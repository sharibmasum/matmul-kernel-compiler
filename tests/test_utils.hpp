#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "compiler/ir/ir.hpp"
#include "compiler/ir/verifier.hpp"

namespace mkc::test {

// ---------------------------------------------------------------------------
// Golden-IR file helpers and readable line-by-line diffing
// ---------------------------------------------------------------------------

inline std::string golden_ir_path(const std::string& filename) {
#ifdef MKC_SOURCE_DIR
    return std::string(MKC_SOURCE_DIR) + "/tests/golden/" + filename;
#else
    return "tests/golden/" + filename;
#endif
}

inline std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Failed to read file '" + path + "'");
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

inline std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        lines.push_back(line);
    }
    return lines;
}

// Produce a readable unified-style line diff between expected and actual IR text.
inline std::string diff_ir_text(const std::string& expected, const std::string& actual) {
    auto exp_lines = split_lines(expected);
    auto act_lines = split_lines(actual);
    const size_t max_lines = std::max(exp_lines.size(), act_lines.size());

    std::ostringstream oss;
    oss << "Golden IR mismatch (expected " << exp_lines.size() << " lines, got "
        << act_lines.size() << " lines):\n";
    for (size_t i = 0; i < max_lines; ++i) {
        bool has_exp = i < exp_lines.size();
        bool has_act = i < act_lines.size();
        if (has_exp && has_act && exp_lines[i] == act_lines[i]) {
            oss << "  " << (i + 1) << " | " << exp_lines[i] << "\n";
        } else {
            if (has_exp) {
                oss << "- " << (i + 1) << " | " << exp_lines[i] << "\n";
            }
            if (has_act) {
                oss << "+ " << (i + 1) << " | " << act_lines[i] << "\n";
            }
        }
    }
    return oss.str();
}

inline void expect_matches_golden_ir(const std::string& actual_ir,
                                     const std::string& golden_filename) {
    std::string expected = read_text_file(golden_ir_path(golden_filename));
    EXPECT_EQ(actual_ir, expected) << diff_ir_text(expected, actual_ir);
}

// ---------------------------------------------------------------------------
// CPU-only IR interpreter for numeric verification of optimization passes
// ---------------------------------------------------------------------------

namespace detail {

struct RuntimeBuffer {
    std::vector<int64_t> shape;
    std::vector<float> data;
    float* external_ptr = nullptr;

    float& at(const std::vector<int64_t>& indices) {
        if (indices.size() != shape.size()) {
            throw std::runtime_error("IR eval: index rank mismatch");
        }
        int64_t flat = 0;
        for (size_t d = 0; d < indices.size(); ++d) {
            if (indices[d] < 0 || indices[d] >= shape[d]) {
                throw std::runtime_error("IR eval: out-of-bounds index " +
                                         std::to_string(indices[d]) + " for dim " +
                                         std::to_string(shape[d]));
            }
            flat = flat * shape[d] + indices[d];
        }
        return external_ptr ? external_ptr[flat] : data[static_cast<size_t>(flat)];
    }

    float read(const std::vector<int64_t>& indices) const {
        if (indices.size() != shape.size()) {
            throw std::runtime_error("IR eval: index rank mismatch");
        }
        int64_t flat = 0;
        for (size_t d = 0; d < indices.size(); ++d) {
            if (indices[d] < 0 || indices[d] >= shape[d]) {
                throw std::runtime_error("IR eval: out-of-bounds index " +
                                         std::to_string(indices[d]) + " for dim " +
                                         std::to_string(shape[d]));
            }
            flat = flat * shape[d] + indices[d];
        }
        return external_ptr ? external_ptr[flat] : data[static_cast<size_t>(flat)];
    }
};

struct ThreadEnv {
    std::map<std::string, int64_t> vars;
    std::map<std::string, RuntimeBuffer> reg_buffers;
};

struct SharedState {
    std::map<std::string, RuntimeBuffer> global_buffers;
    std::map<std::string, RuntimeBuffer> shared_buffers;
};

inline bool stmt_contains_sync_or_thread_binding(const ir::StmtPtr& stmt) {
    bool found = false;
    ir::walk_stmt(stmt, [&](const ir::Stmt& s) {
        if (std::holds_alternative<ir::Sync>(s.node)) {
            found = true;
        } else if (const auto* loop = std::get_if<ir::ForLoop>(&s.node)) {
            if (loop->binding == ir::ThreadBinding::ThreadX ||
                loop->binding == ir::ThreadBinding::ThreadY ||
                loop->binding == ir::ThreadBinding::ThreadZ) {
                found = true;
            }
        }
    });
    return found;
}

inline int64_t eval_int_expr(const ir::ExprPtr& expr,
                             const ThreadEnv& env,
                             const SharedState& shared);

inline float eval_float_expr(const ir::ExprPtr& expr,
                             const ThreadEnv& env,
                             const SharedState& shared) {
    if (const auto* flt = std::get_if<ir::FloatLit>(&expr->node)) {
        return flt->value;
    }
    if (const auto* lit = std::get_if<ir::IntLit>(&expr->node)) {
        return static_cast<float>(lit->value);
    }
    if (const auto* bin = std::get_if<ir::BinaryOp>(&expr->node)) {
        float l = eval_float_expr(bin->lhs, env, shared);
        float r = eval_float_expr(bin->rhs, env, shared);
        switch (bin->op) {
            case ir::BinOp::Add:
                return l + r;
            case ir::BinOp::Sub:
                return l - r;
            case ir::BinOp::Mul:
                return l * r;
            case ir::BinOp::Div:
                return l / r;
            case ir::BinOp::Mod:
                throw std::runtime_error("IR eval: float modulo unsupported");
            case ir::BinOp::Max:
                return std::max(l, r);
        }
    }
    if (const auto* ld = std::get_if<ir::Load>(&expr->node)) {
        std::vector<int64_t> idxs;
        idxs.reserve(ld->indices.size());
        for (const auto& idx : ld->indices) {
            idxs.push_back(eval_int_expr(idx, env, shared));
        }
        auto reg_it = env.reg_buffers.find(ld->buffer);
        if (reg_it != env.reg_buffers.end()) {
            return reg_it->second.read(idxs);
        }
        auto smem_it = shared.shared_buffers.find(ld->buffer);
        if (smem_it != shared.shared_buffers.end()) {
            return smem_it->second.read(idxs);
        }
        auto glob_it = shared.global_buffers.find(ld->buffer);
        if (glob_it != shared.global_buffers.end()) {
            return glob_it->second.read(idxs);
        }
        throw std::runtime_error("IR eval: unknown buffer '" + ld->buffer + "'");
    }
    throw std::runtime_error("IR eval: unexpected float expression");
}

inline int64_t eval_int_expr(const ir::ExprPtr& expr,
                             const ThreadEnv& env,
                             const SharedState& shared) {
    if (const auto* lit = std::get_if<ir::IntLit>(&expr->node)) {
        return lit->value;
    }
    if (const auto* var = std::get_if<ir::Var>(&expr->node)) {
        auto it = env.vars.find(var->name);
        if (it == env.vars.end()) {
            throw std::runtime_error("IR eval: unknown variable '" + var->name + "'");
        }
        return it->second;
    }
    if (const auto* bin = std::get_if<ir::BinaryOp>(&expr->node)) {
        int64_t l = eval_int_expr(bin->lhs, env, shared);
        int64_t r = eval_int_expr(bin->rhs, env, shared);
        switch (bin->op) {
            case ir::BinOp::Add:
                return l + r;
            case ir::BinOp::Sub:
                return l - r;
            case ir::BinOp::Mul:
                return l * r;
            case ir::BinOp::Div:
                return l / r;
            case ir::BinOp::Mod:
                return l % r;
            case ir::BinOp::Max:
                return std::max(l, r);
        }
    }
    throw std::runtime_error("IR eval: unexpected int expression");
}

inline RuntimeBuffer& lookup_writable_buffer(const std::string& name,
                                             ThreadEnv& env,
                                             SharedState& shared) {
    auto reg_it = env.reg_buffers.find(name);
    if (reg_it != env.reg_buffers.end()) {
        return reg_it->second;
    }
    auto smem_it = shared.shared_buffers.find(name);
    if (smem_it != shared.shared_buffers.end()) {
        return smem_it->second;
    }
    auto glob_it = shared.global_buffers.find(name);
    if (glob_it != shared.global_buffers.end()) {
        return glob_it->second;
    }
    throw std::runtime_error("IR eval: unknown writable buffer '" + name + "'");
}

inline void eval_stmt_single_thread(const ir::StmtPtr& stmt,
                                    ThreadEnv& env,
                                    SharedState& shared) {
    if (const auto* blk = std::get_if<ir::Block>(&stmt->node)) {
        std::vector<std::string> local_regs;
        std::vector<std::string> local_smem;
        for (const auto& s : blk->stmts) {
            if (const auto* alloc = std::get_if<ir::AllocBuffer>(&s->node)) {
                if (alloc->buffer.scope == ir::MemoryScope::Register) {
                    local_regs.push_back(alloc->buffer.name);
                } else if (alloc->buffer.scope == ir::MemoryScope::Shared) {
                    local_smem.push_back(alloc->buffer.name);
                }
            }
            eval_stmt_single_thread(s, env, shared);
        }
        for (const auto& name : local_regs) {
            env.reg_buffers.erase(name);
        }
        for (const auto& name : local_smem) {
            shared.shared_buffers.erase(name);
        }
        return;
    }
    if (const auto* loop = std::get_if<ir::ForLoop>(&stmt->node)) {
        int64_t start = eval_int_expr(loop->start, env, shared);
        int64_t end = eval_int_expr(loop->end, env, shared);
        int64_t step = eval_int_expr(loop->step, env, shared);
        for (int64_t v = start; v < end; v += step) {
            env.vars[loop->var] = v;
            eval_stmt_single_thread(loop->body, env, shared);
        }
        env.vars.erase(loop->var);
        return;
    }
    if (const auto* st = std::get_if<ir::Store>(&stmt->node)) {
        std::vector<int64_t> idxs;
        idxs.reserve(st->indices.size());
        for (const auto& idx : st->indices) {
            idxs.push_back(eval_int_expr(idx, env, shared));
        }
        if (st->vector_width > 1) {
            const auto* ld = std::get_if<ir::Load>(&st->value->node);
            if (!ld || ld->vector_width != st->vector_width) {
                throw std::runtime_error("IR eval: vectorized store requires matching vector load");
            }
            std::vector<int64_t> src_idxs;
            src_idxs.reserve(ld->indices.size());
            for (const auto& idx : ld->indices) {
                src_idxs.push_back(eval_int_expr(idx, env, shared));
            }
            const RuntimeBuffer* src_buf = nullptr;
            if (auto it = env.reg_buffers.find(ld->buffer); it != env.reg_buffers.end()) {
                src_buf = &it->second;
            } else if (auto it = shared.shared_buffers.find(ld->buffer);
                       it != shared.shared_buffers.end()) {
                src_buf = &it->second;
            } else if (auto it = shared.global_buffers.find(ld->buffer);
                       it != shared.global_buffers.end()) {
                src_buf = &it->second;
            } else {
                throw std::runtime_error("IR eval: unknown buffer '" + ld->buffer + "'");
            }
            RuntimeBuffer& dst_buf = lookup_writable_buffer(st->buffer, env, shared);
            for (int lane = 0; lane < st->vector_width; ++lane) {
                auto dst_lane = idxs;
                auto src_lane = src_idxs;
                dst_lane.back() += lane;
                src_lane.back() += lane;
                dst_buf.at(dst_lane) = src_buf->read(src_lane);
            }
            return;
        }
        float val = eval_float_expr(st->value, env, shared);
        lookup_writable_buffer(st->buffer, env, shared).at(idxs) = val;
        return;
    }
    if (const auto* acc = std::get_if<ir::Accumulate>(&stmt->node)) {
        std::vector<int64_t> idxs;
        idxs.reserve(acc->indices.size());
        for (const auto& idx : acc->indices) {
            idxs.push_back(eval_int_expr(idx, env, shared));
        }
        float val = eval_float_expr(acc->value, env, shared);
        lookup_writable_buffer(acc->buffer, env, shared).at(idxs) += val;
        return;
    }
    if (const auto* alloc = std::get_if<ir::AllocBuffer>(&stmt->node)) {
        RuntimeBuffer rb;
        int64_t total = 1;
        for (const auto& d : alloc->buffer.shape) {
            int64_t dim = eval_int_expr(d, env, shared);
            rb.shape.push_back(dim);
            total *= dim;
        }
        rb.data.assign(static_cast<size_t>(total), alloc->init_value.value_or(0.0f));
        if (alloc->buffer.scope == ir::MemoryScope::Register) {
            env.reg_buffers[alloc->buffer.name] = std::move(rb);
        } else if (alloc->buffer.scope == ir::MemoryScope::Shared) {
            shared.shared_buffers[alloc->buffer.name] = std::move(rb);
        }
        return;
    }
    if (std::holds_alternative<ir::Sync>(stmt->node)) {
        return;
    }
}

inline void eval_stmt_cooperative(const ir::StmtPtr& stmt,
                                  std::vector<ThreadEnv>& threads,
                                  SharedState& shared) {
    if (const auto* blk = std::get_if<ir::Block>(&stmt->node)) {
        std::vector<std::string> local_regs;
        std::vector<std::string> local_smem;
        for (const auto& s : blk->stmts) {
            if (const auto* alloc = std::get_if<ir::AllocBuffer>(&s->node)) {
                if (alloc->buffer.scope == ir::MemoryScope::Register) {
                    local_regs.push_back(alloc->buffer.name);
                } else if (alloc->buffer.scope == ir::MemoryScope::Shared) {
                    local_smem.push_back(alloc->buffer.name);
                }
            }
            eval_stmt_cooperative(s, threads, shared);
        }
        for (auto& t : threads) {
            for (const auto& name : local_regs) {
                t.reg_buffers.erase(name);
            }
        }
        for (const auto& name : local_smem) {
            shared.shared_buffers.erase(name);
        }
        return;
    }

    if (const auto* loop = std::get_if<ir::ForLoop>(&stmt->node)) {
        if (loop->binding == ir::ThreadBinding::ThreadX ||
            loop->binding == ir::ThreadBinding::ThreadY ||
            loop->binding == ir::ThreadBinding::ThreadZ) {
            std::vector<ThreadEnv> fanned;
            for (const auto& t : threads) {
                int64_t start = eval_int_expr(loop->start, t, shared);
                int64_t end = eval_int_expr(loop->end, t, shared);
                int64_t step = eval_int_expr(loop->step, t, shared);
                for (int64_t v = start; v < end; v += step) {
                    ThreadEnv copy = t;
                    copy.vars[loop->var] = v;
                    fanned.push_back(std::move(copy));
                }
            }
            eval_stmt_cooperative(loop->body, fanned, shared);
            return;
        }

        if (loop->binding == ir::ThreadBinding::BlockX ||
            loop->binding == ir::ThreadBinding::BlockY ||
            loop->binding == ir::ThreadBinding::BlockZ) {
            // Execute each block sequentially with its own fresh shared memory state.
            int64_t start = eval_int_expr(loop->start, threads[0], shared);
            int64_t end = eval_int_expr(loop->end, threads[0], shared);
            int64_t step = eval_int_expr(loop->step, threads[0], shared);
            for (int64_t v = start; v < end; v += step) {
                std::vector<ThreadEnv> block_threads = threads;
                for (auto& t : block_threads) {
                    t.vars[loop->var] = v;
                }
                eval_stmt_cooperative(loop->body, block_threads, shared);
            }
            return;
        }

        if (stmt_contains_sync_or_thread_binding(loop->body)) {
            // Lockstep loop across all threads in the block (e.g., ko loop containing sync).
            int64_t start = eval_int_expr(loop->start, threads[0], shared);
            int64_t end = eval_int_expr(loop->end, threads[0], shared);
            int64_t step = eval_int_expr(loop->step, threads[0], shared);
            for (int64_t v = start; v < end; v += step) {
                for (auto& t : threads) {
                    t.vars[loop->var] = v;
                }
                eval_stmt_cooperative(loop->body, threads, shared);
            }
            for (auto& t : threads) {
                t.vars.erase(loop->var);
            }
            return;
        }

        // Pure per-thread loop without sync or nested thread bindings.
        for (auto& t : threads) {
            eval_stmt_single_thread(stmt, t, shared);
        }
        return;
    }

    if (const auto* alloc = std::get_if<ir::AllocBuffer>(&stmt->node)) {
        if (alloc->buffer.scope == ir::MemoryScope::Shared) {
            RuntimeBuffer rb;
            int64_t total = 1;
            for (const auto& d : alloc->buffer.shape) {
                int64_t dim = eval_int_expr(d, threads[0], shared);
                rb.shape.push_back(dim);
                total *= dim;
            }
            rb.data.assign(static_cast<size_t>(total), alloc->init_value.value_or(0.0f));
            shared.shared_buffers[alloc->buffer.name] = std::move(rb);
        } else {
            for (auto& t : threads) {
                eval_stmt_single_thread(stmt, t, shared);
            }
        }
        return;
    }

    if (std::holds_alternative<ir::Sync>(stmt->node)) {
        // All threads have already completed prior statements in lockstep.
        return;
    }

    // Store / Accumulate
    for (auto& t : threads) {
        eval_stmt_single_thread(stmt, t, shared);
    }
}

}  // namespace detail

// Execute a verified GEMM KernelIR on CPU (simulating blocks, threads, shared memory,
// registers, and sync barriers) to numerically verify IR passes without requiring a GPU.
inline void eval_gemm_ir(const ir::KernelIR& kernel,
                         int M,
                         int N,
                         int K,
                         const float* A,
                         const float* B,
                         float* C,
                         const float* bias = nullptr) {
    ir::VerifyResult check = ir::verify_ir(kernel);
    if (!check.ok) {
        throw std::runtime_error("Cannot evaluate invalid IR: " + check.errors[0]);
    }

    detail::SharedState shared;
    shared.global_buffers["A"] =
        detail::RuntimeBuffer{{M, K}, {}, const_cast<float*>(A)};
    shared.global_buffers["B"] =
        detail::RuntimeBuffer{{K, N}, {}, const_cast<float*>(B)};
    shared.global_buffers["C"] = detail::RuntimeBuffer{{M, N}, {}, C};
    if (bias != nullptr) {
        shared.global_buffers["bias"] =
            detail::RuntimeBuffer{{N}, {}, const_cast<float*>(bias)};
    }

    detail::ThreadEnv root_env;
    root_env.vars["M"] = M;
    root_env.vars["N"] = N;
    root_env.vars["K"] = K;
    std::vector<detail::ThreadEnv> threads = {root_env};

    detail::eval_stmt_cooperative(kernel.root, threads, shared);
}

}  // namespace mkc::test
