#include "compiler/runtime/ir_interpreter.hpp"

#include <algorithm>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "compiler/ir/verifier.hpp"

namespace mkc::runtime {

namespace {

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

bool stmt_contains_sync_or_thread_binding(const ir::StmtPtr& stmt) {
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

int64_t eval_int_expr(const ir::ExprPtr& expr,
                      const ThreadEnv& env,
                      const SharedState& shared);

float eval_float_expr(const ir::ExprPtr& expr,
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

int64_t eval_int_expr(const ir::ExprPtr& expr,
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

RuntimeBuffer& lookup_writable_buffer(const std::string& name,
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

void eval_stmt_single_thread(const ir::StmtPtr& stmt,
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

void eval_stmt_cooperative(const ir::StmtPtr& stmt,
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
        return;
    }

    for (auto& t : threads) {
        eval_stmt_single_thread(stmt, t, shared);
    }
}

}  // namespace

void eval_gemm_ir(const ir::KernelIR& kernel,
                  int M,
                  int N,
                  int K,
                  const float* A,
                  const float* B,
                  float* C,
                  const float* bias) {
    ir::VerifyResult check = ir::verify_ir(kernel);
    if (!check.ok) {
        throw std::runtime_error("Cannot evaluate invalid IR: " + check.errors[0]);
    }

    SharedState shared;
    shared.global_buffers["A"] = RuntimeBuffer{{M, K}, {}, const_cast<float*>(A)};
    shared.global_buffers["B"] = RuntimeBuffer{{K, N}, {}, const_cast<float*>(B)};
    shared.global_buffers["C"] = RuntimeBuffer{{M, N}, {}, C};
    if (bias != nullptr) {
        shared.global_buffers["bias"] = RuntimeBuffer{{N}, {}, const_cast<float*>(bias)};
    }

    ThreadEnv root_env;
    root_env.vars["M"] = M;
    root_env.vars["N"] = N;
    root_env.vars["K"] = K;
    std::vector<ThreadEnv> threads = {root_env};

    eval_stmt_cooperative(kernel.root, threads, shared);
}

}  // namespace mkc::runtime
