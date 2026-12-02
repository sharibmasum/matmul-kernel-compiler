#include "compiler/ir/verifier.hpp"

#include <map>
#include <set>
#include <string>

namespace mkc::ir {

namespace {

struct VerifyContext {
    std::set<std::string> vars;
    // Ordered map for deterministic error order if iterated.
    std::map<std::string, Buffer> buffers;
    bool in_block_context = false;
    std::vector<std::string> errors;

    void error(std::string msg) { errors.push_back(std::move(msg)); }
};

bool is_block_binding(ThreadBinding b) {
    return b == ThreadBinding::BlockX || b == ThreadBinding::BlockY || b == ThreadBinding::BlockZ;
}

void verify_expr(const ExprPtr& expr, VerifyContext& ctx) {
    if (!expr) {
        ctx.error("null expression encountered");
        return;
    }
    if (std::holds_alternative<IntLit>(expr->node) ||
        std::holds_alternative<FloatLit>(expr->node)) {
        return;
    }
    if (const auto* var = std::get_if<Var>(&expr->node)) {
        if (ctx.vars.find(var->name) == ctx.vars.end()) {
            ctx.error("undeclared variable '" + var->name + "'");
        }
        return;
    }
    if (const auto* bin = std::get_if<BinaryOp>(&expr->node)) {
        verify_expr(bin->lhs, ctx);
        verify_expr(bin->rhs, ctx);
        if (bin->lhs) {
            if (const auto* l = std::get_if<Load>(&bin->lhs->node)) {
                if (l->vector_width != 1) {
                    ctx.error("vectorized load not supported inside binary expression");
                }
            }
        }
        if (bin->rhs) {
            if (const auto* r = std::get_if<Load>(&bin->rhs->node)) {
                if (r->vector_width != 1) {
                    ctx.error("vectorized load not supported inside binary expression");
                }
            }
        }
        return;
    }
    if (const auto* ld = std::get_if<Load>(&expr->node)) {
        if (ld->vector_width != 1 && ld->vector_width != 4) {
            ctx.error("invalid load vector_width on buffer '" + ld->buffer +
                      "': expected 1 or 4, got " + std::to_string(ld->vector_width));
        }
        auto it = ctx.buffers.find(ld->buffer);
        if (it == ctx.buffers.end()) {
            ctx.error("load from undeclared buffer '" + ld->buffer + "'");
        } else if (ld->indices.size() != it->second.shape.size()) {
            ctx.error("index rank mismatch on load from buffer '" + ld->buffer + "': expected " +
                      std::to_string(it->second.shape.size()) + ", got " +
                      std::to_string(ld->indices.size()));
        }
        for (const auto& idx : ld->indices) {
            verify_expr(idx, ctx);
        }
    }
}

void verify_write(const std::string& buf_name,
                  const std::vector<ExprPtr>& indices,
                  const ExprPtr& value,
                  const char* op_name,
                  VerifyContext& ctx) {
    auto it = ctx.buffers.find(buf_name);
    if (it == ctx.buffers.end()) {
        ctx.error(std::string(op_name) + " to undeclared buffer '" + buf_name + "'");
    } else {
        if (it->second.is_const) {
            ctx.error(std::string(op_name) + " to const buffer '" + buf_name + "'");
        }
        if (indices.size() != it->second.shape.size()) {
            ctx.error("index rank mismatch on " + std::string(op_name) + " to buffer '" +
                      buf_name + "': expected " + std::to_string(it->second.shape.size()) +
                      ", got " + std::to_string(indices.size()));
        }
    }
    for (const auto& idx : indices) {
        verify_expr(idx, ctx);
    }
    verify_expr(value, ctx);
}

void verify_stmt(const StmtPtr& stmt, VerifyContext& ctx) {
    if (!stmt) {
        ctx.error("null statement encountered");
        return;
    }

    if (const auto* blk = std::get_if<Block>(&stmt->node)) {
        // Track buffers allocated within this block so they don't leak to sibling scopes.
        std::vector<std::string> local_buffers;
        for (const auto& s : blk->stmts) {
            if (const auto* alloc = std::get_if<AllocBuffer>(&s->node)) {
                local_buffers.push_back(alloc->buffer.name);
            }
            verify_stmt(s, ctx);
        }
        for (const auto& name : local_buffers) {
            ctx.buffers.erase(name);
        }
        return;
    }

    if (const auto* loop = std::get_if<ForLoop>(&stmt->node)) {
        if (loop->var.empty()) {
            ctx.error("for-loop has empty loop variable name");
        }
        verify_expr(loop->start, ctx);
        verify_expr(loop->end, ctx);
        verify_expr(loop->step, ctx);

        if (loop->step) {
            if (const auto* step_lit = std::get_if<IntLit>(&loop->step->node)) {
                if (step_lit->value <= 0) {
                    ctx.error("invalid loop step for '" + loop->var +
                              "': step must be > 0, got " + std::to_string(step_lit->value));
                }
            }
        }
        if (loop->start && loop->end) {
            const auto* start_lit = std::get_if<IntLit>(&loop->start->node);
            const auto* end_lit = std::get_if<IntLit>(&loop->end->node);
            if (start_lit && end_lit && end_lit->value < start_lit->value) {
                ctx.error("invalid loop bounds for '" + loop->var + "': end (" +
                          std::to_string(end_lit->value) + ") < start (" +
                          std::to_string(start_lit->value) + ")");
            }
        }
        if (loop->unroll_factor <= 0) {
            ctx.error("invalid unroll factor for '" + loop->var +
                      "': must be >= 1, got " + std::to_string(loop->unroll_factor));
        }

        bool inserted = false;
        if (!loop->var.empty()) {
            if (ctx.vars.find(loop->var) != ctx.vars.end()) {
                ctx.error("loop variable '" + loop->var + "' shadows an existing variable");
            } else {
                ctx.vars.insert(loop->var);
                inserted = true;
            }
        }

        bool prev_block_ctx = ctx.in_block_context;
        if (is_block_binding(loop->binding)) {
            ctx.in_block_context = true;
        }

        verify_stmt(loop->body, ctx);

        ctx.in_block_context = prev_block_ctx;
        if (inserted) {
            ctx.vars.erase(loop->var);
        }
        return;
    }

    if (const auto* st = std::get_if<Store>(&stmt->node)) {
        if (st->vector_width != 1 && st->vector_width != 4) {
            ctx.error("invalid store vector_width on buffer '" + st->buffer +
                      "': expected 1 or 4, got " + std::to_string(st->vector_width));
        }
        if (st->vector_width > 1) {
            const auto* rhs_ld = st->value ? std::get_if<Load>(&st->value->node) : nullptr;
            if (!rhs_ld || rhs_ld->vector_width != st->vector_width) {
                ctx.error("vectorized store to '" + st->buffer +
                          "' requires a matching vectorized load RHS");
            }
        } else if (st->value) {
            if (const auto* rhs_ld = std::get_if<Load>(&st->value->node)) {
                if (rhs_ld->vector_width != 1) {
                    ctx.error("scalar store to '" + st->buffer +
                              "' cannot accept a vectorized load RHS");
                }
            }
        }
        verify_write(st->buffer, st->indices, st->value, "store", ctx);
        return;
    }

    if (const auto* acc = std::get_if<Accumulate>(&stmt->node)) {
        if (acc->value) {
            if (const auto* rhs_ld = std::get_if<Load>(&acc->value->node)) {
                if (rhs_ld->vector_width != 1) {
                    ctx.error("accumulate to '" + acc->buffer +
                              "' does not support vectorized load RHS");
                }
            }
        }
        verify_write(acc->buffer, acc->indices, acc->value, "accumulate", ctx);
        return;
    }

    if (const auto* alloc = std::get_if<AllocBuffer>(&stmt->node)) {
        if (alloc->buffer.name.empty()) {
            ctx.error("buffer allocation has empty name");
        }
        if (alloc->buffer.shape.empty()) {
            ctx.error("buffer '" + alloc->buffer.name + "' has empty shape");
        }
        for (const auto& dim : alloc->buffer.shape) {
            verify_expr(dim, ctx);
            if (dim) {
                if (const auto* lit = std::get_if<IntLit>(&dim->node)) {
                    if (lit->value <= 0) {
                        ctx.error("buffer '" + alloc->buffer.name +
                                  "' has non-positive dimension " + std::to_string(lit->value));
                    }
                }
            }
        }
        if (ctx.buffers.find(alloc->buffer.name) != ctx.buffers.end()) {
            ctx.error("duplicate buffer declaration '" + alloc->buffer.name + "'");
        } else if (!alloc->buffer.name.empty()) {
            ctx.buffers.emplace(alloc->buffer.name, alloc->buffer);
        }
        return;
    }

    if (std::holds_alternative<Sync>(stmt->node)) {
        if (!ctx.in_block_context) {
            ctx.error("sync statement outside device/block context");
        }
        return;
    }
}

void verify_dim3(const Dim3Expr& d, VerifyContext& ctx) {
    verify_expr(d.x, ctx);
    verify_expr(d.y, ctx);
    verify_expr(d.z, ctx);
}

}  // namespace

VerifyResult verify_ir(const KernelIR& kernel) {
    VerifyContext ctx;

    if (kernel.name.empty()) {
        ctx.error("kernel name must not be empty");
    }

    for (const auto& p : kernel.params) {
        if (p.empty()) {
            ctx.error("kernel parameter name must not be empty");
            continue;
        }
        if (!ctx.vars.insert(p).second) {
            ctx.error("duplicate kernel parameter '" + p + "'");
        }
    }

    auto register_io_buffer = [&](const Buffer& b) {
        if (b.name.empty()) {
            ctx.error("I/O buffer has empty name");
            return;
        }
        if (b.shape.empty()) {
            ctx.error("I/O buffer '" + b.name + "' has empty shape");
        }
        for (const auto& dim : b.shape) {
            verify_expr(dim, ctx);
        }
        if (ctx.buffers.find(b.name) != ctx.buffers.end()) {
            ctx.error("duplicate I/O buffer '" + b.name + "'");
        } else {
            ctx.buffers.emplace(b.name, b);
        }
    };

    for (const auto& b : kernel.inputs) {
        register_io_buffer(b);
    }
    for (const auto& b : kernel.outputs) {
        register_io_buffer(b);
    }

    if (kernel.launch_config.has_value()) {
        verify_dim3(kernel.launch_config->grid, ctx);
        verify_dim3(kernel.launch_config->block, ctx);
        ctx.in_block_context = true;
    }

    if (!kernel.root) {
        ctx.error("kernel root statement is null");
    } else {
        verify_stmt(kernel.root, ctx);
    }

    VerifyResult res;
    res.ok = ctx.errors.empty();
    res.errors = std::move(ctx.errors);
    return res;
}

}  // namespace mkc::ir
