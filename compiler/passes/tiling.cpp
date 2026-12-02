#include "compiler/passes/tiling.hpp"

#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace mkc::passes {

namespace {

ir::ExprPtr clone_and_substitute_expr(const ir::ExprPtr& expr,
                                      const std::map<std::string, ir::ExprPtr>& subs) {
    if (!expr) {
        return nullptr;
    }
    if (const auto* lit = std::get_if<ir::IntLit>(&expr->node)) {
        return ir::make_int(lit->value);
    }
    if (const auto* flt = std::get_if<ir::FloatLit>(&expr->node)) {
        return ir::make_float(flt->value);
    }
    if (const auto* var = std::get_if<ir::Var>(&expr->node)) {
        auto it = subs.find(var->name);
        if (it != subs.end()) {
            return clone_and_substitute_expr(it->second, {});
        }
        return ir::make_var(var->name);
    }
    if (const auto* bin = std::get_if<ir::BinaryOp>(&expr->node)) {
        return ir::make_binop(bin->op, clone_and_substitute_expr(bin->lhs, subs),
                              clone_and_substitute_expr(bin->rhs, subs));
    }
    if (const auto* ld = std::get_if<ir::Load>(&expr->node)) {
        std::vector<ir::ExprPtr> new_indices;
        new_indices.reserve(ld->indices.size());
        for (const auto& idx : ld->indices) {
            new_indices.push_back(clone_and_substitute_expr(idx, subs));
        }
        return ir::make_load(ld->buffer, std::move(new_indices));
    }
    return nullptr;
}

ir::StmtPtr clone_and_substitute_stmt(const ir::StmtPtr& stmt,
                                      const std::map<std::string, ir::ExprPtr>& subs) {
    if (!stmt) {
        return nullptr;
    }
    if (const auto* blk = std::get_if<ir::Block>(&stmt->node)) {
        std::vector<ir::StmtPtr> new_stmts;
        new_stmts.reserve(blk->stmts.size());
        for (const auto& s : blk->stmts) {
            new_stmts.push_back(clone_and_substitute_stmt(s, subs));
        }
        return ir::make_block(std::move(new_stmts));
    }
    if (const auto* loop = std::get_if<ir::ForLoop>(&stmt->node)) {
        std::map<std::string, ir::ExprPtr> inner_subs = subs;
        inner_subs.erase(loop->var);
        return ir::make_for(loop->var, clone_and_substitute_expr(loop->start, subs),
                            clone_and_substitute_expr(loop->end, subs),
                            clone_and_substitute_stmt(loop->body, inner_subs),
                            clone_and_substitute_expr(loop->step, subs), loop->binding,
                            loop->unroll_factor);
    }
    if (const auto* st = std::get_if<ir::Store>(&stmt->node)) {
        std::vector<ir::ExprPtr> new_indices;
        new_indices.reserve(st->indices.size());
        for (const auto& idx : st->indices) {
            new_indices.push_back(clone_and_substitute_expr(idx, subs));
        }
        return ir::make_store(st->buffer, std::move(new_indices),
                              clone_and_substitute_expr(st->value, subs));
    }
    if (const auto* acc = std::get_if<ir::Accumulate>(&stmt->node)) {
        std::vector<ir::ExprPtr> new_indices;
        new_indices.reserve(acc->indices.size());
        for (const auto& idx : acc->indices) {
            new_indices.push_back(clone_and_substitute_expr(idx, subs));
        }
        return ir::make_accumulate(acc->buffer, std::move(new_indices),
                                   clone_and_substitute_expr(acc->value, subs));
    }
    if (const auto* alloc = std::get_if<ir::AllocBuffer>(&stmt->node)) {
        ir::Buffer buf = alloc->buffer;
        for (auto& dim : buf.shape) {
            dim = clone_and_substitute_expr(dim, subs);
        }
        return ir::make_alloc(std::move(buf), alloc->init_value);
    }
    if (std::holds_alternative<ir::Sync>(stmt->node)) {
        return ir::make_sync();
    }
    return nullptr;
}

const ir::ForLoop* unwrap_single_for(const ir::StmtPtr& stmt) {
    if (!stmt) {
        return nullptr;
    }
    if (const auto* loop = std::get_if<ir::ForLoop>(&stmt->node)) {
        return loop;
    }
    if (const auto* blk = std::get_if<ir::Block>(&stmt->node)) {
        if (blk->stmts.size() == 1) {
            return unwrap_single_for(blk->stmts[0]);
        }
    }
    return nullptr;
}

bool is_int_literal(const ir::ExprPtr& expr, int64_t expected) {
    if (!expr) {
        return false;
    }
    const auto* lit = std::get_if<ir::IntLit>(&expr->node);
    return lit != nullptr && lit->value == expected;
}

ir::ExprPtr make_tiled_coord(const std::string& outer_var, int tile_size, const std::string& inner_var) {
    if (tile_size == 1) {
        return ir::make_add(ir::make_var(outer_var), ir::make_var(inner_var));
    }
    return ir::make_add(ir::make_mul(ir::make_var(outer_var), ir::make_int(tile_size)),
                        ir::make_var(inner_var));
}

}  // namespace

void TilingPass::run(ir::KernelIR& kernel, const Schedule& schedule) {
    const ir::ForLoop* loop_i = unwrap_single_for(kernel.root);
    if (!loop_i) {
        throw std::runtime_error("TilingPass expects an outer i-loop at kernel root");
    }
    const ir::ForLoop* loop_j = unwrap_single_for(loop_i->body);
    if (!loop_j) {
        throw std::runtime_error("TilingPass expects a nested j-loop inside '" + loop_i->var + "'");
    }
    const ir::ForLoop* loop_k = unwrap_single_for(loop_j->body);
    if (!loop_k) {
        throw std::runtime_error("TilingPass expects a nested k-loop inside '" + loop_j->var + "'");
    }

    for (const ir::ForLoop* lp : {loop_i, loop_j, loop_k}) {
        if (!is_int_literal(lp->start, 0) || !is_int_literal(lp->step, 1)) {
            throw std::runtime_error("TilingPass requires loop '" + lp->var +
                                     "' to have start=0 and step=1");
        }
        if (lp->binding != ir::ThreadBinding::None) {
            throw std::runtime_error("TilingPass expects unbound loops, but '" + lp->var +
                                     "' is already bound");
        }
    }

    std::map<std::string, ir::ExprPtr> subs;
    subs[loop_i->var] = make_tiled_coord("bi", schedule.tile_m, "ti");
    subs[loop_j->var] = make_tiled_coord("bj", schedule.tile_n, "tj");
    subs[loop_k->var] = make_tiled_coord("ko", schedule.tile_k, "ki");

    ir::StmtPtr rewritten_body = clone_and_substitute_stmt(loop_k->body, subs);

    ir::ExprPtr bi_end = ir::make_div(clone_and_substitute_expr(loop_i->end, {}),
                                      ir::make_int(schedule.tile_m));
    ir::ExprPtr bj_end = ir::make_div(clone_and_substitute_expr(loop_j->end, {}),
                                      ir::make_int(schedule.tile_n));
    ir::ExprPtr ko_end = ir::make_div(clone_and_substitute_expr(loop_k->end, {}),
                                      ir::make_int(schedule.tile_k));

    auto ki_loop = ir::make_for("ki", ir::make_int(0), ir::make_int(schedule.tile_k),
                                std::move(rewritten_body));
    auto tj_loop = ir::make_for("tj", ir::make_int(0), ir::make_int(schedule.tile_n),
                                std::move(ki_loop));
    auto ti_loop = ir::make_for("ti", ir::make_int(0), ir::make_int(schedule.tile_m),
                                std::move(tj_loop));
    auto ko_loop = ir::make_for("ko", ir::make_int(0), std::move(ko_end), std::move(ti_loop));
    auto bj_loop = ir::make_for("bj", ir::make_int(0), std::move(bj_end), std::move(ko_loop));
    auto bi_loop = ir::make_for("bi", ir::make_int(0), std::move(bi_end), std::move(bj_loop));

    kernel.root = std::move(bi_loop);
}

}  // namespace mkc::passes
