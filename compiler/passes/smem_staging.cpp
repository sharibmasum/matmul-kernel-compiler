#include "compiler/passes/smem_staging.hpp"

#include <stdexcept>
#include <string>
#include <vector>

#include "compiler/passes/ir_utils.hpp"

namespace mkc::passes {

namespace {

bool matches_scaled_var(const ir::ExprPtr& expr, const std::string& var_name, int scale) {
    if (!expr) {
        return false;
    }
    if (scale == 1) {
        const auto* v = std::get_if<ir::Var>(&expr->node);
        return v != nullptr && v->name == var_name;
    }
    const auto* bin = std::get_if<ir::BinaryOp>(&expr->node);
    if (!bin || bin->op != ir::BinOp::Mul) {
        return false;
    }
    const auto* lhs_var = std::get_if<ir::Var>(&bin->lhs->node);
    const auto* rhs_lit = std::get_if<ir::IntLit>(&bin->rhs->node);
    return lhs_var != nullptr && lhs_var->name == var_name && rhs_lit != nullptr &&
           rhs_lit->value == scale;
}

// Strip a leading `<var> * <scale> + <rest>` (or `<var> + <rest>` when scale == 1) prefix
// from a tiled global coordinate expression to recover the tile-local coordinate `<rest>`.
ir::ExprPtr strip_tile_offset(const ir::ExprPtr& expr, const std::string& var_name, int scale) {
    const auto* bin = std::get_if<ir::BinaryOp>(&expr->node);
    if (bin && bin->op == ir::BinOp::Add && matches_scaled_var(bin->lhs, var_name, scale)) {
        return detail::clone_expr(bin->rhs);
    }
    throw std::runtime_error("SmemStagingPass could not extract tile-local index offset for '" +
                             var_name + "'");
}

ir::ExprPtr rewrite_ab_loads_expr(const ir::ExprPtr& expr, const Schedule& sched) {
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
        return ir::make_var(var->name);
    }
    if (const auto* bin = std::get_if<ir::BinaryOp>(&expr->node)) {
        return ir::make_binop(bin->op, rewrite_ab_loads_expr(bin->lhs, sched),
                              rewrite_ab_loads_expr(bin->rhs, sched));
    }
    if (const auto* ld = std::get_if<ir::Load>(&expr->node)) {
        if (ld->buffer == "A" && ld->indices.size() == 2) {
            auto local_row = strip_tile_offset(ld->indices[0], "bi", sched.tile_m);
            auto local_col = strip_tile_offset(ld->indices[1], "ko", sched.tile_k);
            return ir::make_load("As", {std::move(local_row), std::move(local_col)});
        }
        if (ld->buffer == "B" && ld->indices.size() == 2) {
            auto local_row = strip_tile_offset(ld->indices[0], "ko", sched.tile_k);
            auto local_col = strip_tile_offset(ld->indices[1], "bj", sched.tile_n);
            return ir::make_load("Bs", {std::move(local_row), std::move(local_col)});
        }
        std::vector<ir::ExprPtr> new_indices;
        new_indices.reserve(ld->indices.size());
        for (const auto& idx : ld->indices) {
            new_indices.push_back(rewrite_ab_loads_expr(idx, sched));
        }
        return ir::make_load(ld->buffer, std::move(new_indices));
    }
    return nullptr;
}

ir::StmtPtr rewrite_ab_loads_stmt(const ir::StmtPtr& stmt, const Schedule& sched) {
    if (!stmt) {
        return nullptr;
    }
    if (const auto* blk = std::get_if<ir::Block>(&stmt->node)) {
        std::vector<ir::StmtPtr> stmts;
        stmts.reserve(blk->stmts.size());
        for (const auto& s : blk->stmts) {
            stmts.push_back(rewrite_ab_loads_stmt(s, sched));
        }
        return ir::make_block(std::move(stmts));
    }
    if (const auto* loop = std::get_if<ir::ForLoop>(&stmt->node)) {
        return ir::make_for(loop->var, detail::clone_expr(loop->start),
                            detail::clone_expr(loop->end),
                            rewrite_ab_loads_stmt(loop->body, sched),
                            detail::clone_expr(loop->step), loop->binding, loop->unroll_factor);
    }
    if (const auto* st = std::get_if<ir::Store>(&stmt->node)) {
        std::vector<ir::ExprPtr> new_indices;
        new_indices.reserve(st->indices.size());
        for (const auto& idx : st->indices) {
            new_indices.push_back(rewrite_ab_loads_expr(idx, sched));
        }
        return ir::make_store(st->buffer, std::move(new_indices),
                              rewrite_ab_loads_expr(st->value, sched));
    }
    if (const auto* acc = std::get_if<ir::Accumulate>(&stmt->node)) {
        std::vector<ir::ExprPtr> new_indices;
        new_indices.reserve(acc->indices.size());
        for (const auto& idx : acc->indices) {
            new_indices.push_back(rewrite_ab_loads_expr(idx, sched));
        }
        return ir::make_accumulate(acc->buffer, std::move(new_indices),
                                   rewrite_ab_loads_expr(acc->value, sched));
    }
    if (std::holds_alternative<ir::AllocBuffer>(stmt->node)) {
        return detail::clone_stmt(stmt);
    }
    if (std::holds_alternative<ir::Sync>(stmt->node)) {
        return ir::make_sync();
    }
    return nullptr;
}

ir::ExprPtr make_tile_coord(const std::string& outer_var, int scale, ir::ExprPtr local_expr) {
    if (scale == 1) {
        return ir::make_add(ir::make_var(outer_var), std::move(local_expr));
    }
    return ir::make_add(ir::make_mul(ir::make_var(outer_var), ir::make_int(scale)),
                        std::move(local_expr));
}

}  // namespace

void SmemStagingPass::run(ir::KernelIR& kernel, const Schedule& schedule) {
    auto* loop_bi = detail::unwrap_single_for_mut(kernel.root);
    if (!loop_bi || loop_bi->binding != ir::ThreadBinding::BlockY) {
        throw std::runtime_error(
            "SmemStagingPass expects a block.y-bound outer loop 'bi' (run ThreadMappingPass first)");
    }
    auto* loop_bj = detail::unwrap_single_for_mut(loop_bi->body);
    if (!loop_bj || loop_bj->binding != ir::ThreadBinding::BlockX) {
        throw std::runtime_error(
            "SmemStagingPass expects a block.x-bound loop 'bj' inside 'bi'");
    }
    auto* loop_ty = detail::unwrap_single_for_mut(loop_bj->body);
    if (!loop_ty || loop_ty->binding != ir::ThreadBinding::ThreadY) {
        throw std::runtime_error(
            "SmemStagingPass expects a thread.y-bound loop 'ty' inside 'bj'");
    }
    auto* loop_tx = detail::unwrap_single_for_mut(loop_ty->body);
    if (!loop_tx || loop_tx->binding != ir::ThreadBinding::ThreadX) {
        throw std::runtime_error(
            "SmemStagingPass expects a thread.x-bound loop 'tx' inside 'ty'");
    }

    // Locate the ko loop inside tx's body (either directly or within a Block).
    ir::ForLoop* loop_ko = nullptr;
    if (auto* direct_ko = std::get_if<ir::ForLoop>(&loop_tx->body->node)) {
        if (direct_ko->var == "ko") {
            loop_ko = direct_ko;
        }
    } else if (auto* tx_blk = std::get_if<ir::Block>(&loop_tx->body->node)) {
        for (auto& s : tx_blk->stmts) {
            if (auto* candidate = std::get_if<ir::ForLoop>(&s->node)) {
                if (candidate->var == "ko") {
                    loop_ko = candidate;
                    break;
                }
            }
        }
    }
    if (!loop_ko) {
        throw std::runtime_error("SmemStagingPass could not find 'ko' loop inside thread body");
    }

    const int threads_x = schedule.threads_x();
    const int num_threads = schedule.threads_per_block();
    const int as_elems = schedule.tile_m * schedule.tile_k;
    const int bs_elems = schedule.tile_k * schedule.tile_n;

    // 1. Allocate block-scoped shared memory tiles As[tile_m, tile_k] and Bs[tile_k, tile_n].
    ir::Buffer as_buf{"As",
                      ir::DataType::FP32,
                      {ir::make_int(schedule.tile_m), ir::make_int(schedule.tile_k)},
                      ir::MemoryScope::Shared,
                      false};
    ir::Buffer bs_buf{"Bs",
                      ir::DataType::FP32,
                      {ir::make_int(schedule.tile_k), ir::make_int(schedule.tile_n)},
                      ir::MemoryScope::Shared,
                      false};

    // 2. Build cooperative global -> shared load loops inside ko.
    auto make_tid = [&]() { return detail::make_scaled_add("ty", threads_x, "tx"); };

    auto as_row = ir::make_div(ir::make_var("load_a"), ir::make_int(schedule.tile_k));
    auto as_col = ir::make_mod(ir::make_var("load_a"), ir::make_int(schedule.tile_k));
    auto a_row = detail::clone_expr(as_row);
    auto a_col = detail::clone_expr(as_col);
    auto store_as = ir::make_store(
        "As", {std::move(as_row), std::move(as_col)},
        ir::make_load("A", {make_tile_coord("bi", schedule.tile_m, std::move(a_row)),
                            make_tile_coord("ko", schedule.tile_k, std::move(a_col))}));
    auto load_a_loop = ir::make_for("load_a", make_tid(), ir::make_int(as_elems),
                                    std::move(store_as), ir::make_int(num_threads));

    auto bs_row = ir::make_div(ir::make_var("load_b"), ir::make_int(schedule.tile_n));
    auto bs_col = ir::make_mod(ir::make_var("load_b"), ir::make_int(schedule.tile_n));
    auto b_row = detail::clone_expr(bs_row);
    auto b_col = detail::clone_expr(bs_col);
    auto store_bs = ir::make_store(
        "Bs", {std::move(bs_row), std::move(bs_col)},
        ir::make_load("B", {make_tile_coord("ko", schedule.tile_k, std::move(b_row)),
                            make_tile_coord("bj", schedule.tile_n, std::move(b_col))}));
    auto load_b_loop = ir::make_for("load_b", make_tid(), ir::make_int(bs_elems),
                                    std::move(store_bs), ir::make_int(num_threads));

    // 3. Rewrite inner compute loads A[...] -> As[...] and B[...] -> Bs[...], wrapped by Sync.
    ir::StmtPtr staged_compute = rewrite_ab_loads_stmt(loop_ko->body, schedule);
    loop_ko->body = ir::make_block({
        std::move(load_a_loop),
        std::move(load_b_loop),
        ir::make_sync(),
        std::move(staged_compute),
        ir::make_sync(),
    });

    // 4. Insert As and Bs allocations into bj's block scope before ty.
    ir::StmtPtr existing_ty = loop_bj->body;
    loop_bj->body = ir::make_block({
        ir::make_alloc(std::move(as_buf)),
        ir::make_alloc(std::move(bs_buf)),
        std::move(existing_ty),
    });
}

}  // namespace mkc::passes
