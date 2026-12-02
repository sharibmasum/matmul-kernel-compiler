#include "compiler/passes/vectorize.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "compiler/passes/ir_utils.hpp"

namespace mkc::passes {

namespace {

ir::ExprPtr make_tile_coord(const std::string& outer_var, int scale, ir::ExprPtr local_expr) {
    if (const auto* lit = std::get_if<ir::IntLit>(&local_expr->node)) {
        if (lit->value == 0) {
            return (scale == 1) ? ir::make_var(outer_var)
                                : ir::make_mul(ir::make_var(outer_var), ir::make_int(scale));
        }
    }
    if (scale == 1) {
        return ir::make_add(ir::make_var(outer_var), std::move(local_expr));
    }
    return ir::make_add(ir::make_mul(ir::make_var(outer_var), ir::make_int(scale)),
                        std::move(local_expr));
}

bool is_int_lit(const ir::ExprPtr& e, int64_t expected) {
    if (!e) {
        return false;
    }
    const auto* lit = std::get_if<ir::IntLit>(&e->node);
    return lit != nullptr && lit->value == expected;
}

void vectorize_coop_load(ir::ForLoop& loop,
                         const std::string& smem_buf,
                         const std::string& gmem_buf,
                         const std::string& row_outer,
                         int row_scale,
                         const std::string& col_outer,
                         int col_scale,
                         int tile_rows,
                         int tile_cols) {
    constexpr int kVec = 4;
    const int total_vecs = (tile_rows * tile_cols) / kVec;
    const int col_vecs = tile_cols / kVec;

    ir::ExprPtr smem_row;
    ir::ExprPtr smem_col;
    if (col_vecs == 1) {
        smem_row = ir::make_var(loop.var);
        smem_col = ir::make_int(0);
    } else {
        smem_row = ir::make_div(ir::make_var(loop.var), ir::make_int(col_vecs));
        smem_col = ir::make_mul(ir::make_mod(ir::make_var(loop.var), ir::make_int(col_vecs)),
                                ir::make_int(kVec));
    }

    // Clone before moving to avoid unspecified argument evaluation order across compilers.
    ir::ExprPtr gmem_local_row = detail::clone_expr(smem_row);
    ir::ExprPtr gmem_local_col = detail::clone_expr(smem_col);

    auto gmem_row = make_tile_coord(row_outer, row_scale, std::move(gmem_local_row));
    auto gmem_col = make_tile_coord(col_outer, col_scale, std::move(gmem_local_col));

    loop.end = ir::make_int(total_vecs);
    loop.body = ir::make_store(
        smem_buf, {std::move(smem_row), std::move(smem_col)},
        ir::make_load(gmem_buf, {std::move(gmem_row), std::move(gmem_col)}, kVec), kVec);
}

void try_vectorize_c_epilogue(ir::ForLoop& loop_tn, int thread_n) {
    if (thread_n % 4 != 0 || !is_int_lit(loop_tn.start, 0) ||
        !is_int_lit(loop_tn.end, thread_n) || !is_int_lit(loop_tn.step, 1)) {
        return;
    }
    auto* st = std::get_if<ir::Store>(&loop_tn.body->node);
    if (!st || st->buffer != "C" || st->vector_width != 1 || !st->value) {
        return;
    }
    auto* ld = std::get_if<ir::Load>(&st->value->node);
    if (!ld || ld->buffer != "C_reg" || ld->vector_width != 1) {
        return;
    }

    loop_tn.step = ir::make_int(4);
    if (loop_tn.unroll_factor > 1) {
        loop_tn.unroll_factor = std::max(1, thread_n / 4);
    }
    st->vector_width = 4;
    ld->vector_width = 4;
}

void transform_stmt(const ir::StmtPtr& stmt,
                    const Schedule& sched,
                    bool& found_load_a,
                    bool& found_load_b) {
    if (!stmt) {
        return;
    }
    if (auto* blk = std::get_if<ir::Block>(&stmt->node)) {
        for (auto& s : blk->stmts) {
            transform_stmt(s, sched, found_load_a, found_load_b);
        }
        return;
    }
    if (auto* loop = std::get_if<ir::ForLoop>(&stmt->node)) {
        if (loop->var == "load_a" && loop->binding == ir::ThreadBinding::None) {
            const auto* st = loop->body ? std::get_if<ir::Store>(&loop->body->node) : nullptr;
            if (st && st->buffer == "As") {
                vectorize_coop_load(*loop, "As", "A", "bi", sched.tile_m, "ko", sched.tile_k,
                                    sched.tile_m, sched.tile_k);
                found_load_a = true;
                return;
            }
        }
        if (loop->var == "load_b" && loop->binding == ir::ThreadBinding::None) {
            const auto* st = loop->body ? std::get_if<ir::Store>(&loop->body->node) : nullptr;
            if (st && st->buffer == "Bs") {
                vectorize_coop_load(*loop, "Bs", "B", "ko", sched.tile_k, "bj", sched.tile_n,
                                    sched.tile_k, sched.tile_n);
                found_load_b = true;
                return;
            }
        }
        if (loop->var == "tn" && loop->binding == ir::ThreadBinding::None) {
            try_vectorize_c_epilogue(*loop, sched.thread_n);
        }
        transform_stmt(loop->body, sched, found_load_a, found_load_b);
    }
}

}  // namespace

void VectorizePass::run(ir::KernelIR& kernel, const Schedule& schedule) {
    if (schedule.vector_width == 1) {
        return;
    }
    if (schedule.vector_width != 4) {
        throw std::runtime_error("VectorizePass supports vector_width 1 or 4, got " +
                                 std::to_string(schedule.vector_width));
    }
    if (schedule.tile_k % 4 != 0 || schedule.tile_n % 4 != 0) {
        throw std::runtime_error(
            "VectorizePass requires tile_k and tile_n to be divisible by 4");
    }

    bool found_load_a = false;
    bool found_load_b = false;
    transform_stmt(kernel.root, schedule, found_load_a, found_load_b);

    if (!found_load_a || !found_load_b) {
        throw std::runtime_error(
            "VectorizePass expects staged load_a and load_b loops (run SmemStagingPass first)");
    }
}

}  // namespace mkc::passes
