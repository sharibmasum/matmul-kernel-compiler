#include "compiler/passes/thread_mapping.hpp"

#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "compiler/passes/ir_utils.hpp"

namespace mkc::passes {

void ThreadMappingPass::run(ir::KernelIR& kernel, const Schedule& schedule) {
    const ir::ForLoop* loop_bi = detail::unwrap_single_for(kernel.root);
    if (!loop_bi || loop_bi->var != "bi") {
        throw std::runtime_error("ThreadMappingPass expects tiled outer loop 'bi'");
    }
    const ir::ForLoop* loop_bj = detail::unwrap_single_for(loop_bi->body);
    if (!loop_bj || loop_bj->var != "bj") {
        throw std::runtime_error("ThreadMappingPass expects tiled loop 'bj' inside 'bi'");
    }
    const ir::ForLoop* loop_ko = detail::unwrap_single_for(loop_bj->body);
    if (!loop_ko || loop_ko->var != "ko") {
        throw std::runtime_error("ThreadMappingPass expects tiled loop 'ko' inside 'bj'");
    }
    const ir::ForLoop* loop_ti = detail::unwrap_single_for(loop_ko->body);
    if (!loop_ti || loop_ti->var != "ti") {
        throw std::runtime_error("ThreadMappingPass expects tiled loop 'ti' inside 'ko'");
    }
    const ir::ForLoop* loop_tj = detail::unwrap_single_for(loop_ti->body);
    if (!loop_tj || loop_tj->var != "tj") {
        throw std::runtime_error("ThreadMappingPass expects tiled loop 'tj' inside 'ti'");
    }

    const int threads_y = schedule.threads_y();
    const int threads_x = schedule.threads_x();

    std::map<std::string, ir::ExprPtr> subs;
    subs["ti"] = detail::make_scaled_add("ty", schedule.thread_m, "tm");
    subs["tj"] = detail::make_scaled_add("tx", schedule.thread_n, "tn");

    ir::StmtPtr rewritten_ki = detail::clone_and_substitute_stmt(loop_tj->body, subs);

    auto tn_loop = ir::make_for("tn", ir::make_int(0), ir::make_int(schedule.thread_n),
                                rewritten_ki);
    auto tm_loop = ir::make_for("tm", ir::make_int(0), ir::make_int(schedule.thread_m),
                                std::move(tn_loop));
    auto ko_loop = ir::make_for("ko", detail::clone_expr(loop_ko->start),
                                detail::clone_expr(loop_ko->end), std::move(tm_loop),
                                detail::clone_expr(loop_ko->step));

    // Emit idempotent per-thread C[...] = 0.0 initialization before ko so repeated
    // kernel launches in timing harnesses produce exact results.
    std::vector<ir::StmtPtr> thread_body_stmts;
    if (const ir::Accumulate* acc = detail::find_single_accumulate(rewritten_ki)) {
        std::vector<ir::ExprPtr> init_indices;
        init_indices.reserve(acc->indices.size());
        for (const auto& idx : acc->indices) {
            init_indices.push_back(detail::clone_expr(idx));
        }
        auto zero_store =
            ir::make_store(acc->buffer, std::move(init_indices), ir::make_float(0.0f));
        auto init_tn = ir::make_for("tn", ir::make_int(0), ir::make_int(schedule.thread_n),
                                    std::move(zero_store));
        auto init_tm = ir::make_for("tm", ir::make_int(0), ir::make_int(schedule.thread_m),
                                    std::move(init_tn));
        thread_body_stmts.push_back(std::move(init_tm));
    }
    thread_body_stmts.push_back(std::move(ko_loop));

    auto tx_loop = ir::make_for("tx", ir::make_int(0), ir::make_int(threads_x),
                                ir::make_block(std::move(thread_body_stmts)), ir::make_int(1),
                                ir::ThreadBinding::ThreadX, 1);
    auto ty_loop = ir::make_for("ty", ir::make_int(0), ir::make_int(threads_y), std::move(tx_loop),
                                ir::make_int(1), ir::ThreadBinding::ThreadY, 1);

    auto bj_bound = ir::make_for("bj", detail::clone_expr(loop_bj->start),
                                 detail::clone_expr(loop_bj->end), std::move(ty_loop),
                                 detail::clone_expr(loop_bj->step), ir::ThreadBinding::BlockX, 1);
    auto bi_bound = ir::make_for("bi", detail::clone_expr(loop_bi->start),
                                 detail::clone_expr(loop_bi->end), std::move(bj_bound),
                                 detail::clone_expr(loop_bi->step), ir::ThreadBinding::BlockY, 1);

    kernel.launch_config = ir::LaunchConfig{
        ir::Dim3Expr{detail::clone_expr(loop_bj->end), detail::clone_expr(loop_bi->end),
                     ir::make_int(1)},
        ir::Dim3Expr{ir::make_int(threads_x), ir::make_int(threads_y), ir::make_int(1)},
    };
    kernel.root = std::move(bi_bound);
}

}  // namespace mkc::passes
