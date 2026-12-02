#include "compiler/passes/reg_blocking.hpp"

#include <stdexcept>
#include <string>
#include <vector>

#include "compiler/passes/ir_utils.hpp"

namespace mkc::passes {

namespace {

ir::ForLoop* find_loop_by_binding(const ir::StmtPtr& stmt, ir::ThreadBinding binding) {
    if (!stmt) {
        return nullptr;
    }
    if (auto* loop = std::get_if<ir::ForLoop>(&stmt->node)) {
        if (loop->binding == binding) {
            return loop;
        }
        return find_loop_by_binding(loop->body, binding);
    }
    if (auto* blk = std::get_if<ir::Block>(&stmt->node)) {
        for (auto& s : blk->stmts) {
            if (auto* found = find_loop_by_binding(s, binding)) {
                return found;
            }
        }
    }
    return nullptr;
}

bool is_tm_tn_zero_init_of(const ir::StmtPtr& stmt, const std::string& out_buf) {
    const auto* tm = detail::unwrap_single_for(stmt);
    if (!tm || tm->var != "tm") {
        return false;
    }
    const auto* tn = detail::unwrap_single_for(tm->body);
    if (!tn || tn->var != "tn") {
        return false;
    }
    const auto* st = std::get_if<ir::Store>(&tn->body->node);
    if (!st || st->buffer != out_buf) {
        return false;
    }
    const auto* flt = std::get_if<ir::FloatLit>(&st->value->node);
    return flt != nullptr && flt->value == 0.0f;
}

bool is_compute_tm_tn_ki(const ir::StmtPtr& stmt,
                         const ir::ForLoop*& ki_out,
                         const ir::Accumulate*& acc_out) {
    const auto* tm = detail::unwrap_single_for(stmt);
    if (!tm || tm->var != "tm") {
        return false;
    }
    const auto* tn = detail::unwrap_single_for(tm->body);
    if (!tn || tn->var != "tn") {
        return false;
    }
    const auto* ki = detail::unwrap_single_for(tn->body);
    if (!ki || ki->var != "ki") {
        return false;
    }
    const auto* acc = std::get_if<ir::Accumulate>(&ki->body->node);
    if (!acc) {
        return false;
    }
    ki_out = ki;
    acc_out = acc;
    return true;
}

}  // namespace

void RegBlockingPass::run(ir::KernelIR& kernel, const Schedule& schedule) {
    ir::ForLoop* loop_tx = find_loop_by_binding(kernel.root, ir::ThreadBinding::ThreadX);
    if (!loop_tx) {
        throw std::runtime_error(
            "RegBlockingPass expects a thread.x-bound loop 'tx' (run ThreadMappingPass first)");
    }

    // Locate ko loop inside tx's body.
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
        throw std::runtime_error("RegBlockingPass could not find 'ko' loop inside thread body");
    }

    // Locate the (tm -> tn -> ki -> Accumulate) compute nest inside ko's body.
    ir::StmtPtr* compute_slot = nullptr;
    const ir::ForLoop* old_ki = nullptr;
    const ir::Accumulate* old_acc = nullptr;

    if (is_compute_tm_tn_ki(loop_ko->body, old_ki, old_acc)) {
        compute_slot = &loop_ko->body;
    } else if (auto* ko_blk = std::get_if<ir::Block>(&loop_ko->body->node)) {
        for (auto& s : ko_blk->stmts) {
            if (is_compute_tm_tn_ki(s, old_ki, old_acc)) {
                compute_slot = &s;
                break;
            }
        }
    }
    if (!compute_slot || !old_ki || !old_acc) {
        throw std::runtime_error(
            "RegBlockingPass expects a (tm -> tn -> ki) accumulation nest inside 'ko'");
    }

    const auto* mul = std::get_if<ir::BinaryOp>(&old_acc->value->node);
    if (!mul || mul->op != ir::BinOp::Mul) {
        throw std::runtime_error(
            "RegBlockingPass expects accumulate RHS to be a multiply expression (lhs * rhs)");
    }

    const std::string out_buf = old_acc->buffer;
    std::vector<ir::ExprPtr> out_indices;
    out_indices.reserve(old_acc->indices.size());
    for (const auto& idx : old_acc->indices) {
        out_indices.push_back(detail::clone_expr(idx));
    }

    ir::ExprPtr lhs_load = detail::clone_expr(mul->lhs);
    ir::ExprPtr rhs_load = detail::clone_expr(mul->rhs);

    // 1. Replace (tm -> tn -> ki) compute nest with outer-product (ki -> A_reg, B_reg, C_reg FMA).
    auto load_a_reg = ir::make_for(
        "tm", ir::make_int(0), ir::make_int(schedule.thread_m),
        ir::make_store("A_reg", {ir::make_var("tm")}, std::move(lhs_load)));
    auto load_b_reg = ir::make_for(
        "tn", ir::make_int(0), ir::make_int(schedule.thread_n),
        ir::make_store("B_reg", {ir::make_var("tn")}, std::move(rhs_load)));

    auto fma = ir::make_accumulate(
        "C_reg", {ir::make_var("tm"), ir::make_var("tn")},
        ir::make_mul(ir::make_load("A_reg", {ir::make_var("tm")}),
                     ir::make_load("B_reg", {ir::make_var("tn")})));
    auto fma_tn = ir::make_for("tn", ir::make_int(0), ir::make_int(schedule.thread_n),
                               std::move(fma));
    auto fma_tm = ir::make_for("tm", ir::make_int(0), ir::make_int(schedule.thread_m),
                               std::move(fma_tn));

    auto new_ki = ir::make_for(
        old_ki->var, detail::clone_expr(old_ki->start), detail::clone_expr(old_ki->end),
        ir::make_block({std::move(load_a_reg), std::move(load_b_reg), std::move(fma_tm)}),
        detail::clone_expr(old_ki->step), old_ki->binding, old_ki->unroll_factor);

    *compute_slot = std::move(new_ki);

    // 2. Build register buffer allocations and global C write-back epilogue.
    ir::Buffer c_reg_buf{"C_reg",
                         ir::DataType::FP32,
                         {ir::make_int(schedule.thread_m), ir::make_int(schedule.thread_n)},
                         ir::MemoryScope::Register,
                         false};
    ir::Buffer a_reg_buf{"A_reg",
                         ir::DataType::FP32,
                         {ir::make_int(schedule.thread_m)},
                         ir::MemoryScope::Register,
                         false};
    ir::Buffer b_reg_buf{"B_reg",
                         ir::DataType::FP32,
                         {ir::make_int(schedule.thread_n)},
                         ir::MemoryScope::Register,
                         false};

    auto write_c = ir::make_store(
        out_buf, std::move(out_indices),
        ir::make_load("C_reg", {ir::make_var("tm"), ir::make_var("tn")}));
    auto epilogue_tn = ir::make_for("tn", ir::make_int(0), ir::make_int(schedule.thread_n),
                                    std::move(write_c));
    auto epilogue_tm = ir::make_for("tm", ir::make_int(0), ir::make_int(schedule.thread_m),
                                    std::move(epilogue_tn));

    // 3. Rebuild tx body: alloc C_reg/A_reg/B_reg, keep non-init statements (including ko), then epilogue.
    std::vector<ir::StmtPtr> new_tx_stmts;
    new_tx_stmts.push_back(ir::make_alloc(std::move(c_reg_buf), 0.0f));
    new_tx_stmts.push_back(ir::make_alloc(std::move(a_reg_buf)));
    new_tx_stmts.push_back(ir::make_alloc(std::move(b_reg_buf)));

    if (auto* tx_blk = std::get_if<ir::Block>(&loop_tx->body->node)) {
        for (auto& s : tx_blk->stmts) {
            if (!is_tm_tn_zero_init_of(s, out_buf)) {
                new_tx_stmts.push_back(s);
            }
        }
    } else {
        new_tx_stmts.push_back(loop_tx->body);
    }

    new_tx_stmts.push_back(std::move(epilogue_tm));
    loop_tx->body = ir::make_block(std::move(new_tx_stmts));
}

}  // namespace mkc::passes
