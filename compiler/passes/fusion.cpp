#include "compiler/passes/fusion.hpp"

#include <stdexcept>
#include <string>
#include <vector>

#include "compiler/passes/ir_utils.hpp"

namespace mkc::passes {

const char* to_string(EpilogueKind kind) {
    switch (kind) {
        case EpilogueKind::None:
            return "none";
        case EpilogueKind::BiasAdd:
            return "bias";
        case EpilogueKind::Relu:
            return "relu";
        case EpilogueKind::BiasRelu:
            return "bias_relu";
    }
    return "none";
}

EpilogueKind parse_epilogue_kind(const std::string& text) {
    if (text == "none" || text.empty()) {
        return EpilogueKind::None;
    }
    if (text == "bias" || text == "bias_add") {
        return EpilogueKind::BiasAdd;
    }
    if (text == "relu") {
        return EpilogueKind::Relu;
    }
    if (text == "bias_relu" || text == "bias_add_relu") {
        return EpilogueKind::BiasRelu;
    }
    throw std::runtime_error("Unknown epilogue fusion kind '" + text +
                             "' (expected none, bias, relu, or bias_relu)");
}

namespace {

ir::ForLoop* find_thread_x_loop(const ir::StmtPtr& stmt) {
    if (!stmt) {
        return nullptr;
    }
    if (auto* loop = std::get_if<ir::ForLoop>(&stmt->node)) {
        if (loop->binding == ir::ThreadBinding::ThreadX) {
            return loop;
        }
        return find_thread_x_loop(loop->body);
    }
    if (auto* blk = std::get_if<ir::Block>(&stmt->node)) {
        for (auto& s : blk->stmts) {
            if (auto* found = find_thread_x_loop(s)) {
                return found;
            }
        }
    }
    return nullptr;
}

bool is_c_reg_writeback_epilogue(const ir::StmtPtr& stmt, ir::ExprPtr& col_expr_out) {
    const auto* tm = detail::unwrap_single_for(stmt);
    if (!tm || tm->var != "tm") {
        return false;
    }
    const auto* tn = detail::unwrap_single_for(tm->body);
    if (!tn || tn->var != "tn") {
        return false;
    }
    const auto* st = tn->body ? std::get_if<ir::Store>(&tn->body->node) : nullptr;
    if (!st || st->indices.size() != 2 || !st->value) {
        return false;
    }
    const auto* ld = std::get_if<ir::Load>(&st->value->node);
    if (!ld || ld->buffer != "C_reg") {
        return false;
    }
    col_expr_out = detail::clone_expr(st->indices[1]);
    return true;
}

}  // namespace

void EpilogueFusionPass::run(ir::KernelIR& kernel, const Schedule& schedule) {
    if (kind_ == EpilogueKind::None) {
        return;
    }

    ir::ForLoop* loop_tx = find_thread_x_loop(kernel.root);
    if (!loop_tx) {
        throw std::runtime_error(
            "EpilogueFusionPass expects a thread.x-bound loop 'tx' (run RegBlockingPass first)");
    }

    auto* tx_blk = loop_tx->body ? std::get_if<ir::Block>(&loop_tx->body->node) : nullptr;
    if (!tx_blk) {
        throw std::runtime_error(
            "EpilogueFusionPass expects register-blocked thread body (run RegBlockingPass first)");
    }

    size_t epilogue_idx = tx_blk->stmts.size();
    ir::ExprPtr col_expr;
    for (size_t i = 0; i < tx_blk->stmts.size(); ++i) {
        if (is_c_reg_writeback_epilogue(tx_blk->stmts[i], col_expr)) {
            epilogue_idx = i;
            break;
        }
    }
    if (epilogue_idx == tx_blk->stmts.size()) {
        throw std::runtime_error(
            "EpilogueFusionPass could not find C_reg write-back epilogue (run RegBlockingPass first)");
    }

    const bool use_bias = (kind_ == EpilogueKind::BiasAdd || kind_ == EpilogueKind::BiasRelu);
    const bool use_relu = (kind_ == EpilogueKind::Relu || kind_ == EpilogueKind::BiasRelu);

    if (use_bias && kernel.find_io_buffer("bias") == nullptr) {
        kernel.inputs.push_back(ir::Buffer{
            "bias",
            ir::DataType::FP32,
            {ir::make_var("N")},
            ir::MemoryScope::Global,
            true,
        });
    }

    ir::ExprPtr val = ir::make_load("C_reg", {ir::make_var("tm"), ir::make_var("tn")});
    if (use_bias) {
        auto bias_ld = ir::make_load("bias", {std::move(col_expr)});
        val = ir::make_add(std::move(val), std::move(bias_ld));
    }
    if (use_relu) {
        val = ir::make_max(std::move(val), ir::make_float(0.0f));
    }

    auto reg_update =
        ir::make_store("C_reg", {ir::make_var("tm"), ir::make_var("tn")}, std::move(val));

    const int unroll_tm = (schedule.unroll_k > 1 && schedule.thread_m > 1) ? schedule.thread_m : 1;
    const int unroll_tn = (schedule.unroll_k > 1 && schedule.thread_n > 1) ? schedule.thread_n : 1;

    auto fuse_tn = ir::make_for("tn", ir::make_int(0), ir::make_int(schedule.thread_n),
                                std::move(reg_update), ir::make_int(1), ir::ThreadBinding::None,
                                unroll_tn);
    auto fuse_tm = ir::make_for("tm", ir::make_int(0), ir::make_int(schedule.thread_m),
                                std::move(fuse_tn), ir::make_int(1), ir::ThreadBinding::None,
                                unroll_tm);

    tx_blk->stmts.insert(tx_blk->stmts.begin() + static_cast<std::ptrdiff_t>(epilogue_idx),
                         std::move(fuse_tm));
}

}  // namespace mkc::passes
