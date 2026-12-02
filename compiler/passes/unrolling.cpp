#include "compiler/passes/unrolling.hpp"

#include <optional>
#include <stdexcept>
#include <string>

namespace mkc::passes {

namespace {

std::optional<int> constant_unit_trip_count(const ir::ForLoop& loop) {
    if (loop.binding != ir::ThreadBinding::None || !loop.start || !loop.end || !loop.step) {
        return std::nullopt;
    }
    const auto* start = std::get_if<ir::IntLit>(&loop.start->node);
    const auto* end = std::get_if<ir::IntLit>(&loop.end->node);
    const auto* step = std::get_if<ir::IntLit>(&loop.step->node);
    if (!start || !end || !step || start->value != 0 || step->value != 1 || end->value <= 1) {
        return std::nullopt;
    }
    return static_cast<int>(end->value);
}

void unroll_inner_constant_loops(const ir::StmtPtr& stmt) {
    if (!stmt) {
        return;
    }
    if (auto* blk = std::get_if<ir::Block>(&stmt->node)) {
        for (auto& s : blk->stmts) {
            unroll_inner_constant_loops(s);
        }
        return;
    }
    if (auto* loop = std::get_if<ir::ForLoop>(&stmt->node)) {
        if (auto trip = constant_unit_trip_count(*loop)) {
            loop->unroll_factor = *trip;
        }
        unroll_inner_constant_loops(loop->body);
    }
}

bool references_register_buffer(const ir::StmtPtr& stmt) {
    bool found = false;
    ir::walk_stmt(stmt, nullptr, [&](const ir::Expr& e) {
        if (const auto* ld = std::get_if<ir::Load>(&e.node)) {
            if (ld->buffer == "C_reg" || ld->buffer == "A_reg" || ld->buffer == "B_reg") {
                found = true;
            }
        }
    });
    return found;
}

void annotate_loops(const ir::StmtPtr& stmt, int unroll_k, bool& found_ki) {
    if (!stmt) {
        return;
    }
    if (auto* blk = std::get_if<ir::Block>(&stmt->node)) {
        for (auto& s : blk->stmts) {
            annotate_loops(s, unroll_k, found_ki);
        }
        return;
    }
    if (auto* loop = std::get_if<ir::ForLoop>(&stmt->node)) {
        if (loop->var == "ki" && loop->binding == ir::ThreadBinding::None) {
            found_ki = true;
            loop->unroll_factor = unroll_k;
            unroll_inner_constant_loops(loop->body);
            return;
        }
        // Also fully unroll register epilogue loops (e.g., C[...] = C_reg[tm, tn]) so
        // nvcc keeps C_reg strictly in hardware registers without local-memory spills.
        if (loop->var == "tm" && references_register_buffer(loop->body)) {
            if (auto trip = constant_unit_trip_count(*loop)) {
                loop->unroll_factor = *trip;
            }
            unroll_inner_constant_loops(loop->body);
            return;
        }
        annotate_loops(loop->body, unroll_k, found_ki);
    }
}

}  // namespace

void UnrollingPass::run(ir::KernelIR& kernel, const Schedule& schedule) {
    if (schedule.unroll_k <= 1) {
        return;
    }

    bool found_ki = false;
    annotate_loops(kernel.root, schedule.unroll_k, found_ki);
    if (!found_ki) {
        throw std::runtime_error(
            "UnrollingPass could not find inner 'ki' loop to unroll (run TilingPass first)");
    }
}

}  // namespace mkc::passes
