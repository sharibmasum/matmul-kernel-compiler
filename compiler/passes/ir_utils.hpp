#pragma once

#include <map>
#include <string>
#include <vector>

#include "compiler/ir/ir.hpp"

namespace mkc::passes::detail {

inline ir::ExprPtr clone_and_substitute_expr(const ir::ExprPtr& expr,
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
        return ir::make_load(ld->buffer, std::move(new_indices), ld->vector_width);
    }
    return nullptr;
}

inline ir::StmtPtr clone_and_substitute_stmt(const ir::StmtPtr& stmt,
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
                              clone_and_substitute_expr(st->value, subs), st->vector_width);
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

inline ir::ExprPtr clone_expr(const ir::ExprPtr& expr) {
    return clone_and_substitute_expr(expr, {});
}

inline ir::StmtPtr clone_stmt(const ir::StmtPtr& stmt) {
    return clone_and_substitute_stmt(stmt, {});
}

inline const ir::ForLoop* unwrap_single_for(const ir::StmtPtr& stmt) {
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

inline ir::ForLoop* unwrap_single_for_mut(const ir::StmtPtr& stmt) {
    if (!stmt) {
        return nullptr;
    }
    if (auto* loop = std::get_if<ir::ForLoop>(&stmt->node)) {
        return loop;
    }
    if (auto* blk = std::get_if<ir::Block>(&stmt->node)) {
        if (blk->stmts.size() == 1) {
            return unwrap_single_for_mut(blk->stmts[0]);
        }
    }
    return nullptr;
}

inline ir::ExprPtr make_scaled_add(const std::string& outer_var,
                                   int scale,
                                   const std::string& inner_var) {
    if (scale == 1) {
        return ir::make_add(ir::make_var(outer_var), ir::make_var(inner_var));
    }
    return ir::make_add(ir::make_mul(ir::make_var(outer_var), ir::make_int(scale)),
                        ir::make_var(inner_var));
}

inline const ir::Accumulate* find_single_accumulate(const ir::StmtPtr& stmt) {
    const ir::Accumulate* found = nullptr;
    int count = 0;
    ir::walk_stmt(stmt, [&](const ir::Stmt& s) {
        if (const auto* acc = std::get_if<ir::Accumulate>(&s.node)) {
            found = acc;
            ++count;
        }
    });
    return (count == 1) ? found : nullptr;
}

}  // namespace mkc::passes::detail
