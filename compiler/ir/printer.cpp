#include "compiler/ir/printer.hpp"

#include <iomanip>
#include <sstream>

namespace mkc::ir {

namespace {

int binop_precedence(BinOp op) {
    switch (op) {
        case BinOp::Add:
        case BinOp::Sub:
            return 1;
        case BinOp::Mul:
        case BinOp::Div:
        case BinOp::Mod:
            return 2;
        case BinOp::Max:
            return 3;
    }
    return 0;
}

bool is_int_one(const ExprPtr& e) {
    if (!e) {
        return false;
    }
    if (const auto* lit = std::get_if<IntLit>(&e->node)) {
        return lit->value == 1;
    }
    return false;
}

std::string format_float(float v) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1) << v;
    // If value has more fractional precision (e.g., 0.25), fall back to general format.
    if (std::stof(oss.str()) != v) {
        oss.str("");
        oss.clear();
        oss << std::setprecision(6) << v;
    }
    return oss.str();
}

void write_expr(std::ostringstream& out, const ExprPtr& expr, int parent_prec = 0) {
    if (!expr) {
        out << "<null>";
        return;
    }
    if (const auto* lit = std::get_if<IntLit>(&expr->node)) {
        out << lit->value;
    } else if (const auto* flt = std::get_if<FloatLit>(&expr->node)) {
        out << format_float(flt->value);
    } else if (const auto* var = std::get_if<Var>(&expr->node)) {
        out << var->name;
    } else if (const auto* bin = std::get_if<BinaryOp>(&expr->node)) {
        if (bin->op == BinOp::Max) {
            out << "max(";
            write_expr(out, bin->lhs, 0);
            out << ", ";
            write_expr(out, bin->rhs, 0);
            out << ")";
            return;
        }
        int prec = binop_precedence(bin->op);
        bool need_parens = prec < parent_prec;
        if (need_parens) {
            out << "(";
        }
        write_expr(out, bin->lhs, prec);
        out << " " << to_string(bin->op) << " ";
        // For non-associative ops (-, /, %), parenthesize equal-precedence RHS.
        int rhs_prec =
            (bin->op == BinOp::Sub || bin->op == BinOp::Div || bin->op == BinOp::Mod) ? prec + 1
                                                                                      : prec;
        write_expr(out, bin->rhs, rhs_prec);
        if (need_parens) {
            out << ")";
        }
    } else if (const auto* ld = std::get_if<Load>(&expr->node)) {
        out << ld->buffer << "[";
        for (size_t i = 0; i < ld->indices.size(); ++i) {
            if (i > 0) {
                out << ", ";
            }
            write_expr(out, ld->indices[i], 0);
        }
        out << "]";
        if (ld->vector_width > 1) {
            out << "<f32x" << ld->vector_width << ">";
        }
    }
}

void write_shape(std::ostringstream& out, const std::vector<ExprPtr>& shape) {
    out << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            out << ", ";
        }
        write_expr(out, shape[i], 0);
    }
    out << "]";
}

void write_indent(std::ostringstream& out, int indent) {
    for (int i = 0; i < indent; ++i) {
        out << "  ";
    }
}

void write_stmt(std::ostringstream& out, const StmtPtr& stmt, int indent) {
    if (!stmt) {
        write_indent(out, indent);
        out << "<null-stmt>\n";
        return;
    }
    if (const auto* blk = std::get_if<Block>(&stmt->node)) {
        for (const auto& s : blk->stmts) {
            write_stmt(out, s, indent);
        }
    } else if (const auto* loop = std::get_if<ForLoop>(&stmt->node)) {
        write_indent(out, indent);
        out << "for " << loop->var << " in ";
        write_expr(out, loop->start, 0);
        out << "..";
        write_expr(out, loop->end, 0);
        if (loop->step && !is_int_one(loop->step)) {
            out << " step ";
            write_expr(out, loop->step, 0);
        }
        if (loop->binding != ThreadBinding::None) {
            out << " [" << to_string(loop->binding) << "]";
        }
        if (loop->unroll_factor > 1) {
            out << " [unroll(" << loop->unroll_factor << ")]";
        }
        out << ":\n";
        write_stmt(out, loop->body, indent + 1);
    } else if (const auto* st = std::get_if<Store>(&stmt->node)) {
        write_indent(out, indent);
        out << st->buffer << "[";
        for (size_t i = 0; i < st->indices.size(); ++i) {
            if (i > 0) {
                out << ", ";
            }
            write_expr(out, st->indices[i], 0);
        }
        out << "]";
        if (st->vector_width > 1) {
            out << "<f32x" << st->vector_width << ">";
        }
        out << " = ";
        write_expr(out, st->value, 0);
        out << "\n";
    } else if (const auto* acc = std::get_if<Accumulate>(&stmt->node)) {
        write_indent(out, indent);
        out << acc->buffer << "[";
        for (size_t i = 0; i < acc->indices.size(); ++i) {
            if (i > 0) {
                out << ", ";
            }
            write_expr(out, acc->indices[i], 0);
        }
        out << "] += ";
        write_expr(out, acc->value, 0);
        out << "\n";
    } else if (const auto* alloc = std::get_if<AllocBuffer>(&stmt->node)) {
        write_indent(out, indent);
        out << "alloc " << alloc->buffer.name << ": " << to_string(alloc->buffer.scope) << " "
            << to_string(alloc->buffer.dtype);
        write_shape(out, alloc->buffer.shape);
        if (alloc->init_value.has_value()) {
            out << " = " << format_float(*alloc->init_value);
        }
        out << "\n";
    } else if (std::holds_alternative<Sync>(stmt->node)) {
        write_indent(out, indent);
        out << "sync\n";
    }
}

void write_dim3(std::ostringstream& out, const Dim3Expr& d) {
    out << "(";
    write_expr(out, d.x, 0);
    out << ", ";
    write_expr(out, d.y, 0);
    out << ", ";
    write_expr(out, d.z, 0);
    out << ")";
}

}  // namespace

std::string dump_expr(const ExprPtr& expr) {
    std::ostringstream out;
    write_expr(out, expr, 0);
    return out.str();
}

std::string dump_ir(const KernelIR& kernel) {
    std::ostringstream out;

    out << "kernel " << kernel.name << "(";
    for (size_t i = 0; i < kernel.params.size(); ++i) {
        if (i > 0) {
            out << ", ";
        }
        out << kernel.params[i];
    }
    out << ") {\n";

    for (const auto& b : kernel.inputs) {
        out << "  in  " << b.name << ": " << to_string(b.scope) << " " << to_string(b.dtype);
        write_shape(out, b.shape);
        out << "\n";
    }
    for (const auto& b : kernel.outputs) {
        out << "  out " << b.name << ": " << to_string(b.scope) << " " << to_string(b.dtype);
        write_shape(out, b.shape);
        out << "\n";
    }

    if (kernel.launch_config.has_value()) {
        out << "  launch grid=";
        write_dim3(out, kernel.launch_config->grid);
        out << " block=";
        write_dim3(out, kernel.launch_config->block);
        out << "\n";
    }

    out << "\n";
    write_stmt(out, kernel.root, 1);
    out << "}\n";

    return out.str();
}

}  // namespace mkc::ir
