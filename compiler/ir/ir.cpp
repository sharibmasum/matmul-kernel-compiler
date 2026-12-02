#include "compiler/ir/ir.hpp"

#include <utility>

namespace mkc::ir {

const char* to_string(DataType dt) {
    switch (dt) {
        case DataType::FP32:
            return "f32";
        case DataType::FP32x4:
            return "f32x4";
    }
    return "unknown";
}

const char* to_string(MemoryScope scope) {
    switch (scope) {
        case MemoryScope::Global:
            return "global";
        case MemoryScope::Shared:
            return "shared";
        case MemoryScope::Register:
            return "register";
    }
    return "unknown";
}

const char* to_string(BinOp op) {
    switch (op) {
        case BinOp::Add:
            return "+";
        case BinOp::Sub:
            return "-";
        case BinOp::Mul:
            return "*";
        case BinOp::Div:
            return "/";
        case BinOp::Mod:
            return "%";
        case BinOp::Max:
            return "max";
    }
    return "?";
}

const char* to_string(ThreadBinding binding) {
    switch (binding) {
        case ThreadBinding::None:
            return "none";
        case ThreadBinding::BlockX:
            return "block.x";
        case ThreadBinding::BlockY:
            return "block.y";
        case ThreadBinding::BlockZ:
            return "block.z";
        case ThreadBinding::ThreadX:
            return "thread.x";
        case ThreadBinding::ThreadY:
            return "thread.y";
        case ThreadBinding::ThreadZ:
            return "thread.z";
    }
    return "unknown";
}

// ---------------------------------------------------------------------------
// Expression constructors
// ---------------------------------------------------------------------------

ExprPtr make_int(int64_t v) {
    return std::make_shared<Expr>(IntLit{v});
}

ExprPtr make_float(float v) {
    return std::make_shared<Expr>(FloatLit{v});
}

ExprPtr make_var(std::string name) {
    return std::make_shared<Expr>(Var{std::move(name)});
}

ExprPtr make_binop(BinOp op, ExprPtr lhs, ExprPtr rhs) {
    return std::make_shared<Expr>(BinaryOp{op, std::move(lhs), std::move(rhs)});
}

ExprPtr make_add(ExprPtr lhs, ExprPtr rhs) {
    return make_binop(BinOp::Add, std::move(lhs), std::move(rhs));
}

ExprPtr make_sub(ExprPtr lhs, ExprPtr rhs) {
    return make_binop(BinOp::Sub, std::move(lhs), std::move(rhs));
}

ExprPtr make_mul(ExprPtr lhs, ExprPtr rhs) {
    return make_binop(BinOp::Mul, std::move(lhs), std::move(rhs));
}

ExprPtr make_div(ExprPtr lhs, ExprPtr rhs) {
    return make_binop(BinOp::Div, std::move(lhs), std::move(rhs));
}

ExprPtr make_mod(ExprPtr lhs, ExprPtr rhs) {
    return make_binop(BinOp::Mod, std::move(lhs), std::move(rhs));
}

ExprPtr make_max(ExprPtr lhs, ExprPtr rhs) {
    return make_binop(BinOp::Max, std::move(lhs), std::move(rhs));
}

ExprPtr make_load(std::string buffer, std::vector<ExprPtr> indices, int vector_width) {
    return std::make_shared<Expr>(Load{std::move(buffer), std::move(indices), vector_width});
}

// ---------------------------------------------------------------------------
// Statement constructors
// ---------------------------------------------------------------------------

StmtPtr make_for(std::string var,
                 ExprPtr start,
                 ExprPtr end,
                 StmtPtr body,
                 ExprPtr step,
                 ThreadBinding binding,
                 int unroll_factor) {
    if (!step) {
        step = make_int(1);
    }
    return std::make_shared<Stmt>(ForLoop{
        std::move(var),
        std::move(start),
        std::move(end),
        std::move(step),
        binding,
        unroll_factor,
        std::move(body),
    });
}

StmtPtr make_store(std::string buffer,
                   std::vector<ExprPtr> indices,
                   ExprPtr value,
                   int vector_width) {
    return std::make_shared<Stmt>(
        Store{std::move(buffer), std::move(indices), std::move(value), vector_width});
}

StmtPtr make_accumulate(std::string buffer, std::vector<ExprPtr> indices, ExprPtr value) {
    return std::make_shared<Stmt>(
        Accumulate{std::move(buffer), std::move(indices), std::move(value)});
}

StmtPtr make_alloc(Buffer buffer, std::optional<float> init_value) {
    return std::make_shared<Stmt>(AllocBuffer{std::move(buffer), init_value});
}

StmtPtr make_sync() {
    return std::make_shared<Stmt>(Sync{});
}

StmtPtr make_block(std::vector<StmtPtr> stmts) {
    return std::make_shared<Stmt>(Block{std::move(stmts)});
}

// ---------------------------------------------------------------------------
// KernelIR helpers
// ---------------------------------------------------------------------------

const Buffer* KernelIR::find_io_buffer(const std::string& buf_name) const {
    for (const auto& b : inputs) {
        if (b.name == buf_name) {
            return &b;
        }
    }
    for (const auto& b : outputs) {
        if (b.name == buf_name) {
            return &b;
        }
    }
    return nullptr;
}

// ---------------------------------------------------------------------------
// Traversal helpers
// ---------------------------------------------------------------------------

void walk_expr(const ExprPtr& expr, const std::function<void(const Expr&)>& fn) {
    if (!expr) {
        return;
    }
    if (fn) {
        fn(*expr);
    }
    if (const auto* bin = std::get_if<BinaryOp>(&expr->node)) {
        walk_expr(bin->lhs, fn);
        walk_expr(bin->rhs, fn);
    } else if (const auto* ld = std::get_if<Load>(&expr->node)) {
        for (const auto& idx : ld->indices) {
            walk_expr(idx, fn);
        }
    }
}

void walk_stmt(const StmtPtr& stmt,
               const std::function<void(const Stmt&)>& stmt_fn,
               const std::function<void(const Expr&)>& expr_fn) {
    if (!stmt) {
        return;
    }
    if (stmt_fn) {
        stmt_fn(*stmt);
    }
    if (const auto* loop = std::get_if<ForLoop>(&stmt->node)) {
        walk_expr(loop->start, expr_fn);
        walk_expr(loop->end, expr_fn);
        walk_expr(loop->step, expr_fn);
        walk_stmt(loop->body, stmt_fn, expr_fn);
    } else if (const auto* st = std::get_if<Store>(&stmt->node)) {
        for (const auto& idx : st->indices) {
            walk_expr(idx, expr_fn);
        }
        walk_expr(st->value, expr_fn);
    } else if (const auto* acc = std::get_if<Accumulate>(&stmt->node)) {
        for (const auto& idx : acc->indices) {
            walk_expr(idx, expr_fn);
        }
        walk_expr(acc->value, expr_fn);
    } else if (const auto* alloc = std::get_if<AllocBuffer>(&stmt->node)) {
        for (const auto& dim : alloc->buffer.shape) {
            walk_expr(dim, expr_fn);
        }
    } else if (const auto* blk = std::get_if<Block>(&stmt->node)) {
        for (const auto& s : blk->stmts) {
            walk_stmt(s, stmt_fn, expr_fn);
        }
    }
}

// ---------------------------------------------------------------------------
// Naive matmul constructor
// ---------------------------------------------------------------------------

KernelIR build_naive_matmul_ir(int M, int N, int K, std::string kernel_name) {
    KernelIR ir;
    ir.name = std::move(kernel_name);
    ir.params = {"M", "N", "K"};
    ir.problem_m = M;
    ir.problem_n = N;
    ir.problem_k = K;

    ir.inputs = {
        Buffer{"A", DataType::FP32, {make_var("M"), make_var("K")}, MemoryScope::Global, true},
        Buffer{"B", DataType::FP32, {make_var("K"), make_var("N")}, MemoryScope::Global, true},
    };
    ir.outputs = {
        Buffer{"C", DataType::FP32, {make_var("M"), make_var("N")}, MemoryScope::Global, false},
    };

    auto load_a = make_load("A", {make_var("i"), make_var("k")});
    auto load_b = make_load("B", {make_var("k"), make_var("j")});
    auto prod = make_mul(load_a, load_b);
    auto acc = make_accumulate("C", {make_var("i"), make_var("j")}, prod);

    auto loop_k = make_for("k", make_int(0), make_var("K"), acc);
    auto loop_j = make_for("j", make_int(0), make_var("N"), loop_k);
    auto loop_i = make_for("i", make_int(0), make_var("M"), loop_j);

    ir.root = loop_i;
    return ir;
}

}  // namespace mkc::ir
