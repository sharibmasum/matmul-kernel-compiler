#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace mkc::ir {

// ---------------------------------------------------------------------------
// Core enums
// ---------------------------------------------------------------------------

enum class DataType {
    FP32,
    FP32x4,
};

enum class MemoryScope {
    Global,
    Shared,
    Register,
};

enum class BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Max,
};

enum class ThreadBinding {
    None,
    BlockX,
    BlockY,
    BlockZ,
    ThreadX,
    ThreadY,
    ThreadZ,
};

const char* to_string(DataType dt);
const char* to_string(MemoryScope scope);
const char* to_string(BinOp op);
const char* to_string(ThreadBinding binding);

// ---------------------------------------------------------------------------
// Expressions
// ---------------------------------------------------------------------------

struct Expr;
using ExprPtr = std::shared_ptr<Expr>;

struct IntLit {
    int64_t value;
};

struct FloatLit {
    float value;
};

struct Var {
    std::string name;
};

struct BinaryOp {
    BinOp op;
    ExprPtr lhs;
    ExprPtr rhs;
};

struct Load {
    std::string buffer;
    std::vector<ExprPtr> indices;
    int vector_width = 1;
};

struct Expr {
    using Variant = std::variant<IntLit, FloatLit, Var, BinaryOp, Load>;
    Variant node;

    explicit Expr(Variant v) : node(std::move(v)) {}
};

// Expression constructors
ExprPtr make_int(int64_t v);
ExprPtr make_float(float v);
ExprPtr make_var(std::string name);
ExprPtr make_binop(BinOp op, ExprPtr lhs, ExprPtr rhs);
ExprPtr make_add(ExprPtr lhs, ExprPtr rhs);
ExprPtr make_sub(ExprPtr lhs, ExprPtr rhs);
ExprPtr make_mul(ExprPtr lhs, ExprPtr rhs);
ExprPtr make_div(ExprPtr lhs, ExprPtr rhs);
ExprPtr make_mod(ExprPtr lhs, ExprPtr rhs);
ExprPtr make_max(ExprPtr lhs, ExprPtr rhs);
ExprPtr make_load(std::string buffer, std::vector<ExprPtr> indices, int vector_width = 1);

// ---------------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------------

struct Buffer {
    std::string name;
    DataType dtype = DataType::FP32;
    std::vector<ExprPtr> shape;
    MemoryScope scope = MemoryScope::Global;
    bool is_const = false;
};

// ---------------------------------------------------------------------------
// Statements
// ---------------------------------------------------------------------------

struct Stmt;
using StmtPtr = std::shared_ptr<Stmt>;

struct ForLoop {
    std::string var;
    ExprPtr start;
    ExprPtr end;
    ExprPtr step;
    ThreadBinding binding = ThreadBinding::None;
    int unroll_factor = 1;
    StmtPtr body;
};

struct Store {
    std::string buffer;
    std::vector<ExprPtr> indices;
    ExprPtr value;
    int vector_width = 1;
};

struct Accumulate {
    std::string buffer;
    std::vector<ExprPtr> indices;
    ExprPtr value;
};

struct AllocBuffer {
    Buffer buffer;
    std::optional<float> init_value;
};

struct Sync {};

struct Block {
    std::vector<StmtPtr> stmts;
};

struct Stmt {
    using Variant = std::variant<ForLoop, Store, Accumulate, AllocBuffer, Sync, Block>;
    Variant node;

    explicit Stmt(Variant v) : node(std::move(v)) {}
};

// Statement constructors
StmtPtr make_for(std::string var,
                 ExprPtr start,
                 ExprPtr end,
                 StmtPtr body,
                 ExprPtr step = nullptr,
                 ThreadBinding binding = ThreadBinding::None,
                 int unroll_factor = 1);
StmtPtr make_store(std::string buffer,
                   std::vector<ExprPtr> indices,
                   ExprPtr value,
                   int vector_width = 1);
StmtPtr make_accumulate(std::string buffer, std::vector<ExprPtr> indices, ExprPtr value);
StmtPtr make_alloc(Buffer buffer, std::optional<float> init_value = std::nullopt);
StmtPtr make_sync();
StmtPtr make_block(std::vector<StmtPtr> stmts);

// ---------------------------------------------------------------------------
// Launch metadata & KernelIR
// ---------------------------------------------------------------------------

struct Dim3Expr {
    ExprPtr x;
    ExprPtr y;
    ExprPtr z;
};

struct LaunchConfig {
    Dim3Expr grid;
    Dim3Expr block;
};

struct KernelIR {
    std::string name;
    // Symbolic scalar integer parameters (e.g., {"M", "N", "K"}).
    std::vector<std::string> params;
    // Optional concrete problem dimensions (0 if unspecified/dynamic).
    int problem_m = 0;
    int problem_n = 0;
    int problem_k = 0;

    std::vector<Buffer> inputs;
    std::vector<Buffer> outputs;
    StmtPtr root;
    std::optional<LaunchConfig> launch_config;

    // Lookup a top-level input or output buffer by name.
    const Buffer* find_io_buffer(const std::string& buf_name) const;
};

// ---------------------------------------------------------------------------
// AST Traversal helpers
// ---------------------------------------------------------------------------

void walk_expr(const ExprPtr& expr, const std::function<void(const Expr&)>& fn);
void walk_stmt(const StmtPtr& stmt,
               const std::function<void(const Stmt&)>& stmt_fn,
               const std::function<void(const Expr&)>& expr_fn = nullptr);

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

// Build the canonical naive FP32 row-major GEMM loop-nest IR:
//   for i in 0..M:
//     for j in 0..N:
//       for k in 0..K:
//         C[i, j] += A[i, k] * B[k, j]
KernelIR build_naive_matmul_ir(int M = 0, int N = 0, int K = 0,
                               std::string kernel_name = "matmul_naive_gen");

}  // namespace mkc::ir
