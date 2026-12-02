#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "compiler/backend/cuda_codegen.hpp"
#include "compiler/ir/ir.hpp"
#include "compiler/passes/fusion.hpp"
#include "compiler/passes/legality.hpp"
#include "compiler/passes/pass_manager.hpp"
#include "compiler/passes/schedule.hpp"

namespace mkc::frontend {

// Symbolic or concrete matrix dimension used by the C++ Builder API.
struct Dim {
    std::string symbol;
    std::optional<int64_t> value;

    Dim(int64_t concrete_val) : symbol(""), value(concrete_val) {}
    Dim(int concrete_val) : symbol(""), value(static_cast<int64_t>(concrete_val)) {}
    Dim(std::string sym_name) : symbol(std::move(sym_name)), value(std::nullopt) {}
    Dim(const char* sym_name) : symbol(sym_name ? sym_name : ""), value(std::nullopt) {}

    bool is_concrete() const { return value.has_value(); }
    std::string to_string() const;

    bool operator==(const Dim& other) const;
    bool operator!=(const Dim& other) const { return !(*this == other); }
};

// High-level 2D tensor buffer declaration decoupled from hardware schedules.
class Buffer {
   public:
    Buffer(std::string name, std::vector<Dim> shape, ir::DataType dtype = ir::DataType::FP32);

    const std::string& name() const { return name_; }
    const std::vector<Dim>& shape() const { return shape_; }
    ir::DataType dtype() const { return dtype_; }
    size_t rank() const { return shape_.size(); }

   private:
    std::string name_;
    std::vector<Dim> shape_;
    ir::DataType dtype_;
};

// Algorithm-only matrix multiplication expression produced by matmul(A, B).
class MatmulExpr {
   public:
    MatmulExpr(Buffer lhs, Buffer rhs, std::string out_name = "C");

    const Buffer& lhs() const { return lhs_; }
    const Buffer& rhs() const { return rhs_; }
    const std::string& output_name() const { return out_name_; }

    const Dim& dim_m() const { return lhs_.shape()[0]; }
    const Dim& dim_k() const { return lhs_.shape()[1]; }
    const Dim& dim_n() const { return rhs_.shape()[1]; }

    // Lower the algorithm expression into canonical 3-loop KernelIR (unbound, unscheduled).
    ir::KernelIR to_ir(std::string kernel_name = "matmul_gen") const;

   private:
    Buffer lhs_;
    Buffer rhs_;
    std::string out_name_;
};

struct CompileOptions {
    std::string kernel_name = "matmul_gen";
    std::string stop_after;
    std::string dump_dir;
    passes::EpilogueKind epilogue = passes::EpilogueKind::None;
    passes::TargetLimits limits;
    backend::CudaCodegenOptions codegen_opts;
};

struct CompiledKernel {
    ir::KernelIR ir;
    std::string ir_text;
    std::string cuda_source;
    std::vector<passes::PassDumpRecord> pass_dumps;
};

// Construct an algorithm-only GEMM expression C = A * B with shape & dtype validation.
MatmulExpr matmul(const Buffer& A, const Buffer& B, std::string out_name = "C");

// Build the canonical Full-tier PassManager (tiling -> thread_mapping -> smem_staging ->
// reg_blocking -> unrolling -> vectorize).
passes::PassManager make_default_pass_manager();

// Compile a MatmulExpr with a decoupled Schedule into verified KernelIR and CUDA C (.cuh).
// Throws std::runtime_error if schedule legality, pass execution, or verification fails.
CompiledKernel compile(const MatmulExpr& expr,
                       const passes::Schedule& schedule,
                       const CompileOptions& opts = {});

// Lower a MatmulExpr directly to a naive CUDA kernel without optimization passes.
CompiledKernel compile_naive(const MatmulExpr& expr,
                             std::string kernel_name = "matmul_naive_gen",
                             const backend::CudaCodegenOptions& codegen_opts = {});

}  // namespace mkc::frontend
