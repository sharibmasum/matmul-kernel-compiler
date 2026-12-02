#include "compiler/frontend/builder.hpp"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "compiler/ir/printer.hpp"
#include "compiler/ir/verifier.hpp"
#include "compiler/passes/reg_blocking.hpp"
#include "compiler/passes/smem_staging.hpp"
#include "compiler/passes/thread_mapping.hpp"
#include "compiler/passes/tiling.hpp"
#include "compiler/passes/unrolling.hpp"
#include "compiler/passes/vectorize.hpp"

namespace mkc::frontend {

std::string Dim::to_string() const {
    if (value.has_value()) {
        return std::to_string(*value);
    }
    return symbol;
}

bool Dim::operator==(const Dim& other) const {
    if (is_concrete() != other.is_concrete()) {
        return false;
    }
    if (is_concrete()) {
        return *value == *other.value;
    }
    return symbol == other.symbol;
}

Buffer::Buffer(std::string name, std::vector<Dim> shape, ir::DataType dtype)
    : name_(std::move(name)), shape_(std::move(shape)), dtype_(dtype) {
    if (name_.empty()) {
        throw std::invalid_argument("Buffer name must not be empty");
    }
    if (shape_.empty()) {
        throw std::invalid_argument("Buffer '" + name_ + "' must have at least one dimension");
    }
    for (size_t i = 0; i < shape_.size(); ++i) {
        if (shape_[i].is_concrete()) {
            if (*shape_[i].value <= 0) {
                throw std::invalid_argument("Buffer '" + name_ + "' dimension " +
                                            std::to_string(i) + " must be > 0, got " +
                                            std::to_string(*shape_[i].value));
            }
        } else if (shape_[i].symbol.empty()) {
            throw std::invalid_argument("Buffer '" + name_ + "' dimension " + std::to_string(i) +
                                        " has empty symbolic name");
        }
    }
}

MatmulExpr::MatmulExpr(Buffer lhs, Buffer rhs, std::string out_name)
    : lhs_(std::move(lhs)), rhs_(std::move(rhs)), out_name_(std::move(out_name)) {
    if (lhs_.rank() != 2) {
        throw std::invalid_argument("matmul expects 2D LHS buffer '" + lhs_.name() + "', got rank " +
                                    std::to_string(lhs_.rank()));
    }
    if (rhs_.rank() != 2) {
        throw std::invalid_argument("matmul expects 2D RHS buffer '" + rhs_.name() + "', got rank " +
                                    std::to_string(rhs_.rank()));
    }
    if (lhs_.dtype() != ir::DataType::FP32 || rhs_.dtype() != ir::DataType::FP32) {
        throw std::invalid_argument("matmul currently supports FP32 input buffers only");
    }
    if (lhs_.name() == rhs_.name()) {
        throw std::invalid_argument("matmul input buffers must have distinct names ('" +
                                    lhs_.name() + "')");
    }
    if (out_name_.empty()) {
        throw std::invalid_argument("matmul output buffer name must not be empty");
    }
    if (out_name_ == lhs_.name() || out_name_ == rhs_.name()) {
        throw std::invalid_argument("matmul output buffer name '" + out_name_ +
                                    "' collides with an input buffer");
    }
    if (lhs_.shape()[1] != rhs_.shape()[0]) {
        throw std::invalid_argument("matmul inner dimension mismatch: " + lhs_.name() + "[" +
                                    lhs_.shape()[0].to_string() + ", " +
                                    lhs_.shape()[1].to_string() + "] x " + rhs_.name() + "[" +
                                    rhs_.shape()[0].to_string() + ", " +
                                    rhs_.shape()[1].to_string() + "]");
    }
}

ir::KernelIR MatmulExpr::to_ir(std::string kernel_name) const {
    const int m_concrete = dim_m().is_concrete() ? static_cast<int>(*dim_m().value) : 0;
    const int n_concrete = dim_n().is_concrete() ? static_cast<int>(*dim_n().value) : 0;
    const int k_concrete = dim_k().is_concrete() ? static_cast<int>(*dim_k().value) : 0;

    ir::KernelIR kernel =
        ir::build_naive_matmul_ir(m_concrete, n_concrete, k_concrete, std::move(kernel_name));

    // Preserve canonical A/B/C buffer names if standard, or honor custom builder names.
    if (lhs_.name() != "A" || rhs_.name() != "B" || out_name_ != "C") {
        kernel.inputs[0].name = lhs_.name();
        kernel.inputs[1].name = rhs_.name();
        kernel.outputs[0].name = out_name_;

        auto load_a = ir::make_load(lhs_.name(), {ir::make_var("i"), ir::make_var("k")});
        auto load_b = ir::make_load(rhs_.name(), {ir::make_var("k"), ir::make_var("j")});
        auto prod = ir::make_mul(std::move(load_a), std::move(load_b));
        auto acc =
            ir::make_accumulate(out_name_, {ir::make_var("i"), ir::make_var("j")}, std::move(prod));
        auto loop_k = ir::make_for("k", ir::make_int(0), ir::make_var("K"), std::move(acc));
        auto loop_j = ir::make_for("j", ir::make_int(0), ir::make_var("N"), std::move(loop_k));
        kernel.root = ir::make_for("i", ir::make_int(0), ir::make_var("M"), std::move(loop_j));
    }

    return kernel;
}

MatmulExpr matmul(const Buffer& A, const Buffer& B, std::string out_name) {
    return MatmulExpr(A, B, std::move(out_name));
}

passes::PassManager make_default_pass_manager() {
    passes::PassManager pm;
    pm.add_pass(std::make_unique<passes::TilingPass>());
    pm.add_pass(std::make_unique<passes::ThreadMappingPass>());
    pm.add_pass(std::make_unique<passes::SmemStagingPass>());
    pm.add_pass(std::make_unique<passes::RegBlockingPass>());
    pm.add_pass(std::make_unique<passes::UnrollingPass>());
    pm.add_pass(std::make_unique<passes::VectorizePass>());
    return pm;
}

CompiledKernel compile(const MatmulExpr& expr,
                       const passes::Schedule& schedule,
                       const CompileOptions& opts) {
    ir::KernelIR kernel = expr.to_ir(opts.kernel_name);

    passes::PassManager pm = make_default_pass_manager();
    if (opts.epilogue != passes::EpilogueKind::None) {
        pm.add_pass(std::make_unique<passes::EpilogueFusionPass>(opts.epilogue));
    }
    passes::PassManagerOptions pm_opts;
    pm_opts.dump_dir = opts.dump_dir;
    pm_opts.stop_after = opts.stop_after;
    pm_opts.limits = opts.limits;

    passes::PassRunResult run_res = pm.run(kernel, schedule, pm_opts);
    if (!run_res.ok) {
        throw std::runtime_error(run_res.error);
    }

    CompiledKernel out;
    out.ir_text = ir::dump_ir(kernel);
    out.cuda_source = backend::emit_cuda(kernel, opts.codegen_opts);
    out.ir = std::move(kernel);
    out.pass_dumps = std::move(run_res.dumps);
    return out;
}

CompiledKernel compile_naive(const MatmulExpr& expr,
                             std::string kernel_name,
                             const backend::CudaCodegenOptions& codegen_opts) {
    ir::KernelIR kernel = expr.to_ir(std::move(kernel_name));
    ir::VerifyResult check = ir::verify_ir(kernel);
    if (!check.ok) {
        throw std::runtime_error("Naive IR verification failed: " + check.errors[0]);
    }

    CompiledKernel out;
    out.ir_text = ir::dump_ir(kernel);
    out.cuda_source = backend::emit_cuda(kernel, codegen_opts);
    out.ir = std::move(kernel);
    return out;
}

}  // namespace mkc::frontend
