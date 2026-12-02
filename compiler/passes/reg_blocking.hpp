#pragma once

#include <string>

#include "compiler/passes/pass_manager.hpp"

namespace mkc::passes {

// Promotes per-thread output accumulation into register-scoped C_reg[thread_m, thread_n]
// (plus register operand vectors A_reg[thread_m], B_reg[thread_n]), reorders the inner
// compute nest to outer-product form (ki -> load A_reg/B_reg -> tm -> tn), removes any
// redundant global C zero-init prologue, and emits a single global C epilogue write-back
// after the ko reduction loop.
class RegBlockingPass : public Pass {
   public:
    std::string name() const override { return "reg_blocking"; }
    void run(ir::KernelIR& kernel, const Schedule& schedule) override;
};

}  // namespace mkc::passes
