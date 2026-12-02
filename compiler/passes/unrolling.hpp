#pragma once

#include <string>

#include "compiler/passes/pass_manager.hpp"

namespace mkc::passes {

// Applies schedule-driven unroll_k annotations to the inner ki compute loop and
// fully unrolls constant-bound per-thread register micro-tile loops (tm, tn)
// inside ki and the register write-back epilogue when unroll_k > 1.
class UnrollingPass : public Pass {
   public:
    std::string name() const override { return "unrolling"; }
    void run(ir::KernelIR& kernel, const Schedule& schedule) override;
};

}  // namespace mkc::passes
