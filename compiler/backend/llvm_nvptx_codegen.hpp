#pragma once

#include <string>

#include "compiler/ir/ir.hpp"

namespace mkc::backend {

struct LlvmNvptxOptions {
    // Target NVIDIA SM architecture comment / default for llc lowering (e.g., "sm_75").
    std::string sm_arch = "sm_75";
    // Emit explanatory header comments including the exact `llc` invocation to lower to PTX.
    bool emit_comments = true;
};

// Lower a verified KernelIR directly into deterministic LLVM IR (.ll) targeting
// `nvptx64-nvidia-cuda` (with NVVM intrinsics, addrspace(1/3), !nvvm.annotations,
// <4 x float> vector ops, and !llvm.loop.unroll.count metadata).
// Throws std::runtime_error if the IR fails verification or contains unsupported constructs.
std::string emit_llvm_nvptx(const ir::KernelIR& kernel, const LlvmNvptxOptions& opts = {});

}  // namespace mkc::backend
