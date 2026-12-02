#pragma once

#include <string>

#include "compiler/ir/ir.hpp"

namespace mkc::backend {

struct OpenClCodegenOptions {
    // Emit explanatory header comment above the OpenCL C kernel.
    bool emit_header_comment = true;
};

// Lower a verified post-pass KernelIR into deterministic, portable OpenCL C 1.2+ source (.cl)
// without modifying any optimization pass (`__kernel`, `__local`, `barrier(CLK_LOCAL_MEM_FENCE)`,
// `get_group_id`/`get_local_id`, `vload4`/`vstore4`, and `fmax`).
// Throws std::runtime_error if the IR fails verification.
std::string emit_opencl(const ir::KernelIR& kernel, const OpenClCodegenOptions& opts = {});

}  // namespace mkc::backend
