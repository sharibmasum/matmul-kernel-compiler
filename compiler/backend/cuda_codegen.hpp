#pragma once

#include <string>

#include "compiler/ir/ir.hpp"

namespace mkc::backend {

struct CudaCodegenOptions {
    // Default 2D block dimensions used when lowering unbound naive matmul loops.
    int default_block_x = 16;
    int default_block_y = 16;
    // Emit #pragma once and #include <cuda_runtime.h> header prologue.
    bool emit_header_guards = true;
};

// Lower a verified KernelIR into deterministic CUDA C source (.cuh)
// containing both `__global__ void <name>(...)` and `inline void launch_<name>(...)`.
// Throws std::runtime_error if the IR fails verification or cannot be lowered.
std::string emit_cuda(const ir::KernelIR& kernel, const CudaCodegenOptions& opts = {});

}  // namespace mkc::backend
