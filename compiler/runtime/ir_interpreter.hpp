#pragma once

#include "compiler/ir/ir.hpp"

namespace mkc::runtime {

// Execute a verified GEMM KernelIR on CPU (simulating thread blocks, threads,
// shared memory, private registers, vector lanes, fused epilogues, and sync barriers).
// Throws std::runtime_error if the IR fails verification or encounters an out-of-bounds access.
void eval_gemm_ir(const ir::KernelIR& kernel,
                  int M,
                  int N,
                  int K,
                  const float* A,
                  const float* B,
                  float* C,
                  const float* bias = nullptr);

}  // namespace mkc::runtime
