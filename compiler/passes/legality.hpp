#pragma once

#include <string>
#include <vector>

#include "compiler/ir/ir.hpp"
#include "compiler/passes/schedule.hpp"

namespace mkc::passes {

// Target GPU hardware limits (defaults match NVIDIA Tesla T4 / Turing sm_75).
struct TargetLimits {
    int max_threads_per_block = 1024;
    int max_shared_mem_bytes = 49152;  // 48 KiB static shared memory per block
};

struct LegalityResult {
    bool ok = true;
    std::vector<std::string> errors;

    explicit operator bool() const { return ok; }
};

// Validate a schedule against positivity, divisibility, vector alignment,
// and target hardware limits (threads/block, shared memory).
// Concrete problem dimensions (M, N, K) are checked for tile divisibility when > 0.
LegalityResult check_schedule_legality(const Schedule& sched,
                                       int M = 0,
                                       int N = 0,
                                       int K = 0,
                                       const TargetLimits& limits = {});

// Convenience overload reading concrete problem dimensions from KernelIR.
LegalityResult check_schedule_legality(const Schedule& sched,
                                       const ir::KernelIR& kernel,
                                       const TargetLimits& limits = {});

}  // namespace mkc::passes
