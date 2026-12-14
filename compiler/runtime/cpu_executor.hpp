#pragma once

#include <cstdint>

#include "compiler/runtime/executor.hpp"

namespace mkc::runtime {

// Default operation ceiling (256^3 = 16,777,216) for interactive CPU IR simulation
// to avoid accidentally hanging a terminal on large matrix sizes.
constexpr int64_t kCpuSimDefaultMaxOps = 256LL * 256LL * 256LL;

// Cooperative CPU IR interpreter executor (always available without a GPU).
// Executes any verified KernelIR stage (including intermediate passes and fused epilogues)
// and validates against the FP64-accumulated CPU reference.
class CpuSimExecutor final : public DeviceExecutor {
   public:
    explicit CpuSimExecutor(int64_t max_ops_guard = kCpuSimDefaultMaxOps)
        : max_ops_guard_(max_ops_guard) {}

    DeviceInfo info() const override;
    ExecutionResult execute(const ExecutionRequest& req) override;

   private:
    int64_t max_ops_guard_;
};

}  // namespace mkc::runtime
