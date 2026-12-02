#pragma once

#include <string>

#include "compiler/passes/pass_manager.hpp"

namespace mkc::passes {

// Allocates block-scoped __shared__ tiles As[tile_m, tile_k] and Bs[tile_k, tile_n],
// emits coalesced cooperative global -> shared load loops inside ko, rewrites inner
// compute loads from global A/B to shared As/Bs, and inserts Sync barriers before
// and after the inner compute nest.
class SmemStagingPass : public Pass {
   public:
    std::string name() const override { return "smem_staging"; }
    void run(ir::KernelIR& kernel, const Schedule& schedule) override;
};

}  // namespace mkc::passes
