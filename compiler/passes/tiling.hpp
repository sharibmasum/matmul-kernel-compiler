#pragma once

#include <string>

#include "compiler/passes/pass_manager.hpp"

namespace mkc::passes {

// Transforms a 3-level (i, j, k) GEMM loop nest into a 6-level tiled loop nest
// (bi, bj, ko, ti, tj, ki) according to schedule.{tile_m, tile_n, tile_k},
// rewriting all index expressions inside the body directly on the KernelIR AST.
class TilingPass : public Pass {
   public:
    std::string name() const override { return "tiling"; }
    void run(ir::KernelIR& kernel, const Schedule& schedule) override;
};

}  // namespace mkc::passes
