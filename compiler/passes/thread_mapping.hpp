#pragma once

#include <string>

#include "compiler/passes/pass_manager.hpp"

namespace mkc::passes {

// Binds tiled block loops (bi, bj) to (block.y, block.x) and splits inner tile
// loops (ti, tj) into thread-bound loops (ty [thread.y], tx [thread.x]) hoisted
// above ko plus per-thread micro-tile loops (tm, tn). Populates KernelIR::launch_config
// and emits idempotent per-thread output initialization before the ko reduction loop.
class ThreadMappingPass : public Pass {
   public:
    std::string name() const override { return "thread_mapping"; }
    void run(ir::KernelIR& kernel, const Schedule& schedule) override;
};

}  // namespace mkc::passes
