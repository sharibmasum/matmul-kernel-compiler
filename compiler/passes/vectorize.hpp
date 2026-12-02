#pragma once

#include <string>

#include "compiler/passes/pass_manager.hpp"

namespace mkc::passes {

// Vectorizes contiguous width-4 global -> shared cooperative loads (load_a, load_b)
// and optional register -> global C write-back stores into 128-bit f32x4 (float4) ops
// when schedule.vector_width == 4. Acts as a no-op when schedule.vector_width == 1.
class VectorizePass : public Pass {
   public:
    std::string name() const override { return "vectorize"; }
    void run(ir::KernelIR& kernel, const Schedule& schedule) override;
};

}  // namespace mkc::passes
