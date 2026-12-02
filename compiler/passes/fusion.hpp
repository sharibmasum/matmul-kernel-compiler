#pragma once

#include <string>

#include "compiler/passes/pass_manager.hpp"

namespace mkc::passes {

enum class EpilogueKind {
    None,
    BiasAdd,
    Relu,
    BiasRelu,
};

const char* to_string(EpilogueKind kind);
EpilogueKind parse_epilogue_kind(const std::string& text);

// Fuses bias-add (broadcast along rows: bias[col]) and/or ReLU (max(x, 0.0))
// directly into the thread-private C_reg register tile immediately prior to global C
// write-back, eliminating an extra global memory round-trip while remaining fully
// compatible with float4 vectorized C epilogue stores.
class EpilogueFusionPass : public Pass {
   public:
    explicit EpilogueFusionPass(EpilogueKind kind = EpilogueKind::BiasRelu) : kind_(kind) {}

    std::string name() const override { return "epilogue_fusion"; }
    EpilogueKind kind() const { return kind_; }
    void run(ir::KernelIR& kernel, const Schedule& schedule) override;

   private:
    EpilogueKind kind_;
};

}  // namespace mkc::passes
