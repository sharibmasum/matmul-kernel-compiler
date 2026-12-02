#pragma once

#include <string>
#include <vector>

#include "compiler/ir/ir.hpp"

namespace mkc::ir {

struct VerifyResult {
    bool ok = true;
    std::vector<std::string> errors;

    explicit operator bool() const { return ok; }
};

// Verify structural well-formedness of a KernelIR:
//  - Non-empty kernel name and non-null root statement
//  - No undeclared scalar/loop variables
//  - No undeclared buffers (and no duplicate buffer declarations in scope)
//  - Index rank matches buffer shape rank on every Load/Store/Accumulate
//  - No writes (Store/Accumulate) to const buffers
//  - Valid loop bounds (step > 0 when constant, end >= start when both constant, unroll_factor >= 1)
//  - Sync only appears inside a device/block context (enclosing block-bound loop or launch_config)
VerifyResult verify_ir(const KernelIR& kernel);

}  // namespace mkc::ir
