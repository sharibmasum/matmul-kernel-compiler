#pragma once

#include <string>

#include "compiler/ir/ir.hpp"

namespace mkc::ir {

// Deterministic, human-readable text representation of an expression.
std::string dump_expr(const ExprPtr& expr);

// Deterministic, human-readable text representation of a KernelIR.
std::string dump_ir(const KernelIR& kernel);

}  // namespace mkc::ir
