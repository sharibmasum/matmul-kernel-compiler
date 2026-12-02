#pragma once

#include <memory>
#include <string>
#include <vector>

#include "compiler/ir/ir.hpp"
#include "compiler/passes/legality.hpp"
#include "compiler/passes/schedule.hpp"

namespace mkc::passes {

// Base interface for an IR-to-IR optimization pass.
class Pass {
   public:
    virtual ~Pass() = default;
    virtual std::string name() const = 0;
    virtual void run(ir::KernelIR& kernel, const Schedule& schedule) = 0;
};

struct PassManagerOptions {
    // Optional directory to write numbered IR dumps (00_initial.ir, 01_<pass>.ir, ...).
    std::string dump_dir;
    // Optional pass name to stop after (inclusive), or "initial" to stop before running passes.
    std::string stop_after;
    // Hardware limits used by the pre-pass legality checker.
    TargetLimits limits;
    // Run check_schedule_legality() before executing any passes.
    bool check_legality = true;
    // Run verify_ir() on initial IR and after every pass.
    bool verify_each = true;
};

struct PassDumpRecord {
    int index = 0;
    std::string stage_name;
    std::string filename;
    std::string ir_text;
};

struct PassRunResult {
    bool ok = true;
    std::string error;
    std::vector<PassDumpRecord> dumps;

    explicit operator bool() const { return ok; }
};

// Executes optimization passes sequentially with legality checking, per-pass IR verification,
// numbered deterministic IR dumps, and optional stop-after support.
class PassManager {
   public:
    void add_pass(std::unique_ptr<Pass> pass);

    const std::vector<std::unique_ptr<Pass>>& passes() const { return passes_; }

    PassRunResult run(ir::KernelIR& kernel,
                      const Schedule& schedule,
                      const PassManagerOptions& opts = {}) const;

   private:
    std::vector<std::unique_ptr<Pass>> passes_;
};

}  // namespace mkc::passes
