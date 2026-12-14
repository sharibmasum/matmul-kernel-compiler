#pragma once

#include <optional>
#include <string>
#include <vector>

#include "compiler/ir/ir.hpp"
#include "compiler/passes/fusion.hpp"
#include "compiler/passes/legality.hpp"
#include "compiler/passes/pass_manager.hpp"
#include "compiler/passes/schedule.hpp"
#include "compiler/runtime/executor.hpp"

namespace mkc::interactive {

struct SessionStatus {
    bool ok = true;
    std::string message;
};

struct RunRecord {
    int run_index = 0;
    std::string device_id;
    std::string stage;  // "final" or specific pass name
    std::string schedule_id;
    passes::EpilogueKind epilogue = passes::EpilogueKind::None;
    int M = 0;
    int N = 0;
    int K = 0;
    runtime::ExecutionResult result;
    std::optional<double> delta_pct_vs_prev;  // % GFLOP/s change vs prior valid run on same shape/device
};

// Compute a readable unified-style line diff between two multi-line texts using LCS.
std::string compute_unified_diff(const std::string& label_a,
                                 const std::string& text_a,
                                 const std::string& label_b,
                                 const std::string& text_b);

// Stateful interactive compiler session managing problem shape, schedule, epilogue fusion,
// target backend, active CPU/GPU executor, pass-by-pass IR snapshots, unified diffs, and run history.
class CompilerSession {
   public:
    explicit CompilerSession(runtime::ExecutorRegistry registry = runtime::ExecutorRegistry::discover());

    // Session configuration accessors
    const std::string& kernel_name() const { return kernel_name_; }
    int M() const { return M_; }
    int N() const { return N_; }
    int K() const { return K_; }
    const passes::Schedule& schedule() const { return schedule_; }
    passes::EpilogueKind epilogue() const { return epilogue_; }
    const std::string& target() const { return target_; }
    const std::string& active_device_id() const { return active_device_id_; }
    std::vector<runtime::DeviceInfo> list_devices() const { return registry_.list_devices(); }
    runtime::DeviceExecutor* active_executor() const { return registry_.find(active_device_id_); }

    bool is_compiled() const { return final_ir_.has_value(); }
    const std::vector<passes::PassDumpRecord>& pass_dumps() const { return pass_dumps_; }
    const std::vector<RunRecord>& history() const { return history_; }

    // Mutators (all validate before committing; illegal mutations preserve prior valid state)
    SessionStatus set_kernel_name(const std::string& name);
    SessionStatus set_shape(int M, int N, int K);
    SessionStatus set_schedule(const passes::Schedule& sched);
    SessionStatus set_schedule_param(const std::string& key, int value);
    SessionStatus set_epilogue(passes::EpilogueKind kind);
    SessionStatus set_target(const std::string& target);
    SessionStatus set_device(const std::string& device_id);
    SessionStatus load_schedule_file(const std::string& path);
    SessionStatus load_mkc_file(const std::string& path);

    // Inspection & Codegen
    std::vector<std::string> stage_names() const;
    std::string get_stage_ir_text(const std::string& stage = "final") const;
    std::string diff_stages(const std::string& stage_a, const std::string& stage_b) const;
    std::string emit_code(const std::string& target_override = "") const;

    // Live execution & benchmarking on the active device
    RunRecord run(int warmup_runs = 1,
                  int timed_runs = 5,
                  bool verify_reference = true,
                  bool force_large_cpu = false,
                  const std::string& stage = "");

   private:
    SessionStatus recompile_with(int M,
                                 int N,
                                 int K,
                                 const passes::Schedule& sched,
                                 passes::EpilogueKind epilogue,
                                 const std::string& kernel_name,
                                 bool commit_on_success);

    ir::KernelIR compile_stage_ir(const std::string& stage) const;

    runtime::ExecutorRegistry registry_;
    std::string active_device_id_;

    std::string kernel_name_ = "matmul_interactive";
    int M_ = 64;
    int N_ = 64;
    int K_ = 64;
    passes::Schedule schedule_;
    passes::EpilogueKind epilogue_ = passes::EpilogueKind::None;
    std::string target_ = "cuda";
    passes::TargetLimits limits_;

    std::optional<ir::KernelIR> final_ir_;
    std::vector<passes::PassDumpRecord> pass_dumps_;
    std::vector<RunRecord> history_;
};

}  // namespace mkc::interactive
