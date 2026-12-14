#include "compiler/interactive/session.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "compiler/backend/cuda_codegen.hpp"
#include "compiler/backend/llvm_nvptx_codegen.hpp"
#include "compiler/backend/opencl_codegen.hpp"
#include "compiler/frontend/builder.hpp"
#include "compiler/frontend/parser.hpp"
#include "compiler/ir/printer.hpp"

namespace mkc::interactive {

namespace {

std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        lines.push_back(line);
    }
    return lines;
}

std::string normalize_target(const std::string& raw) {
    if (raw == "cuda" || raw == "cu") return "cuda";
    if (raw == "llvm-nvptx" || raw == "nvptx" || raw == "llvm") return "llvm-nvptx";
    if (raw == "opencl" || raw == "cl") return "opencl";
    return "";
}

std::string join_errors(const std::vector<std::string>& errs) {
    std::ostringstream oss;
    for (size_t i = 0; i < errs.size(); ++i) {
        if (i > 0) oss << "; ";
        oss << errs[i];
    }
    return oss.str();
}

}  // namespace

std::string compute_unified_diff(const std::string& label_a,
                                 const std::string& text_a,
                                 const std::string& label_b,
                                 const std::string& text_b) {
    auto a = split_lines(text_a);
    auto b = split_lines(text_b);
    const size_t n = a.size();
    const size_t m = b.size();

    // Standard LCS dynamic programming table (IR dumps are ~15-60 lines).
    std::vector<std::vector<size_t>> dp(n + 1, std::vector<size_t>(m + 1, 0));
    for (size_t i = n; i-- > 0;) {
        for (size_t j = m; j-- > 0;) {
            if (a[i] == b[j]) {
                dp[i][j] = dp[i + 1][j + 1] + 1;
            } else {
                dp[i][j] = std::max(dp[i + 1][j], dp[i][j + 1]);
            }
        }
    }

    std::ostringstream oss;
    oss << "--- " << label_a << "\n";
    oss << "+++ " << label_b << "\n";

    size_t i = 0;
    size_t j = 0;
    bool any_diff = false;
    while (i < n || j < m) {
        if (i < n && j < m && a[i] == b[j]) {
            oss << "  " << a[i] << "\n";
            ++i;
            ++j;
        } else if (i < n && (j == m || dp[i + 1][j] >= dp[i][j + 1])) {
            oss << "- " << a[i] << "\n";
            any_diff = true;
            ++i;
        } else {
            oss << "+ " << b[j] << "\n";
            any_diff = true;
            ++j;
        }
    }
    if (!any_diff) {
        return "(no differences between " + label_a + " and " + label_b + ")\n";
    }
    return oss.str();
}

CompilerSession::CompilerSession(runtime::ExecutorRegistry registry)
    : registry_(std::move(registry)) {
    if (auto* def = registry_.default_executor()) {
        active_device_id_ = def->info().id;
        if (active_device_id_ == "opencl-gpu") {
            target_ = "opencl";
            M_ = 128;
            N_ = 128;
            K_ = 128;
        } else if (active_device_id_ == "cuda-gpu") {
            target_ = "cuda";
            M_ = 512;
            N_ = 512;
            K_ = 512;
        } else {
            target_ = "cuda";
            M_ = 64;
            N_ = 64;
            K_ = 64;
        }
    }

    // Default schedule legal for 64, 128, 512, 1024, ...
    schedule_.tile_m = 64;
    schedule_.tile_n = 64;
    schedule_.tile_k = 8;
    schedule_.thread_m = 4;
    schedule_.thread_n = 4;
    schedule_.unroll_k = 8;
    schedule_.vector_width = 4;

    recompile_with(M_, N_, K_, schedule_, epilogue_, kernel_name_, /*commit_on_success=*/true);
}

SessionStatus CompilerSession::recompile_with(int M,
                                              int N,
                                              int K,
                                              const passes::Schedule& sched,
                                              passes::EpilogueKind epilogue,
                                              const std::string& kernel_name,
                                              bool commit_on_success) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return {false, "M, N, and K must be positive integers"};
    }
    if (kernel_name.empty()) {
        return {false, "kernel name must be non-empty"};
    }

    passes::LegalityResult leg = passes::check_schedule_legality(sched, M, N, K, limits_);
    if (!leg.ok) {
        return {false, "Illegal schedule: " + join_errors(leg.errors)};
    }

    try {
        frontend::Buffer A("A", {"M", "K"});
        frontend::Buffer B("B", {"K", "N"});
        auto expr = frontend::matmul(A, B, "C");

        frontend::CompileOptions opts;
        opts.kernel_name = kernel_name;
        opts.epilogue = epilogue;
        opts.limits = limits_;

        frontend::CompiledKernel compiled = frontend::compile(expr, sched, opts);
        if (commit_on_success) {
            M_ = M;
            N_ = N;
            K_ = K;
            schedule_ = sched;
            epilogue_ = epilogue;
            kernel_name_ = kernel_name;
            final_ir_ = std::move(compiled.ir);
            pass_dumps_ = std::move(compiled.pass_dumps);
        }
        return {true, "OK (" + sched.id() + ", " + std::to_string(pass_dumps_.size()) + " stages)"};
    } catch (const std::exception& ex) {
        return {false, std::string("Compilation failed: ") + ex.what()};
    }
}

SessionStatus CompilerSession::set_kernel_name(const std::string& name) {
    return recompile_with(M_, N_, K_, schedule_, epilogue_, name, true);
}

SessionStatus CompilerSession::set_shape(int M, int N, int K) {
    return recompile_with(M, N, K, schedule_, epilogue_, kernel_name_, true);
}

SessionStatus CompilerSession::set_schedule(const passes::Schedule& sched) {
    return recompile_with(M_, N_, K_, sched, epilogue_, kernel_name_, true);
}

SessionStatus CompilerSession::set_schedule_param(const std::string& key, int value) {
    passes::Schedule next = schedule_;
    if (key == "tile_m") {
        next.tile_m = value;
    } else if (key == "tile_n") {
        next.tile_n = value;
    } else if (key == "tile_k") {
        next.tile_k = value;
    } else if (key == "thread_m") {
        next.thread_m = value;
    } else if (key == "thread_n") {
        next.thread_n = value;
    } else if (key == "unroll_k") {
        next.unroll_k = value;
    } else if (key == "vector_width") {
        next.vector_width = value;
    } else {
        return {false, "Unknown schedule parameter '" + key +
                           "' (expected tile_m, tile_n, tile_k, thread_m, thread_n, unroll_k, "
                           "vector_width)"};
    }
    return set_schedule(next);
}

SessionStatus CompilerSession::set_epilogue(passes::EpilogueKind kind) {
    return recompile_with(M_, N_, K_, schedule_, kind, kernel_name_, true);
}

SessionStatus CompilerSession::set_target(const std::string& target) {
    std::string norm = normalize_target(target);
    if (norm.empty()) {
        return {false, "Unknown target '" + target + "' (expected cuda, llvm-nvptx, or opencl)"};
    }
    target_ = norm;
    return {true, "Target set to " + target_};
}

SessionStatus CompilerSession::set_device(const std::string& device_id) {
    if (!registry_.find(device_id)) {
        return {false, "Device '" + device_id + "' not available on this host"};
    }
    active_device_id_ = device_id;
    return {true, "Active device set to " + active_device_id_};
}

SessionStatus CompilerSession::load_schedule_file(const std::string& path) {
    try {
        passes::Schedule sched = passes::load_schedule_file(path);
        return set_schedule(sched);
    } catch (const std::exception& ex) {
        return {false, std::string("Failed to load schedule '") + path + "': " + ex.what()};
    }
}

SessionStatus CompilerSession::load_mkc_file(const std::string& path) {
    try {
        frontend::ParsedProgram prog = frontend::load_mkc_file(path);
        int next_m = prog.expr.dim_m().is_concrete() ? static_cast<int>(*prog.expr.dim_m().value) : M_;
        int next_n = prog.expr.dim_n().is_concrete() ? static_cast<int>(*prog.expr.dim_n().value) : N_;
        int next_k = prog.expr.dim_k().is_concrete() ? static_cast<int>(*prog.expr.dim_k().value) : K_;
        passes::Schedule next_sched = prog.schedule.has_value() ? *prog.schedule : schedule_;
        return recompile_with(next_m, next_n, next_k, next_sched, epilogue_, prog.kernel_name, true);
    } catch (const std::exception& ex) {
        return {false, std::string("Failed to load .mkc file '") + path + "': " + ex.what()};
    }
}

std::vector<std::string> CompilerSession::stage_names() const {
    std::vector<std::string> names;
    names.reserve(pass_dumps_.size());
    for (const auto& d : pass_dumps_) {
        names.push_back(d.stage_name);
    }
    return names;
}

std::string CompilerSession::get_stage_ir_text(const std::string& stage) const {
    if (pass_dumps_.empty()) {
        throw std::runtime_error("Session has no compiled IR snapshots");
    }
    if (stage.empty() || stage == "final") {
        return pass_dumps_.back().ir_text;
    }
    for (const auto& d : pass_dumps_) {
        if (d.stage_name == stage || d.filename == stage ||
            d.filename == stage + ".ir") {
            return d.ir_text;
        }
    }
    throw std::runtime_error("Unknown IR stage '" + stage + "'");
}

std::string CompilerSession::diff_stages(const std::string& stage_a,
                                         const std::string& stage_b) const {
    std::string text_a = get_stage_ir_text(stage_a);
    std::string text_b = get_stage_ir_text(stage_b);
    return compute_unified_diff(stage_a, text_a, stage_b, text_b);
}

std::string CompilerSession::emit_code(const std::string& target_override) const {
    if (!final_ir_.has_value()) {
        throw std::runtime_error("Session has no compiled KernelIR");
    }
    std::string tgt = target_override.empty() ? target_ : normalize_target(target_override);
    if (tgt == "cuda") {
        return backend::emit_cuda(*final_ir_);
    }
    if (tgt == "llvm-nvptx") {
        return backend::emit_llvm_nvptx(*final_ir_);
    }
    if (tgt == "opencl") {
        return backend::emit_opencl(*final_ir_);
    }
    throw std::runtime_error("Unknown backend target '" + target_override + "'");
}

ir::KernelIR CompilerSession::compile_stage_ir(const std::string& stage) const {
    if (stage.empty() || stage == "final") {
        if (!final_ir_.has_value()) {
            throw std::runtime_error("Session has no compiled KernelIR");
        }
        return *final_ir_;
    }
    if (stage == "initial" || stage == "00_initial") {
        return ir::build_naive_matmul_ir(M_, N_, K_, kernel_name_);
    }

    frontend::Buffer A("A", {"M", "K"});
    frontend::Buffer B("B", {"K", "N"});
    auto expr = frontend::matmul(A, B, "C");
    frontend::CompileOptions opts;
    opts.kernel_name = kernel_name_;
    opts.stop_after = stage;
    opts.epilogue = (stage == "epilogue_fusion") ? epilogue_ : passes::EpilogueKind::None;
    opts.limits = limits_;

    passes::PassManager pm = frontend::make_default_pass_manager();
    if (epilogue_ != passes::EpilogueKind::None) {
        pm.add_pass(std::make_unique<passes::EpilogueFusionPass>(epilogue_));
    }
    ir::KernelIR kernel = expr.to_ir(kernel_name_);
    passes::PassManagerOptions pm_opts;
    pm_opts.stop_after = stage;
    pm_opts.limits = limits_;
    pm.run(kernel, schedule_, pm_opts);
    return kernel;
}

RunRecord CompilerSession::run(int warmup_runs,
                               int timed_runs,
                               bool verify_reference,
                               bool force_large_cpu,
                               const std::string& stage) {
    RunRecord rec;
    rec.run_index = static_cast<int>(history_.size()) + 1;
    rec.device_id = active_device_id_;
    rec.stage = stage.empty() ? "final" : stage;
    rec.schedule_id = schedule_.id();
    rec.epilogue = (rec.stage == "final" || rec.stage == "epilogue_fusion")
                       ? epilogue_
                       : passes::EpilogueKind::None;
    rec.M = M_;
    rec.N = N_;
    rec.K = K_;

    runtime::DeviceExecutor* exec = active_executor();
    if (!exec) {
        rec.result.error = "No active device executor registered";
        return rec;
    }

    if (rec.stage != "final" && !exec->info().supports_intermediate_ir) {
        rec.result.error = "Device '" + exec->info().id +
                           "' does not support running intermediate IR stage '" + rec.stage +
                           "' (switch to cpu-sim)";
        return rec;
    }

    try {
        ir::KernelIR stage_ir = compile_stage_ir(rec.stage);
        runtime::ExecutionRequest req;
        req.kernel = &stage_ir;
        req.schedule = schedule_;
        req.epilogue = rec.epilogue;
        req.M = M_;
        req.N = N_;
        req.K = K_;
        req.warmup_runs = warmup_runs;
        req.timed_runs = timed_runs;
        req.verify_reference = verify_reference;
        req.force_large_cpu = force_large_cpu;

        rec.result = exec->execute(req);
    } catch (const std::exception& ex) {
        rec.result.error = ex.what();
        return rec;
    }

    if (rec.result.executed_ok && rec.result.verified_ok && rec.result.gflops > 0.0) {
        for (auto it = history_.rbegin(); it != history_.rend(); ++it) {
            if (it->device_id == rec.device_id && it->M == rec.M && it->N == rec.N &&
                it->K == rec.K && it->result.executed_ok && it->result.verified_ok &&
                it->result.gflops > 0.0) {
                rec.delta_pct_vs_prev =
                    ((rec.result.gflops - it->result.gflops) / it->result.gflops) * 100.0;
                break;
            }
        }
    }

    history_.push_back(rec);
    return rec;
}

}  // namespace mkc::interactive
