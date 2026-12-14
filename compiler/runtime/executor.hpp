#pragma once

#include <memory>
#include <string>
#include <vector>

#include "compiler/ir/ir.hpp"
#include "compiler/passes/fusion.hpp"
#include "compiler/passes/schedule.hpp"

namespace mkc::runtime {

struct DeviceInfo {
    std::string id;            // "cpu-sim", "opencl-gpu", "cuda-gpu"
    std::string display_name;  // Human-readable hardware/backend name
    bool is_gpu = false;
    bool supports_intermediate_ir = false;  // true for cpu-sim
};

struct ExecutionRequest {
    const ir::KernelIR* kernel = nullptr;
    passes::Schedule schedule;
    passes::EpilogueKind epilogue = passes::EpilogueKind::None;
    int M = 128;
    int N = 128;
    int K = 128;
    int warmup_runs = 1;
    int timed_runs = 5;
    bool verify_reference = true;
    bool force_large_cpu = false;
};

struct ExecutionResult {
    bool compiled_ok = false;
    bool executed_ok = false;
    bool verified_ok = false;
    double compile_ms = 0.0;
    double median_ms = 0.0;
    double gflops = 0.0;
    double pct_of_cublas = 0.0;
    double max_abs_error = 0.0;
    std::string error;
};

class DeviceExecutor {
   public:
    virtual ~DeviceExecutor() = default;
    virtual DeviceInfo info() const = 0;
    virtual ExecutionResult execute(const ExecutionRequest& req) = 0;
};

// Registry managing available CPU/GPU executors on the current host.
class ExecutorRegistry {
   public:
    void register_executor(std::unique_ptr<DeviceExecutor> exec);

    const std::vector<std::unique_ptr<DeviceExecutor>>& executors() const { return executors_; }
    std::vector<DeviceInfo> list_devices() const;

    DeviceExecutor* find(const std::string& id) const;
    DeviceExecutor* default_executor() const;

    // Discover all executors compiled and available on this host (GPU preferred over CPU).
    static ExecutorRegistry discover();

   private:
    std::vector<std::unique_ptr<DeviceExecutor>> executors_;
};

// Shared deterministic test-data filler used across executors for consistent verification.
void fill_deterministic_inputs(int M,
                               int N,
                               int K,
                               std::vector<float>& A,
                               std::vector<float>& B,
                               std::vector<float>& bias);

// Compute median of a non-empty timing vector in milliseconds.
double compute_median_ms(std::vector<double> samples_ms);

// Compute GEMM throughput in GFLOP/s: (2 * M * N * K) / (ms * 1e6).
double compute_gemm_gflops(int M, int N, int K, double time_ms);

}  // namespace mkc::runtime
