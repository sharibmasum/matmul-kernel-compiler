#include "compiler/runtime/executor.hpp"

#include <algorithm>
#include <cstddef>

#include "compiler/runtime/cpu_executor.hpp"
#include "compiler/runtime/opencl_executor.hpp"

namespace mkc::runtime {

void ExecutorRegistry::register_executor(std::unique_ptr<DeviceExecutor> exec) {
    if (!exec) {
        return;
    }
    executors_.push_back(std::move(exec));
}

std::vector<DeviceInfo> ExecutorRegistry::list_devices() const {
    std::vector<DeviceInfo> out;
    out.reserve(executors_.size());
    for (const auto& e : executors_) {
        out.push_back(e->info());
    }
    return out;
}

DeviceExecutor* ExecutorRegistry::find(const std::string& id) const {
    for (const auto& e : executors_) {
        if (e->info().id == id) {
            return e.get();
        }
    }
    return nullptr;
}

DeviceExecutor* ExecutorRegistry::default_executor() const {
    // Prefer GPU executors (cuda-gpu > opencl-gpu) over cpu-sim when available.
    if (auto* cuda = find("cuda-gpu")) {
        return cuda;
    }
    if (auto* ocl = find("opencl-gpu")) {
        return ocl;
    }
    if (auto* cpu = find("cpu-sim")) {
        return cpu;
    }
    return executors_.empty() ? nullptr : executors_.front().get();
}

ExecutorRegistry ExecutorRegistry::discover() {
    ExecutorRegistry reg;
    if (auto ocl = create_opencl_executor()) {
        reg.register_executor(std::move(ocl));
    }
    reg.register_executor(std::make_unique<CpuSimExecutor>());
    return reg;
}

void fill_deterministic_inputs(int M,
                               int N,
                               int K,
                               std::vector<float>& A,
                               std::vector<float>& B,
                               std::vector<float>& bias) {
    A.resize(static_cast<size_t>(M) * static_cast<size_t>(K));
    B.resize(static_cast<size_t>(K) * static_cast<size_t>(N));
    bias.resize(static_cast<size_t>(N));

    for (size_t i = 0; i < A.size(); ++i) {
        A[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.25f;
    }
    for (size_t i = 0; i < B.size(); ++i) {
        B[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.25f;
    }
    for (size_t j = 0; j < bias.size(); ++j) {
        bias[j] = static_cast<float>(static_cast<int>(j % 7) - 3) * 0.5f;
    }
}

double compute_median_ms(std::vector<double> samples_ms) {
    if (samples_ms.empty()) {
        return 0.0;
    }
    std::sort(samples_ms.begin(), samples_ms.end());
    size_t mid = samples_ms.size() / 2;
    if (samples_ms.size() % 2 == 1) {
        return samples_ms[mid];
    }
    return 0.5 * (samples_ms[mid - 1] + samples_ms[mid]);
}

double compute_gemm_gflops(int M, int N, int K, double time_ms) {
    if (time_ms <= 0.0) {
        return 0.0;
    }
    const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) *
                         static_cast<double>(K);
    return flops / (time_ms * 1.0e6);
}

}  // namespace mkc::runtime
