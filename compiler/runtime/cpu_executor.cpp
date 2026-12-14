#include "compiler/runtime/cpu_executor.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <string>
#include <vector>

#include "bench/cpu_ref.hpp"
#include "compiler/ir/verifier.hpp"
#include "compiler/runtime/ir_interpreter.hpp"

namespace mkc::runtime {

DeviceInfo CpuSimExecutor::info() const {
    DeviceInfo di;
    di.id = "cpu-sim";
    di.display_name = "CPU Cooperative IR Interpreter";
    di.is_gpu = false;
    di.supports_intermediate_ir = true;
    return di;
}

ExecutionResult CpuSimExecutor::execute(const ExecutionRequest& req) {
    ExecutionResult res;
    if (req.kernel == nullptr) {
        res.error = "CpuSimExecutor: null KernelIR pointer";
        return res;
    }
    if (req.M <= 0 || req.N <= 0 || req.K <= 0) {
        res.error = "CpuSimExecutor: M, N, and K must be positive";
        return res;
    }

    const int64_t total_ops = static_cast<int64_t>(req.M) * static_cast<int64_t>(req.N) *
                              static_cast<int64_t>(req.K);
    if (!req.force_large_cpu && total_ops > max_ops_guard_) {
        res.error = "CpuSimExecutor: problem size " + std::to_string(req.M) + "x" +
                    std::to_string(req.N) + "x" + std::to_string(req.K) +
                    " exceeds CPU simulation guardrail (" + std::to_string(max_ops_guard_) +
                    " ops); pass --force to override or switch to a GPU device";
        return res;
    }

    const auto compile_t0 = std::chrono::steady_clock::now();
    ir::VerifyResult check = ir::verify_ir(*req.kernel);
    const auto compile_t1 = std::chrono::steady_clock::now();
    res.compile_ms =
        std::chrono::duration<double, std::milli>(compile_t1 - compile_t0).count();
    if (!check.ok) {
        res.error = "IR verification failed: " + check.errors.front();
        return res;
    }
    res.compiled_ok = true;

    const bool use_bias = (req.epilogue == passes::EpilogueKind::Bias ||
                           req.epilogue == passes::EpilogueKind::BiasRelu ||
                           req.kernel->find_io_buffer("bias") != nullptr);
    const bool use_relu = (req.epilogue == passes::EpilogueKind::Relu ||
                           req.epilogue == passes::EpilogueKind::BiasRelu);

    std::vector<float> h_A;
    std::vector<float> h_B;
    std::vector<float> h_bias;
    fill_deterministic_inputs(req.M, req.N, req.K, h_A, h_B, h_bias);

    const size_t out_elems = static_cast<size_t>(req.M) * static_cast<size_t>(req.N);
    std::vector<float> h_C(out_elems, 0.0f);

    const int warmups = req.warmup_runs > 0 ? req.warmup_runs : 0;
    const int timed = req.timed_runs > 0 ? req.timed_runs : 1;

    try {
        for (int w = 0; w < warmups; ++w) {
            std::fill(h_C.begin(), h_C.end(), 0.0f);
            eval_gemm_ir(*req.kernel, req.M, req.N, req.K, h_A.data(), h_B.data(), h_C.data(),
                         use_bias ? h_bias.data() : nullptr);
        }

        std::vector<double> samples_ms;
        samples_ms.reserve(static_cast<size_t>(timed));
        for (int r = 0; r < timed; ++r) {
            std::fill(h_C.begin(), h_C.end(), 0.0f);
            const auto t0 = std::chrono::steady_clock::now();
            eval_gemm_ir(*req.kernel, req.M, req.N, req.K, h_A.data(), h_B.data(), h_C.data(),
                         use_bias ? h_bias.data() : nullptr);
            const auto t1 = std::chrono::steady_clock::now();
            samples_ms.push_back(
                std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        res.executed_ok = true;
        res.median_ms = compute_median_ms(std::move(samples_ms));
        res.gflops = compute_gemm_gflops(req.M, req.N, req.K, res.median_ms);
    } catch (const std::exception& ex) {
        res.error = std::string("CpuSimExecutor execution failed: ") + ex.what();
        return res;
    }

    if (req.verify_reference) {
        std::vector<float> h_ref(out_elems, 0.0f);
        bench::cpu_matmul_epilogue_ref(req.M, req.N, req.K, h_A.data(), h_B.data(),
                                       use_bias ? h_bias.data() : nullptr, use_relu,
                                       h_ref.data());
        bench::ValidationResult val =
            bench::validate_outputs(h_C.data(), h_ref.data(), out_elems);
        res.max_abs_error = val.max_abs_error;
        res.verified_ok = val.ok;
        if (!val.ok) {
            res.error = "Numerical validation failed (max_abs_error=" +
                        std::to_string(val.max_abs_error) + ", mismatch at index " +
                        std::to_string(val.first_mismatch_idx) + ")";
        }
    } else {
        res.verified_ok = true;
    }

    return res;
}

}  // namespace mkc::runtime
