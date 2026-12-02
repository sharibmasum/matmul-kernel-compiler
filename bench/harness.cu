#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "bench/cpu_ref.hpp"
#include "common.cuh"
#include "kernels/01_naive.cuh"
#include "kernels/08_warptiling.cuh"
#include "mkc_core_reg_blocked.cuh"
#include "mkc_core_smem.cuh"
#include "mkc_core_thread_mapped.cuh"
#include "mkc_core_unrolled.cuh"
#include "mkc_full_small_vec4.cuh"
#include "mkc_full_vec4.cuh"
#include "mkc_naive.cuh"

namespace {

constexpr const char* kCoreScheduleId = "tm128_tn128_tk8_rm8_rn8_uk8_vw1";
constexpr const char* kVec4ScheduleId = "tm128_tn128_tk8_rm8_rn8_uk8_vw4";
constexpr const char* kSmallVec4ScheduleId = "tm64_tn64_tk8_rm4_rn4_uk8_vw4";

std::string current_iso_date() {
    std::time_t now = std::time(nullptr);
    std::tm utc_tm{};
#if defined(_WIN32)
    gmtime_s(&utc_tm, &now);
#else
    gmtime_r(&now, &utc_tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc_tm);
    return std::string(buf);
}

void fill_random(std::vector<float>& buf, unsigned int seed) {
    std::srand(seed);
    for (float& v : buf) {
        v = static_cast<float>(std::rand()) / static_cast<float>(RAND_MAX);
    }
}

template <typename Launcher>
bool validate_kernel_cpu(const char* name,
                         int M,
                         int N,
                         int K,
                         const std::vector<float>& h_A,
                         const std::vector<float>& h_B,
                         const std::vector<float>& h_ref,
                         float* d_A,
                         float* d_B,
                         float* d_C,
                         Launcher launcher) {
    const size_t size_c = static_cast<size_t>(M) * N;
    std::vector<float> h_got(size_c);
    (void)h_A;
    (void)h_B;

    CUDA_CHECK(cudaMemset(d_C, 0, size_c * sizeof(float)));
    launcher();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_C, size_c * sizeof(float), cudaMemcpyDeviceToHost));

    auto val = mkc::bench::validate_outputs(h_got.data(), h_ref.data(), size_c);
    std::printf("[CPU-REF] %-24s M=%d N=%d K=%d  status=%s  max_abs_error=%.3e\n", name, M, N, K,
                val.ok ? "PASS" : "FAIL", val.max_abs_error);
    return val.ok;
}

bool validate_small_cpu_cases() {
    struct Shape {
        int M;
        int N;
        int K;
        bool run_core_passes;
    };
    const std::vector<Shape> cases = {
        {64, 64, 64, false},
        {73, 117, 59, false},  // Rectangular / non-multiple of block size (naive)
        {128, 128, 128, true}, // Divisible by default_core schedule (128x128x8)
    };

    bool all_ok = true;
    for (const auto& s : cases) {
        const size_t size_a = static_cast<size_t>(s.M) * s.K;
        const size_t size_b = static_cast<size_t>(s.K) * s.N;
        const size_t size_c = static_cast<size_t>(s.M) * s.N;

        std::vector<float> h_A(size_a), h_B(size_b), h_ref(size_c);
        fill_random(h_A, 42);
        fill_random(h_B, 1337);
        mkc::bench::cpu_matmul_ref(s.M, s.N, s.K, h_A.data(), h_B.data(), h_ref.data());

        float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
        CUDA_CHECK(cudaMalloc(&d_A, size_a * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_B, size_b * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_C, size_c * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), size_a * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), size_b * sizeof(float), cudaMemcpyHostToDevice));

        all_ok &= validate_kernel_cpu("mkc_naive_gen", s.M, s.N, s.K, h_A, h_B, h_ref, d_A, d_B,
                                      d_C, [&]() {
                                          launch_matmul_naive_gen(s.M, s.N, s.K, d_A, d_B, d_C);
                                      });

        if (s.run_core_passes) {
            all_ok &= validate_kernel_cpu(
                "mkc_core_thread_mapped", s.M, s.N, s.K, h_A, h_B, h_ref, d_A, d_B, d_C, [&]() {
                    launch_matmul_core_thread_mapped(s.M, s.N, s.K, d_A, d_B, d_C);
                });
            all_ok &= validate_kernel_cpu(
                "mkc_core_smem", s.M, s.N, s.K, h_A, h_B, h_ref, d_A, d_B, d_C,
                [&]() { launch_matmul_core_smem(s.M, s.N, s.K, d_A, d_B, d_C); });
            all_ok &= validate_kernel_cpu(
                "mkc_core_reg_blocked", s.M, s.N, s.K, h_A, h_B, h_ref, d_A, d_B, d_C, [&]() {
                    launch_matmul_core_reg_blocked(s.M, s.N, s.K, d_A, d_B, d_C);
                });
            all_ok &= validate_kernel_cpu(
                "mkc_core_unrolled", s.M, s.N, s.K, h_A, h_B, h_ref, d_A, d_B, d_C,
                [&]() { launch_matmul_core_unrolled(s.M, s.N, s.K, d_A, d_B, d_C); });
            all_ok &= validate_kernel_cpu(
                "mkc_full_vec4", s.M, s.N, s.K, h_A, h_B, h_ref, d_A, d_B, d_C,
                [&]() { launch_matmul_full_vec4(s.M, s.N, s.K, d_A, d_B, d_C); });
            all_ok &= validate_kernel_cpu(
                "mkc_full_small_vec4", s.M, s.N, s.K, h_A, h_B, h_ref, d_A, d_B, d_C,
                [&]() { launch_matmul_full_small_vec4(s.M, s.N, s.K, d_A, d_B, d_C); });
        }

        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
    }
    return all_ok;
}

struct CsvRow {
    std::string kernel;
    std::string variant;
    std::string schedule_id;
    int N;
    double time_ms_median;
    double gflops;
    double pct_of_cublas;
    double max_abs_error;
};

void write_csv(const std::string& path, const std::vector<CsvRow>& rows) {
    std::ofstream ofs(path, std::ios::out | std::ios::trunc);
    if (!ofs) {
        std::cerr << "Error: failed to open CSV output path '" << path << "'\n";
        std::exit(1);
    }

    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    int driver_ver = 0;
    int runtime_ver = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driver_ver));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));

    ofs << "# gpu_name=" << prop.name << "\n";
    ofs << "# driver_version=" << (driver_ver / 1000) << "." << ((driver_ver % 100) / 10) << "\n";
    ofs << "# cuda_runtime_version=" << (runtime_ver / 1000) << "." << ((runtime_ver % 100) / 10)
        << "\n";
#ifdef __CUDACC_VER_MAJOR__
    ofs << "# nvcc_version=" << __CUDACC_VER_MAJOR__ << "." << __CUDACC_VER_MINOR__ << "\n";
#else
    ofs << "# nvcc_version=unknown\n";
#endif
    ofs << "# date_utc=" << current_iso_date() << "\n";

    ofs << "kernel,variant,schedule_id,N,time_ms_median,gflops,pct_of_cublas,max_abs_error\n";
    ofs << std::fixed;
    for (const auto& r : rows) {
        ofs << r.kernel << "," << r.variant << "," << r.schedule_id << "," << r.N << ","
            << std::setprecision(4) << r.time_ms_median << "," << std::setprecision(2) << r.gflops
            << "," << std::setprecision(2) << r.pct_of_cublas << "," << std::scientific
            << std::setprecision(3) << r.max_abs_error << std::fixed << "\n";
    }
}

std::vector<int> parse_sizes_csv(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(std::stoi(item));
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::string csv_path;
    bool sanitizer_only = false;
    std::vector<int> sizes = {512, 1024, 2048, 4096, 8192};

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--csv" && i + 1 < argc) {
            csv_path = argv[++i];
        } else if (arg == "--sanitizer-only") {
            sanitizer_only = true;
        } else if (arg == "--sizes" && i + 1 < argc) {
            sizes = parse_sizes_csv(argv[++i]);
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: " << argv[0]
                      << " [--csv <output.csv>] [--sizes 512,1024,...] [--sanitizer-only]\n";
            return 0;
        }
    }

    if (!validate_small_cpu_cases()) {
        std::cerr << "ERROR: CPU reference validation failed! Aborting benchmark.\n";
        return 1;
    }

    if (sanitizer_only) {
        std::cout << "All small CPU-reference validation cases passed.\n";
        return 0;
    }

    cublasHandle_t handle;
    cublasCreate(&handle);

    const float alpha = 1.0f;
    const float beta = 0.0f;

    std::vector<CsvRow> rows;
    bool all_valid = true;

    std::printf("\n%6s %24s %10s %10s %9s %11s %6s\n", "N", "kernel", "med_ms", "GFLOP/s",
                "%cuBLAS", "max_err", "valid");

    for (int N : sizes) {
        const size_t count = static_cast<size_t>(N) * N;
        const size_t bytes = count * sizeof(float);
        const int runs = (N >= 2048) ? 5 : 11;
        const double flops = 2.0 * static_cast<double>(N) * N * N;

        std::vector<float> h_A(count), h_B(count), h_ref(count), h_got(count);
        fill_random(h_A, 100);
        fill_random(h_B, 200);

        float *d_A = nullptr, *d_B = nullptr, *d_ref = nullptr, *d_C = nullptr;
        CUDA_CHECK(cudaMalloc(&d_A, bytes));
        CUDA_CHECK(cudaMalloc(&d_B, bytes));
        CUDA_CHECK(cudaMalloc(&d_ref, bytes));
        CUDA_CHECK(cudaMalloc(&d_C, bytes));

        CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

        // 1. cuBLAS reference (row-major C = A * B via col-major C^T = B^T * A^T)
        auto run_cublas = [&]() {
            cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, N, N, &alpha, d_B, N, d_A, N, &beta,
                        d_ref, N);
        };
        double ms_cublas = timeMS(run_cublas, runs);
        double gf_cublas = flops / (ms_cublas * 1e6);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, bytes, cudaMemcpyDeviceToHost));

        rows.push_back({"cublas", "vendor", "none", N, ms_cublas, gf_cublas, 100.0, 0.0});
        std::printf("%6d %24s %10.3f %10.1f %8.1f%% %11.3e %6s\n", N, "cublas", ms_cublas,
                    gf_cublas, 100.0, 0.0, "PASS");

        auto bench_variant = [&](const std::string& name, const std::string& variant,
                                 const std::string& schedule_id, auto launcher) {
            CUDA_CHECK(cudaMemset(d_C, 0, bytes));
            double ms = timeMS(launcher, runs);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_C, bytes, cudaMemcpyDeviceToHost));
            auto val = mkc::bench::validate_outputs(h_got.data(), h_ref.data(), count);
            double gf = flops / (ms * 1e6);
            double pct = 100.0 * gf / gf_cublas;

            std::printf("%6d %24s %10.3f %10.1f %8.1f%% %11.3e %6s\n", N, name.c_str(), ms, gf,
                        pct, val.max_abs_error, val.ok ? "PASS" : "FAIL");
            if (!val.ok) {
                all_valid = false;
                return;  // Reject failing kernel per NFR-01
            }
            rows.push_back({name, variant, schedule_id, N, ms, gf, pct, val.max_abs_error});
        };

        // 2. Hand-written baselines
        dim3 block_naive(32, 32);
        dim3 grid_naive((N + 31) / 32, (N + 31) / 32);
        bench_variant("hand_naive", "handwritten", "none", [&]() {
            matmul_naive<<<grid_naive, block_naive>>>(N, N, N, alpha, d_A, d_B, beta, d_C);
        });

        constexpr int BM3 = 128, BN3 = 128, BK3 = 16, WM3 = 64, WN3 = 64, WNITER3 = 4, TM3 = 8,
                      TN3 = 4;
        constexpr int NT3 = (BM3 / WM3) * (BN3 / WN3) * 32;
        dim3 block_warp(NT3);
        dim3 grid_warp((N + BN3 - 1) / BN3, (N + BM3 - 1) / BM3);
        bench_variant("hand_warptiling", "handwritten", "none", [&]() {
            matmul_warp<BM3, BN3, BK3, WM3, WN3, WNITER3, TM3, TN3, NT3>
                <<<grid_warp, block_warp>>>(N, N, N, alpha, d_A, d_B, beta, d_C);
        });

        // 3. Compiler-generated per-pass progression (Naive -> Core passes)
        bench_variant("mkc_naive_gen", "generated", "naive", [&]() {
            launch_matmul_naive_gen(N, N, N, d_A, d_B, d_C);
        });

        if (N % 128 == 0) {
            bench_variant("mkc_core_thread_mapped", "generated", kCoreScheduleId, [&]() {
                launch_matmul_core_thread_mapped(N, N, N, d_A, d_B, d_C);
            });
            bench_variant("mkc_core_smem", "generated", kCoreScheduleId, [&]() {
                launch_matmul_core_smem(N, N, N, d_A, d_B, d_C);
            });
            bench_variant("mkc_core_reg_blocked", "generated", kCoreScheduleId, [&]() {
                launch_matmul_core_reg_blocked(N, N, N, d_A, d_B, d_C);
            });
            bench_variant("mkc_core_unrolled", "generated", kCoreScheduleId, [&]() {
                launch_matmul_core_unrolled(N, N, N, d_A, d_B, d_C);
            });
            bench_variant("mkc_full_vec4", "generated", kVec4ScheduleId, [&]() {
                launch_matmul_full_vec4(N, N, N, d_A, d_B, d_C);
            });
            if (N <= 1024) {
                bench_variant("mkc_autotuned", "generated", kSmallVec4ScheduleId, [&]() {
                    launch_matmul_full_small_vec4(N, N, N, d_A, d_B, d_C);
                });
            } else {
                bench_variant("mkc_autotuned", "generated", kVec4ScheduleId, [&]() {
                    launch_matmul_full_vec4(N, N, N, d_A, d_B, d_C);
                });
            }
        }

        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_ref));
        CUDA_CHECK(cudaFree(d_C));
    }

    cublasDestroy(handle);

    if (!csv_path.empty()) {
        write_csv(csv_path, rows);
        std::cout << "\nWrote benchmark CSV to " << csv_path << "\n";
    }

    return all_valid ? 0 : 1;
}
