#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "bench/cpu_ref.hpp"
#include "compiler/backend/cuda_codegen.hpp"
#include "compiler/ir/ir.hpp"
#include "compiler/passes/pass_manager.hpp"
#include "compiler/passes/thread_mapping.hpp"
#include "compiler/passes/tiling.hpp"
#include "tests/test_utils.hpp"

using namespace mkc::ir;
using namespace mkc::passes;

TEST(ThreadMappingPassTest, MatchesGoldenIRPopulatesLaunchConfigAndEmitsCuda) {
    Schedule sched{128, 128, 8, 8, 8, 8, 4};
    PassManager pm;
    pm.add_pass(std::make_unique<TilingPass>());
    pm.add_pass(std::make_unique<ThreadMappingPass>());

    KernelIR kernel = build_naive_matmul_ir(1024, 1024, 1024, "matmul_gen");
    PassRunResult res = pm.run(kernel, sched);
    ASSERT_TRUE(res.ok) << res.error;
    ASSERT_EQ(res.dumps.size(), 3u);
    EXPECT_EQ(res.dumps[2].filename, "02_thread_mapping.ir");

    mkc::test::expect_matches_golden_ir(res.dumps[2].ir_text, "02_thread_mapping.ir");
    ASSERT_TRUE(kernel.launch_config.has_value());

    std::string cuda = mkc::backend::emit_cuda(kernel);
    EXPECT_NE(cuda.find("const int bi = static_cast<int>(blockIdx.y);"), std::string::npos);
    EXPECT_NE(cuda.find("const int bj = static_cast<int>(blockIdx.x);"), std::string::npos);
    EXPECT_NE(cuda.find("const int ty = static_cast<int>(threadIdx.y);"), std::string::npos);
    EXPECT_NE(cuda.find("const int tx = static_cast<int>(threadIdx.x);"), std::string::npos);
    EXPECT_NE(cuda.find("dim3 grid(N / 128, M / 128, 1);"), std::string::npos);
    EXPECT_NE(cuda.find("dim3 block(16, 16, 1);"), std::string::npos);
}

TEST(ThreadMappingPassTest, NumericallyMatchesCpuReferenceAndIsIdempotent) {
    const int M = 32;
    const int N = 48;
    const int K = 24;
    Schedule sched{16, 16, 8, 4, 4, 1, 1};

    PassManager pm;
    pm.add_pass(std::make_unique<TilingPass>());
    pm.add_pass(std::make_unique<ThreadMappingPass>());

    KernelIR kernel = build_naive_matmul_ir(M, N, K, "matmul_mapped");
    PassRunResult res = pm.run(kernel, sched);
    ASSERT_TRUE(res.ok) << res.error;

    std::vector<float> A(M * K), B(K * N), C_ref(M * N, 0.0f);
    // Start C_got with non-zero garbage to verify idempotent zero-initialization.
    std::vector<float> C_got(M * N, 123.45f);
    for (int i = 0; i < M * K; ++i) {
        A[i] = static_cast<float>((i % 9) - 4) * 0.25f;
    }
    for (int i = 0; i < K * N; ++i) {
        B[i] = static_cast<float>((i % 7) - 3) * 0.5f;
    }

    mkc::bench::cpu_matmul_ref(M, N, K, A.data(), B.data(), C_ref.data());
    mkc::test::eval_gemm_ir(kernel, M, N, K, A.data(), B.data(), C_got.data());

    auto val = mkc::bench::validate_outputs(C_got.data(), C_ref.data(), C_ref.size());
    EXPECT_TRUE(val.ok) << "max_abs_error=" << val.max_abs_error;
}

TEST(ThreadMappingPassTest, RejectsUntiledIR) {
    Schedule sched{16, 16, 8, 4, 4, 1, 1};
    PassManager pm;
    pm.add_pass(std::make_unique<ThreadMappingPass>());

    KernelIR untiled = build_naive_matmul_ir(32, 32, 16, "untiled");
    PassRunResult res = pm.run(untiled, sched);
    EXPECT_FALSE(res.ok);
    EXPECT_NE(res.error.find("ThreadMappingPass expects tiled outer loop 'bi'"), std::string::npos);
}
