#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "bench/cpu_ref.hpp"
#include "compiler/backend/cuda_codegen.hpp"
#include "compiler/ir/ir.hpp"
#include "compiler/passes/pass_manager.hpp"
#include "compiler/passes/smem_staging.hpp"
#include "compiler/passes/thread_mapping.hpp"
#include "compiler/passes/tiling.hpp"
#include "tests/test_utils.hpp"

using namespace mkc::ir;
using namespace mkc::passes;

TEST(SmemStagingPassTest, MatchesGoldenIRAndEmitsSharedMemoryAndSyncs) {
    Schedule sched{128, 128, 8, 8, 8, 8, 4};
    PassManager pm;
    pm.add_pass(std::make_unique<TilingPass>());
    pm.add_pass(std::make_unique<ThreadMappingPass>());
    pm.add_pass(std::make_unique<SmemStagingPass>());

    KernelIR kernel = build_naive_matmul_ir(1024, 1024, 1024, "matmul_gen");
    PassRunResult res = pm.run(kernel, sched);
    ASSERT_TRUE(res.ok) << res.error;
    ASSERT_EQ(res.dumps.size(), 4u);
    EXPECT_EQ(res.dumps[3].filename, "03_smem_staging.ir");

    mkc::test::expect_matches_golden_ir(res.dumps[3].ir_text, "03_smem_staging.ir");

    std::string cuda = mkc::backend::emit_cuda(kernel);
    EXPECT_NE(cuda.find("__shared__ float As[128][8];"), std::string::npos);
    EXPECT_NE(cuda.find("__shared__ float Bs[8][128];"), std::string::npos);

    // Count __syncthreads() occurrences: must have 2 barriers (after load and after compute).
    size_t sync_count = 0;
    size_t pos = 0;
    while ((pos = cuda.find("__syncthreads();", pos)) != std::string::npos) {
        ++sync_count;
        pos += 16;
    }
    EXPECT_EQ(sync_count, 2u);
}

TEST(SmemStagingPassTest, NumericallyMatchesCpuReferenceOnRectangularMatmul) {
    const int M = 32;
    const int N = 48;
    const int K = 24;
    Schedule sched{16, 16, 8, 4, 4, 1, 1};

    PassManager pm;
    pm.add_pass(std::make_unique<TilingPass>());
    pm.add_pass(std::make_unique<ThreadMappingPass>());
    pm.add_pass(std::make_unique<SmemStagingPass>());

    KernelIR kernel = build_naive_matmul_ir(M, N, K, "matmul_smem");
    PassRunResult res = pm.run(kernel, sched);
    ASSERT_TRUE(res.ok) << res.error;

    std::vector<float> A(M * K), B(K * N), C_ref(M * N, 0.0f), C_got(M * N, -7.0f);
    for (int i = 0; i < M * K; ++i) {
        A[i] = static_cast<float>((i % 13) - 6) * 0.25f;
    }
    for (int i = 0; i < K * N; ++i) {
        B[i] = static_cast<float>((i % 9) - 4) * 0.5f;
    }

    mkc::bench::cpu_matmul_ref(M, N, K, A.data(), B.data(), C_ref.data());
    mkc::test::eval_gemm_ir(kernel, M, N, K, A.data(), B.data(), C_got.data());

    auto val = mkc::bench::validate_outputs(C_got.data(), C_ref.data(), C_ref.size());
    EXPECT_TRUE(val.ok) << "max_abs_error=" << val.max_abs_error;
}

TEST(SmemStagingPassTest, HandlesMoreThreadsThanTileElementsWithoutOOB) {
    // 16x16 = 256 threads loading 16x4 = 64 elements of As and 4x16 = 64 elements of Bs.
    const int M = 16;
    const int N = 16;
    const int K = 12;
    Schedule sched{16, 16, 4, 1, 1, 1, 1};

    PassManager pm;
    pm.add_pass(std::make_unique<TilingPass>());
    pm.add_pass(std::make_unique<ThreadMappingPass>());
    pm.add_pass(std::make_unique<SmemStagingPass>());

    KernelIR kernel = build_naive_matmul_ir(M, N, K, "matmul_smem_wide");
    PassRunResult res = pm.run(kernel, sched);
    ASSERT_TRUE(res.ok) << res.error;

    std::vector<float> A(M * K), B(K * N), C_ref(M * N, 0.0f), C_got(M * N, 0.0f);
    for (int i = 0; i < M * K; ++i) {
        A[i] = static_cast<float>((i % 5) - 2) * 0.5f;
    }
    for (int i = 0; i < K * N; ++i) {
        B[i] = static_cast<float>((i % 7) - 3) * 0.25f;
    }

    mkc::bench::cpu_matmul_ref(M, N, K, A.data(), B.data(), C_ref.data());
    mkc::test::eval_gemm_ir(kernel, M, N, K, A.data(), B.data(), C_got.data());

    auto val = mkc::bench::validate_outputs(C_got.data(), C_ref.data(), C_ref.size());
    EXPECT_TRUE(val.ok) << "max_abs_error=" << val.max_abs_error;
}
