#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "bench/cpu_ref.hpp"
#include "compiler/backend/cuda_codegen.hpp"
#include "compiler/ir/ir.hpp"
#include "compiler/passes/pass_manager.hpp"
#include "compiler/passes/reg_blocking.hpp"
#include "compiler/passes/smem_staging.hpp"
#include "compiler/passes/thread_mapping.hpp"
#include "compiler/passes/tiling.hpp"
#include "tests/test_utils.hpp"

using namespace mkc::ir;
using namespace mkc::passes;

TEST(RegBlockingPassTest, MatchesGoldenIRAndEmitsRegisterTileCuda) {
    Schedule sched{128, 128, 8, 8, 8, 8, 4};
    PassManager pm;
    pm.add_pass(std::make_unique<TilingPass>());
    pm.add_pass(std::make_unique<ThreadMappingPass>());
    pm.add_pass(std::make_unique<SmemStagingPass>());
    pm.add_pass(std::make_unique<RegBlockingPass>());

    KernelIR kernel = build_naive_matmul_ir(1024, 1024, 1024, "matmul_gen");
    PassRunResult res = pm.run(kernel, sched);
    ASSERT_TRUE(res.ok) << res.error;
    ASSERT_EQ(res.dumps.size(), 5u);
    EXPECT_EQ(res.dumps[4].filename, "04_reg_blocking.ir");

    mkc::test::expect_matches_golden_ir(res.dumps[4].ir_text, "04_reg_blocking.ir");

    std::string cuda = mkc::backend::emit_cuda(kernel);
    EXPECT_NE(cuda.find("float C_reg[8][8] = {0.0f};"), std::string::npos);
    EXPECT_NE(cuda.find("float A_reg[8];"), std::string::npos);
    EXPECT_NE(cuda.find("float B_reg[8];"), std::string::npos);
    EXPECT_NE(cuda.find("C_reg[tm][tn] += A_reg[tm] * B_reg[tn];"), std::string::npos);
    EXPECT_NE(cuda.find("= C_reg[tm][tn];"), std::string::npos);
}

TEST(RegBlockingPassTest, NumericallyMatchesCpuReferenceWithSmemAndWithoutSmem) {
    const int M = 32;
    const int N = 48;
    const int K = 24;
    Schedule sched{16, 16, 8, 4, 4, 1, 1};

    std::vector<float> A(M * K), B(K * N), C_ref(M * N, 0.0f);
    for (int i = 0; i < M * K; ++i) {
        A[i] = static_cast<float>((i % 11) - 5) * 0.25f;
    }
    for (int i = 0; i < K * N; ++i) {
        B[i] = static_cast<float>((i % 7) - 3) * 0.5f;
    }
    mkc::bench::cpu_matmul_ref(M, N, K, A.data(), B.data(), C_ref.data());

    // 1. Full pipeline through smem_staging + reg_blocking
    {
        PassManager pm;
        pm.add_pass(std::make_unique<TilingPass>());
        pm.add_pass(std::make_unique<ThreadMappingPass>());
        pm.add_pass(std::make_unique<SmemStagingPass>());
        pm.add_pass(std::make_unique<RegBlockingPass>());

        KernelIR kernel = build_naive_matmul_ir(M, N, K, "matmul_reg_smem");
        PassRunResult res = pm.run(kernel, sched);
        ASSERT_TRUE(res.ok) << res.error;

        std::vector<float> C_got(M * N, 999.0f);
        mkc::test::eval_gemm_ir(kernel, M, N, K, A.data(), B.data(), C_got.data());
        auto val = mkc::bench::validate_outputs(C_got.data(), C_ref.data(), C_ref.size());
        EXPECT_TRUE(val.ok) << "max_abs_error=" << val.max_abs_error;
    }

    // 2. Composable without smem_staging (directly after thread_mapping)
    {
        PassManager pm;
        pm.add_pass(std::make_unique<TilingPass>());
        pm.add_pass(std::make_unique<ThreadMappingPass>());
        pm.add_pass(std::make_unique<RegBlockingPass>());

        KernelIR kernel = build_naive_matmul_ir(M, N, K, "matmul_reg_only");
        PassRunResult res = pm.run(kernel, sched);
        ASSERT_TRUE(res.ok) << res.error;

        std::vector<float> C_got(M * N, -42.0f);
        mkc::test::eval_gemm_ir(kernel, M, N, K, A.data(), B.data(), C_got.data());
        auto val = mkc::bench::validate_outputs(C_got.data(), C_ref.data(), C_ref.size());
        EXPECT_TRUE(val.ok) << "max_abs_error=" << val.max_abs_error;
    }
}
