#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "bench/cpu_ref.hpp"
#include "compiler/ir/ir.hpp"
#include "compiler/ir/printer.hpp"
#include "compiler/passes/pass_manager.hpp"
#include "compiler/passes/tiling.hpp"
#include "tests/test_utils.hpp"

using namespace mkc::ir;
using namespace mkc::passes;

TEST(TilingPassTest, MatchesGoldenIRAndIsDeterministic) {
    Schedule sched{128, 128, 8, 8, 8, 8, 4};
    PassManager pm;
    pm.add_pass(std::make_unique<TilingPass>());

    KernelIR k1 = build_naive_matmul_ir(1024, 1024, 1024, "matmul_gen");
    PassRunResult r1 = pm.run(k1, sched);
    ASSERT_TRUE(r1.ok) << r1.error;
    ASSERT_EQ(r1.dumps.size(), 2u);
    EXPECT_EQ(r1.dumps[1].filename, "01_tiling.ir");

    mkc::test::expect_matches_golden_ir(r1.dumps[1].ir_text, "01_tiling.ir");

    KernelIR k2 = build_naive_matmul_ir(1024, 1024, 1024, "matmul_gen");
    PassRunResult r2 = pm.run(k2, sched);
    ASSERT_TRUE(r2.ok) << r2.error;
    EXPECT_EQ(r1.dumps[1].ir_text, r2.dumps[1].ir_text);
}

TEST(TilingPassTest, NumericallyMatchesCpuReferenceOnRectangularMatmul) {
    const int M = 32;
    const int N = 48;
    const int K = 24;
    Schedule sched{16, 16, 8, 4, 4, 1, 1};

    PassManager pm;
    pm.add_pass(std::make_unique<TilingPass>());

    KernelIR kernel = build_naive_matmul_ir(M, N, K, "matmul_tiled");
    PassRunResult res = pm.run(kernel, sched);
    ASSERT_TRUE(res.ok) << res.error;

    std::vector<float> A(M * K), B(K * N), C_ref(M * N, 0.0f), C_got(M * N, 0.0f);
    for (int i = 0; i < M * K; ++i) {
        A[i] = static_cast<float>((i % 11) - 5) * 0.25f;
    }
    for (int i = 0; i < K * N; ++i) {
        B[i] = static_cast<float>((i % 7) - 3) * 0.5f;
    }

    mkc::bench::cpu_matmul_ref(M, N, K, A.data(), B.data(), C_ref.data());
    mkc::test::eval_gemm_ir(kernel, M, N, K, A.data(), B.data(), C_got.data());

    auto val = mkc::bench::validate_outputs(C_got.data(), C_ref.data(), C_ref.size());
    EXPECT_TRUE(val.ok) << "max_abs_error=" << val.max_abs_error;
}

TEST(TilingPassTest, RejectsMalformedLoopNest) {
    Schedule sched{16, 16, 8, 4, 4, 1, 1};
    PassManager pm;
    pm.add_pass(std::make_unique<TilingPass>());

    KernelIR bad = build_naive_matmul_ir(32, 32, 16, "bad_ir");
    // Only a 1-level loop instead of (i, j, k)
    bad.root = make_for("i", make_int(0), make_var("M"),
                        make_store("C", {make_var("i"), make_int(0)}, make_float(0.0f)));

    PassRunResult res = pm.run(bad, sched);
    EXPECT_FALSE(res.ok);
    EXPECT_NE(res.error.find("TilingPass expects a nested j-loop"), std::string::npos);
}
