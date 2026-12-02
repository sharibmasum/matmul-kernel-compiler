#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "bench/cpu_ref.hpp"
#include "compiler/backend/cuda_codegen.hpp"
#include "compiler/ir/ir.hpp"
#include "compiler/ir/printer.hpp"
#include "compiler/ir/verifier.hpp"
#include "compiler/passes/pass_manager.hpp"
#include "compiler/passes/reg_blocking.hpp"
#include "compiler/passes/smem_staging.hpp"
#include "compiler/passes/thread_mapping.hpp"
#include "compiler/passes/tiling.hpp"
#include "compiler/passes/unrolling.hpp"
#include "compiler/passes/vectorize.hpp"
#include "tests/test_utils.hpp"

namespace {

mkc::passes::PassManager make_full_vec_pipeline() {
    mkc::passes::PassManager pm;
    pm.add_pass(std::make_unique<mkc::passes::TilingPass>());
    pm.add_pass(std::make_unique<mkc::passes::ThreadMappingPass>());
    pm.add_pass(std::make_unique<mkc::passes::SmemStagingPass>());
    pm.add_pass(std::make_unique<mkc::passes::RegBlockingPass>());
    pm.add_pass(std::make_unique<mkc::passes::UnrollingPass>());
    pm.add_pass(std::make_unique<mkc::passes::VectorizePass>());
    return pm;
}

TEST(VectorizePassTest, MatchesGoldenIRAndEmitsFloat4Cuda) {
    mkc::passes::Schedule sched;
    sched.tile_m = 128;
    sched.tile_n = 128;
    sched.tile_k = 8;
    sched.thread_m = 8;
    sched.thread_n = 8;
    sched.unroll_k = 8;
    sched.vector_width = 4;

    auto pm = make_full_vec_pipeline();
    auto k1 = mkc::ir::build_naive_matmul_ir(0, 0, 0, "matmul_gen");
    auto res1 = pm.run(k1, sched);
    ASSERT_TRUE(res1.ok) << res1.error;

    const std::string ir_dump = mkc::ir::dump_ir(k1);
    mkc::test::expect_matches_golden_ir(ir_dump, "06_vectorize.ir");

    // Determinism check
    auto k2 = mkc::ir::build_naive_matmul_ir(0, 0, 0, "matmul_gen");
    auto res2 = pm.run(k2, sched);
    ASSERT_TRUE(res2.ok) << res2.error;
    EXPECT_EQ(mkc::ir::dump_ir(k2), ir_dump);

    const std::string cuda = mkc::backend::emit_cuda(k1);
    EXPECT_EQ(mkc::backend::emit_cuda(k2), cuda);
    EXPECT_NE(cuda.find("alignas(16) __shared__ float As[128][8];"), std::string::npos);
    EXPECT_NE(cuda.find("alignas(16) __shared__ float Bs[8][128];"), std::string::npos);
    EXPECT_NE(cuda.find("reinterpret_cast<float4*>(&As["), std::string::npos);
    EXPECT_NE(cuda.find("reinterpret_cast<const float4*>(&A["), std::string::npos);
    EXPECT_NE(cuda.find("reinterpret_cast<float4*>(&Bs["), std::string::npos);
    EXPECT_NE(cuda.find("reinterpret_cast<const float4*>(&B["), std::string::npos);
    EXPECT_NE(cuda.find("make_float4(C_reg[tm][tn], C_reg[tm][tn + 1], C_reg[tm][tn + 2], C_reg[tm][tn + 3])"),
              std::string::npos);
    EXPECT_NE(cuda.find("#pragma unroll 2"), std::string::npos);
}

TEST(VectorizePassTest, VectorWidthOneIsANoOp) {
    mkc::passes::Schedule sched;
    sched.tile_m = 128;
    sched.tile_n = 128;
    sched.tile_k = 8;
    sched.thread_m = 8;
    sched.thread_n = 8;
    sched.unroll_k = 8;
    sched.vector_width = 1;

    auto pm = make_full_vec_pipeline();
    auto kernel = mkc::ir::build_naive_matmul_ir(0, 0, 0, "matmul_gen");
    auto res = pm.run(kernel, sched);
    ASSERT_TRUE(res.ok) << res.error;

    mkc::test::expect_matches_golden_ir(mkc::ir::dump_ir(kernel), "05_unrolling.ir");
}

TEST(VectorizePassTest, FullVectorizedPipelineNumericallyMatchesCpuRef) {
    // Rectangular GEMM exercising both tile_k=8 (multi-vec row) and tile_k=4 (single-vec row)
    // plus wide-block case where num_threads > as_vecs.
    struct Case {
        int M, N, K;
        mkc::passes::Schedule sched;
    };
    std::vector<Case> cases = {
        {32, 48, 24, {16, 16, 8, 4, 4, 4, 4}},   // 16 threads, tile_k=8, thread_n=4 (vec C store)
        {16, 24, 12, {8, 8, 4, 2, 2, 4, 4}},     // 16 threads > 8 as_vecs, tile_k=4, thread_n=2 (scalar C)
    };

    for (const auto& tc : cases) {
        auto pm = make_full_vec_pipeline();
        auto kernel = mkc::ir::build_naive_matmul_ir(tc.M, tc.N, tc.K, "matmul_vec_test");
        auto res = pm.run(kernel, tc.sched);
        ASSERT_TRUE(res.ok) << res.error;

        std::vector<float> A(static_cast<size_t>(tc.M) * tc.K);
        std::vector<float> B(static_cast<size_t>(tc.K) * tc.N);
        std::vector<float> C_ref(static_cast<size_t>(tc.M) * tc.N, 0.0f);
        std::vector<float> C_got(static_cast<size_t>(tc.M) * tc.N, -1.0f);

        for (size_t i = 0; i < A.size(); ++i) {
            A[i] = static_cast<float>((i * 7 + 3) % 19) * 0.125f - 1.0f;
        }
        for (size_t i = 0; i < B.size(); ++i) {
            B[i] = static_cast<float>((i * 11 + 5) % 23) * 0.125f - 1.25f;
        }

        mkc::bench::cpu_matmul_ref(tc.M, tc.N, tc.K, A.data(), B.data(), C_ref.data());
        mkc::test::eval_gemm_ir(kernel, tc.M, tc.N, tc.K, A.data(), B.data(), C_got.data());

        auto check = mkc::bench::validate_outputs(C_got.data(), C_ref.data(), C_ref.size());
        EXPECT_TRUE(check.ok) << "max_abs_error=" << check.max_abs_error;
    }
}

TEST(VectorizePassTest, RejectsUnstagedIRAndVerifierCatchesMismatchedVectorWidths) {
    mkc::passes::Schedule sched{32, 32, 8, 4, 4, 4, 4};

    // Running VectorizePass without SmemStagingPass should fail cleanly.
    mkc::passes::PassManager pm;
    pm.add_pass(std::make_unique<mkc::passes::TilingPass>());
    pm.add_pass(std::make_unique<mkc::passes::ThreadMappingPass>());
    pm.add_pass(std::make_unique<mkc::passes::VectorizePass>());
    auto kernel = mkc::ir::build_naive_matmul_ir(32, 32, 8, "matmul_unstaged");
    auto res = pm.run(kernel, sched);
    EXPECT_FALSE(res.ok);

    // Verifier rejects mismatched scalar store with vectorized load RHS.
    auto bad = mkc::ir::build_naive_matmul_ir(0, 0, 0, "bad_vec");
    bad.root = mkc::ir::make_store(
        "C", {mkc::ir::make_int(0), mkc::ir::make_int(0)},
        mkc::ir::make_load("A", {mkc::ir::make_int(0), mkc::ir::make_int(0)}, 4), 1);
    auto ver = mkc::ir::verify_ir(bad);
    EXPECT_FALSE(ver.ok);
}

}  // namespace
