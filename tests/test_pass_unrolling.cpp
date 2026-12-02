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
#include "compiler/passes/unrolling.hpp"
#include "tests/test_utils.hpp"

using namespace mkc::ir;
using namespace mkc::passes;

namespace {

PassManager make_core_pipeline() {
    PassManager pm;
    pm.add_pass(std::make_unique<TilingPass>());
    pm.add_pass(std::make_unique<ThreadMappingPass>());
    pm.add_pass(std::make_unique<SmemStagingPass>());
    pm.add_pass(std::make_unique<RegBlockingPass>());
    pm.add_pass(std::make_unique<UnrollingPass>());
    return pm;
}

}  // namespace

TEST(UnrollingPassTest, MatchesGoldenIRAndEmitsPragmaUnrollInCuda) {
    Schedule sched{128, 128, 8, 8, 8, 8, 4};
    PassManager pm = make_core_pipeline();

    KernelIR kernel = build_naive_matmul_ir(1024, 1024, 1024, "matmul_gen");
    PassRunResult res = pm.run(kernel, sched);
    ASSERT_TRUE(res.ok) << res.error;
    ASSERT_EQ(res.dumps.size(), 6u);
    EXPECT_EQ(res.dumps[5].filename, "05_unrolling.ir");

    mkc::test::expect_matches_golden_ir(res.dumps[5].ir_text, "05_unrolling.ir");

    std::string cuda = mkc::backend::emit_cuda(kernel);
    EXPECT_NE(cuda.find("#pragma unroll 8\n    for (int ki = 0; ki < 8; ++ki)"),
              std::string::npos);

    // Determinism check (NFR-07)
    std::string cuda2 = mkc::backend::emit_cuda(kernel);
    EXPECT_EQ(cuda, cuda2);
}

TEST(UnrollingPassTest, UnrollOneIsANoOp) {
    Schedule sched{128, 128, 8, 8, 8, 1, 1};
    PassManager pm = make_core_pipeline();

    KernelIR kernel = build_naive_matmul_ir(1024, 1024, 1024, "matmul_gen");
    PassRunResult res = pm.run(kernel, sched);
    ASSERT_TRUE(res.ok) << res.error;
    // Output of unrolling with unroll_k=1 must equal output of reg_blocking.
    EXPECT_EQ(res.dumps[5].ir_text, res.dumps[4].ir_text);
}

TEST(UnrollingPassTest, FullCorePipelineNumericallyMatchesCpuReference) {
    const int M = 32;
    const int N = 48;
    const int K = 24;
    Schedule sched{16, 16, 8, 4, 4, 4, 1};

    PassManager pm = make_core_pipeline();
    KernelIR kernel = build_naive_matmul_ir(M, N, K, "matmul_core");
    PassRunResult res = pm.run(kernel, sched);
    ASSERT_TRUE(res.ok) << res.error;

    std::vector<float> A(M * K), B(K * N), C_ref(M * N, 0.0f), C_got(M * N, 1.0f);
    for (int i = 0; i < M * K; ++i) {
        A[i] = static_cast<float>((i % 13) - 6) * 0.25f;
    }
    for (int i = 0; i < K * N; ++i) {
        B[i] = static_cast<float>((i % 11) - 5) * 0.5f;
    }

    mkc::bench::cpu_matmul_ref(M, N, K, A.data(), B.data(), C_ref.data());
    mkc::test::eval_gemm_ir(kernel, M, N, K, A.data(), B.data(), C_got.data());

    auto val = mkc::bench::validate_outputs(C_got.data(), C_ref.data(), C_ref.size());
    EXPECT_TRUE(val.ok) << "max_abs_error=" << val.max_abs_error;
}
