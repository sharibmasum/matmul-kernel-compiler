#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "bench/cpu_ref.hpp"
#include "compiler/frontend/builder.hpp"
#include "tests/test_utils.hpp"

namespace {

using mkc::frontend::Buffer;
using mkc::frontend::compile;
using mkc::frontend::compile_naive;
using mkc::frontend::CompileOptions;
using mkc::frontend::matmul;

TEST(FrontendBuilderTest, SymbolicMatmulCompilesToGoldenCoreAndVectorizedIR) {
    auto A = Buffer("A", {"M", "K"});
    auto B = Buffer("B", {"K", "N"});
    auto C = matmul(A, B);

    mkc::passes::Schedule core_sched{128, 128, 8, 8, 8, 8, 1};
    auto compiled_core = compile(C, core_sched);
    mkc::test::expect_matches_golden_ir(compiled_core.ir_text, "05_unrolling.ir");
    EXPECT_NE(compiled_core.cuda_source.find("__global__ void matmul_gen("), std::string::npos);
    EXPECT_EQ(compiled_core.pass_dumps.size(), 7u);  // 00_initial + 6 passes

    mkc::passes::Schedule vec_sched{128, 128, 8, 8, 8, 8, 4};
    auto compiled_vec = compile(C, vec_sched);
    mkc::test::expect_matches_golden_ir(compiled_vec.ir_text, "06_vectorize.ir");
    EXPECT_NE(compiled_vec.cuda_source.find("reinterpret_cast<const float4*>"), std::string::npos);
}

TEST(FrontendBuilderTest, ConcreteDimsEnforceLegalityAndEvaluateNumerically) {
    const int M = 32;
    const int N = 48;
    const int K = 24;

    auto A = Buffer("A", {M, K});
    auto B = Buffer("B", {K, N});
    auto C = matmul(A, B);

    // Legal schedule dividing 32x48x24
    mkc::passes::Schedule legal{16, 16, 8, 4, 4, 4, 4};
    CompileOptions opts;
    opts.kernel_name = "matmul_builder_num";
    auto compiled = compile(C, legal, opts);
    EXPECT_EQ(compiled.ir.problem_m, M);
    EXPECT_EQ(compiled.ir.problem_n, N);
    EXPECT_EQ(compiled.ir.problem_k, K);

    std::vector<float> h_A(static_cast<size_t>(M) * K);
    std::vector<float> h_B(static_cast<size_t>(K) * N);
    std::vector<float> h_ref(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> h_got(static_cast<size_t>(M) * N, -1.0f);
    for (size_t i = 0; i < h_A.size(); ++i) {
        h_A[i] = static_cast<float>((i * 5 + 1) % 13) * 0.25f - 1.0f;
    }
    for (size_t i = 0; i < h_B.size(); ++i) {
        h_B[i] = static_cast<float>((i * 7 + 2) % 17) * 0.25f - 1.5f;
    }

    mkc::bench::cpu_matmul_ref(M, N, K, h_A.data(), h_B.data(), h_ref.data());
    mkc::test::eval_gemm_ir(compiled.ir, M, N, K, h_A.data(), h_B.data(), h_got.data());

    auto val = mkc::bench::validate_outputs(h_got.data(), h_ref.data(), h_ref.size());
    EXPECT_TRUE(val.ok) << "max_abs_error=" << val.max_abs_error;

    // Non-divisible concrete problem dim rejected by legality gate
    mkc::passes::Schedule bad_tile{64, 64, 8, 4, 4, 4, 1};
    EXPECT_THROW(compile(C, bad_tile, opts), std::runtime_error);
}

TEST(FrontendBuilderTest, CompileNaiveAndStopAfterWork) {
    auto A = Buffer("A", {"M", "K"});
    auto B = Buffer("B", {"K", "N"});
    auto C = matmul(A, B);

    auto naive = compile_naive(C, "naive_from_builder");
    EXPECT_NE(naive.cuda_source.find("__global__ void naive_from_builder("), std::string::npos);

    CompileOptions opts;
    opts.stop_after = "smem_staging";
    mkc::passes::Schedule sched{128, 128, 8, 8, 8, 8, 1};
    auto partial = compile(C, sched, opts);
    mkc::test::expect_matches_golden_ir(partial.ir_text, "03_smem_staging.ir");
}

TEST(FrontendBuilderTest, RejectsInvalidShapesDtypesAndNames) {
    EXPECT_THROW(Buffer("", {16, 16}), std::invalid_argument);
    EXPECT_THROW(Buffer("A", {}), std::invalid_argument);
    EXPECT_THROW(Buffer("A", {0, 16}), std::invalid_argument);
    EXPECT_THROW(Buffer("A", {-4, 16}), std::invalid_argument);

    auto vec1d = Buffer("V", {16});
    auto mat2d = Buffer("B", {16, 16});
    EXPECT_THROW(matmul(vec1d, mat2d), std::invalid_argument);

    auto A1 = Buffer("A", {32, 16});
    auto B1 = Buffer("B", {24, 32});
    EXPECT_THROW(matmul(A1, B1), std::invalid_argument);

    auto As = Buffer("A", {"M", "K1"});
    auto Bs = Buffer("B", {"K2", "N"});
    EXPECT_THROW(matmul(As, Bs), std::invalid_argument);

    auto same_a = Buffer("A", {16, 16});
    EXPECT_THROW(matmul(same_a, same_a), std::invalid_argument);
    EXPECT_THROW(matmul(Buffer("A", {16, 16}), Buffer("B", {16, 16}), "A"), std::invalid_argument);

    auto bad_dt = Buffer("A", {16, 16}, mkc::ir::DataType::FP32x4);
    EXPECT_THROW(matmul(bad_dt, mat2d), std::invalid_argument);
}

}  // namespace
