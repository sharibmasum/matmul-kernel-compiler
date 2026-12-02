#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "bench/cpu_ref.hpp"
#include "compiler/frontend/builder.hpp"
#include "compiler/frontend/parser.hpp"
#include "tests/test_utils.hpp"

namespace {

using mkc::frontend::compile;
using mkc::frontend::CompileOptions;
using mkc::frontend::load_mkc_file;
using mkc::frontend::parse_mkc_program;
using mkc::frontend::ParseError;

std::string example_mkc_path(const std::string& filename) {
#ifdef MKC_SOURCE_DIR
    return std::string(MKC_SOURCE_DIR) + "/examples/" + filename;
#else
    return "examples/" + filename;
#endif
}

TEST(FrontendParserTest, LoadsExampleMkcFileAndCompilesToGoldenVectorizedIR) {
    auto prog = load_mkc_file(example_mkc_path("gemm_vec4.mkc"));
    EXPECT_EQ(prog.kernel_name, "matmul_gen");
    ASSERT_TRUE(prog.schedule.has_value());
    EXPECT_EQ(prog.schedule->vector_width, 4);

    CompileOptions opts;
    opts.kernel_name = prog.kernel_name;
    auto compiled = compile(prog.expr, *prog.schedule, opts);
    mkc::test::expect_matches_golden_ir(compiled.ir_text, "06_vectorize.ir");
}

TEST(FrontendParserTest, ParsesConcreteDimensionsAndEvaluatesNumerically) {
    const std::string src = R"(
        # Concrete 32x48x24 GEMM with inline schedule
        kernel matmul_small {
          in  A: f32[32, 24]
          in  B: f32[24, 48]
          out C: f32[32, 48]
          C = matmul(A, B)
          schedule {
            tile_m = 16, tile_n = 16, tile_k = 8,
            thread_m = 4, thread_n = 4,
            unroll_k = 4, vector_width = 4
          }
        }
    )";

    auto prog = parse_mkc_program(src);
    EXPECT_EQ(prog.kernel_name, "matmul_small");
    ASSERT_TRUE(prog.schedule.has_value());

    CompileOptions opts;
    opts.kernel_name = prog.kernel_name;
    auto compiled = compile(prog.expr, *prog.schedule, opts);

    const int M = 32, N = 48, K = 24;
    std::vector<float> A(M * K), B(K * N), C_ref(M * N, 0.0f), C_got(M * N, -1.0f);
    for (size_t i = 0; i < A.size(); ++i) {
        A[i] = static_cast<float>((i * 3 + 1) % 11) * 0.25f - 1.0f;
    }
    for (size_t i = 0; i < B.size(); ++i) {
        B[i] = static_cast<float>((i * 5 + 2) % 13) * 0.25f - 1.0f;
    }
    mkc::bench::cpu_matmul_ref(M, N, K, A.data(), B.data(), C_ref.data());
    mkc::test::eval_gemm_ir(compiled.ir, M, N, K, A.data(), B.data(), C_got.data());

    auto val = mkc::bench::validate_outputs(C_got.data(), C_ref.data(), C_ref.size());
    EXPECT_TRUE(val.ok) << "max_abs_error=" << val.max_abs_error;
}

TEST(FrontendParserTest, ParsesAlgorithmOnlyProgramWithoutScheduleBlock) {
    const std::string src = R"(
        kernel alg_only {
          in  A: f32[M, K]
          in  B: f32[K, N]
          out C: f32[M, N]
          C = matmul(A, B)
        }
    )";

    auto prog = parse_mkc_program(src);
    EXPECT_EQ(prog.kernel_name, "alg_only");
    EXPECT_FALSE(prog.schedule.has_value());
}

TEST(FrontendParserTest, ReportsLineAndColumnDiagnosticsOnErrors) {
    // Unknown schedule field on line 7
    const std::string bad_sched =
        "kernel k {\n"
        "  in  A: f32[M, K]\n"
        "  in  B: f32[K, N]\n"
        "  out C: f32[M, N]\n"
        "  C = matmul(A, B)\n"
        "  schedule {\n"
        "    bogus_key = 8\n"
        "  }\n"
        "}\n";
    try {
        (void)parse_mkc_program(bad_sched);
        FAIL() << "Expected ParseError for unknown schedule field";
    } catch (const ParseError& err) {
        EXPECT_EQ(err.line(), 7);
        EXPECT_EQ(err.col(), 5);
        EXPECT_NE(std::string(err.what()).find("7:5:"), std::string::npos);
    }

    // Output shape mismatch
    const std::string bad_shape =
        "kernel k {\n"
        "  in  A: f32[32, 16]\n"
        "  in  B: f32[16, 64]\n"
        "  out C: f32[32, 32]\n"
        "  C = matmul(A, B)\n"
        "}\n";
    EXPECT_THROW((void)parse_mkc_program(bad_shape), ParseError);

    // Undeclared input buffer
    const std::string undeclared =
        "kernel k {\n"
        "  in  A: f32[M, K]\n"
        "  out C: f32[M, N]\n"
        "  C = matmul(A, Z)\n"
        "}\n";
    EXPECT_THROW((void)parse_mkc_program(undeclared), ParseError);
}

}  // namespace
