#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "bench/cpu_ref.hpp"
#include "compiler/backend/cuda_codegen.hpp"
#include "compiler/frontend/builder.hpp"
#include "compiler/passes/fusion.hpp"
#include "compiler/passes/pass_manager.hpp"
#include "compiler/passes/reg_blocking.hpp"
#include "compiler/passes/smem_staging.hpp"
#include "compiler/passes/thread_mapping.hpp"
#include "compiler/passes/tiling.hpp"
#include "compiler/passes/unrolling.hpp"
#include "compiler/passes/vectorize.hpp"
#include "tests/test_utils.hpp"

namespace {

using mkc::frontend::Buffer;
using mkc::frontend::compile;
using mkc::frontend::CompileOptions;
using mkc::frontend::matmul;
using mkc::passes::EpilogueFusionPass;
using mkc::passes::EpilogueKind;
using mkc::passes::Schedule;

TEST(FusionPassTest, BiasReluMatchesGoldenIRAndComposesWithFloat4Cuda) {
    auto C = matmul(Buffer("A", {"M", "K"}), Buffer("B", {"K", "N"}));
    Schedule sched{128, 128, 8, 8, 8, 8, 4};

    CompileOptions opts;
    opts.kernel_name = "matmul_gen";
    opts.epilogue = EpilogueKind::BiasRelu;

    auto compiled = compile(C, sched, opts);
    mkc::test::expect_matches_golden_ir(compiled.ir_text, "07_fusion_bias_relu.ir");

    // Verify deterministic CUDA emission includes bias input, fmaxf ReLU, and float4 C stores.
    EXPECT_NE(compiled.cuda_source.find("const float* bias"), std::string::npos);
    EXPECT_NE(compiled.cuda_source.find("fmaxf(C_reg[tm][tn] + bias[bj * 128 + tx * 8 + tn], 0.0f)"),
              std::string::npos);
    EXPECT_NE(compiled.cuda_source.find("make_float4(C_reg[tm][tn]"), std::string::npos);
}

TEST(FusionPassTest, NumericallyMatchesCpuReferenceForBiasReluVariants) {
    const int M = 32;
    const int N = 48;
    const int K = 24;
    Schedule sched{16, 16, 8, 4, 4, 4, 4};

    std::vector<float> A(static_cast<size_t>(M) * K);
    std::vector<float> B(static_cast<size_t>(K) * N);
    std::vector<float> bias(static_cast<size_t>(N));

    // Signed values so ReLU genuinely clips negative outputs to 0.
    for (size_t i = 0; i < A.size(); ++i) {
        A[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.25f;
    }
    for (size_t i = 0; i < B.size(); ++i) {
        B[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.25f;
    }
    for (size_t j = 0; j < bias.size(); ++j) {
        bias[j] = static_cast<float>(static_cast<int>(j % 7) - 3) * 0.5f;
    }

    auto C_expr = matmul(Buffer("A", {M, K}), Buffer("B", {K, N}));

    struct Case {
        EpilogueKind kind;
        bool use_bias;
        bool use_relu;
    };
    const std::vector<Case> cases = {
        {EpilogueKind::BiasAdd, true, false},
        {EpilogueKind::Relu, false, true},
        {EpilogueKind::BiasRelu, true, true},
    };

    for (const auto& tc : cases) {
        CompileOptions opts;
        opts.kernel_name = std::string("matmul_") + mkc::passes::to_string(tc.kind);
        opts.epilogue = tc.kind;
        auto compiled = compile(C_expr, sched, opts);

        std::vector<float> C_ref(static_cast<size_t>(M) * N, 0.0f);
        std::vector<float> C_got(static_cast<size_t>(M) * N, -99.0f);

        mkc::bench::cpu_matmul_epilogue_ref(M, N, K, A.data(), B.data(),
                                            tc.use_bias ? bias.data() : nullptr, tc.use_relu,
                                            C_ref.data());
        mkc::test::eval_gemm_ir(compiled.ir, M, N, K, A.data(), B.data(), C_got.data(),
                                tc.use_bias ? bias.data() : nullptr);

        auto val = mkc::bench::validate_outputs(C_got.data(), C_ref.data(), C_ref.size());
        EXPECT_TRUE(val.ok) << "kind=" << mkc::passes::to_string(tc.kind)
                            << " max_abs_error=" << val.max_abs_error;

        if (tc.use_relu) {
            for (float v : C_got) {
                EXPECT_GE(v, 0.0f);
            }
        }
    }
}

TEST(FusionPassTest, RejectsNonRegisterBlockedIRAndParsesKindStrings) {
    EXPECT_EQ(mkc::passes::parse_epilogue_kind("none"), EpilogueKind::None);
    EXPECT_EQ(mkc::passes::parse_epilogue_kind("bias"), EpilogueKind::BiasAdd);
    EXPECT_EQ(mkc::passes::parse_epilogue_kind("relu"), EpilogueKind::Relu);
    EXPECT_EQ(mkc::passes::parse_epilogue_kind("bias_relu"), EpilogueKind::BiasRelu);
    EXPECT_THROW(mkc::passes::parse_epilogue_kind("gelu"), std::runtime_error);

    mkc::passes::PassManager pm;
    pm.add_pass(std::make_unique<mkc::passes::TilingPass>());
    pm.add_pass(std::make_unique<mkc::passes::ThreadMappingPass>());
    pm.add_pass(std::make_unique<EpilogueFusionPass>(EpilogueKind::BiasRelu));

    auto kernel = mkc::ir::build_naive_matmul_ir(32, 32, 8, "no_reg");
    auto res = pm.run(kernel, Schedule{16, 16, 8, 4, 4, 4, 1});
    EXPECT_FALSE(res.ok);
}

}  // namespace
