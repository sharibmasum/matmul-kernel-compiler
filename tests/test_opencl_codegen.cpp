#include <gtest/gtest.h>

#include <string>

#include "compiler/backend/opencl_codegen.hpp"
#include "compiler/frontend/builder.hpp"
#include "compiler/ir/ir.hpp"
#include "compiler/passes/fusion.hpp"
#include "compiler/passes/schedule.hpp"

namespace {

TEST(OpenClCodegenTest, EmitsDeterministicNaiveOpenClKernel) {
    auto kernel = mkc::ir::build_naive_matmul_ir(0, 0, 0, "matmul_naive_cl");
    std::string cl1 = mkc::backend::emit_opencl(kernel);
    std::string cl2 = mkc::backend::emit_opencl(kernel);
    EXPECT_EQ(cl1, cl2);

    EXPECT_NE(cl1.find("__kernel void matmul_naive_cl(int M, int N, int K, "
                       "__global const float* A, __global const float* B, __global float* C)"),
              std::string::npos);
    EXPECT_NE(cl1.find("const int i = (int)get_global_id(1);"), std::string::npos);
    EXPECT_NE(cl1.find("const int j = (int)get_global_id(0);"), std::string::npos);
    EXPECT_NE(cl1.find("C[i * N + j] = 0.0f;"), std::string::npos);
}

TEST(OpenClCodegenTest, LowersSamePostPassVectorizedAndFusedIRWithoutModifyingPasses) {
    auto C = mkc::frontend::matmul(mkc::frontend::Buffer("A", {"M", "K"}),
                                   mkc::frontend::Buffer("B", {"K", "N"}));
    mkc::passes::Schedule sched{128, 128, 8, 8, 8, 8, 4};

    mkc::frontend::CompileOptions opts;
    opts.kernel_name = "matmul_full_fused_cl";
    opts.epilogue = mkc::passes::EpilogueKind::BiasRelu;
    auto compiled = mkc::frontend::compile(C, sched, opts);

    std::string cl = mkc::backend::emit_opencl(compiled.ir);
    EXPECT_EQ(mkc::backend::emit_opencl(compiled.ir), cl);

    EXPECT_NE(cl.find("__kernel void matmul_full_fused_cl("), std::string::npos);
    EXPECT_NE(cl.find("__global const float* bias"), std::string::npos);
    EXPECT_NE(cl.find("const int bi = (int)get_group_id(1);"), std::string::npos);
    EXPECT_NE(cl.find("const int bj = (int)get_group_id(0);"), std::string::npos);
    EXPECT_NE(cl.find("const int ty = (int)get_local_id(1);"), std::string::npos);
    EXPECT_NE(cl.find("const int tx = (int)get_local_id(0);"), std::string::npos);
    EXPECT_NE(cl.find("__local float As[128][8];"), std::string::npos);
    EXPECT_NE(cl.find("__local float Bs[8][128];"), std::string::npos);
    EXPECT_NE(cl.find("barrier(CLK_LOCAL_MEM_FENCE);"), std::string::npos);
    EXPECT_NE(cl.find("vstore4(vload4(0, &A["), std::string::npos);
    EXPECT_NE(cl.find("vstore4((float4)(C_reg[tm][tn], C_reg[tm][tn + 1], C_reg[tm][tn + 2], "
                      "C_reg[tm][tn + 3]), 0, &C["),
              std::string::npos);
    EXPECT_NE(cl.find("fmax(C_reg[tm][tn] + bias[bj * 128 + tx * 8 + tn], 0.0f)"),
              std::string::npos);
    EXPECT_NE(cl.find("#pragma unroll"), std::string::npos);
}

TEST(OpenClCodegenTest, RejectsInvalidIR) {
    mkc::ir::KernelIR bad;
    bad.name = "";
    EXPECT_THROW((void)mkc::backend::emit_opencl(bad), std::runtime_error);
}

}  // namespace
