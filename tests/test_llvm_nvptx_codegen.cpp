#include <gtest/gtest.h>

#include <regex>
#include <set>
#include <sstream>
#include <string>

#include "compiler/backend/llvm_nvptx_codegen.hpp"
#include "compiler/frontend/builder.hpp"
#include "compiler/ir/ir.hpp"
#include "compiler/passes/fusion.hpp"
#include "compiler/passes/schedule.hpp"

namespace {

// Lightweight structural sanity check on emitted LLVM IR:
// verifies that every `label %<name>` target has a matching `<name>:` basic block definition.
void expect_all_branch_labels_defined(const std::string& ll) {
    std::set<std::string> defined;
    std::istringstream iss(ll);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == ':' && line[0] != ' ' && line[0] != ';') {
            defined.insert(line.substr(0, line.size() - 1));
        }
    }
    std::regex ref_re(R"(label %([A-Za-z0-9_.-]+))");
    for (auto it = std::sregex_iterator(ll.begin(), ll.end(), ref_re);
         it != std::sregex_iterator(); ++it) {
        std::string target = (*it)[1].str();
        EXPECT_TRUE(defined.count(target) > 0) << "Undefined LLVM basic block label: " << target;
    }
}

TEST(LlvmNvptxCodegenTest, EmitsValidNaiveKernelAndIsDeterministic) {
    auto kernel = mkc::ir::build_naive_matmul_ir(0, 0, 0, "matmul_naive_ll");
    std::string ll1 = mkc::backend::emit_llvm_nvptx(kernel);
    std::string ll2 = mkc::backend::emit_llvm_nvptx(kernel);
    EXPECT_EQ(ll1, ll2);

    EXPECT_NE(ll1.find("target triple = \"nvptx64-nvidia-cuda\""), std::string::npos);
    EXPECT_NE(ll1.find("define ptx_kernel void @matmul_naive_ll("), std::string::npos);
    EXPECT_NE(ll1.find("@llvm.nvvm.read.ptx.sreg.ctaid.x"), std::string::npos);
    EXPECT_NE(ll1.find("@llvm.nvvm.read.ptx.sreg.tid.y"), std::string::npos);
    EXPECT_NE(ll1.find("!nvvm.annotations = !{!0}"), std::string::npos);
    EXPECT_NE(ll1.find("!0 = !{ptr @matmul_naive_ll, !\"kernel\", i32 1}"), std::string::npos);
    expect_all_branch_labels_defined(ll1);
}

TEST(LlvmNvptxCodegenTest, EmitsFullVectorizedAndFusedBiasReluKernel) {
    auto C = mkc::frontend::matmul(mkc::frontend::Buffer("A", {"M", "K"}),
                                   mkc::frontend::Buffer("B", {"K", "N"}));
    mkc::passes::Schedule sched{128, 128, 8, 8, 8, 8, 4};

    mkc::frontend::CompileOptions opts;
    opts.kernel_name = "matmul_full_fused";
    opts.epilogue = mkc::passes::EpilogueKind::BiasRelu;
    auto compiled = mkc::frontend::compile(C, sched, opts);

    std::string ll = mkc::backend::emit_llvm_nvptx(compiled.ir);
    EXPECT_EQ(mkc::backend::emit_llvm_nvptx(compiled.ir), ll);

    // Module globals for shared memory (addrspace 3)
    EXPECT_NE(ll.find("@As = internal addrspace(3) global [1024 x float] undef, align 16"),
              std::string::npos);
    EXPECT_NE(ll.find("@Bs = internal addrspace(3) global [1024 x float] undef, align 16"),
              std::string::npos);
    // Register allocas + zero-init memset
    EXPECT_NE(ll.find("%C_reg.reg = alloca [64 x float], align 16"), std::string::npos);
    EXPECT_NE(ll.find("@llvm.memset.p0.i64(ptr align 16 %C_reg.reg, i8 0, i64 256, i1 false)"),
              std::string::npos);
    // NVVM barrier0 & bias input argument
    EXPECT_NE(ll.find("call void @llvm.nvvm.barrier0()"), std::string::npos);
    EXPECT_NE(ll.find("ptr addrspace(1) noalias readonly %bias"), std::string::npos);
    // 128-bit vector loads/stores and register packing
    EXPECT_NE(ll.find("load <4 x float>, ptr addrspace(1)"), std::string::npos);
    EXPECT_NE(ll.find("store <4 x float>"), std::string::npos);
    EXPECT_NE(ll.find("insertelement <4 x float>"), std::string::npos);
    // Fused ReLU (fcmp ogt + select) and loop unroll metadata
    EXPECT_NE(ll.find("fcmp ogt float"), std::string::npos);
    EXPECT_NE(ll.find("select i1"), std::string::npos);
    EXPECT_NE(ll.find("!\"llvm.loop.unroll.count\", i32 8"), std::string::npos);
    expect_all_branch_labels_defined(ll);
}

TEST(LlvmNvptxCodegenTest, RejectsInvalidIR) {
    mkc::ir::KernelIR bad;
    bad.name = "";
    EXPECT_THROW((void)mkc::backend::emit_llvm_nvptx(bad), std::runtime_error);
}

}  // namespace
