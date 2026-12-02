#include <gtest/gtest.h>

#include <string>

#include "compiler/ir/ir.hpp"
#include "compiler/ir/printer.hpp"
#include "compiler/ir/verifier.hpp"

using namespace mkc::ir;

TEST(IRPrinterTest, NaiveMatmulDumpMatchesExpected) {
    KernelIR kernel = build_naive_matmul_ir(128, 128, 128);

    const std::string expected =
        "kernel matmul_naive_gen(M, N, K) {\n"
        "  in  A: global f32[M, K]\n"
        "  in  B: global f32[K, N]\n"
        "  out C: global f32[M, N]\n"
        "\n"
        "  for i in 0..M:\n"
        "    for j in 0..N:\n"
        "      for k in 0..K:\n"
        "        C[i, j] += A[i, k] * B[k, j]\n"
        "}\n";

    std::string dump1 = dump_ir(kernel);
    std::string dump2 = dump_ir(kernel);

    EXPECT_EQ(dump1, expected);
    EXPECT_EQ(dump1, dump2);  // Determinism (NFR-07)
}

TEST(IRPrinterTest, PrintsBindingsUnrollAllocAndSync) {
    KernelIR kernel = build_naive_matmul_ir(64, 64, 64, "staged_demo");
    kernel.launch_config = LaunchConfig{
        Dim3Expr{make_int(2), make_int(2), make_int(1)},
        Dim3Expr{make_int(32), make_int(32), make_int(1)},
    };

    Buffer as_buf{"As", DataType::FP32, {make_int(32), make_int(8)}, MemoryScope::Shared, false};
    auto inner = make_for(
        "ki",
        make_int(0),
        make_int(8),
        make_accumulate("C", {make_var("bi"), make_var("ki")}, make_load("As", {make_var("bi"), make_var("ki")})),
        make_int(2),
        ThreadBinding::None,
        4);
    auto body = make_block({make_alloc(as_buf), make_sync(), inner});
    kernel.root = make_for("bi", make_int(0), make_int(2), body, make_int(1), ThreadBinding::BlockY, 1);

    std::string text = dump_ir(kernel);
    EXPECT_NE(text.find("launch grid=(2, 2, 1) block=(32, 32, 1)"), std::string::npos);
    EXPECT_NE(text.find("for bi in 0..2 [block.y]:"), std::string::npos);
    EXPECT_NE(text.find("alloc As: shared f32[32, 8]"), std::string::npos);
    EXPECT_NE(text.find("sync"), std::string::npos);
    EXPECT_NE(text.find("for ki in 0..8 step 2 [unroll(4)]:"), std::string::npos);

    auto res = verify_ir(kernel);
    EXPECT_TRUE(res.ok) << (res.errors.empty() ? "" : res.errors[0]);
}

TEST(IRVerifierTest, ValidNaiveIRPasses) {
    KernelIR kernel = build_naive_matmul_ir(64, 64, 64);
    VerifyResult res = verify_ir(kernel);
    EXPECT_TRUE(res.ok);
    EXPECT_TRUE(res.errors.empty());
}

TEST(IRVerifierTest, RejectsUndeclaredVariable) {
    KernelIR kernel = build_naive_matmul_ir(64, 64, 64);
    // Replace root with a loop referencing undeclared variable 'z'
    kernel.root = make_for("i", make_int(0), make_var("M"),
                           make_store("C", {make_var("i"), make_var("z")}, make_float(1.0f)));
    VerifyResult res = verify_ir(kernel);
    EXPECT_FALSE(res.ok);
    ASSERT_FALSE(res.errors.empty());
    EXPECT_NE(res.errors[0].find("undeclared variable 'z'"), std::string::npos);
}

TEST(IRVerifierTest, RejectsUndeclaredBuffer) {
    KernelIR kernel = build_naive_matmul_ir(64, 64, 64);
    kernel.root = make_for("i", make_int(0), make_var("M"),
                           make_store("C", {make_var("i"), make_int(0)},
                                      make_load("NoSuchBuf", {make_var("i"), make_int(0)})));
    VerifyResult res = verify_ir(kernel);
    EXPECT_FALSE(res.ok);
    ASSERT_FALSE(res.errors.empty());
    EXPECT_NE(res.errors[0].find("undeclared buffer 'NoSuchBuf'"), std::string::npos);
}

TEST(IRVerifierTest, RejectsIndexRankMismatch) {
    KernelIR kernel = build_naive_matmul_ir(64, 64, 64);
    // C is 2D [M, N], but indexed with 1 index
    kernel.root = make_for("i", make_int(0), make_var("M"),
                           make_store("C", {make_var("i")}, make_float(0.0f)));
    VerifyResult res = verify_ir(kernel);
    EXPECT_FALSE(res.ok);
    ASSERT_FALSE(res.errors.empty());
    EXPECT_NE(res.errors[0].find("index rank mismatch"), std::string::npos);
}

TEST(IRVerifierTest, RejectsInvalidLoopStep) {
    KernelIR kernel = build_naive_matmul_ir(64, 64, 64);
    kernel.root = make_for("i", make_int(0), make_var("M"),
                           make_store("C", {make_var("i"), make_int(0)}, make_float(0.0f)),
                           make_int(0));
    VerifyResult res = verify_ir(kernel);
    EXPECT_FALSE(res.ok);
    ASSERT_FALSE(res.errors.empty());
    EXPECT_NE(res.errors[0].find("step must be > 0"), std::string::npos);
}

TEST(IRVerifierTest, RejectsInvalidConstantLoopBounds) {
    KernelIR kernel = build_naive_matmul_ir(64, 64, 64);
    kernel.root = make_for("i", make_int(10), make_int(5),
                           make_store("C", {make_var("i"), make_int(0)}, make_float(0.0f)));
    VerifyResult res = verify_ir(kernel);
    EXPECT_FALSE(res.ok);
    ASSERT_FALSE(res.errors.empty());
    EXPECT_NE(res.errors[0].find("end (5) < start (10)"), std::string::npos);
}

TEST(IRVerifierTest, RejectsSyncOutsideBlockContext) {
    KernelIR kernel = build_naive_matmul_ir(64, 64, 64);
    // No block binding and no launch_config -> Sync is illegal
    kernel.root = make_for("i", make_int(0), make_var("M"), make_sync());
    VerifyResult res = verify_ir(kernel);
    EXPECT_FALSE(res.ok);
    ASSERT_FALSE(res.errors.empty());
    EXPECT_NE(res.errors[0].find("sync statement outside device/block context"), std::string::npos);
}

TEST(IRVerifierTest, RejectsWriteToConstInputBuffer) {
    KernelIR kernel = build_naive_matmul_ir(64, 64, 64);
    kernel.root = make_for("i", make_int(0), make_var("M"),
                           make_store("A", {make_var("i"), make_int(0)}, make_float(0.0f)));
    VerifyResult res = verify_ir(kernel);
    EXPECT_FALSE(res.ok);
    ASSERT_FALSE(res.errors.empty());
    EXPECT_NE(res.errors[0].find("const buffer 'A'"), std::string::npos);
}
