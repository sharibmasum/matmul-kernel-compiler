#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "compiler/ir/ir.hpp"

using namespace mkc::ir;

TEST(IRBasicTest, NaiveMatmulStructure) {
    KernelIR kernel = build_naive_matmul_ir(128, 256, 64);

    EXPECT_EQ(kernel.name, "matmul_naive_gen");
    EXPECT_EQ(kernel.params, (std::vector<std::string>{"M", "N", "K"}));
    EXPECT_EQ(kernel.problem_m, 128);
    EXPECT_EQ(kernel.problem_n, 256);
    EXPECT_EQ(kernel.problem_k, 64);
    EXPECT_FALSE(kernel.launch_config.has_value());

    ASSERT_EQ(kernel.inputs.size(), 2u);
    EXPECT_EQ(kernel.inputs[0].name, "A");
    EXPECT_EQ(kernel.inputs[0].dtype, DataType::FP32);
    EXPECT_EQ(kernel.inputs[0].scope, MemoryScope::Global);
    EXPECT_TRUE(kernel.inputs[0].is_const);
    EXPECT_EQ(kernel.inputs[0].shape.size(), 2u);

    EXPECT_EQ(kernel.inputs[1].name, "B");
    EXPECT_EQ(kernel.inputs[1].shape.size(), 2u);

    ASSERT_EQ(kernel.outputs.size(), 1u);
    EXPECT_EQ(kernel.outputs[0].name, "C");
    EXPECT_FALSE(kernel.outputs[0].is_const);
    EXPECT_EQ(kernel.outputs[0].shape.size(), 2u);

    ASSERT_NE(kernel.find_io_buffer("A"), nullptr);
    ASSERT_NE(kernel.find_io_buffer("B"), nullptr);
    ASSERT_NE(kernel.find_io_buffer("C"), nullptr);
    EXPECT_EQ(kernel.find_io_buffer("D"), nullptr);

    // Check triple-loop nest: i -> j -> k -> C[i, j] += A[i, k] * B[k, j]
    ASSERT_NE(kernel.root, nullptr);
    const auto* loop_i = std::get_if<ForLoop>(&kernel.root->node);
    ASSERT_NE(loop_i, nullptr);
    EXPECT_EQ(loop_i->var, "i");
    EXPECT_EQ(loop_i->binding, ThreadBinding::None);
    EXPECT_EQ(loop_i->unroll_factor, 1);

    const auto* loop_j = std::get_if<ForLoop>(&loop_i->body->node);
    ASSERT_NE(loop_j, nullptr);
    EXPECT_EQ(loop_j->var, "j");

    const auto* loop_k = std::get_if<ForLoop>(&loop_j->body->node);
    ASSERT_NE(loop_k, nullptr);
    EXPECT_EQ(loop_k->var, "k");

    const auto* acc = std::get_if<Accumulate>(&loop_k->body->node);
    ASSERT_NE(acc, nullptr);
    EXPECT_EQ(acc->buffer, "C");
    EXPECT_EQ(acc->indices.size(), 2u);

    const auto* mul = std::get_if<BinaryOp>(&acc->value->node);
    ASSERT_NE(mul, nullptr);
    EXPECT_EQ(mul->op, BinOp::Mul);
}

TEST(IRBasicTest, WalkStmtVisitsAllNodes) {
    KernelIR kernel = build_naive_matmul_ir(64, 64, 64);

    int loop_count = 0;
    int acc_count = 0;
    int load_count = 0;

    walk_stmt(
        kernel.root,
        [&](const Stmt& s) {
            if (std::holds_alternative<ForLoop>(s.node)) {
                ++loop_count;
            } else if (std::holds_alternative<Accumulate>(s.node)) {
                ++acc_count;
            }
        },
        [&](const Expr& e) {
            if (std::holds_alternative<Load>(e.node)) {
                ++load_count;
            }
        });

    EXPECT_EQ(loop_count, 3);
    EXPECT_EQ(acc_count, 1);
    EXPECT_EQ(load_count, 2);
}

TEST(IRBasicTest, AllocSyncAndBlockNodes) {
    Buffer shared_a{"As", DataType::FP32, {make_int(32), make_int(8)}, MemoryScope::Shared, false};
    auto alloc = make_alloc(shared_a);
    auto sync = make_sync();
    auto store = make_store("As", {make_int(0), make_int(0)}, make_float(0.0f));
    auto blk = make_block({alloc, store, sync});

    int stmt_count = 0;
    walk_stmt(blk, [&](const Stmt&) { ++stmt_count; });
    // Block + AllocBuffer + Store + Sync = 4
    EXPECT_EQ(stmt_count, 4);
}
