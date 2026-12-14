#include <gtest/gtest.h>

#include "compiler/frontend/builder.hpp"
#include "compiler/ir/ir.hpp"
#include "compiler/passes/fusion.hpp"
#include "compiler/passes/schedule.hpp"
#include "compiler/runtime/cpu_executor.hpp"
#include "compiler/runtime/executor.hpp"

using namespace mkc;

TEST(RuntimeCpuExecutorTest, DiscoversCpuSimAndExecutesNaiveAndVectorizedIR) {
    auto reg = runtime::ExecutorRegistry::discover();
    auto* cpu = reg.find("cpu-sim");
    ASSERT_NE(cpu, nullptr);
    EXPECT_FALSE(cpu->info().is_gpu);
    EXPECT_TRUE(cpu->info().supports_intermediate_ir);

    // 1. Naive IR
    ir::KernelIR naive = ir::build_naive_matmul_ir(16, 16, 16, "naive_cpu_test");
    runtime::ExecutionRequest req;
    req.kernel = &naive;
    req.M = 16;
    req.N = 16;
    req.K = 16;
    req.warmup_runs = 0;
    req.timed_runs = 2;

    auto res = cpu->execute(req);
    EXPECT_TRUE(res.compiled_ok) << res.error;
    EXPECT_TRUE(res.executed_ok) << res.error;
    EXPECT_TRUE(res.verified_ok) << res.error;
    EXPECT_LE(res.max_abs_error, 1e-4);
    EXPECT_GT(res.median_ms, 0.0);
    EXPECT_GT(res.gflops, 0.0);

    // 2. Full vectorized + BiasRelu fused IR
    frontend::Buffer A("A", {"M", "K"});
    frontend::Buffer B("B", {"K", "N"});
    auto expr = frontend::matmul(A, B);

    passes::Schedule sched;
    sched.tile_m = 16;
    sched.tile_n = 16;
    sched.tile_k = 8;
    sched.thread_m = 4;
    sched.thread_n = 4;
    sched.unroll_k = 4;
    sched.vector_width = 4;

    frontend::CompileOptions opts;
    opts.epilogue = passes::EpilogueKind::BiasRelu;
    auto compiled = frontend::compile(expr, sched, opts);

    runtime::ExecutionRequest fused_req;
    fused_req.kernel = &compiled.ir;
    fused_req.schedule = sched;
    fused_req.epilogue = passes::EpilogueKind::BiasRelu;
    fused_req.M = 32;
    fused_req.N = 32;
    fused_req.K = 16;
    fused_req.warmup_runs = 0;
    fused_req.timed_runs = 1;

    auto fused_res = cpu->execute(fused_req);
    EXPECT_TRUE(fused_res.compiled_ok) << fused_res.error;
    EXPECT_TRUE(fused_res.executed_ok) << fused_res.error;
    EXPECT_TRUE(fused_res.verified_ok) << fused_res.error;
    EXPECT_LE(fused_res.max_abs_error, 1e-4);
}

TEST(RuntimeCpuExecutorTest, EnforcesLargeSizeGuardrailAndAllowsForceOverride) {
    runtime::CpuSimExecutor cpu(/*max_ops_guard=*/1000);
    ir::KernelIR naive = ir::build_naive_matmul_ir(16, 16, 16);

    runtime::ExecutionRequest req;
    req.kernel = &naive;
    req.M = 16;
    req.N = 16;
    req.K = 16;  // 4096 ops > 1000 guard
    req.warmup_runs = 0;
    req.timed_runs = 1;

    auto blocked = cpu.execute(req);
    EXPECT_FALSE(blocked.executed_ok);
    EXPECT_NE(blocked.error.find("guardrail"), std::string::npos);

    req.force_large_cpu = true;
    auto forced = cpu.execute(req);
    EXPECT_TRUE(forced.executed_ok) << forced.error;
    EXPECT_TRUE(forced.verified_ok) << forced.error;
}

TEST(RuntimeCpuExecutorTest, RejectsInvalidIRAndNullKernel) {
    runtime::CpuSimExecutor cpu;

    runtime::ExecutionRequest null_req;
    auto null_res = cpu.execute(null_req);
    EXPECT_FALSE(null_res.compiled_ok);
    EXPECT_FALSE(null_res.error.empty());

    ir::KernelIR bad;
    bad.name = "";  // invalid empty name
    runtime::ExecutionRequest bad_req;
    bad_req.kernel = &bad;
    bad_req.M = 8;
    bad_req.N = 8;
    bad_req.K = 8;
    auto bad_res = cpu.execute(bad_req);
    EXPECT_FALSE(bad_res.compiled_ok);
    EXPECT_FALSE(bad_res.error.empty());
}
