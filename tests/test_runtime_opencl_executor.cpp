#include <gtest/gtest.h>

#include "compiler/frontend/builder.hpp"
#include "compiler/passes/fusion.hpp"
#include "compiler/passes/schedule.hpp"
#include "compiler/runtime/executor.hpp"
#include "compiler/runtime/opencl_executor.hpp"

using namespace mkc;

TEST(RuntimeOpenClExecutorTest, ExecutesVectorizedAndFusedBiasReluOnOpenClIfAvailable) {
    auto exec = runtime::create_opencl_executor();
    if (!exec) {
        GTEST_SKIP() << "OpenCL runtime not compiled in or no OpenCL device available on host";
    }

    EXPECT_EQ(exec->info().id, "opencl-gpu");
    EXPECT_TRUE(exec->info().is_gpu);

    frontend::Buffer A("A", {"M", "K"});
    frontend::Buffer B("B", {"K", "N"});
    auto expr = frontend::matmul(A, B);

    passes::Schedule sched;
    sched.tile_m = 64;
    sched.tile_n = 64;
    sched.tile_k = 8;
    sched.thread_m = 4;
    sched.thread_n = 4;
    sched.unroll_k = 8;
    sched.vector_width = 4;

    // 1. Standard float4 GEMM
    auto compiled = frontend::compile(expr, sched);
    runtime::ExecutionRequest req;
    req.kernel = &compiled.ir;
    req.schedule = sched;
    req.epilogue = passes::EpilogueKind::None;
    req.M = 128;
    req.N = 128;
    req.K = 128;
    req.warmup_runs = 1;
    req.timed_runs = 3;

    auto res = exec->execute(req);
    EXPECT_TRUE(res.compiled_ok) << res.error;
    EXPECT_TRUE(res.executed_ok) << res.error;
    EXPECT_TRUE(res.verified_ok) << res.error;
    EXPECT_LE(res.max_abs_error, 1e-3);
    EXPECT_GT(res.gflops, 0.0);

    // 2. Fused BiasRelu float4 GEMM
    frontend::CompileOptions fused_opts;
    fused_opts.kernel_name = "matmul_ocl_fused_test";
    fused_opts.epilogue = passes::EpilogueKind::BiasRelu;
    auto compiled_fused = frontend::compile(expr, sched, fused_opts);

    runtime::ExecutionRequest fused_req = req;
    fused_req.kernel = &compiled_fused.ir;
    fused_req.epilogue = passes::EpilogueKind::BiasRelu;

    auto fused_res = exec->execute(fused_req);
    EXPECT_TRUE(fused_res.compiled_ok) << fused_res.error;
    EXPECT_TRUE(fused_res.executed_ok) << fused_res.error;
    EXPECT_TRUE(fused_res.verified_ok) << fused_res.error;
    EXPECT_LE(fused_res.max_abs_error, 1e-3);
}
