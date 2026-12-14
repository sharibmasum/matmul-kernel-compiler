#include <gtest/gtest.h>

#include <memory>
#include <string>

#include "compiler/interactive/session.hpp"
#include "compiler/runtime/cpu_executor.hpp"

using namespace mkc;

namespace {

runtime::ExecutorRegistry make_cpu_only_registry() {
    runtime::ExecutorRegistry reg;
    reg.register_executor(std::make_unique<runtime::CpuSimExecutor>());
    return reg;
}

std::string repo_path(const std::string& rel) {
#ifdef MKC_SOURCE_DIR
    return std::string(MKC_SOURCE_DIR) + "/" + rel;
#else
    return rel;
#endif
}

}  // namespace

TEST(InteractiveSessionTest, InitializesValidSessionAndPreservesStateOnIllegalMutation) {
    interactive::CompilerSession sess(make_cpu_only_registry());
    EXPECT_TRUE(sess.is_compiled());
    EXPECT_EQ(sess.active_device_id(), "cpu-sim");
    const std::string orig_sched_id = sess.schedule().id();

    // Illegal mutation (thread_m = 7 does not divide tile_m = 64) must fail and preserve state.
    auto bad = sess.set_schedule_param("thread_m", 7);
    EXPECT_FALSE(bad.ok);
    EXPECT_NE(bad.message.find("Illegal schedule"), std::string::npos);
    EXPECT_EQ(sess.schedule().id(), orig_sched_id);

    // Unknown parameter must also fail cleanly.
    auto unk = sess.set_schedule_param("warp_m", 32);
    EXPECT_FALSE(unk.ok);
    EXPECT_EQ(sess.schedule().id(), orig_sched_id);

    // Valid mutation updates schedule and recompiles cleanly.
    auto ok = sess.set_schedule_param("vector_width", 1);
    EXPECT_TRUE(ok.ok) << ok.message;
    EXPECT_EQ(sess.schedule().vector_width, 1);
}

TEST(InteractiveSessionTest, CapturesPassSnapshotsDiffsAndEmitsAllThreeBackends) {
    interactive::CompilerSession sess(make_cpu_only_registry());
    auto fuse_ok = sess.set_epilogue(passes::EpilogueKind::BiasRelu);
    ASSERT_TRUE(fuse_ok.ok) << fuse_ok.message;

    auto stages = sess.stage_names();
    ASSERT_GE(stages.size(), 7u);
    EXPECT_EQ(stages.front(), "initial");
    EXPECT_EQ(stages.back(), "epilogue_fusion");

    std::string diff = sess.diff_stages("smem_staging", "reg_blocking");
    EXPECT_NE(diff.find("--- smem_staging"), std::string::npos);
    EXPECT_NE(diff.find("+++ reg_blocking"), std::string::npos);
    EXPECT_NE(diff.find("+ "), std::string::npos);
    EXPECT_NE(diff.find("C_reg"), std::string::npos);

    // Identical stage diff reports no differences.
    std::string same = sess.diff_stages("vectorize", "vectorize");
    EXPECT_NE(same.find("no differences"), std::string::npos);

    // All three codegen backends emit valid deterministic code.
    std::string cuda_src = sess.emit_code("cuda");
    std::string nvptx_src = sess.emit_code("llvm-nvptx");
    std::string ocl_src = sess.emit_code("opencl");
    EXPECT_NE(cuda_src.find("__global__ void"), std::string::npos);
    EXPECT_NE(nvptx_src.find("nvptx64-nvidia-cuda"), std::string::npos);
    EXPECT_NE(ocl_src.find("__kernel void"), std::string::npos);
}

TEST(InteractiveSessionTest, LoadsMkcAndScheduleFilesAndTracksRunHistoryDelta) {
    interactive::CompilerSession sess(make_cpu_only_registry());

    // Load example .mkc program (128x128 tile), set concrete shape 128x128x8 first or via shape
    ASSERT_TRUE(sess.set_shape(128, 128, 16).ok);
    auto mkc_status = sess.load_mkc_file(repo_path("examples/gemm_vec4.mkc"));
    EXPECT_TRUE(mkc_status.ok) << mkc_status.message;
    EXPECT_EQ(sess.schedule().tile_m, 128);
    EXPECT_EQ(sess.schedule().vector_width, 4);

    // Switch to a small shape for fast CPU-sim execution & history delta verification.
    passes::Schedule small;
    small.tile_m = 16;
    small.tile_n = 16;
    small.tile_k = 8;
    small.thread_m = 4;
    small.thread_n = 4;
    small.unroll_k = 4;
    small.vector_width = 4;
    ASSERT_TRUE(sess.set_schedule(small).ok);
    ASSERT_TRUE(sess.set_shape(16, 16, 16).ok);

    // Run 1: final stage
    auto run1 = sess.run(/*warmup=*/0, /*timed=*/1, /*verify=*/true);
    EXPECT_TRUE(run1.result.executed_ok) << run1.result.error;
    EXPECT_TRUE(run1.result.verified_ok) << run1.result.error;
    EXPECT_FALSE(run1.delta_pct_vs_prev.has_value());

    // Run 2: intermediate stage on cpu-sim -> should record delta_pct_vs_prev
    auto run2 = sess.run(/*warmup=*/0, /*timed=*/1, /*verify=*/true, false, "smem_staging");
    EXPECT_TRUE(run2.result.executed_ok) << run2.result.error;
    EXPECT_TRUE(run2.result.verified_ok) << run2.result.error;
    EXPECT_TRUE(run2.delta_pct_vs_prev.has_value());
    EXPECT_EQ(sess.history().size(), 2u);
}
