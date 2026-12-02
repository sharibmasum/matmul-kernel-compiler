#include <gtest/gtest.h>

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench/cpu_ref.hpp"
#include "compiler/ir/ir.hpp"
#include "compiler/ir/printer.hpp"
#include "compiler/passes/pass_manager.hpp"
#include "tests/test_utils.hpp"

using namespace mkc::ir;
using namespace mkc::passes;

namespace {

// Dummy pass that appends a tag to kernel.name so we can test PassManager ordering & dumps.
class RenamePass : public Pass {
   public:
    RenamePass(std::string pass_name, std::string suffix)
        : pass_name_(std::move(pass_name)), suffix_(std::move(suffix)) {}

    std::string name() const override { return pass_name_; }

    void run(KernelIR& kernel, const Schedule&) override { kernel.name += suffix_; }

   private:
    std::string pass_name_;
    std::string suffix_;
};

// Dummy pass that intentionally corrupts the IR to verify per-pass verify_ir() enforcement.
class CorruptingPass : public Pass {
   public:
    std::string name() const override { return "corrupt"; }

    void run(KernelIR& kernel, const Schedule&) override {
        // Sync outside block context violates verify_ir().
        kernel.root = make_sync();
    }
};

}  // namespace

TEST(PassManagerTest, RunsPassesWritesNumberedDumpsAndSupportsStopAfter) {
    PassManager pm;
    pm.add_pass(std::make_unique<RenamePass>("alpha", "_a"));
    pm.add_pass(std::make_unique<RenamePass>("beta", "_b"));

    Schedule sched{64, 64, 8, 4, 4, 1, 1};
    KernelIR kernel = build_naive_matmul_ir(128, 128, 128, "demo");

    std::filesystem::path dump_dir =
        std::filesystem::temp_directory_path() / "mkc_test_pm_dumps";
    std::filesystem::remove_all(dump_dir);

    PassManagerOptions opts;
    opts.dump_dir = dump_dir.string();

    PassRunResult res = pm.run(kernel, sched, opts);
    ASSERT_TRUE(res.ok) << res.error;
    EXPECT_EQ(kernel.name, "demo_a_b");

    ASSERT_EQ(res.dumps.size(), 3u);
    EXPECT_EQ(res.dumps[0].filename, "00_initial.ir");
    EXPECT_EQ(res.dumps[1].filename, "01_alpha.ir");
    EXPECT_EQ(res.dumps[2].filename, "02_beta.ir");

    EXPECT_TRUE(std::filesystem::exists(dump_dir / "00_initial.ir"));
    EXPECT_TRUE(std::filesystem::exists(dump_dir / "01_alpha.ir"));
    EXPECT_TRUE(std::filesystem::exists(dump_dir / "02_beta.ir"));
    EXPECT_EQ(mkc::test::read_text_file((dump_dir / "01_alpha.ir").string()),
              res.dumps[1].ir_text);
    EXPECT_NE(res.dumps[1].ir_text.find("kernel demo_a("), std::string::npos);

    // Test stop_after
    KernelIR kernel2 = build_naive_matmul_ir(128, 128, 128, "demo");
    PassManagerOptions stop_opts;
    stop_opts.stop_after = "alpha";
    PassRunResult res2 = pm.run(kernel2, sched, stop_opts);
    ASSERT_TRUE(res2.ok) << res2.error;
    EXPECT_EQ(kernel2.name, "demo_a");
    ASSERT_EQ(res2.dumps.size(), 2u);
    EXPECT_EQ(res2.dumps[1].stage_name, "alpha");

    std::filesystem::remove_all(dump_dir);
}

TEST(PassManagerTest, RejectsIllegalScheduleBeforeRunningPasses) {
    PassManager pm;
    pm.add_pass(std::make_unique<RenamePass>("alpha", "_a"));

    Schedule bad_sched{64, 64, 8, 1, 1, 1, 1};  // 4096 threads > 1024
    KernelIR kernel = build_naive_matmul_ir(128, 128, 128, "demo");

    PassRunResult res = pm.run(kernel, bad_sched);
    EXPECT_FALSE(res.ok);
    EXPECT_NE(res.error.find("Schedule legality check failed"), std::string::npos);
    EXPECT_EQ(kernel.name, "demo");  // Pass must not have executed
    EXPECT_TRUE(res.dumps.empty());
}

TEST(PassManagerTest, CatchesVerifierFailureAfterPass) {
    PassManager pm;
    pm.add_pass(std::make_unique<CorruptingPass>());

    Schedule sched{64, 64, 8, 4, 4, 1, 1};
    KernelIR kernel = build_naive_matmul_ir(128, 128, 128, "demo");

    PassRunResult res = pm.run(kernel, sched);
    EXPECT_FALSE(res.ok);
    EXPECT_NE(res.error.find("IR verification failed after pass 'corrupt'"), std::string::npos);
}

TEST(PassManagerTest, RejectsUnknownStopAfterPassName) {
    PassManager pm;
    pm.add_pass(std::make_unique<RenamePass>("alpha", "_a"));

    Schedule sched{64, 64, 8, 4, 4, 1, 1};
    KernelIR kernel = build_naive_matmul_ir(128, 128, 128, "demo");

    PassManagerOptions opts;
    opts.stop_after = "nonexistent_pass";
    PassRunResult res = pm.run(kernel, sched, opts);
    EXPECT_FALSE(res.ok);
    EXPECT_NE(res.error.find("Unknown stop_after pass"), std::string::npos);
}

TEST(TestUtilsTest, DiffHelperHighlightsChangesAndEvalMatchesCpuRef) {
    std::string diff = mkc::test::diff_ir_text("line1\nline2\n", "line1\nlineX\n");
    EXPECT_NE(diff.find("- 2 | line2"), std::string::npos);
    EXPECT_NE(diff.find("+ 2 | lineX"), std::string::npos);

    // Verify CPU IR evaluator on naive matmul IR against cpu_matmul_ref
    const int M = 8, N = 8, K = 8;
    std::vector<float> A(M * K), B(K * N), C_ref(M * N, 0.0f), C_ir(M * N, 0.0f);
    for (int i = 0; i < M * K; ++i) A[i] = static_cast<float>((i % 7) - 3) * 0.25f;
    for (int i = 0; i < K * N; ++i) B[i] = static_cast<float>((i % 5) - 2) * 0.5f;

    mkc::bench::cpu_matmul_ref(M, N, K, A.data(), B.data(), C_ref.data());
    KernelIR kernel = build_naive_matmul_ir(M, N, K);
    mkc::test::eval_gemm_ir(kernel, M, N, K, A.data(), B.data(), C_ir.data());

    auto val = mkc::bench::validate_outputs(C_ir.data(), C_ref.data(), C_ref.size());
    EXPECT_TRUE(val.ok) << "max_abs_error=" << val.max_abs_error;
}
