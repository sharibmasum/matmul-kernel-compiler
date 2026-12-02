#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "bench/cpu_ref.hpp"
#include "compiler/backend/cuda_codegen.hpp"
#include "compiler/ir/ir.hpp"
#include "compiler/passes/legality.hpp"
#include "compiler/passes/pass_manager.hpp"
#include "compiler/passes/reg_blocking.hpp"
#include "compiler/passes/schedule.hpp"
#include "compiler/passes/smem_staging.hpp"
#include "compiler/passes/thread_mapping.hpp"
#include "compiler/passes/tiling.hpp"
#include "compiler/passes/unrolling.hpp"
#include "compiler/passes/vectorize.hpp"
#include "tests/test_utils.hpp"

using namespace mkc::ir;
using namespace mkc::passes;

namespace {

std::string default_core_schedule_path() {
#ifdef MKC_SOURCE_DIR
    return std::string(MKC_SOURCE_DIR) + "/schedules/default_core.json";
#else
    return "schedules/default_core.json";
#endif
}

PassManager make_core_pipeline() {
    PassManager pm;
    pm.add_pass(std::make_unique<TilingPass>());
    pm.add_pass(std::make_unique<ThreadMappingPass>());
    pm.add_pass(std::make_unique<SmemStagingPass>());
    pm.add_pass(std::make_unique<RegBlockingPass>());
    pm.add_pass(std::make_unique<UnrollingPass>());
    return pm;
}

}  // namespace

TEST(CorePipelineE2ETest, DefaultCoreScheduleIsLegalForAllSweepSizes) {
    Schedule sched = load_schedule_file(default_core_schedule_path());
    EXPECT_EQ(sched.id(), "tm128_tn128_tk8_rm8_rn8_uk8_vw1");

    const std::vector<int> sweep_sizes = {128, 512, 1024, 2048, 4096, 8192};
    for (int N : sweep_sizes) {
        LegalityResult leg = check_schedule_legality(sched, N, N, N);
        EXPECT_TRUE(leg.ok) << "N=" << N << " failed legality: "
                            << (leg.errors.empty() ? "" : leg.errors[0]);
    }
}

TEST(CorePipelineE2ETest, AllCoreStagesLowerDeterministicallyToCuda) {
    Schedule sched = load_schedule_file(default_core_schedule_path());
    PassManager pm = make_core_pipeline();

    struct StageSpec {
        std::string stop_after;
        std::string kernel_name;
    };
    const std::vector<StageSpec> stages = {
        {"thread_mapping", "matmul_core_thread_mapped"},
        {"smem_staging", "matmul_core_smem"},
        {"reg_blocking", "matmul_core_reg_blocked"},
        {"unrolling", "matmul_core_unrolled"},
    };

    for (const auto& st : stages) {
        KernelIR k1 = build_naive_matmul_ir(4096, 4096, 4096, st.kernel_name);
        PassManagerOptions opts;
        opts.stop_after = st.stop_after;

        PassRunResult r1 = pm.run(k1, sched, opts);
        ASSERT_TRUE(r1.ok) << st.stop_after << ": " << r1.error;

        std::string cuda1 = mkc::backend::emit_cuda(k1);
        std::string cuda2 = mkc::backend::emit_cuda(k1);
        EXPECT_EQ(cuda1, cuda2);
        EXPECT_NE(cuda1.find("__global__ void " + st.kernel_name + "("), std::string::npos);
        EXPECT_NE(cuda1.find("inline void launch_" + st.kernel_name + "("), std::string::npos);
    }
}

TEST(CorePipelineE2ETest, EveryRunnableCoreStageNumericallyMatchesCpuReference) {
    const int M = 32;
    const int N = 32;
    const int K = 16;
    Schedule sched{16, 16, 8, 4, 4, 8, 1};
    PassManager pm = make_core_pipeline();

    std::vector<float> A(M * K), B(K * N), C_ref(M * N, 0.0f);
    for (int i = 0; i < M * K; ++i) {
        A[i] = static_cast<float>((i % 13) - 6) * 0.25f;
    }
    for (int i = 0; i < K * N; ++i) {
        B[i] = static_cast<float>((i % 9) - 4) * 0.5f;
    }
    mkc::bench::cpu_matmul_ref(M, N, K, A.data(), B.data(), C_ref.data());

    const std::vector<std::string> stages = {
        "thread_mapping",
        "smem_staging",
        "reg_blocking",
        "unrolling",
    };

    for (const auto& stage : stages) {
        KernelIR kernel = build_naive_matmul_ir(M, N, K, "matmul_" + stage);
        PassManagerOptions opts;
        opts.stop_after = stage;
        PassRunResult res = pm.run(kernel, sched, opts);
        ASSERT_TRUE(res.ok) << stage << ": " << res.error;

        std::vector<float> C_got(M * N, 55.0f);
        mkc::test::eval_gemm_ir(kernel, M, N, K, A.data(), B.data(), C_got.data());

        auto val = mkc::bench::validate_outputs(C_got.data(), C_ref.data(), C_ref.size());
        EXPECT_TRUE(val.ok) << "stage=" << stage << " max_abs_error=" << val.max_abs_error;
    }
}

TEST(CorePipelineE2ETest, FullVec4SchedulesAreLegalAndEmitFloat4Cuda) {
    auto sched_path = [](const std::string& file) {
#ifdef MKC_SOURCE_DIR
        return std::string(MKC_SOURCE_DIR) + "/schedules/" + file;
#else
        return "schedules/" + file;
#endif
    };

    PassManager pm = make_core_pipeline();
    pm.add_pass(std::make_unique<VectorizePass>());

    for (const std::string& file : {"default_vec4.json", "small_vec4.json"}) {
        Schedule sched = load_schedule_file(sched_path(file));
        EXPECT_EQ(sched.vector_width, 4);
        for (int N : {128, 512, 1024, 2048, 4096, 8192}) {
            EXPECT_TRUE(check_schedule_legality(sched, N, N, N).ok);
        }
        KernelIR kernel = build_naive_matmul_ir(4096, 4096, 4096, "matmul_full_test");
        PassRunResult res = pm.run(kernel, sched);
        ASSERT_TRUE(res.ok) << file << ": " << res.error;
        std::string cuda = mkc::backend::emit_cuda(kernel);
        EXPECT_NE(cuda.find("reinterpret_cast<const float4*>"), std::string::npos);
        EXPECT_NE(cuda.find("make_float4("), std::string::npos);
    }
}
