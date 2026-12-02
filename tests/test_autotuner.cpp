#include <gtest/gtest.h>

#include <filesystem>
#include <string>

#include "compiler/autotune/autotuner.hpp"
#include "compiler/autotune/cache.hpp"
#include "compiler/frontend/builder.hpp"
#include "compiler/passes/legality.hpp"

namespace {

using mkc::autotune::AutotuneOptions;
using mkc::autotune::Autotuner;
using mkc::autotune::CacheEntry;
using mkc::autotune::EvalResult;
using mkc::autotune::generate_legal_candidates;
using mkc::autotune::make_analytical_t4_evaluator;
using mkc::autotune::ProblemShape;
using mkc::autotune::ScheduleCache;
using mkc::autotune::SearchSpace;
using mkc::frontend::Buffer;
using mkc::frontend::matmul;
using mkc::passes::Schedule;

TEST(AutotunerTest, CacheRoundTripSerializationIsDeterministic) {
    ScheduleCache cache;
    cache.put(CacheEntry{ProblemShape{4096, 4096, 4096}, Schedule{128, 128, 16, 8, 8, 8, 4},
                         4120.5, 33.35, "sm_75"});
    cache.put(CacheEntry{ProblemShape{512, 512, 512}, Schedule{64, 64, 8, 4, 4, 8, 4},
                         2150.25, 0.1248, "sm_75"});

    std::string json1 = cache.serialize_json();
    ScheduleCache parsed = ScheduleCache::parse_json(json1);
    std::string json2 = parsed.serialize_json();
    EXPECT_EQ(json1, json2);

    auto hit = parsed.find(4096, 4096, 4096);
    ASSERT_TRUE(hit.has_value());
    EXPECT_EQ(hit->best_schedule, (Schedule{128, 128, 16, 8, 8, 8, 4}));
    EXPECT_NEAR(hit->best_gflops, 4120.5, 1e-2);
    EXPECT_FALSE(parsed.find(1024, 1024, 1024).has_value());

    // File save/load round trip
    auto tmp = std::filesystem::temp_directory_path() / "mkc_test_schedule_cache.json";
    cache.save_file(tmp.string());
    ScheduleCache loaded = ScheduleCache::load_file(tmp.string());
    EXPECT_EQ(loaded.serialize_json(), json1);
    std::filesystem::remove(tmp);
}

TEST(AutotunerTest, Prunes100PercentOfIllegalCandidatesBeforeCompile) {
    SearchSpace space;
    space.tile_m = {64, 128, 256};       // 256x256x64 exceeds 48 KiB SMEM
    space.tile_n = {64, 128, 256};
    space.tile_k = {6, 8, 64};           // 6 fails vector_width=4 and unroll_k=8
    space.thread_m = {2, 8};             // 256/2 * 256/2 > 1024 threads/block
    space.thread_n = {2, 8};
    space.unroll_k = {8};
    space.vector_width = {1, 4};

    auto stats = generate_legal_candidates(space, 512, 512, 512);
    EXPECT_GT(stats.total_considered, 0u);
    EXPECT_GT(stats.pruned_illegal, 0u);
    EXPECT_GT(stats.legal_candidates.size(), 0u);
    EXPECT_EQ(stats.pruned_illegal + stats.legal_candidates.size(), stats.total_considered);

    for (const auto& s : stats.legal_candidates) {
        EXPECT_TRUE(mkc::passes::check_schedule_legality(s, 512, 512, 512).ok);
    }
}

TEST(AutotunerTest, RejectsInvalidHighThroughputCandidateAndUsesCache) {
    auto A = Buffer("A", {256, 256});
    auto B = Buffer("B", {256, 256});
    auto C = matmul(A, B);

    SearchSpace small_space;
    small_space.tile_m = {64, 128};
    small_space.tile_n = {64, 128};
    small_space.tile_k = {8};
    small_space.thread_m = {4, 8};
    small_space.thread_n = {4, 8};
    small_space.unroll_k = {8};
    small_space.vector_width = {4};

    auto cache_path = std::filesystem::temp_directory_path() / "mkc_test_autotuner_run.json";
    std::filesystem::remove(cache_path);

    AutotuneOptions opts;
    opts.space = small_space;
    opts.cache_path = cache_path.string();

    int eval_calls = 0;
    Schedule expected_winner{64, 64, 8, 4, 4, 8, 4};
    Schedule rigged_invalid{128, 128, 8, 8, 8, 8, 4};

    auto mock_eval = [&](const Schedule& s, const mkc::frontend::CompiledKernel& compiled) {
        ++eval_calls;
        EXPECT_FALSE(compiled.cuda_source.empty());
        if (s == rigged_invalid) {
            return EvalResult{true, false, 0.001, 99999.0, 5.0, "numeric mismatch"};
        }
        if (s == expected_winner) {
            return EvalResult{true, true, 0.5, 3200.0, 1e-5, ""};
        }
        return EvalResult{true, true, 1.0, 1800.0, 1e-5, ""};
    };

    Autotuner tuner;
    auto res1 = tuner.tune(C, 256, 256, 256, opts, mock_eval);
    ASSERT_TRUE(res1.ok) << res1.error;
    EXPECT_FALSE(res1.cache_hit);
    EXPECT_EQ(res1.best_schedule, expected_winner);
    EXPECT_DOUBLE_EQ(res1.best_gflops, 3200.0);
    EXPECT_GT(eval_calls, 0);

    // Second call should hit cache without calling evaluator again.
    int prev_calls = eval_calls;
    auto res2 = tuner.tune(C, 256, 256, 256, opts, mock_eval);
    ASSERT_TRUE(res2.ok) << res2.error;
    EXPECT_TRUE(res2.cache_hit);
    EXPECT_EQ(res2.best_schedule, expected_winner);
    EXPECT_EQ(eval_calls, prev_calls);

    // force_retune bypasses cache and re-evaluates.
    opts.force_retune = true;
    auto res3 = tuner.tune(C, 256, 256, 256, opts, mock_eval);
    ASSERT_TRUE(res3.ok);
    EXPECT_FALSE(res3.cache_hit);
    EXPECT_GT(eval_calls, prev_calls);

    std::filesystem::remove(cache_path);
}

TEST(AutotunerTest, AnalyticalT4EvaluatorAdaptsTileSizeToProblemShape) {
    Autotuner tuner;
    AutotuneOptions opts;
    opts.space = SearchSpace::default_t4_space();

    auto C_small = matmul(Buffer("A", {512, 512}), Buffer("B", {512, 512}));
    auto r_small = tuner.tune(C_small, 512, 512, 512, opts, make_analytical_t4_evaluator(512, 512, 512));
    ASSERT_TRUE(r_small.ok) << r_small.error;
    // On N=512 (40 SMs on T4), smaller tiles (<128) yield much higher SM occupancy.
    EXPECT_LE(r_small.best_schedule.tile_m, 64);
    EXPECT_EQ(r_small.best_schedule.vector_width, 4);

    auto C_large = matmul(Buffer("A", {4096, 4096}), Buffer("B", {4096, 4096}));
    auto r_large =
        tuner.tune(C_large, 4096, 4096, 4096, opts, make_analytical_t4_evaluator(4096, 4096, 4096));
    ASSERT_TRUE(r_large.ok) << r_large.error;
    EXPECT_EQ(r_large.best_schedule.vector_width, 4);
    EXPECT_EQ(r_large.best_schedule.thread_m, 8);
    EXPECT_EQ(r_large.best_schedule.thread_n, 8);
}

}  // namespace
