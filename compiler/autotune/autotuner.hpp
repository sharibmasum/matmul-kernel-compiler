#pragma once

#include <functional>
#include <string>
#include <vector>

#include "compiler/autotune/cache.hpp"
#include "compiler/frontend/builder.hpp"
#include "compiler/passes/legality.hpp"
#include "compiler/passes/schedule.hpp"

namespace mkc::autotune {

struct SearchSpace {
    std::vector<int> tile_m;
    std::vector<int> tile_n;
    std::vector<int> tile_k;
    std::vector<int> thread_m;
    std::vector<int> thread_n;
    std::vector<int> unroll_k;
    std::vector<int> vector_width;

    // Default Tesla T4 (sm_75) GEMM search space covering small through large problem sizes.
    static SearchSpace default_t4_space();
};

struct CandidateStats {
    size_t total_considered = 0;
    size_t pruned_illegal = 0;
    std::vector<passes::Schedule> legal_candidates;
};

// Deterministically enumerate SearchSpace and prune 100% of illegal schedules via
// check_schedule_legality() before any compilation or GPU execution.
CandidateStats generate_legal_candidates(const SearchSpace& space,
                                         int M,
                                         int N,
                                         int K,
                                         const passes::TargetLimits& limits = {});

struct EvalResult {
    bool compiled = false;
    bool valid = false;
    double median_ms = 0.0;
    double gflops = 0.0;
    double max_abs_error = 0.0;
    std::string error;
};

using ScheduleEvaluator =
    std::function<EvalResult(const passes::Schedule&, const frontend::CompiledKernel&)>;

struct TrialRecord {
    passes::Schedule schedule;
    EvalResult eval;
};

struct AutotuneOptions {
    SearchSpace space = SearchSpace::default_t4_space();
    passes::TargetLimits limits;
    std::string cache_path;
    std::string target_gpu = "sm_75";
    bool force_retune = false;
    // 0 = evaluate all legal candidates; >0 caps number of trials deterministically.
    size_t max_candidates = 0;
};

struct AutotuneResult {
    bool ok = false;
    bool cache_hit = false;
    passes::Schedule best_schedule;
    double best_gflops = 0.0;
    double best_median_ms = 0.0;
    size_t total_considered = 0;
    size_t pruned_illegal = 0;
    size_t trials_run = 0;
    size_t trials_valid = 0;
    std::vector<TrialRecord> history;
    std::string error;
};

// Analytical Tesla T4 (40 SMs) performance model for CPU-only/offline schedule ranking and testing.
ScheduleEvaluator make_analytical_t4_evaluator(int M, int N, int K);

// Search legal schedules for a MatmulExpr at shape (M, N, K), gating strictly on correctness
// (NFR-01) and reading/writing a deterministic per-size JSON cache.
class Autotuner {
   public:
    AutotuneResult tune(const frontend::MatmulExpr& expr,
                        int M,
                        int N,
                        int K,
                        const AutotuneOptions& opts,
                        const ScheduleEvaluator& evaluator) const;
};

}  // namespace mkc::autotune
