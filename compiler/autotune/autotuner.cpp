#include "compiler/autotune/autotuner.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace mkc::autotune {

SearchSpace SearchSpace::default_t4_space() {
    SearchSpace s;
    s.tile_m = {32, 64, 128};
    s.tile_n = {32, 64, 128};
    s.tile_k = {8, 16};
    s.thread_m = {4, 8};
    s.thread_n = {4, 8};
    s.unroll_k = {4, 8};
    s.vector_width = {1, 4};
    return s;
}

CandidateStats generate_legal_candidates(const SearchSpace& space,
                                         int M,
                                         int N,
                                         int K,
                                         const passes::TargetLimits& limits) {
    CandidateStats stats;
    for (int tm : space.tile_m) {
        for (int tn : space.tile_n) {
            for (int tk : space.tile_k) {
                for (int rm : space.thread_m) {
                    for (int rn : space.thread_n) {
                        for (int uk : space.unroll_k) {
                            for (int vw : space.vector_width) {
                                ++stats.total_considered;
                                passes::Schedule cand{tm, tn, tk, rm, rn, uk, vw};
                                auto leg = passes::check_schedule_legality(cand, M, N, K, limits);
                                if (leg.ok) {
                                    stats.legal_candidates.push_back(cand);
                                } else {
                                    ++stats.pruned_illegal;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return stats;
}

ScheduleEvaluator make_analytical_t4_evaluator(int M, int N, int K) {
    return [M, N, K](const passes::Schedule& sched,
                     const frontend::CompiledKernel& /*compiled*/) -> EvalResult {
        constexpr double kT4PeakGflops = 8100.0;
        constexpr double kT4NumSMs = 40.0;

        // 1. Grid wave / SM occupancy utilization (penalizes huge tiles on small matrices like N=512).
        double blocks_m = static_cast<double>(M) / static_cast<double>(sched.tile_m);
        double blocks_n = static_cast<double>(N) / static_cast<double>(sched.tile_n);
        double total_blocks = blocks_m * blocks_n;
        double wave_util = std::min(1.0, total_blocks / (kT4NumSMs * 2.0));

        // 2. Thread-block occupancy sweet spot (128..512 threads/block).
        int tpb = sched.threads_per_block();
        double tpb_factor = 1.0;
        if (tpb < 64) {
            tpb_factor = 0.55;
        } else if (tpb < 128) {
            tpb_factor = 0.80;
        } else if (tpb > 512) {
            tpb_factor = 0.85;
        }

        // 3. Register-tile arithmetic intensity: 2 * rm * rn / (rm + rn) FLOPs per SMEM load.
        double reg_ai = (2.0 * sched.thread_m * sched.thread_n) /
                        static_cast<double>(sched.thread_m + sched.thread_n);
        double ai_factor = std::min(1.0, reg_ai / 8.0);

        // 4. Shared-memory reuse and global load vectorization bonus.
        double smem_reuse = std::min(1.0, static_cast<double>(sched.tile_k) / 8.0);
        double vec_factor = (sched.vector_width == 4) ? 1.18 : 1.0;
        double unroll_factor = (sched.unroll_k >= 8) ? 1.08 : ((sched.unroll_k >= 4) ? 1.04 : 0.92);

        // 5. Register pressure penalty for 8x8 tiles with 512+ threads.
        double reg_penalty =
            (sched.thread_m * sched.thread_n >= 64 && tpb > 256) ? 0.82 : 1.0;

        double est_gflops = kT4PeakGflops * 0.52 * wave_util * tpb_factor * ai_factor *
                            smem_reuse * vec_factor * unroll_factor * reg_penalty;
        double total_flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) *
                             static_cast<double>(K);
        double est_ms = (est_gflops > 0.0) ? (total_flops / (est_gflops * 1e6)) : 0.0;

        EvalResult res;
        res.compiled = true;
        res.valid = true;
        res.gflops = est_gflops;
        res.median_ms = est_ms;
        res.max_abs_error = 0.0;
        return res;
    };
}

AutotuneResult Autotuner::tune(const frontend::MatmulExpr& expr,
                               int M,
                               int N,
                               int K,
                               const AutotuneOptions& opts,
                               const ScheduleEvaluator& evaluator) const {
    AutotuneResult result;

    // 1. Load existing cache if present and check for a cache hit.
    ScheduleCache cache;
    if (!opts.cache_path.empty() && std::filesystem::exists(opts.cache_path)) {
        try {
            cache = ScheduleCache::load_file(opts.cache_path);
        } catch (const std::exception& ex) {
            result.ok = false;
            result.error = std::string("Failed loading schedule cache: ") + ex.what();
            return result;
        }
    }

    if (!opts.force_retune) {
        if (auto cached = cache.find(M, N, K)) {
            auto leg = passes::check_schedule_legality(cached->best_schedule, M, N, K, opts.limits);
            if (leg.ok) {
                result.ok = true;
                result.cache_hit = true;
                result.best_schedule = cached->best_schedule;
                result.best_gflops = cached->best_gflops;
                result.best_median_ms = cached->median_ms;
                return result;
            }
        }
    }

    // 2. Enumerate & prune 100% of illegal schedules before compiling.
    CandidateStats cstats = generate_legal_candidates(opts.space, M, N, K, opts.limits);
    result.total_considered = cstats.total_considered;
    result.pruned_illegal = cstats.pruned_illegal;

    if (cstats.legal_candidates.empty()) {
        result.ok = false;
        result.error = "No legal schedules found in search space for shape " +
                       ProblemShape{M, N, K}.key();
        return result;
    }

    size_t limit = cstats.legal_candidates.size();
    if (opts.max_candidates > 0 && opts.max_candidates < limit) {
        limit = opts.max_candidates;
    }

    // 3. Compile, validate, and rank legal candidates.
    bool found_valid = false;
    for (size_t i = 0; i < limit; ++i) {
        const passes::Schedule& cand = cstats.legal_candidates[i];
        ++result.trials_run;

        TrialRecord rec;
        rec.schedule = cand;

        frontend::CompileOptions copts;
        copts.kernel_name = "matmul_tune_" + cand.id();
        copts.limits = opts.limits;

        try {
            frontend::CompiledKernel compiled = frontend::compile(expr, cand, copts);
            rec.eval = evaluator(cand, compiled);
        } catch (const std::exception& ex) {
            rec.eval.compiled = false;
            rec.eval.valid = false;
            rec.eval.error = ex.what();
        }

        // Strict correctness gate (NFR-01): only compiled & numerically valid kernels can win.
        if (rec.eval.compiled && rec.eval.valid) {
            ++result.trials_valid;
            if (!found_valid || rec.eval.gflops > result.best_gflops) {
                found_valid = true;
                result.best_schedule = cand;
                result.best_gflops = rec.eval.gflops;
                result.best_median_ms = rec.eval.median_ms;
            }
        }
        result.history.push_back(std::move(rec));
    }

    if (!found_valid) {
        result.ok = false;
        result.error = "All evaluated candidate schedules failed compilation or validation";
        return result;
    }

    result.ok = true;

    // 4. Persist winner to per-size JSON cache if requested.
    if (!opts.cache_path.empty()) {
        CacheEntry entry;
        entry.shape = ProblemShape{M, N, K};
        entry.best_schedule = result.best_schedule;
        entry.best_gflops = result.best_gflops;
        entry.median_ms = result.best_median_ms;
        entry.target_gpu = opts.target_gpu;
        cache.put(entry);
        try {
            cache.save_file(opts.cache_path);
        } catch (const std::exception& ex) {
            result.ok = false;
            result.error = std::string("Tuning succeeded but failed saving cache: ") + ex.what();
        }
    }

    return result;
}

}  // namespace mkc::autotune
