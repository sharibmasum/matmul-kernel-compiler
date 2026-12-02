#include "compiler/passes/legality.hpp"

#include <cstdint>
#include <string>

namespace mkc::passes {

LegalityResult check_schedule_legality(const Schedule& sched,
                                       int M,
                                       int N,
                                       int K,
                                       const TargetLimits& limits) {
    LegalityResult res;
    auto err = [&](std::string msg) {
        res.ok = false;
        res.errors.push_back(std::move(msg));
    };

    // 1. Target limits sanity
    if (limits.max_threads_per_block <= 0) {
        err("max_threads_per_block must be > 0, got " +
            std::to_string(limits.max_threads_per_block));
    }
    if (limits.max_shared_mem_bytes <= 0) {
        err("max_shared_mem_bytes must be > 0, got " +
            std::to_string(limits.max_shared_mem_bytes));
    }

    // 2. Positivity of all schedule parameters
    if (sched.tile_m <= 0) {
        err("tile_m must be > 0, got " + std::to_string(sched.tile_m));
    }
    if (sched.tile_n <= 0) {
        err("tile_n must be > 0, got " + std::to_string(sched.tile_n));
    }
    if (sched.tile_k <= 0) {
        err("tile_k must be > 0, got " + std::to_string(sched.tile_k));
    }
    if (sched.thread_m <= 0) {
        err("thread_m must be > 0, got " + std::to_string(sched.thread_m));
    }
    if (sched.thread_n <= 0) {
        err("thread_n must be > 0, got " + std::to_string(sched.thread_n));
    }
    if (sched.unroll_k <= 0) {
        err("unroll_k must be > 0, got " + std::to_string(sched.unroll_k));
    }
    if (sched.vector_width != 1 && sched.vector_width != 4) {
        err("vector_width must be 1 or 4, got " + std::to_string(sched.vector_width));
    }

    // 3. Problem dimension sanity
    if (M < 0) {
        err("problem dimension M must be >= 0, got " + std::to_string(M));
    }
    if (N < 0) {
        err("problem dimension N must be >= 0, got " + std::to_string(N));
    }
    if (K < 0) {
        err("problem dimension K must be >= 0, got " + std::to_string(K));
    }

    // 4. Tile/thread divisibility and hardware limits (only if dimensions are positive)
    if (sched.tile_m > 0 && sched.thread_m > 0 && (sched.tile_m % sched.thread_m != 0)) {
        err("tile_m (" + std::to_string(sched.tile_m) + ") must be divisible by thread_m (" +
            std::to_string(sched.thread_m) + ")");
    }
    if (sched.tile_n > 0 && sched.thread_n > 0 && (sched.tile_n % sched.thread_n != 0)) {
        err("tile_n (" + std::to_string(sched.tile_n) + ") must be divisible by thread_n (" +
            std::to_string(sched.thread_n) + ")");
    }
    if (sched.tile_k > 0 && sched.unroll_k > 0) {
        if (sched.unroll_k > sched.tile_k) {
            err("unroll_k (" + std::to_string(sched.unroll_k) + ") must not exceed tile_k (" +
                std::to_string(sched.tile_k) + ")");
        } else if (sched.tile_k % sched.unroll_k != 0) {
            err("tile_k (" + std::to_string(sched.tile_k) + ") must be divisible by unroll_k (" +
                std::to_string(sched.unroll_k) + ")");
        }
    }

    // 5. Vector alignment constraints (float4 requires contiguous K and N tile dims divisible by 4)
    if (sched.vector_width == 4) {
        if (sched.tile_k > 0 && (sched.tile_k % 4 != 0)) {
            err("tile_k (" + std::to_string(sched.tile_k) +
                ") must be divisible by vector_width (4)");
        }
        if (sched.tile_n > 0 && (sched.tile_n % 4 != 0)) {
            err("tile_n (" + std::to_string(sched.tile_n) +
                ") must be divisible by vector_width (4)");
        }
    }

    // 6. Threads per block limit (use 64-bit math to prevent overflow)
    if (sched.tile_m > 0 && sched.tile_n > 0 && sched.thread_m > 0 && sched.thread_n > 0 &&
        (sched.tile_m % sched.thread_m == 0) && (sched.tile_n % sched.thread_n == 0)) {
        int64_t threads_y = sched.tile_m / sched.thread_m;
        int64_t threads_x = sched.tile_n / sched.thread_n;
        int64_t total_threads = threads_x * threads_y;
        if (limits.max_threads_per_block > 0 && total_threads > limits.max_threads_per_block) {
            err("threads per block (" + std::to_string(total_threads) + " = " +
                std::to_string(threads_x) + "x" + std::to_string(threads_y) +
                ") exceeds max_threads_per_block (" +
                std::to_string(limits.max_threads_per_block) + ")");
        }
    }

    // 7. Static shared memory limit for As[tile_m, tile_k] + Bs[tile_k, tile_n]
    if (sched.tile_m > 0 && sched.tile_n > 0 && sched.tile_k > 0) {
        int64_t smem_elems = static_cast<int64_t>(sched.tile_m) * sched.tile_k +
                             static_cast<int64_t>(sched.tile_k) * sched.tile_n;
        int64_t smem_bytes = smem_elems * static_cast<int64_t>(sizeof(float));
        if (limits.max_shared_mem_bytes > 0 && smem_bytes > limits.max_shared_mem_bytes) {
            err("shared memory requirement (" + std::to_string(smem_bytes) +
                " bytes) exceeds max_shared_mem_bytes (" +
                std::to_string(limits.max_shared_mem_bytes) + " bytes)");
        }
    }

    // 8. Concrete problem dimension divisibility
    if (M > 0 && sched.tile_m > 0 && (M % sched.tile_m != 0)) {
        err("problem M (" + std::to_string(M) + ") is not divisible by tile_m (" +
            std::to_string(sched.tile_m) + ")");
    }
    if (N > 0 && sched.tile_n > 0 && (N % sched.tile_n != 0)) {
        err("problem N (" + std::to_string(N) + ") is not divisible by tile_n (" +
            std::to_string(sched.tile_n) + ")");
    }
    if (K > 0 && sched.tile_k > 0 && (K % sched.tile_k != 0)) {
        err("problem K (" + std::to_string(K) + ") is not divisible by tile_k (" +
            std::to_string(sched.tile_k) + ")");
    }

    return res;
}

LegalityResult check_schedule_legality(const Schedule& sched,
                                       const ir::KernelIR& kernel,
                                       const TargetLimits& limits) {
    return check_schedule_legality(sched, kernel.problem_m, kernel.problem_n, kernel.problem_k,
                                   limits);
}

}  // namespace mkc::passes
