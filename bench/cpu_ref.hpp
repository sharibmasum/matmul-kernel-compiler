#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace mkc::bench {

struct ValidationResult {
    bool ok = true;
    double max_abs_error = 0.0;
    size_t first_bad_index = 0;
};

// Row-major CPU reference GEMM: C[M, N] = A[M, K] * B[K, N]
// Accumulates in FP64 internally to avoid catastrophic cancellation on small/medium checks.
inline void cpu_matmul_ref(int M, int N, int K, const float* A, const float* B, float* C) {
    for (int i = 0; i < M; ++i) {
        const float* a_row = A + static_cast<size_t>(i) * K;
        float* c_row = C + static_cast<size_t>(i) * N;
        for (int j = 0; j < N; ++j) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(a_row[k]) *
                       static_cast<double>(B[static_cast<size_t>(k) * N + j]);
            }
            c_row[j] = static_cast<float>(acc);
        }
    }
}

// Row-major CPU reference GEMM with optional fused bias-add (broadcast along rows) and ReLU:
//   C[i, j] = max(A[i, :] * B[:, j] + (bias ? bias[j] : 0), 0)
inline void cpu_matmul_epilogue_ref(int M,
                                    int N,
                                    int K,
                                    const float* A,
                                    const float* B,
                                    const float* bias,
                                    bool apply_relu,
                                    float* C) {
    for (int i = 0; i < M; ++i) {
        const float* a_row = A + static_cast<size_t>(i) * K;
        float* c_row = C + static_cast<size_t>(i) * N;
        for (int j = 0; j < N; ++j) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(a_row[k]) *
                       static_cast<double>(B[static_cast<size_t>(k) * N + j]);
            }
            if (bias != nullptr) {
                acc += static_cast<double>(bias[j]);
            }
            if (apply_relu && acc < 0.0) {
                acc = 0.0;
            }
            c_row[j] = static_cast<float>(acc);
        }
    }
}

// Validate `got` against `ref` using the locked NFR-01 tolerance:
//   |got[i] - ref[i]| <= 1e-3 * max(1.0, |ref[i]|)
inline ValidationResult validate_outputs(const float* got,
                                         const float* ref,
                                         size_t count,
                                         double rel_tol = 1e-3) {
    ValidationResult res;
    for (size_t i = 0; i < count; ++i) {
        double g = static_cast<double>(got[i]);
        double r = static_cast<double>(ref[i]);
        if (!std::isfinite(g) || !std::isfinite(r)) {
            if (res.ok) {
                res.ok = false;
                res.first_bad_index = i;
            }
            res.max_abs_error = INFINITY;
            continue;
        }
        double err = std::fabs(g - r);
        if (err > res.max_abs_error) {
            res.max_abs_error = err;
        }
        double limit = rel_tol * std::max(1.0, std::fabs(r));
        if (err > limit && res.ok) {
            res.ok = false;
            res.first_bad_index = i;
        }
    }
    return res;
}

}  // namespace mkc::bench
