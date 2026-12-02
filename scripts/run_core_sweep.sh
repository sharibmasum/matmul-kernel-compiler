#!/usr/bin/env bash
set -euo pipefail

# Core Tier (M2 / MKC-014) GPU verification, sanitizer, benchmark sweep, and Nsight profiling.
# Intended to be run on an NVIDIA Tesla T4 (sm_75) host with CUDA Toolkit >= 12.0.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build-cuda"
RESULTS_DIR="${ROOT_DIR}/bench/results"
CSV_OUT="${RESULTS_DIR}/core_per_pass.csv"

mkdir -p "${RESULTS_DIR}"

echo "==> [1/5] Configuring and building CUDA targets (sm_75)..."
cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
  -DENABLE_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build "${BUILD_DIR}" -j

echo "==> [2/5] Running CPU-only compiler unit tests..."
ctest --test-dir "${BUILD_DIR}" --output-on-failure

echo "==> [3/5] Running compute-sanitizer (memcheck + racecheck) on all Core pass stages..."
compute-sanitizer --tool memcheck --error-exitcode 1 \
  "${BUILD_DIR}/mkc_bench" --sanitizer-only
compute-sanitizer --tool racecheck --error-exitcode 1 \
  "${BUILD_DIR}/mkc_bench" --sanitizer-only

echo "==> [4/5] Running Core per-pass benchmark sweep (N=512..8192) -> ${CSV_OUT}..."
"${BUILD_DIR}/mkc_bench" --csv "${CSV_OUT}"

echo "==> [5/5] Capturing Nsight Compute metrics for matmul_core_unrolled (if ncu is available)..."
if command -v ncu >/dev/null 2>&1; then
  ncu --kernel-name matmul_core_unrolled --launch-skip 1 --launch-count 1 \
    --set full "${BUILD_DIR}/mkc_bench" --sizes 4096 \
    > "${RESULTS_DIR}/ncu_core_unrolled.txt" 2>&1 || true
  echo "Saved Nsight Compute output to ${RESULTS_DIR}/ncu_core_unrolled.txt"
else
  echo "ncu not found in PATH; skipping Nsight Compute capture."
fi

echo "==> Done. Benchmark results written to ${CSV_OUT}"
