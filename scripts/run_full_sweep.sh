#!/usr/bin/env bash
set -euo pipefail

# Full Tier (M3/M4 / MKC-019) GPU verification, sanitizer, vectorized + autotuned sweep, and plots.
# Intended to be run on an NVIDIA Tesla T4 (sm_75) host with CUDA Toolkit >= 12.0.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build-cuda"
RESULTS_DIR="${ROOT_DIR}/bench/results"
CSV_OUT="${RESULTS_DIR}/full_autotuned.csv"

mkdir -p "${RESULTS_DIR}/plots"

echo "==> [1/5] Configuring and building CUDA targets (sm_75)..."
cmake -S "${ROOT_DIR}" -B "${BUILD_DIR}" \
  -DENABLE_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build "${BUILD_DIR}" -j

echo "==> [2/5] Running CPU-only compiler unit tests..."
ctest --test-dir "${BUILD_DIR}" --output-on-failure

echo "==> [3/5] Running compute-sanitizer (memcheck + racecheck) on Core + Full vec4 kernels..."
compute-sanitizer --tool memcheck --error-exitcode 1 \
  "${BUILD_DIR}/mkc_bench" --sanitizer-only
compute-sanitizer --tool racecheck --error-exitcode 1 \
  "${BUILD_DIR}/mkc_bench" --sanitizer-only

echo "==> [4/5] Running Full per-pass + float4 + autotuned sweep (N=512..8192) -> ${CSV_OUT}..."
"${BUILD_DIR}/mkc_bench" --csv "${CSV_OUT}"

echo "==> [5/5] Generating 4-way and per-pass comparison plots..."
if command -v python3 >/dev/null 2>&1; then
  python3 "${ROOT_DIR}/bench/plot_results.py" "${CSV_OUT}" --out-dir "${RESULTS_DIR}/plots" || true
fi

echo "==> Done. Full benchmark results written to ${CSV_OUT}"
