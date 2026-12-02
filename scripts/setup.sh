#!/usr/bin/env bash
# Environment & toolchain check script for Matmul Kernel Compiler (NFR-08)
set -euo pipefail

echo "=== Matmul Kernel Compiler Toolchain Check ==="
echo "Pinned minimum / target versions:"
echo "  CMake:       >= 3.20 (tested: 3.29.x)"
echo "  C++:         C++17 (AppleClang >= 15 / GCC >= 11 / Clang >= 15)"
echo "  GoogleTest:  v1.14.0 (fetched via CMake FetchContent)"
echo "  CUDA / nvcc: >= 12.0 (target GPU: NVIDIA Tesla T4, sm_75)"
echo "  Driver:      >= 525.x (on GPU host)"
echo ""

echo "--- Detected local tools ---"
command -v cmake >/dev/null && cmake --version | head -n 1 || echo "cmake: NOT FOUND"
command -v c++ >/dev/null && c++ --version | head -n 1 || echo "c++: NOT FOUND"
if command -v nvcc >/dev/null; then
    nvcc --version | tail -n 2
else
    echo "nvcc: NOT FOUND (CPU-only mode: use -DENABLE_CUDA=OFF)"
fi
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
else
    echo "nvidia-smi: NOT FOUND"
fi

echo ""
echo "--- Suggested build commands ---"
echo "CPU-only build & test:"
echo "  cmake -B build -DENABLE_CUDA=OFF"
echo "  cmake --build build -j"
echo "  ctest --test-dir build --output-on-failure"
echo ""
echo "CUDA build (Tesla T4 / GPU host):"
echo "  cmake -B build-cuda -DENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75"
echo "  cmake --build build-cuda -j"
echo "  ./build-cuda/mkc_bench --csv bench/results/naive_baseline.csv"
