# `mkc` — Matmul Kernel Compiler & Hand-Optimized CUDA SGEMM

[![CPU CI](https://github.com/sharibmasum/matmul/actions/workflows/ci.yml/badge.svg)](https://github.com/sharibmasum/matmul/actions/workflows/ci.yml)
![C++17](https://img.shields.io/badge/C%2B%2B-17-blue)
![CUDA](https://img.shields.io/badge/CUDA-sm__75%20%28Tesla%20T4%29-76B900)
![Tests](https://img.shields.io/badge/tests-54%2F54%20passing-brightgreen)

An open-source **C++17 loop-nest compiler (`mkc`)** and **hand-optimized CUDA SGEMM** suite built from scratch to explore GPU kernel optimization both **manually** (hand-tuned CUDA kernels) and **automatically** (real AST-to-AST compiler passes).

> **Why build both?** Part 1 establishes a hand-tuned CUDA baseline from naive SGEMM to warptiling on an NVIDIA Tesla T4. Part 2 (`mkc`) automates those GPU optimizations in a standalone compiler with a typed loop-nest IR, decoupled JSON schedules, hardware legality checking, deterministic IR dumps, a structural verifier, a CPU-only cooperative IR interpreter, and a deterministic CUDA C backend.

**Documentation:** [Compiler Architecture & Reference (`docs/compiler.md`)](docs/compiler.md) · [Product Requirements (`docs/PRD.md`)](docs/PRD.md) · [Engineering Roadmap (`docs/TICKETS.md`)](docs/TICKETS.md) · [Tesla T4 Benchmark CSV (`bench/results/core_per_pass.csv`)](bench/results/core_per_pass.csv)

---

## Highlights (Verified on NVIDIA Tesla T4, CUDA 13.0)

- **Real IR-to-IR Compiler Pipeline (`compiler/`):** Lowers a canonical 3-loop FP32 GEMM (`C[i,j] += A[i,k] * B[k,j]`) through **5 composable AST passes** (`tiling` → `thread_mapping` → `smem_staging` → `reg_blocking` → `unrolling`) into deterministic `.cuh` CUDA kernels + launch wrappers—zero string templating.
- **Compiler-Generated GPU Performance:** Automatically reaches **3,389.8 GFLOP/s** (`N=2048`) and **76.9% of cuBLAS** (`N=8192`) on a Tesla T4—**16.3× faster** than compiler-generated naive and **55.4× faster** than hand-written naive—using a single unvectorized schedule (`vector_width=1`).
- **Zero Memory Errors & Zero Data Races:** All 5 compiler-generated kernel stages pass NVIDIA `compute-sanitizer` with **0 `memcheck` errors** and **0 `racecheck` hazards** (0 errors, 0 warnings), and pass numerical validation (`|got - ref| <= 1e-3 * max(1, |ref|)`) against both an FP64 CPU reference and cuBLAS across `N = 512–8192`.
- **CPU-Only Testability (54/54 Unit Tests):** Builds and runs all 54 GoogleTest suites on macOS/Linux CI without a GPU—including golden-IR snapshot diffs and a cooperative CPU IR interpreter (`eval_gemm_ir`) that simulates thread blocks, threads, shared memory, registers, and `__syncthreads()` barriers.
- **Hand-Optimized CUDA Baseline (`src/`):** 7-step progression from naive to warptiled SGEMM reaching **6,150.8 GFLOP/s** (`83.4%` of cuBLAS at `N=2048`) and **103.4% of cuBLAS** at `N=4096`.

---

## Architecture (`mkc`)

```mermaid
flowchart LR
    A["Naive GEMM Builder<br/>KernelIR (3-loop AST)"] --> G["Schedule Legality Gate<br/>(divisibility, sm_75 limits)"]
    S["Schedule JSON<br/>(tile, thread, unroll)"] --> G
    G --> P1["1. Tiling<br/>(3 → 6 loops)"]
    P1 --> P2["2. Thread Map<br/>(block/thread + LaunchConfig)"]
    P2 --> P3["3. SMEM Stage<br/>(As/Bs + dual sync)"]
    P3 --> P4["4. Reg Block<br/>(C_reg/A_reg/B_reg outer prod)"]
    P4 --> P5["5. Unroll<br/>(ki, tm, tn)"]
    P5 --> BE["CUDA C Backend<br/>emit_cuda() → .cuh"]
    P1 -. "verify_ir() + dump_ir()" .-> V["Golden-IR Tests &<br/>CPU IR Interpreter"]
    P5 -. "verify_ir() + dump_ir()" .-> V
    BE --> GPU["nvcc + compute-sanitizer<br/>+ cuBLAS Benchmark Harness"]
```

### Example IR Transformation (Before → After 5 Core Passes)

From `build_naive_matmul_ir()` to `tests/golden/05_unrolling.ir` using [`schedules/default_core.json`](schedules/default_core.json) (`128×128×8` block tile, `8×8` register tile per thread, `16×16` threads/block, `unroll_k=8`):

```text
# Input IR (00_initial.ir)                     # Output IR after 5 passes (05_unrolling.ir)
kernel matmul_gen(M, N, K) {                   kernel matmul_gen(M, N, K) {
  in  A: global f32[M, K]                        in  A: global f32[M, K]
  in  B: global f32[K, N]                        in  B: global f32[K, N]
  out C: global f32[M, N]                        out C: global f32[M, N]
                                                 launch grid=(N / 128, M / 128, 1) block=(16, 16, 1)
  for i in 0..M:
    for j in 0..N:                               for bi in 0..M / 128 [block.y]:
      for k in 0..K:                               for bj in 0..N / 128 [block.x]:
        C[i, j] += A[i, k] * B[k, j]                 alloc As: shared f32[128, 8]
}                                                    alloc Bs: shared f32[8, 128]
                                                     for ty in 0..16 [thread.y]:
                                                       for tx in 0..16 [thread.x]:
                                                         alloc C_reg: register f32[8, 8] = 0.0
                                                         alloc A_reg: register f32[8]
                                                         alloc B_reg: register f32[8]
                                                         for ko in 0..K / 8:
                                                           for load_a in ty * 16 + tx..1024 step 256:
                                                             As[load_a / 8, load_a % 8] = A[bi * 128 + load_a / 8, ko * 8 + load_a % 8]
                                                           for load_b in ty * 16 + tx..1024 step 256:
                                                             Bs[load_b / 128, load_b % 128] = B[ko * 8 + load_b / 128, bj * 128 + load_b % 128]
                                                           sync
                                                           for ki in 0..8 [unroll(8)]:
                                                             for tm in 0..8 [unroll(8)]: A_reg[tm] = As[ty * 8 + tm, ki]
                                                             for tn in 0..8 [unroll(8)]: B_reg[tn] = Bs[ki, tx * 8 + tn]
                                                             for tm in 0..8 [unroll(8)]:
                                                               for tn in 0..8 [unroll(8)]:
                                                                 C_reg[tm, tn] += A_reg[tm] * B_reg[tn]
                                                           sync
                                                         for tm in 0..8 [unroll(8)]:
                                                           for tn in 0..8 [unroll(8)]:
                                                             C[bi * 128 + ty * 8 + tm, bj * 128 + tx * 8 + tn] = C_reg[tm, tn]
                                               }
```

---

## Compiler Benchmark Results (Tesla T4, CUDA 13.0)

Captured via [`scripts/run_core_sweep.sh`](scripts/run_core_sweep.sh) and archived in [`bench/results/core_per_pass.csv`](bench/results/core_per_pass.csv) (median CUDA event latency over 5–11 timed runs after warm-up; every cell passed `|got - ref| <= 1e-3 * max(1, |ref|)`):

| Kernel | Variant | N=512 | N=1024 | N=2048 | N=4096 | N=8192 | % cuBLAS (4096 / 8192) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `hand_naive` | Handwritten | 56.1 | 60.6 | 61.3 | 61.6 | 59.4 | 1.5% / 1.6% |
| `mkc_naive_gen` | **Compiler (Naive)** | 342.9 | 228.9 | 207.6 | 202.2 | 179.7 | 4.9% / 5.0% |
| `mkc_core_thread_mapped` | **Compiler (Pass 1–2)** | 39.2 | 39.6 | 41.8 | 38.7 | 33.8 | 0.9% / 0.9% |
| `mkc_core_smem` | **Compiler (Pass 1–3)** | 450.4 | 366.6 | 347.8 | 329.9 | 289.0 | 8.0% / 8.0% |
| `mkc_core_reg_blocked` | **Compiler (Pass 1–4)** | 1506.6 | 2335.6 | 2951.6 | 2524.9 | 2230.0 | 60.9% / 61.6% |
| **`mkc_core_unrolled`** | **Compiler (Pass 1–5)** | **1706.0** | **2759.4** | **3389.8** | **3061.4** | **2783.8** | **73.8% / 76.9%** |
| `hand_warptiling` | Handwritten (Best) | 2241.2 | 4828.7 | 6150.8 | 4288.6 | 3540.5 | 103.4% / 97.8% |
| `cublas` | Vendor (`cublasSgemm`) | 4694.2 | 6199.4 | 7373.9 | 4148.6 | 3619.6 | 100.0% / 100.0% |

*All throughput values are in **GFLOP/s** (`2 * N³ / time`). Schedule for Core stages: `tm128_tn128_tk8_rm8_rn8_uk8_vw1`.*

### Engineering Takeaways
- **Why `thread_mapped` dips before `reg_blocking`:** Splitting into `8×8` per-thread micro-tiles without register accumulators causes strided global read-modify-writes to `C` on every K step. Once `reg_blocking` promotes `C_reg[8][8]` to registers and switches to outer-product FMA, throughput jumps **7.5–8.5×**.
- **Why `unrolling` adds +13–25%:** Fully unrolling constant `tm`/`tn` loops lets `nvcc` resolve every register array index statically, eliminating local-memory register spills.
- **What closes the remaining gap to `hand_warptiling` / cuBLAS (Milestone M3):**
  1. **`float4` vectorized global/shared loads (`MKC-015`)** — current Core schedule uses scalar `vector_width=1`.
  2. **Per-size schedule autotuning (`MKC-017`)** — `128×128` tiles only launch `4×4 = 16` blocks at `N=512` (under-utilizing a 40-SM T4).

---

## Quick Start

### 1. Build & Run CPU-Only Compiler Tests (macOS / Linux — No GPU Required)

```bash
cmake -B build -DENABLE_CUDA=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
```

Compile a schedule into a CUDA `.cuh` kernel and inspect every intermediate IR stage:

```bash
./build/mkc compile \
  --schedule schedules/default_core.json \
  --name matmul_core_unrolled \
  --dump-dir build/ir_dumps \
  --out build/mkc_core_unrolled.cuh
```

### 2. Full GPU Verification, Sanitizer & Benchmark Sweep (NVIDIA Tesla T4 / `nvcc`)

```bash
./scripts/run_core_sweep.sh
```

This builds with `-DENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75`, runs all 54 unit tests, runs `compute-sanitizer` (`memcheck` and `racecheck`) on every generated stage, benchmarks `N = 512..8192` against cuBLAS & hand-written baselines, and writes `bench/results/core_per_pass.csv`.

Check your local toolchain versions with `./scripts/setup.sh`.

---

## Project Status & Roadmap

| Milestone | Scope | Status |
| :--- | :--- | :---: |
| **M0 — Foundation** (`MKC-001`–`002`) | C++17/CMake build, CPU-only GitHub Actions CI, living docs | ✅ Complete |
| **M1 — Minimum Compiler** (`MKC-003`–`006`) | Loop-nest IR, deterministic printer & verifier, CUDA backend v1, CPU ref + cuBLAS CSV harness | ✅ Complete |
| **M2 — Core Optimization Passes** (`MKC-007`–`014`) | Schedule JSON + `sm_75` legality checker, PassManager, 5 AST passes (`tiling`, `thread_mapping`, `smem_staging`, `reg_blocking`, `unrolling`), `compute-sanitizer` & Tesla T4 sweep | ✅ Complete |
| **M3 — Vectorization, Frontends & Autotuner** (`MKC-015`–`018`) | `float4` vectorized-load pass, C++ builder API, schedule autotuner + cache, `.mkc` mini-language parser | 🚧 Next |
| **M4 — Analysis & Plots** (`MKC-019`–`020`) | Full autotuned sweep, 4-way comparison plots, `docs/results.md` | ⬜ Planned |
| **M5 — Stretch Backends & Fusion** (`MKC-021`–`023`) | Epilogue fusion (bias + ReLU), LLVM IR → NVPTX backend, OpenCL backend | ⬜ Planned |

See [`docs/TICKETS.md`](docs/TICKETS.md) for the full ticket-by-ticket tracker.

---

## Hand-Optimized CUDA SGEMM Baseline (`src/`)

Before automating optimizations in `mkc`, `src/kernels/` implements 7 progressive hand-written FP32 SGEMM kernels (`C = alpha * A @ B + beta * C`) benchmarked on an NVIDIA Tesla T4 (CUDA 13.0) against `cublasSgemm`:

### Progression Across `N = 512–8192` (GFLOP/s)

| N | Naive | Coal. | SMEM | 1D | 2D | Vec. | Warp | cuBLAS | Warp % cuBLAS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 37.8 | 515.2 | 651.6 | 1226.7 | 1262.9 | 1407.9 | 1458.1 | 3378.1 | 43.2% |
| 1024 | 57.5 | 776.1 | 849.9 | 1672.9 | 2880.3 | 3352.2 | 4064.8 | 5584.8 | 72.8% |
| 2048 | 61.3 | 598.1 | 861.8 | 1933.0 | 3617.4 | 3790.0 | 4724.2 | 5548.0 | 85.2% |
| 4096 | 62.0 | 581.7 | 900.6 | 1866.6 | 3309.3 | 3655.2 | 4278.3 | 3952.7 | 108.2% |
| 8192 | 60.2 | 461.2 | 749.1 | 1519.1 | 2436.5 | 2966.9 | 3305.9 | 3012.1 | 109.8% |

<details>
<summary><strong>Deep Dive: All 7 Hand-Written Kernels &amp; Compile-Time Autotuner Sweep</strong></summary>

1. **Naive (`src/kernels/01_naive.cuh`):** One thread per `C[row, col]` with `threadIdx.x` mapped to rows → uncoalesced warp reads (~1% of cuBLAS).
2. **Global Memory Coalescing (`02_gmem_coalescing.cuh`):** Swap `threadIdx.x` to columns so a warp reads 32 consecutive floats in a single 128-byte transaction (**10–15× jump**, zero algorithm change).
3. **Shared-Memory Blocking (`03_smem_blocking.cuh`):** Cooperatively stages `32×32` tiles into `__shared__` memory, cutting global traffic by `TILE` but remaining shared-memory load bound.
4. **1D Blocktiling (`04_1d_blocktiling.cuh`):** Each thread computes `TM=8` outputs in registers, reusing each `Bs` load `TM` times.
5. **2D Blocktiling (`05_2d_blocktiling.cuh`):** Each thread computes an `8×8` output tile via outer products in 64 registers, roughly doubling throughput over 1D.
6. **Vectorized Memory Access (`06_vectorize.cuh`):** Uses 128-bit `float4` global loads/stores and transposes `As` on store so inner shared loads are contiguous `LDS.128`.
7. **Warptiling (`08_warptiling.cuh`):** Adds a warp-tile level (`64×64` per warp, 9 template parameters validated via `static_assert`) for better register-cache and SMEM locality. At `N=4096/8192`, this tuned shape edges past cuBLAS's heuristic kernel choice on Tesla T4.

**Compile-Time Template Autotuner (`src/autotune.cu`, `N = 4096`, cuBLAS = `4191.0` GFLOP/s):**

| BM | BN | BK | TM | TN | threads | GFLOP/s | ok |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 128 | 128 | 8 | 8 | 8 | 256 | 3696.6 | YES |
| 128 | 128 | 16 | 8 | 8 | 256 | 3660.5 | YES |
| 128 | 128 | 32 | 8 | 8 | 256 | 3553.1 | YES |
| 64 | 64 | 16 | 4 | 4 | 256 | 2585.9 | YES |
| 64 | 64 | 16 | 8 | 8 | 64 | 2823.4 | YES |
| 128 | 64 | 8 | 8 | 8 | 128 | 3185.0 | YES |
| 64 | 128 | 8 | 8 | 8 | 128 | 3170.7 | YES |
| **128** | **128** | **16** | **8** | **4** | **512** | **3828.2** | **YES** |
| 128 | 128 | 16 | 4 | 8 | 512 | 2650.7 | YES |
| 128 | 128 | 8 | 4 | 8 | - | skipped (`if constexpr`) | - |

</details>

---

## Repository Layout

```text
.
├── CMakeLists.txt              # C++17 CPU-only & optional CUDA (sm_75) build
├── .github/workflows/ci.yml    # Automated CPU-only CI (Ubuntu & macOS, 54 tests + CLI smoke)
├── compiler/
│   ├── ir/                     # Loop-nest IR AST, deterministic printer, structural verifier
│   ├── passes/                 # Schedule JSON, sm_75 legality gate, PassManager, 5 Core passes
│   ├── backend/                # Deterministic CUDA C emitter (emit_cuda)
│   ├── cli/                    # mkc command-line compiler driver
│   ├── frontend/               # C++ builder API & .mkc text parser (M3)
│   └── autotune/               # Schedule search & per-size cache (M3)
├── schedules/
│   └── default_core.json       # Core schedule (128x128x8 tile, 8x8 thread, unroll_k=8)
├── bench/
│   ├── cpu_ref.hpp             # FP64-accumulated CPU reference & tolerance validator
│   ├── harness.cu              # Integrated CPU ref + cuBLAS + handwritten + mkc CSV harness
│   └── results/
│       └── core_per_pass.csv   # Recorded Tesla T4 per-pass benchmark sweep (N=512..8192)
├── src/                        # Hand-written SGEMM kernels (01_naive → 08_warptiling) & autotuner
├── tests/                      # 13 GoogleTest suites (54 tests), golden IR snapshots & CPU IR interpreter
├── scripts/                    # setup.sh (toolchain check) & run_core_sweep.sh (T4 sweep automation)
└── docs/                       # PRD.md, compiler.md, TICKETS.md
```

---

## Contributing

Contributions, issues, and benchmark runs on other NVIDIA architectures (`sm_80`, `sm_86`, `sm_89`, `sm_90`) are welcome! Check [`docs/TICKETS.md`](docs/TICKETS.md) for open Milestone M3–M5 tickets (such as `MKC-015` vectorized loads or `MKC-016` C++ Builder API), and make sure `ctest --test-dir build --output-on-failure` passes cleanly before opening a PR.
