# Engineering Roadmap & Build Tickets

**Specification:** [Product Requirements Document (PRD)](PRD.md) · **Architecture:** [Compiler Reference](compiler.md)  
**Stack:** C++17 · CMake · GoogleTest · CUDA (`nvcc`, Tesla T4 `sm_75`)

---

## Overview

This roadmap tracks the incremental construction of the Matmul Kernel Compiler (`mkc`) from `MKC-001` through `MKC-023`. Each milestone ends at a **Gate** — a complete, verifiable deliverable.

### Definition of Done (for every optimization pass)
1. **Real IR transformation** — mutates `KernelIR` AST nodes directly (never string-templates CUDA).
2. **Before/after IR dumps** — deterministic, human-readable text output (`NFR-03`, `NFR-07`).
3. **CPU-only golden-IR unit test** — `input IR → expected output IR` passing without a GPU (`NFR-02`).
4. **Verification** — passes `verify_ir()` and numeric check within `|got - ref| <= 1e-3 * max(1.0, |ref|)` (`FR-12`, `NFR-01`, matching [`src/common.cuh`](../src/common.cuh)).
5. **Living documentation** — [`docs/compiler.md`](compiler.md) updated in the same commit (`NFR-09`).

---

## Progress Summary

| Ticket | Title | Milestone | Tier | Pri | Status | Depends On |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| `MKC-001` | CMake C++17 build, repo layout & test framework | M0 | Minimum | P0 | ✅ Done | — |
| `MKC-002` | CPU-only CI workflow & `docs/compiler.md` scaffold | M0 | Minimum | P0 | ✅ Done | `MKC-001` |
| `MKC-003` | Loop-nest IR data structures & naive matmul constructor | M1 | Minimum | P0 | ✅ Done | `MKC-001` |
| `MKC-004` | Deterministic IR text dumper & IR verifier | M1 | Minimum | P0 | ✅ Done | `MKC-003` |
| `MKC-005` | CUDA C backend v1 (naive kernel + launch config) | M1 | Minimum | P0 | ✅ Done | `MKC-004` |
| `MKC-006` | CPU reference check & benchmark harness integration (CSV) | M1 | Minimum | P0 | ✅ Done | `MKC-005` |
| `MKC-007` | Schedule schema, JSON parser & legality checker | M2 | Core | P1 | ✅ Done | `MKC-004` |
| `MKC-008` | Pass manager, dump pipeline & golden-IR test harness | M2 | Core | P1 | ✅ Done | `MKC-004`, `MKC-007` |
| `MKC-009` | Tiling pass (`i, j, k` loop splitting) | M2 | Core | P1 | ✅ Done | `MKC-008` |
| `MKC-010` | Thread-mapping pass (`blockIdx` / `threadIdx` binding) | M2 | Core | P1 | ✅ Done | `MKC-009` |
| `MKC-011` | Shared-memory staging pass + `__syncthreads()` | M2 | Core | P1 | ✅ Done | `MKC-010` |
| `MKC-012` | Register-blocking pass (per-thread `C` tile) | M2 | Core | P1 | ✅ Done | `MKC-011` |
| `MKC-013` | Inner-loop unrolling pass | M2 | Core | P1 | ✅ Done | `MKC-012` |
| `MKC-014` | Core tier benchmark sweep, sanitizer & Nsight profiling | M2 | Core | P1 | ✅ Done | `MKC-006`, `MKC-013` |
| `MKC-015` | Vectorized-load pass (`float4`) | M3 | Full | P2 | ✅ Done | `MKC-013` |
| `MKC-016` | C++ Builder-API frontend (`Buffer`, `matmul`, `compile`) | M3 | Full | P2 | ✅ Done | `MKC-008` |
| `MKC-017` | Schedule autotuner & per-size cache | M3 | Full | P2 | ✅ Done | `MKC-014`, `MKC-015`, `MKC-016` |
| `MKC-018` | Text mini-language frontend (matmul + schedule parser) | M3 | Full | P2 | ✅ Done | `MKC-016` |
| `MKC-019` | Full autotuned sweep (`N=512–8192`) & 4-way comparison plots | M4 | Full | P2 | ✅ Done | `MKC-017` |
| `MKC-020` | Results write-up (`docs/results.md`) & README update | M4 | Full | P2 | ✅ Done | `MKC-019` |
| `MKC-021` | Stretch: Matmul + bias-add + ReLU fusion pass | M5 | Stretch | P3 | ✅ Done | `MKC-015` |
| `MKC-022` | Stretch: LLVM IR → NVPTX backend | M5 | Stretch | P3 | ✅ Done | `MKC-015` |
| `MKC-023` | Stretch: OpenCL backend | M5 | Stretch | P3 | ✅ Done | `MKC-015` |

*Milestones M0–M2 (`MKC-001` through `MKC-014`) are complete and verified on NVIDIA Tesla T4 (`CUDA 13.0`, `sm_75`): `54/54` unit tests passing, `compute-sanitizer` `memcheck` (0 errors) and `racecheck` (0 hazards), and per-pass sweep archived in [`bench/results/core_per_pass.csv`](../bench/results/core_per_pass.csv) reaching `3389.8` GFLOP/s (`N=2048`) and `76.9%` of cuBLAS (`N=8192`).*

---

## Milestone M0 — Project Scaffolding, Build System & CI (Minimum / P0)

### `MKC-001` — CMake C++17 Build, Repo Layout & Test Framework
- **Status:** ✅ Done · **Tier / Pri:** Minimum / P0 · **PRD:** `NFR-08`, §3, §10, §11
- **Goal:** Establish the repository layout, CMake C++17 build (decoupling CPU-only compiler targets from optional CUDA targets so unit tests run on macOS/Linux CI without a GPU), and GoogleTest integration.
- **Files:** [`CMakeLists.txt`](../CMakeLists.txt), [`scripts/setup.sh`](../scripts/setup.sh), [`tests/test_smoke.cpp`](../tests/test_smoke.cpp), [`src/kernels/`](../src/kernels/) (preserved untouched).
- **Acceptance Criteria:**
  - [x] `cmake -B build -DENABLE_CUDA=OFF && cmake --build build && ctest --test-dir build` succeeds on a CPU-only machine.
  - [x] `-DENABLE_CUDA=ON` configures CUDA targets cleanly for `nvcc` (`sm_75`).
  - [x] GoogleTest (`v1.14.0`) integrated via `FetchContent` with passing smoke test.
  - [x] Toolchain versions documented/pinned (`NFR-08`).

### `MKC-002` — CPU-Only CI Workflow & `docs/compiler.md` Scaffold
- **Status:** ✅ Done · **Tier / Pri:** Minimum / P0 · **PRD:** `NFR-02`, `NFR-09`, §10
- **Goal:** Run the CPU-only build and test suite automatically on every push/PR, and establish the living compiler architecture document.
- **Files:** [`.github/workflows/ci.yml`](../.github/workflows/ci.yml), [`docs/compiler.md`](compiler.md).
- **Acceptance Criteria:**
  - [x] GitHub Actions builds with `-DENABLE_CUDA=OFF` and runs `ctest` on push/PR (`ubuntu-latest` & `macos-latest`).
  - [x] `docs/compiler.md` documents the pipeline, locked decisions, and build/test commands.

---

## Milestone M1 — Minimum Viable Compiler: Naive IR → CUDA → Harness (Minimum / P0)

### `MKC-003` — Loop-Nest IR Data Structures & Naive Matmul Constructor
- **Status:** ✅ Done · **Tier / Pri:** Minimum / P0 · **PRD:** `FR-01`, §3, §8.3
- **Goal:** Implement the core loop-nest IR representing FP32 row-major GEMM (`C[i,j] += A[i,k] * B[k,j]`) and supporting future tiled, staged, and register-blocked forms.
- **Files:** [`compiler/ir/ir.hpp`](../compiler/ir/ir.hpp), [`compiler/ir/ir.cpp`](../compiler/ir/ir.cpp), [`tests/test_ir_basic.cpp`](../tests/test_ir_basic.cpp).
- **Acceptance Criteria:**
  - [x] IR represents typed buffers (`FP32`, `FP32x4`), memory scopes (`Global`, `Shared`, `Register`), explicit loops, index expressions, loads/stores/accumulates, buffer allocations, and `Sync` barriers.
  - [x] `build_naive_matmul_ir(M, N, K)` constructs `for i in 0..M: for j in 0..N: for k in 0..K: C[i, j] += A[i, k] * B[k, j]`.
  - [x] Unit tests verify construction and AST traversal.
  - [x] `docs/compiler.md` updated with IR node reference.

### `MKC-004` — Deterministic IR Text Dumper & IR Verifier
- **Status:** ✅ Done · **Tier / Pri:** Minimum / P0 · **PRD:** `FR-02`, `FR-12`, `NFR-03`, `NFR-07`
- **Goal:** Provide a clean, deterministic text dump for golden-IR tests and deliverables, plus a structural well-formedness verifier.
- **Files:** [`compiler/ir/printer.hpp`](../compiler/ir/printer.hpp), [`compiler/ir/printer.cpp`](../compiler/ir/printer.cpp), [`compiler/ir/verifier.hpp`](../compiler/ir/verifier.hpp), [`compiler/ir/verifier.cpp`](../compiler/ir/verifier.cpp), [`tests/test_ir_printer_verifier.cpp`](../tests/test_ir_printer_verifier.cpp).
- **Acceptance Criteria:**
  - [x] `dump_ir(const KernelIR&)` prints clean, indented, deterministic text (memory scopes, bounds, bindings, unroll annotations, `alloc`, `sync`).
  - [x] Repeated calls to `dump_ir()` produce byte-identical strings (`NFR-07`).
  - [x] `verify_ir(const KernelIR&)` catches undeclared variables/buffers, index rank mismatches, const-buffer writes, invalid loop bounds/steps, and `Sync` outside device/block context.
  - [x] Unit tests cover valid IR dumps and every verifier failure mode.

### `MKC-005` — CUDA C Backend v1 (Naive Kernel + Launch Config)
- **Status:** ✅ Done · **Tier / Pri:** Minimum / P0 · **PRD:** `FR-03`, `NFR-07`
- **Goal:** Lower verified `KernelIR` into a compilable `.cuh` CUDA kernel and host launch helper, exposed via the `mkc` CLI.
- **Files:** [`compiler/backend/cuda_codegen.hpp`](../compiler/backend/cuda_codegen.hpp), [`compiler/backend/cuda_codegen.cpp`](../compiler/backend/cuda_codegen.cpp), [`compiler/cli/mkc.cpp`](../compiler/cli/mkc.cpp), [`tests/test_cuda_codegen_naive.cpp`](../tests/test_cuda_codegen_naive.cpp).
- **Acceptance Criteria:**
  - [x] Emits `__global__ void <name>(int M, int N, int K, const float* A, const float* B, float* C)` and `launch_<name>(...)`.
  - [x] Maps unbound outer `i, j` loops to a 2D `dim3(16, 16, 1)` grid/block with bounds guards and idempotent `C[i * N + j] = 0.0f` initialization.
  - [x] Output is byte-identical across repeated runs (`NFR-07`).
  - [x] CPU-only golden test verifies emitted CUDA text and rejects invalid IR.
  - [x] Verify clean `nvcc` compilation on GPU host (verified on Tesla T4, `nvcc 13.0.88`).

### `MKC-006` — CPU Reference Check & Benchmark Harness Integration (CSV)
- **Status:** ✅ Done · **Tier / Pri:** Minimum / P0 · **PRD:** `FR-04`, `NFR-01`, `NFR-04`, `NFR-05`, §8.4
- **Goal:** Validate compiler-generated kernels against an FP64-accumulated CPU reference on small/rectangular sizes and against cuBLAS across `N = 512–8192`, reporting median latency and standardized CSV output.
- **Files:** [`bench/cpu_ref.hpp`](../bench/cpu_ref.hpp), [`bench/harness.cu`](../bench/harness.cu), [`src/common.cuh`](../src/common.cuh), [`tests/test_cpu_ref.cpp`](../tests/test_cpu_ref.cpp).
- **Acceptance Criteria:**
  - [x] CPU reference (`bench/cpu_ref.hpp`) validates square (`64`, `128`) and rectangular (`73x117x59`) cases; unit-tested on CPU.
  - [x] Uses `|got - ref| <= 1e-3 * max(1.0, |ref|)`, logs `max_abs_error`, and rejects failing kernels (`NFR-01`).
  - [x] `timeMS()` in [`src/common.cuh`](../src/common.cuh) upgraded to warm-up + **median** of repeated timed runs (`NFR-05`).
  - [x] Writes CSV with hardware/toolchain metadata header and columns `kernel,variant,schedule_id,N,time_ms_median,gflops,pct_of_cublas,max_abs_error`.
  - [x] Run `mkc_bench` on Tesla T4 and record baseline CSV across `N = 512–8192` ([`bench/results/core_per_pass.csv`](../bench/results/core_per_pass.csv)).

> ### Milestone M1 Gate (Minimum Tier)
> Naive matmul IR builds, dumps cleanly, passes the IR verifier, lowers deterministically to CUDA, and integrates with the CPU-reference + cuBLAS CSV benchmark harness.

---

## Milestone M2 — Core Optimization Passes & Schedule Checker (Core / P1)

### `MKC-007` — Schedule Schema, JSON Parser & Legality Checker
- **Status:** ✅ Done · **Tier / Pri:** Core / P1 · **PRD:** `FR-05`, `FR-11`, §8.2 · **Depends on:** `MKC-004`
- **Goal:** Define the schedule data structure (`tile_m`, `tile_n`, `tile_k`, `thread_m`, `thread_n`, `unroll_k`, `vector_width`) separate from the algorithm, parse from JSON, and reject illegal schedules (non-positive values, non-divisible dimensions, `> 1024` threads/block, `> 49152` bytes shared memory, invalid vector width) before any pass runs.
- **Files:** [`compiler/passes/schedule.hpp`](../compiler/passes/schedule.hpp), [`compiler/passes/schedule.cpp`](../compiler/passes/schedule.cpp), [`compiler/passes/legality.hpp`](../compiler/passes/legality.hpp), [`compiler/passes/legality.cpp`](../compiler/passes/legality.cpp), [`tests/test_legality.cpp`](../tests/test_legality.cpp).

### `MKC-008` — Pass Manager, Dump Pipeline & Golden-IR Test Harness
- **Status:** ✅ Done · **Tier / Pri:** Core / P1 · **PRD:** `FR-12`, `NFR-02`, `NFR-03` · **Depends on:** `MKC-004`, `MKC-007`
- **Goal:** Implement `Pass` interface and `PassManager` that runs legality checking, executes passes sequentially with `verify_ir()` after each pass, writes numbered IR dumps (`00_initial.ir`, `01_tiling.ir`, ...), supports stopping after any named pass, and provides a golden-IR diff helper.
- **Files:** [`compiler/passes/pass_manager.hpp`](../compiler/passes/pass_manager.hpp), [`compiler/passes/pass_manager.cpp`](../compiler/passes/pass_manager.cpp), [`tests/test_utils.hpp`](../tests/test_utils.hpp), [`tests/golden/README.md`](../tests/golden/README.md), [`tests/test_pass_manager.cpp`](../tests/test_pass_manager.cpp).

### `MKC-009` — Tiling Pass (`i, j, k` Loop Splitting)
- **Status:** ✅ Done · **Tier / Pri:** Core / P1 · **PRD:** `FR-06`, `NFR-02`, `NFR-09` · **Depends on:** `MKC-008`
- **Goal:** Transform `(i, j, k)` into a 6-level tiled loop nest `(bi, bj, ko, ti, tj, ki)` using `tile_m`, `tile_n`, `tile_k` and rewrite index expressions.
- **Files:** [`compiler/passes/tiling.hpp`](../compiler/passes/tiling.hpp), [`compiler/passes/tiling.cpp`](../compiler/passes/tiling.cpp), [`tests/test_pass_tiling.cpp`](../tests/test_pass_tiling.cpp), [`tests/golden/01_tiling.ir`](../tests/golden/01_tiling.ir).

### `MKC-010` — Thread-Mapping Pass (`blockIdx` / `threadIdx` Binding)
- **Status:** ✅ Done · **Tier / Pri:** Core / P1 · **PRD:** `FR-07`, `NFR-02`, `NFR-09` · **Depends on:** `MKC-009`
- **Goal:** Bind `bi`/`bj` to `blockIdx.y`/`blockIdx.x` and inner thread loops to `threadIdx.y`/`threadIdx.x` (coalescing `j` along `threadIdx.x`), populating `KernelIR::launch_config`.
- **Files:** [`compiler/passes/thread_mapping.hpp`](../compiler/passes/thread_mapping.hpp), [`compiler/passes/thread_mapping.cpp`](../compiler/passes/thread_mapping.cpp), [`compiler/passes/ir_utils.hpp`](../compiler/passes/ir_utils.hpp), [`tests/test_pass_thread_mapping.cpp`](../tests/test_pass_thread_mapping.cpp), [`tests/golden/02_thread_mapping.ir`](../tests/golden/02_thread_mapping.ir).

### `MKC-011` — Shared-Memory Staging Pass + Synchronization
- **Status:** ✅ Done (CPU + Tesla T4 `compute-sanitizer` verified: 0 memcheck errors, 0 racecheck hazards) · **Tier / Pri:** Core / P1 · **PRD:** `FR-08`, `NFR-02`, `NFR-09`, §9 · **Depends on:** `MKC-010`
- **Goal:** Allocate `__shared__` tiles `As[tile_m, tile_k]` and `Bs[tile_k, tile_n]`, emit cooperative global → shared loads inside `ko`, insert `Sync()` barriers before and after inner compute, and verify zero errors under `compute-sanitizer` (`memcheck` & `racecheck`).
- **Files:** [`compiler/passes/smem_staging.hpp`](../compiler/passes/smem_staging.hpp), [`compiler/passes/smem_staging.cpp`](../compiler/passes/smem_staging.cpp), [`tests/test_pass_smem_staging.cpp`](../tests/test_pass_smem_staging.cpp), [`tests/golden/03_smem_staging.ir`](../tests/golden/03_smem_staging.ir).

### `MKC-012` — Register-Blocking Pass (Per-Thread `C` Tile)
- **Status:** ✅ Done · **Tier / Pri:** Core / P1 · **PRD:** `FR-09`, `NFR-02`, `NFR-09` · **Depends on:** `MKC-011`
- **Goal:** Allocate `Register`-scoped `C_reg[thread_m, thread_n]`, accumulate outer products inside `ki`, and write back to global `C` once after the `ko` loop.
- **Files:** [`compiler/passes/reg_blocking.hpp`](../compiler/passes/reg_blocking.hpp), [`compiler/passes/reg_blocking.cpp`](../compiler/passes/reg_blocking.cpp), [`tests/test_pass_reg_blocking.cpp`](../tests/test_pass_reg_blocking.cpp), [`tests/golden/04_reg_blocking.ir`](../tests/golden/04_reg_blocking.ir).

### `MKC-013` — Inner-Loop Unrolling Pass
- **Status:** ✅ Done · **Tier / Pri:** Core / P1 · **PRD:** `FR-10`, `NFR-02`, `NFR-09` · **Depends on:** `MKC-012`
- **Goal:** Apply schedule-driven `unroll_k` annotations/unrolling to inner compute loops.
- **Files:** [`compiler/passes/unrolling.hpp`](../compiler/passes/unrolling.hpp), [`compiler/passes/unrolling.cpp`](../compiler/passes/unrolling.cpp), [`compiler/cli/mkc.cpp`](../compiler/cli/mkc.cpp), [`tests/test_pass_unrolling.cpp`](../tests/test_pass_unrolling.cpp), [`tests/golden/05_unrolling.ir`](../tests/golden/05_unrolling.ir).

### `MKC-014` — Core Tier Benchmark Sweep, Sanitizer & Nsight Profiling
- **Status:** ✅ Done (Tesla T4 sweep & `compute-sanitizer` passed; CSV archived) · **Tier / Pri:** Core / P1 · **PRD:** `FR-04`, `NFR-04`, `NFR-05`, §10 · **Depends on:** `MKC-006`, `MKC-013`
- **Goal:** Benchmark each pass stage across `N = 512–8192` on Tesla T4, verify all pass `compute-sanitizer`, and document bottleneck notes to guide M3.
- **Files:** [`schedules/default_core.json`](../schedules/default_core.json), [`scripts/run_core_sweep.sh`](../scripts/run_core_sweep.sh), [`bench/harness.cu`](../bench/harness.cu), [`bench/results/core_per_pass.csv`](../bench/results/core_per_pass.csv), [`CMakeLists.txt`](../CMakeLists.txt), [`tests/test_core_pipeline_e2e.cpp`](../tests/test_core_pipeline_e2e.cpp).

> ### Milestone M2 Gate (Core Tier) — Passed on Tesla T4 (`CUDA 13.0`, `sm_75`)
> All 5 Core optimization passes (`tiling`, `thread_mapping`, `smem_staging`, `reg_blocking`, `unrolling`) pass `54/54` CPU unit tests, `compute-sanitizer` (`0` memcheck errors, `0` racecheck hazards), and cuBLAS/CPU-reference accuracy checks across `N = 512–8192`. `mkc_core_unrolled` reaches **3,389.8 GFLOP/s** (`N=2048`) and **76.9% of cuBLAS** (`N=8192`) with scalar loads (`vector_width=1`).

---

## Milestone M3 — Vectorization, Frontends & Autotuner (Full / P2)

### `MKC-015` — Vectorized-Load Pass (`float4`)
- **Status:** ✅ Done · **Tier / Pri:** Full / P2 · **PRD:** `FR-13`, `NFR-02`, `NFR-09` · **Depends on:** `MKC-013`
- **Goal:** Vectorize contiguous width-4 global → shared loads (and optional `C` stores) to `FP32x4` / `float4` when `vector_width == 4` and alignment holds.
- **Files:** [`compiler/passes/vectorize.hpp`](../compiler/passes/vectorize.hpp), [`compiler/passes/vectorize.cpp`](../compiler/passes/vectorize.cpp), [`compiler/ir/ir.hpp`](../compiler/ir/ir.hpp), [`compiler/backend/cuda_codegen.cpp`](../compiler/backend/cuda_codegen.cpp), [`tests/test_pass_vectorize.cpp`](../tests/test_pass_vectorize.cpp), [`tests/golden/06_vectorize.ir`](../tests/golden/06_vectorize.ir).

### `MKC-016` — C++ Builder-API Frontend
- **Status:** ✅ Done · **Tier / Pri:** Full / P2 · **PRD:** `FR-14`, §8.1 · **Depends on:** `MKC-008`
- **Goal:** Expose `Buffer`, `matmul(A, B)`, and `compile(C, schedule)` with shape validation.
- **Files:** [`compiler/frontend/builder.hpp`](../compiler/frontend/builder.hpp), [`compiler/frontend/builder.cpp`](../compiler/frontend/builder.cpp), [`tests/test_frontend_builder.cpp`](../tests/test_frontend_builder.cpp).

### `MKC-017` — Schedule Autotuner & Per-Size Cache
- **Status:** ✅ Done · **Tier / Pri:** Full / P2 · **PRD:** `FR-15`, §3, §4.3, §9 · **Depends on:** `MKC-014`, `MKC-015`, `MKC-016`
- **Goal:** Search legal candidate schedules, validate correctness, benchmark survivors, and cache the winning schedule per `(M, N, K)` in JSON.
- **Files:** [`compiler/autotune/cache.hpp`](../compiler/autotune/cache.hpp), [`compiler/autotune/cache.cpp`](../compiler/autotune/cache.cpp), [`compiler/autotune/autotuner.hpp`](../compiler/autotune/autotuner.hpp), [`compiler/autotune/autotuner.cpp`](../compiler/autotune/autotuner.cpp), [`compiler/cli/mkc.cpp`](../compiler/cli/mkc.cpp), [`tests/test_autotuner.cpp`](../tests/test_autotuner.cpp).

### `MKC-018` — Text Mini-Language Frontend
- **Status:** ✅ Done · **Tier / Pri:** Full / P2 · **PRD:** `FR-16`, §2 · **Depends on:** `MKC-016`
- **Goal:** Recursive-descent parser reading matmul + schedule specs from `.mkc` files with line/column diagnostics.
- **Files:** [`compiler/frontend/parser.hpp`](../compiler/frontend/parser.hpp), [`compiler/frontend/parser.cpp`](../compiler/frontend/parser.cpp), [`examples/gemm_vec4.mkc`](../examples/gemm_vec4.mkc), [`compiler/cli/mkc.cpp`](../compiler/cli/mkc.cpp), [`tests/test_frontend_parser.cpp`](../tests/test_frontend_parser.cpp).

---

## Milestone M4 — Full Benchmark, Plotting & Results Write-Up (Full / P2)

### `MKC-019` — Full Autotuned Sweep (`N = 512–8192`) & 4-Way Comparison Plots
- **Status:** ✅ Done (verified on Tesla T4: `86.5%` cuBLAS at `N=4096`, `3,799` GFLOP/s at `N=2048`, 0 sanitizer errors/hazards) · **Tier / Pri:** Full / P2 · **PRD:** `FR-04`, `NFR-04`, `NFR-05`, `NFR-06` · **Depends on:** `MKC-017`
- **Goal:** Sweep `N = 512..8192` on Tesla T4 and plot **naive**, **hand-written SGEMM**, **compiler-generated (autotuned)**, and **cuBLAS**, plus per-pass speedup progression.
- **Files:** [`schedules/default_vec4.json`](../schedules/default_vec4.json), [`schedules/small_vec4.json`](../schedules/small_vec4.json), [`bench/harness.cu`](../bench/harness.cu), [`bench/plot_results.py`](../bench/plot_results.py), [`scripts/run_full_sweep.sh`](../scripts/run_full_sweep.sh), [`bench/results/full_autotuned.csv`](../bench/results/full_autotuned.csv), [`bench/results/plots/four_way_comparison.png`](../bench/results/plots/four_way_comparison.png), [`bench/results/plots/per_pass_progression.png`](../bench/results/plots/per_pass_progression.png).

### `MKC-020` — Final Results Write-Up & Documentation Update
- **Status:** ✅ Done · **Tier / Pri:** Full / P2 · **PRD:** `FR-17`, `NFR-04`, `NFR-06` · **Depends on:** `MKC-019`
- **Goal:** Publish `docs/results.md` with hardware/toolchain metadata, before/after IR dumps, per-pass speedups, 4-way comparison plots, and an honest breakdown of any remaining gap vs. hand-written kernels.
- **Files:** [`docs/results.md`](results.md), [`README.md`](../README.md), [`docs/compiler.md`](compiler.md), [`docs/TICKETS.md`](TICKETS.md).

> ### Milestone M3 & M4 Gate (Full Tier / P2) — Passed on Tesla T4 (`CUDA 13.0`, `sm_75`)
> All 6 Full-tier P2 tickets (`MKC-015` through `MKC-020`) are complete and hardware-verified on NVIDIA Tesla T4: `71/71` unit tests passing, `compute-sanitizer` (`0` memcheck errors, `0` racecheck hazards across all 7 generated kernels including `float4`), and [`bench/results/full_autotuned.csv`](../bench/results/full_autotuned.csv) recording **`86.5%` of cuBLAS at `N = 4096`** (`3,428.0` GFLOP/s — exceeding the `NFR-06` `>= 80%` target), **`3,799.0` GFLOP/s at `N = 2048`**, and **`+26.5%` faster than `hand_warptiling` at `N = 512`**.

---

## Milestone M5 — Stretch Goals (Stretch / P3)

*Scheduled only after Milestone M4 ships cleanly.*

- **`MKC-021` — Matmul + Bias-Add + ReLU Fusion Pass** (`FR-18`, ✅ Done): Fuses row-broadcast bias addition and ReLU (`BinOp::Max` → `fmaxf`) into `C_reg` prior to global write-back, composing cleanly with `float4` stores ([`compiler/passes/fusion.hpp`](../compiler/passes/fusion.hpp), [`tests/golden/07_fusion_bias_relu.ir`](../tests/golden/07_fusion_bias_relu.ir), [`tests/test_pass_fusion.cpp`](../tests/test_pass_fusion.cpp)).
- **`MKC-022` — LLVM IR → NVPTX Backend** (`FR-19`, ✅ Done): Lowers verified `KernelIR` directly into opaque-pointer LLVM IR (`nvptx64-nvidia-cuda`) with NVVM intrinsics, `addrspace(1/3)`, `<4 x float>` vector ops, `!llvm.loop.unroll.count`, and `!nvvm.annotations` ([`compiler/backend/llvm_nvptx_codegen.hpp`](../compiler/backend/llvm_nvptx_codegen.hpp), [`tests/test_llvm_nvptx_codegen.cpp`](../tests/test_llvm_nvptx_codegen.cpp)).
- **`MKC-023` — OpenCL Backend** (`FR-20`, ✅ Done — live-verified on Apple M1 Pro GPU with `0.000e+00` max error): Lowers the exact same post-pass IR to portable OpenCL C 1.2+ (`__kernel`, `__local`, `barrier(CLK_LOCAL_MEM_FENCE)`, `vload4`/`vstore4`, `fmax`) with optional live desktop OpenCL runner ([`compiler/backend/opencl_codegen.hpp`](../compiler/backend/opencl_codegen.hpp), [`bench/opencl_runner.cpp`](../bench/opencl_runner.cpp), [`tests/test_opencl_codegen.cpp`](../tests/test_opencl_codegen.cpp)).

> ### Milestone M5 Gate (Stretch Tier / P3) — Complete
> All 23 roadmap tickets (`MKC-001` through `MKC-023`) are complete: 7 composable IR passes (including `float4` vectorization and matmul + bias-add + ReLU epilogue fusion), 2 frontends (C++ Builder API + `.mkc` DSL), legality-pruned schedule autotuner with JSON cache, and **3 independent codegen backends** (CUDA C, LLVM IR → NVPTX, and OpenCL C).
