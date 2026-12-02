# Product Requirements Document: Matmul Kernel Compiler (`mkc`)

**Author:** Sharib Masum · **Date:** December 1, 2026  
**Related Docs:** [Compiler Architecture](compiler.md) · [Engineering Roadmap & Tickets](TICKETS.md)

---

## 1. Overview

> **One-liner:** *A C++17 loop-nest compiler that automatically generates the CUDA matrix-multiplication kernels previously optimized by hand, benchmarked head-to-head against cuBLAS and hand-written kernels.*

The preceding CUDA SGEMM project hand-optimized FP32 matrix multiplication kernels up to **87% of cuBLAS** (**78×** over the naive baseline) on an NVIDIA Tesla T4, with a validation and benchmark harness sweeping `N = 512–8192`.

This project automates those optimizations as composable compiler passes over a dedicated loop-nest intermediate representation (IR):

```text
matmul description + schedule
        │
        ▼
    Frontend ──► Loop-Nest IR ──► Optimization Passes ──► CUDA Backend ──► nvcc
                      │                   │                                  │
                      └── Verifier & ◄────┘                                  ▼
                          IR Dumps                                  Benchmark Harness
                                                             (CPU Ref + cuBLAS + Hand-Written)
```

### Why a Real Compiler (Not a Template Generator)
A script that substitutes tile numbers into a hand-written CUDA string template is not a compiler. Every optimization in `mkc` (`tiling`, `thread_mapping`, `smem_staging`, `reg_blocking`, `unrolling`, `vectorize`) is a genuine **IR-to-IR transformation pass** over structured AST nodes. Deterministic before/after IR dumps and CPU-only golden-IR unit tests are first-class deliverables for every pass.

### Milestone Tiers

| Tier | Priority | Deliverable ("Done" Criteria) |
| :--- | :---: | :--- |
| **Minimum** | P0 | Loop-nest IR, deterministic IR dumper & verifier, CUDA C backend v1, CPU reference check & CSV benchmark harness integration |
| **Core** | P1 | Separate JSON schedule spec, legality checker, 5 core passes (`tiling → thread_mapping → smem_staging → reg_blocking → unrolling`), per-pass speedup report |
| **Full** | P2 | Vectorized loads (`float4`), C++ builder-API frontend, text mini-language frontend, schedule autotuner with cache, full 4-way benchmark & write-up (target: within 10% of hand-written kernel at `N = 4096`) |
| **Stretch** | P3 | Matmul + bias-add + ReLU epilogue fusion, LLVM IR → NVPTX backend, OpenCL backend |

Each tier is a complete, standalone deliverable.

---

## 2. Scope

### In Scope
- A loop-nest IR with explicit loops, index expressions, typed buffers, and memory scopes (`global`, `shared`, `register`).
- Modular IR-to-IR optimization passes, each with deterministic before/after IR dumps, golden-IR unit tests, and numeric verification.
- A CUDA C backend compiled with `nvcc`, targeting NVIDIA Tesla T4 (`sm_75`).
- End-to-end validation and benchmarking against a CPU reference (small/rectangular sizes), cuBLAS, and the existing hand-written kernels in [`src/kernels/`](../src/kernels/) across `N = 512–8192`.
- Schedule descriptions decoupled from the algorithm so an autotuner can search the schedule space without modifying the matmul definition.
- Transparent performance reporting across all sizes, including honest gap analysis against hand-written kernels.

### Non-Goals
- A general-purpose ML or tensor compiler (scope is strictly FP32 GEMM, plus single-epilogue fusion as a P3 stretch goal).
- Dynamic shapes, batched GEMM, transposed layouts, or non-FP32 data types.
- Tensor Cores, multi-GPU execution, or non-T4 targets prior to the P3 stretch backends.
- Autograd, training, or PyTorch graph integration.
- A full general-purpose language parser.

---

## 3. Architectural Decisions

| Topic | Decision | Rationale |
| :--- | :--- | :--- |
| **Compiler Language** | C++17 + CMake | Idiomatic for GPU/compiler engineering, integrates cleanly with the CUDA harness, and leaves a direct path to LLVM. |
| **Target Operation** | FP32 row-major GEMM (`C = A × B`), square and rectangular | Matches the hand-written SGEMM project for apples-to-apples comparison. |
| **IR Design** | Loop-nest IR (explicit loops, index expressions, loads/stores, memory scopes) | Maps each GPU optimization directly to a clean, inspectable loop transformation. |
| **Algorithm vs. Schedule** | Decoupled (Halide / TVM style); schedule is pure data (tile sizes, thread shape, unroll, vector width) | Enables schedule legality checking and automated search without altering the algorithm. |
| **Backend v1** | Deterministic CUDA C emission (`.cuh`) compiled with `nvcc` | Fastest path to readable, profilable GPU kernels with Nsight Compute and `compute-sanitizer`. |
| **Backend v2 (Stretch)** | LLVM IR → NVPTX and OpenCL C | Demonstrates lowering beyond CUDA C text emission and cross-vendor portability. |
| **Frontend** | C++ builder API first, minimal text DSL second | Keeps focus on the IR, passes, and codegen core first. |
| **Verification** | CPU FP64-accumulated reference on small/rectangular sizes + cuBLAS on `N = 512–8192` | No kernel is accepted or reported without passing numeric validation. |
| **Schedule Legality** | Pre-pass checker enforcing hardware & divisibility constraints | Prevents invalid launches (>1024 threads/block, >48 KiB shared memory, non-divisible tiles) before invoking `nvcc`. |
| **Autotuner** | Grid/random search over legal schedules with per-size JSON cache | Simple, reproducible search that avoids redundant compilations. |
| **Benchmark Hardware** | NVIDIA Tesla T4 (`sm_75`) | Directly comparable to the 87% of cuBLAS hand-written baseline. |

---

## 4. User Flows

### 4.1 Minimum Tier (P0)
1. Build the canonical naive triple-loop IR (`C[i, j] += A[i, k] * B[k, j]`) via the IR constructor / `mkc` CLI.
2. Verify the IR and write its deterministic text dump.
3. Lower the IR to a CUDA kernel + launch wrapper (`.cuh`) and compile with `nvcc`.
4. Validate against the CPU reference (small & rectangular sizes) and cuBLAS (`N = 512–8192`), emitting a standardized CSV.

### 4.2 Core Tier (P1)
1. Provide a JSON schedule specifying tile sizes, thread micro-tile, and unroll factor.
2. Run the pass pipeline (`tiling → thread_mapping → smem_staging → reg_blocking → unrolling`) with `verify_ir()` and numbered IR dumps after each pass.
3. Sweep `N = 512–8192` in the harness and record per-pass throughput and `% of cuBLAS`.

### 4.3 Full Tier (P2)
1. Run the autotuner for each target size: generate candidates, prune illegal schedules, compile & validate survivors, and cache the best schedule.
2. Generate four-way comparison plots across `N = 512–8192`: **naive**, **hand-written SGEMM**, **compiler-generated (autotuned)**, and **cuBLAS**.
3. Publish a full engineering write-up (`docs/results.md`) covering IR progressions, per-pass speedups, and remaining bottlenecks.

---

## 5. Functional Requirements

Areas: **IR** = Intermediate Representation · **PASS** = Optimization Passes · **BACK** = Code Generation · **FE** = Frontend · **TUNE** = Autotuner · **BENCH** = Validation & Benchmarking · **DOC** = Documentation

| ID | Requirement | Pri | Area |
| :--- | :--- | :---: | :---: |
| `FR-01` | Loop-nest IR representing `C[i,j] += A[i,k] * B[k,j]` with typed buffers, memory scopes, explicit loops, and index expressions. | P0 | IR |
| `FR-02` | Deterministic, human-readable IR text dump for before/after pass inspection and golden tests. | P0 | IR |
| `FR-03` | CUDA C backend emitting a compilable kernel and launch wrapper from the IR. | P0 | BACK |
| `FR-04` | Benchmark harness validating generated kernels against CPU reference and cuBLAS across `N = 512–8192`, writing standardized CSVs. | P0 | BENCH |
| `FR-05` | Schedule data file (tile sizes, thread shape, unroll factor, vector width) decoupled from the algorithm. | P1 | PASS |
| `FR-06` | Tiling pass: splits `i, j, k` loops into block and inner loops according to the schedule. | P1 | PASS |
| `FR-07` | Thread-mapping pass: binds block and thread loops to CUDA `blockIdx` and `threadIdx`. | P1 | PASS |
| `FR-08` | Shared-memory staging pass: stages `A` and `B` tiles into `__shared__` memory with `__syncthreads()`. | P1 | PASS |
| `FR-09` | Register-blocking pass: computes a per-thread `C` micro-tile in registers before epilogue write-back. | P1 | PASS |
| `FR-10` | Inner-loop unrolling pass controlled by the schedule's `unroll_k`. | P1 | PASS |
| `FR-11` | Schedule legality checker rejecting hardware/divisibility violations before codegen. | P1 | PASS |
| `FR-12` | Structural IR verifier executed after every pass, paired with small-size numeric checks. | P1 | BENCH |
| `FR-13` | Vectorized-load pass (`float4`) when alignment and divisibility hold. | P2 | PASS |
| `FR-14` | C++ builder-API frontend (`Buffer`, `matmul`, `compile`). | P2 | FE |
| `FR-15` | Schedule autotuner with legality pruning, correctness gating, and per-size JSON cache. | P2 | TUNE |
| `FR-16` | Minimal text frontend parsing matmul + schedule files (`.mkc`). | P2 | FE |
| `FR-17` | Results write-up (`docs/results.md`) with per-pass speedups, 4-way plots, and gap analysis. | P2 | DOC |
| `FR-18` | Epilogue fusion pass: `matmul → bias_add → ReLU` in a single kernel. | P3 | PASS |
| `FR-19` | LLVM IR backend targeting NVPTX (`nvptx64-nvidia-cuda`). | P3 | BACK |
| `FR-20` | OpenCL C backend runnable on a desktop OpenCL driver. | P3 | BACK |

---

## 6. Non-Functional Requirements

| ID | Requirement |
| :--- | :--- |
| `NFR-01` | **Correctness first:** Reject any kernel failing `\|got - ref\| <= 1e-3 * max(1.0, \|ref\|)` (accounting for FP32 reassociation). |
| `NFR-02` | **CPU-only testability:** Every IR pass has a golden-IR unit test (`input IR → expected output IR`) that runs without a GPU. |
| `NFR-03` | **Inspectable transformations:** Every pass writes before/after IR dumps readable without inspecting compiler internals. |
| `NFR-04` | **Honest reporting:** Report all sizes `N = 512–8192` alongside both cuBLAS and hand-written baselines. |
| `NFR-05` | **Benchmark hygiene:** Warm-up runs, **median** of repeated timed runs, and GPU/driver/CUDA/`nvcc`/date metadata in every CSV. |
| `NFR-06` | **Performance target:** Generated kernel within 10% of the hand-written kernel (87% of cuBLAS) and `>= 80%` of cuBLAS at `N = 4096`. |
| `NFR-07` | **Determinism:** Identical IR and schedule always produce byte-identical IR dumps and CUDA source. |
| `NFR-08` | **Reproducibility:** Toolchain versions pinned in `scripts/setup.sh` and `docs/compiler.md`. |
| `NFR-09` | **Living documentation:** `docs/compiler.md` updated in the same commit as every pass. |

---

## 7. Architecture

```mermaid
flowchart LR
    Alg["Algorithm<br/>(Naive / Builder / .mkc)"] --> IR["Loop-Nest IR<br/>(KernelIR)"]
    Sched["Schedule JSON"] --> Leg["Legality Checker"]
    Leg --> PM["Pass Manager<br/>(Tiling → Thread Map → SMEM → Reg Block → Unroll → Vec)"]
    IR --> PM
    PM --> Ver["IR Verifier &<br/>IR Dumps"]
    PM --> Codegen["CUDA C Backend<br/>(emit_cuda)"]
    Codegen --> NVCC["nvcc"]
    NVCC --> Bench["Validation & Benchmark Harness<br/>(CPU Ref + cuBLAS)"]
    Bench -. "median GFLOP/s" .-> Tuner["Autotuner & Cache"]
    Tuner -. "candidate schedules" .-> Leg
```

---

## 8. Data Contracts

### 8.1 Builder API (`FR-14`)
```cpp
auto A = Buffer("A", {M, K});
auto B = Buffer("B", {K, N});
auto C = matmul(A, B);              // algorithm only
auto kernel = compile(C, schedule); // schedule supplied separately
```

### 8.2 Schedule JSON (`FR-05`)
```json
{
  "tile_m": 128, "tile_n": 128, "tile_k": 8,
  "thread_m": 8, "thread_n": 8,
  "unroll_k": 8,
  "vector_width": 4
}
```

### 8.3 IR Text Dump (`FR-02`)
Before optimization passes:
```text
kernel matmul_naive_gen(M, N, K) {
  in  A: global f32[M, K]
  in  B: global f32[K, N]
  out C: global f32[M, N]

  for i in 0..M:
    for j in 0..N:
      for k in 0..K:
        C[i, j] += A[i, k] * B[k, j]
}
```

Illustrative form after tiling, thread mapping, and shared-memory staging:
```text
for bi in 0..M / tile_m [block.y]:
  for bj in 0..N / tile_n [block.x]:
    alloc As: shared f32[tile_m, tile_k]
    alloc Bs: shared f32[tile_k, tile_n]
    for ko in 0..K / tile_k:
      // cooperative global -> shared loads
      sync
      for ki in 0..tile_k:
        // inner compute using As, Bs
      sync
```

### 8.4 Benchmark CSV (`FR-04`)
Commented metadata header (`gpu_name`, `driver_version`, `cuda_runtime_version`, `nvcc_version`, `date_utc`) followed by:
```text
kernel,variant,schedule_id,N,time_ms_median,gflops,pct_of_cublas,max_abs_error
```

---

## 9. Risk Mitigation

| Risk | Primary Mitigation | Fallback |
| :--- | :--- | :--- |
| Generated kernel trails hand-written SGEMM | Stage passes to mirror the hand-written kernel structure; profile with Nsight Compute | Publish honest per-pass breakdown and document remaining gap (e.g., warp-level tiling / double buffering) |
| Reads like a template generator | Enforce real AST transformations, before/after IR dumps, and CPU-only golden-IR tests | Add LLVM IR → NVPTX stretch backend (`FR-19`) |
| Shared-memory / sync race bugs | Run `compute-sanitizer` (`memcheck` + `racecheck`) on small sizes after every pass | Gate CI/harness on small & rectangular CPU-reference checks |
| Autotuner search space explosion | Prune 100% of illegal schedules before `nvcc` via legality checker | Coarse grid search over tile sizes only |
| Non-divisible matrix dimensions | Enforce divisibility in legality checker for tiled passes | Add bounds-guarded loads or padding pass |
| Scope creep | Keep single-op FP32 GEMM scope strictly locked until M4 ships | Defer P3 stretch goals until after M4 |

---

## 10. Compute & Tooling

| Tool | Role |
| :--- | :--- |
| CMake (`>= 3.20`) & C++17 | Cross-platform build system (CPU-only and CUDA modes) |
| GoogleTest (`v1.14.0`) | CPU-only IR, verifier, pass, and codegen unit tests |
| GitHub Actions | Automated CPU-only CI on Linux and macOS |
| CUDA Toolkit & `nvcc` (`>= 12.0`) | Compiles generated kernels for Tesla T4 (`sm_75`) |
| cuBLAS | Numeric reference and throughput ceiling |
| `compute-sanitizer` & Nsight Compute | Memory/race checking and bottleneck profiling |
| Python + `matplotlib` | Four-way and per-pass benchmark plots |

---

## 11. Milestones & Repository Layout

```mermaid
flowchart LR
    M0["M0: Build & CI<br/>(P0)"] --> M1["M1: Naive IR → CUDA → Harness<br/>(P0)"]
    M1 --> M2["M2: 5 Core Passes & Schedule Checker<br/>(P1)"]
    M2 --> M3["M3: Vectorize, Frontends & Autotuner<br/>(P2)"]
    M3 --> M4["M4: Full Sweep, Plots & Write-Up<br/>(P2)"]
    M4 -.-> M5["M5: Fusion / LLVM-NVPTX / OpenCL<br/>(P3 Stretch)"]
```

| Path | Contents |
| :--- | :--- |
| `src/kernels/` | Hand-written CUDA SGEMM kernels (baseline, untouched) |
| `compiler/ir/` | Loop-nest IR AST, deterministic printer, structural verifier |
| `compiler/passes/` | Schedule schema, legality checker, pass manager, optimization passes |
| `compiler/backend/` | CUDA C backend (and stretch NVPTX / OpenCL backends) |
| `compiler/frontend/` | C++ builder API and text mini-language parser |
| `compiler/autotune/` | Schedule search engine and per-size JSON cache |
| `compiler/cli/` | `mkc` command-line driver |
| `bench/` | CPU reference, CUDA validation/benchmark harness, CSV outputs, plotting |
| `tests/` | CPU-only GoogleTest suite and golden-IR tests |
| `docs/` | `PRD.md`, `compiler.md`, `TICKETS.md`, and `results.md` |
