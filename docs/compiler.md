# Matmul Kernel Compiler (`mkc`) — Architecture & Reference

**Related Docs:** [README](../README.md) · [IR & Pass Spec](ir_spec.md) · [Frontends & CLI](frontends_and_cli.md) · [Multi-Backend Codegen](backends.md) · [Testing & Verification](testing_and_verification.md) · [Results](results.md) · [Core PRD](PRD.md) · [Roadmap & Tickets](TICKETS.md) · [Interactive PRD](INTERACTIVE_PRD.md) · [Interactive Tickets](INTERACTIVE_TICKETS.md)

This document is the living technical reference for the Matmul Kernel Compiler (`mkc`), covering the architecture, locked design decisions, IR specification, optimization passes, frontends, autotuner, codegen backends (CUDA C, LLVM NVPTX, OpenCL C), and build/test workflows.

---

## 1. Pipeline Architecture

```mermaid
flowchart LR
    A["Frontends<br/>Naive / C++ Builder / .mkc DSL"] --> IR["Loop-Nest IR<br/>(KernelIR AST)"]
    S["Schedule JSON /<br/>Autotuner + Cache"] --> LEG["Schedule Legality Gate<br/>(divisibility, sm_75 limits)"]
    IR --> LEG
    LEG --> PM["PassManager (7 AST Passes)<br/>tiling → thread_mapping → smem_staging<br/>→ reg_blocking → unrolling → vectorize → fusion"]
    PM -. "verify_ir() + dump_ir()" .-> CPU["Golden-IR Diffs &<br/>CPU IR Interpreter (80 tests)"]
    PM --> B1["CUDA C Backend<br/>emit_cuda() → .cuh + launch wrapper"]
    PM --> B2["LLVM IR → NVPTX Backend<br/>emit_llvm_nvptx() → .ll"]
    PM --> B3["OpenCL C Backend<br/>emit_opencl() → .cl"]
    B1 --> GPU["nvcc + compute-sanitizer<br/>+ cuBLAS Benchmark Harness (CSV)"]
```

---

## 2. Locked Design Decisions

- **Language & Build:** C++17 with CMake (`>= 3.20`). CPU-only compiler targets are decoupled from CUDA (`-DENABLE_CUDA=OFF` by default) so all IR, pass, verifier, and codegen unit tests run without a GPU (macOS / Linux CI).
- **Target Architecture:** NVIDIA Tesla T4 (`sm_75`, Turing) with `max_threads_per_block = 1024` and `max_shared_mem_bytes = 49152` (48 KiB).
- **Data Layout & Precision:** FP32 (`float`) row-major matrices `A[M, K]`, `B[K, N]`, `C[M, N]` computing `C = A * B` (`C[i, j] += A[i, k] * B[k, j]`).
- **Real IR Transformations:** Every pass transforms `KernelIR` AST nodes directly — never string-templating CUDA kernels.
- **Determinism (NFR-07):** Both `dump_ir()` and `emit_cuda()` are 100% deterministic (no pointer addresses, hash-map iteration order, or timestamps in output).
- **Numeric Validation Tolerance (NFR-01):** `|got - ref| <= 1e-3 * max(1.0, |ref|)`, matching `src/common.cuh`.
- **Legacy Repo Preservation:** Existing hand-written CUDA kernels in `src/kernels/` remain untouched and can be benchmarked side-by-side.

---

## 3. Build, Test & Toolchain

### Pinned Toolchain Versions (NFR-08)
| Tool | Minimum / Pinned Version |
| :--- | :--- |
| CMake | `>= 3.20` (tested `3.29.3`) |
| C++ Compiler | C++17 (`AppleClang >= 15`, `GCC >= 11`, `Clang >= 15`) |
| Unit Test Framework | GoogleTest `v1.14.0` (via CMake `FetchContent`) |
| CUDA / `nvcc` (GPU host) | `>= 12.0`, `sm_75` (Tesla T4) |
| NVIDIA Driver (GPU host) | `>= 525.x` |

Run `./scripts/setup.sh` to inspect your local toolchain.

### CPU-Only Build & Test (macOS / Linux / CI)
```bash
cmake -B build -DENABLE_CUDA=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Emit Naive & Core Kernels via CLI
```bash
./build/mkc emit-naive --out build/mkc_naive.cuh --dump-ir build/mkc_naive.ir
./build/mkc compile --schedule schedules/default_core.json --name matmul_core_unrolled --dump-dir build/ir_dumps --out build/mkc_core_unrolled.cuh
```

### CUDA Build, Sanitizer & Core Sweep (GPU Host / Tesla T4)
```bash
./scripts/run_core_sweep.sh
```
Or manually:
```bash
cmake -B build-cuda -DENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build-cuda -j
compute-sanitizer --tool memcheck --error-exitcode 1 ./build-cuda/mkc_bench --sanitizer-only
compute-sanitizer --tool racecheck --error-exitcode 1 ./build-cuda/mkc_bench --sanitizer-only
./build-cuda/mkc_bench --csv bench/results/core_per_pass.csv
```

---

## 4. Loop-Nest IR Reference

*Entry points:* `compiler/ir/ir.hpp`, `compiler/ir/ir.cpp`, `compiler/ir/printer.hpp`, `compiler/ir/verifier.hpp`.

### 4.1 Core Data Structures (`namespace mkc::ir`)
- **`Buffer`**: `name`, `dtype` (`FP32`, `FP32x4`), `shape` (`std::vector<ExprPtr>`), `scope` (`Global`, `Shared`, `Register`), `is_const`.
- **`Expr`** (variant): `IntLit`, `FloatLit`, `Var`, `BinaryOp` (`+`, `-`, `*`, `/`, `%`, `Max`), `Load(buffer, indices)`.
- **`Stmt`** (variant):
  - `ForLoop(var, start, end, step, binding, unroll_factor, body)` — `binding` is one of `None`, `BlockX/Y/Z`, `ThreadX/Y/Z`.
  - `Store(buffer, indices, value)` — `buf[...] = val`.
  - `Accumulate(buffer, indices, value)` — `buf[...] += val`.
  - `AllocBuffer(buffer, init_value)` — declares a `Shared` or `Register` tile inside a scope.
  - `Sync` — lowers to `__syncthreads()`.
  - `Block(stmts)` — sequential statement list with lexical buffer scoping.
- **`KernelIR`**: `name`, `params` (`{"M", "N", "K"}`), optional concrete `problem_m/n/k`, `inputs`, `outputs`, `root`, and optional `LaunchConfig { grid, block }`.
- **Naive Constructor:** `build_naive_matmul_ir(M, N, K, name)` produces:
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

### 4.2 Deterministic IR Printer & Verifier
- **`dump_ir(const KernelIR&)`**: Deterministic, precedence-aware text dump used for deliverables and golden-IR tests.
- **`verify_ir(const KernelIR&)`**: Checks kernel/parameter validity, undeclared variables and buffers, index rank vs. buffer shape rank, writes to `const` input buffers, invalid loop steps (`<= 0`) or constant bounds (`end < start`), duplicate buffer declarations, and `Sync` outside a device/block context.

---

## 5. Optimization Passes

### 5.0 Schedule Schema & Legality Checker (`MKC-007`)
*Entry points:* `compiler/passes/schedule.hpp`, `compiler/passes/schedule.cpp`, `compiler/passes/legality.hpp`, `compiler/passes/legality.cpp`.

- **`mkc::passes::Schedule`**: Decouples schedule parameters (`tile_m`, `tile_n`, `tile_k`, `thread_m`, `thread_n`, `unroll_k`, `vector_width`) from the algorithm IR. Provides deterministic JSON parsing (`parse_schedule_json`, `load_schedule_file`), serialization (`serialize_schedule_json`), and compact `Schedule::id()` identifiers.
- **`check_schedule_legality(sched, M, N, K, limits)`**: Validates schedules before any pass runs:
  - Positivity of all schedule parameters and non-negative problem dimensions.
  - Divisibility: `tile_m % thread_m == 0`, `tile_n % thread_n == 0`, `unroll_k <= tile_k && tile_k % unroll_k == 0`, and concrete problem dimension divisibility (`M % tile_m == 0`, `N % tile_n == 0`, `K % tile_k == 0` when specified).
  - Vector width: `vector_width ∈ {1, 4}`, with `tile_k % 4 == 0` and `tile_n % 4 == 0` when `vector_width == 4`.
  - Hardware limits (Tesla T4 `sm_75` defaults): `(tile_m / thread_m) * (tile_n / thread_n) <= 1024` threads/block and `(tile_m * tile_k + tile_k * tile_n) * 4 <= 49152` bytes of static shared memory.

### 5.0.1 Pass Manager & Golden-IR Test Harness (`MKC-008`)
*Entry points:* `compiler/passes/pass_manager.hpp`, `compiler/passes/pass_manager.cpp`, `tests/test_utils.hpp`, `tests/golden/README.md`.

- **`Pass` & `PassManager`**: Executes registered IR-to-IR passes sequentially. Before any pass runs, `PassManager::run()` validates `stop_after`, runs `check_schedule_legality()`, and runs `verify_ir()` on the initial IR. After every pass, it runs `verify_ir()` and captures deterministic numbered IR dumps (`00_initial.ir`, `01_<pass>.ir`, ...), optionally writing them to `dump_dir` and supporting stopping after any named pass (`stop_after`).
- **Golden-IR & CPU Numeric Test Harness (`tests/test_utils.hpp`)**: Provides `expect_matches_golden_ir()` with unified line-by-line diffs (`NFR-02`, `NFR-03`) plus `eval_gemm_ir()`, a cooperative CPU-only IR interpreter simulating blocks, threads, shared memory, registers, and `sync` barriers so every pass is numerically verified against `cpu_matmul_ref()` without requiring a GPU (`NFR-01`).

### 5.1 Tiling (`MKC-009`)
*Entry points:* `compiler/passes/tiling.hpp`, `compiler/passes/tiling.cpp`, `tests/golden/01_tiling.ir`.

- Splits the canonical 3-level `(i, j, k)` GEMM loop nest into a 6-level tiled loop nest `(bi, bj, ko, ti, tj, ki)` using `schedule.{tile_m, tile_n, tile_k}`:
  - `bi in 0..M / tile_m`, `bj in 0..N / tile_n`, `ko in 0..K / tile_k`
  - `ti in 0..tile_m`, `tj in 0..tile_n`, `ki in 0..tile_k`
- Rewrites all occurrences of `i -> bi * tile_m + ti`, `j -> bj * tile_n + tj`, and `k -> ko * tile_k + ki` directly on AST `Expr` / `Stmt` nodes inside the innermost loop body.
- Verified by golden-IR test (`tests/golden/01_tiling.ir`) and CPU-only numeric IR evaluation against `cpu_matmul_ref()`.

### 5.2 Thread Mapping (`MKC-010`)
*Entry points:* `compiler/passes/thread_mapping.hpp`, `compiler/passes/thread_mapping.cpp`, `tests/golden/02_thread_mapping.ir`.

- Binds `bi -> block.y` and `bj -> block.x`, and populates `KernelIR::launch_config` with `grid = (N / tile_n, M / tile_m, 1)` and `block = (tile_n / thread_n, tile_m / thread_m, 1)`.
- Splits `ti` and `tj` into thread-bound loops `ty [thread.y]` and `tx [thread.x]` hoisted above `ko` (coalescing row-major columns `j` along `threadIdx.x`) plus per-thread micro-tile loops `tm in 0..thread_m` and `tn in 0..thread_n`.
- Emits an idempotent per-thread `C[...] = 0.0` prologue before `ko` so repeated timing launches produce exact results even before register blocking runs.
- Verified by golden-IR test (`tests/golden/02_thread_mapping.ir`), CUDA codegen assertions, and CPU numeric IR evaluation.

### 5.3 Shared-Memory Staging (`MKC-011`)
*Entry points:* `compiler/passes/smem_staging.hpp`, `compiler/passes/smem_staging.cpp`, `tests/golden/03_smem_staging.ir`.

- Allocates block-scoped `__shared__` buffers `As[tile_m, tile_k]` and `Bs[tile_k, tile_n]` directly under `(bi, bj)`.
- Emits coalesced strided cooperative load loops (`load_a`, `load_b`) starting at linear thread ID `ty * threads_x + tx` with `step = threads_per_block` so every legal schedule (including when `threads_per_block > tile_m * tile_k`) executes cleanly with zero out-of-bounds accesses.
- Rewrites inner compute loads from global `A`/`B` to tile-local shared `As`/`Bs` by stripping the `bi * tile_m`, `ko * tile_k`, and `bj * tile_n` offsets directly on AST expressions.
- Wraps the inner compute nest inside `ko` with two `sync` (`__syncthreads()`) barriers — after cooperative loads and after inner compute — to prevent both RAW and WAR data races.
- Verified by golden-IR test (`tests/golden/03_smem_staging.ir`), CUDA codegen assertions, and cooperative CPU IR evaluation (including wide-block edge cases).

### 5.4 Register Blocking (`MKC-012`)
*Entry points:* `compiler/passes/reg_blocking.hpp`, `compiler/passes/reg_blocking.cpp`, `tests/golden/04_reg_blocking.ir`.

- Allocates thread-private `Register`-scoped buffers inside `(ty, tx)`: `C_reg[thread_m, thread_n] = 0.0`, `A_reg[thread_m]`, and `B_reg[thread_n]`.
- Reorders the inner compute nest `(tm -> tn -> ki)` into outer-product order `ki -> { load A_reg[tm], load B_reg[tn], tm -> tn -> C_reg[tm, tn] += A_reg[tm] * B_reg[tn] }`, cutting shared-memory reads per FMA by `O(thread_m + thread_n)`.
- Removes any redundant global `C = 0.0` prologue before `ko` and appends a single global `C[row, col] = C_reg[tm, tn]` write-back epilogue after `ko`.
- Composes cleanly both after `SmemStagingPass` and directly after `ThreadMappingPass`. Verified by golden-IR test (`tests/golden/04_reg_blocking.ir`), CUDA codegen assertions, and CPU numeric IR evaluation.

### 5.5 Inner-Loop Unrolling (`MKC-013`)
*Entry points:* `compiler/passes/unrolling.hpp`, `compiler/passes/unrolling.cpp`, `tests/golden/05_unrolling.ir`.

- When `schedule.unroll_k == 1`, acts as a clean no-op.
- When `schedule.unroll_k > 1`, annotates the inner `ki` compute loop with `[unroll(unroll_k)]` and fully unrolls constant-trip-count per-thread register micro-tile loops (`tm`, `tn`) inside `ki` and the `C_reg` write-back epilogue so `nvcc` keeps `C_reg`, `A_reg`, and `B_reg` strictly in hardware registers without local-memory spills.
- Lowered by `emit_cuda()` to `#pragma unroll <N>` directives directly above each annotated loop.
- Exposed end-to-end via the CLI subcommand `mkc compile --schedule <file.json> [--stop-after <pass>] [--dump-dir <dir>] [--out <file.cuh>]`.
- Verified by golden-IR test (`tests/golden/05_unrolling.ir`), CUDA codegen assertions, determinism checks, and full 5-pass CPU numeric IR evaluation.

### 5.6 Vectorized Loads (`MKC-015`)
*Entry points:* `compiler/passes/vectorize.hpp`, `compiler/passes/vectorize.cpp`, `tests/golden/06_vectorize.ir`.

- When `schedule.vector_width == 1`, acts as a clean no-op (preserving all scalar Core IR dumps and generated CUDA kernels).
- When `schedule.vector_width == 4`, transforms contiguous width-4 cooperative global → shared loads (`load_a`, `load_b`) into explicit `<f32x4>` (`Load`/`Store` with `vector_width = 4`), cutting cooperative load loop trip counts by 4×.
- When `schedule.thread_n % 4 == 0`, also vectorizes the post-`ko` global `C` write-back epilogue (`tn step 4`) using `make_float4(...)` in CUDA codegen so `nvcc` keeps `C_reg` in hardware registers with zero local-memory spills while emitting 128-bit `STG.E.128` stores.
- `emit_cuda()` emits `alignas(16) __shared__` on shared tiles whenever vectorized accesses are present, and `verify_ir()` + `eval_gemm_ir()` validate and execute every vector lane on CPU.

### 5.7 Epilogue Fusion (`MKC-021`: Matmul + Bias-Add + ReLU)
*Entry points:* `compiler/passes/fusion.hpp`, `compiler/passes/fusion.cpp`, `tests/golden/07_fusion_bias_relu.ir`, `tests/test_pass_fusion.cpp`.

- Adds `BinOp::Max` (`max(a, b)` in IR, `fmaxf(a, b)` in CUDA) and `EpilogueFusionPass` (`none`, `bias`, `relu`, `bias_relu`).
- Fuses row-broadcast bias addition (`bias[col]`) and ReLU activation (`max(..., 0.0)`) directly into the thread-private `C_reg[tm, tn]` register tile immediately before global `C` write-back, eliminating an extra global memory round-trip while remaining 100% compatible with `float4` vectorized `C` stores.
- Exposed via `CompileOptions::epilogue` in the Builder API and `--fuse <bias|relu|bias_relu>` in `mkc compile`.

---

## 6. Frontends

### 6.1 C++ Builder-API Frontend (`MKC-016`)
*Entry points:* `compiler/frontend/builder.hpp`, `compiler/frontend/builder.cpp`, `tests/test_frontend_builder.cpp`.

- Exposes `mkc::frontend::Buffer`, `matmul(A, B)`, `compile(C, schedule, opts)`, and `compile_naive(C)` matching PRD §8.1.
- Supports both symbolic (`{"M", "K"}`) and concrete (`{64, 32}`) 2D FP32 dimensions, validating rank, inner-`K` match, positive bounds, and distinct buffer names before lowering to `KernelIR`.
- Runs the full 6-pass `PassManager` (`tiling -> thread_mapping -> smem_staging -> reg_blocking -> unrolling -> vectorize`) and lowers deterministically to CUDA C (`.cuh`).

### 6.2 Text Mini-Language Frontend (`.mkc`, `MKC-018`)
*Entry points:* `compiler/frontend/parser.hpp`, `compiler/frontend/parser.cpp`, `examples/gemm_vec4.mkc`, `tests/test_frontend_parser.cpp`.

- Recursive-descent lexer and parser reading `.mkc` programs (`kernel <name> { in/out buffers, C = matmul(A, B), optional schedule { ... } }`) with exact `line:col` error diagnostics (`ParseError`).
- Supports both symbolic (`f32[M, K]`) and concrete (`f32[32, 24]`) dimensions and validates output shape consistency against `A * B`.
- Exposed via CLI: `./build/mkc compile --input examples/gemm_vec4.mkc --out build/gemm_vec4.cuh` (optional `--schedule <file.json>` overrides any inline schedule).

---

## 7. Schedule Autotuner & Per-Size Cache (`MKC-017`)
*Entry points:* `compiler/autotune/cache.hpp`, `compiler/autotune/cache.cpp`, `compiler/autotune/autotuner.hpp`, `compiler/autotune/autotuner.cpp`, `tests/test_autotuner.cpp`.

- **`generate_legal_candidates()`:** Deterministically enumerates `SearchSpace` (default Tesla T4 space: `tile_m/n ∈ {32, 64, 128}`, `tile_k ∈ {8, 16}`, `thread_m/n ∈ {4, 8}`, `unroll_k ∈ {4, 8}`, `vector_width ∈ {1, 4}`) and prunes **100% of illegal schedules** via `check_schedule_legality()` before any compilation or GPU launch.
- **`Autotuner::tune()`:** Checks `ScheduleCache` first (`MxNxK` key), compiles & evaluates legal candidates via a pluggable `ScheduleEvaluator` (CPU analytical T4 model or live GPU harness), enforces strict correctness gating (`NFR-01`: invalid candidates are never selected), and persists the winning schedule to deterministic JSON.
- **CLI (`mkc autotune`):** `mkc autotune --M <m> --N <n> --K <k> [--cache <cache.json>] [--out <best.json>] [--emit-cuda <best.cuh>] [--force]`.

---

## 8. Codegen Backends (CUDA C, LLVM NVPTX, OpenCL C)

*Entry points:* `compiler/backend/cuda_codegen.hpp`, `compiler/backend/cuda_codegen.cpp`, `compiler/cli/mkc.cpp`.

- **`emit_cuda(const KernelIR&, const CudaCodegenOptions&)`** verifies the IR first and lowers it deterministically into a `.cuh` header containing:
  1. `__global__ void <name>(int M, int N, int K, const float* A, const float* B, float* C)`
  2. `inline void launch_<name>(..., cudaStream_t stream = 0)`
- **Unbound naive lowering:** When no thread bindings or `LaunchConfig` are present on a 2+ level loop nest (`i -> j -> ...`), outer `i` (row) is mapped to `blockIdx.y * blockDim.y + threadIdx.y` and `j` (col) to `blockIdx.x * blockDim.x + threadIdx.x` (default `dim3(16, 16, 1)`) with bounds guards (`i < M && j < N`). The output element is zero-initialized before the reduction loop so repeated benchmark launches are idempotent.
- **Bound/staged IR lowering:** Already supports `ThreadBinding` (`blockIdx`/`threadIdx`), `__shared__` and register array `AllocBuffer`, `#pragma unroll <N>`, and `__syncthreads()`, ready for M2 passes.
- **CLI (`mkc`):** `mkc emit-naive [--name <name>] [--M <m>] [--N <n>] [--K <k>] [--target <cuda|llvm-nvptx|opencl>] [--out <file>] [--dump-ir <file.ir>]`.

### 8.1 LLVM IR → NVPTX Backend (`MKC-022`)
*Entry points:* `compiler/backend/llvm_nvptx_codegen.hpp`, `compiler/backend/llvm_nvptx_codegen.cpp`, `tests/test_llvm_nvptx_codegen.cpp`.

- Lowers the exact same post-pass `KernelIR` directly into opaque-pointer LLVM IR (`.ll`) targeting `nvptx64-nvidia-cuda`:
  - Shared tiles → module-level `addrspace(3)` globals (`align 16`); register tiles & loop counters → entry-block `alloca`s (`@llvm.memset.p0.i64` zero-init).
  - Thread bindings → `@llvm.nvvm.read.ptx.sreg.ctaid.*` / `tid.*`; `Sync` → `@llvm.nvvm.barrier0()`.
  - `vector_width == 4` → `<4 x float>` `align 16` loads/stores (and `insertelement` packing for register arrays); `BinOp::Max` → `fcmp ogt` + `select`; unroll factors → `!llvm.loop.unroll.count`; kernel entry marked via `!nvvm.annotations`.
- Lower to PTX with `llc -march=nvptx64 -mcpu=sm_75 -O3 <file.ll> -o <file.ptx>`, or invoke via CLI: `mkc compile --input examples/gemm_vec4.mkc --target llvm-nvptx --out build/gemm.ll`.

### 8.2 OpenCL C Backend (`MKC-023`)
*Entry points:* `compiler/backend/opencl_codegen.hpp`, `compiler/backend/opencl_codegen.cpp`, `bench/opencl_runner.cpp`, `tests/test_opencl_codegen.cpp`.

- Lowers the exact same post-pass `KernelIR` (zero changes to any optimization pass) into portable OpenCL C 1.2+ (`.cl`):
  - `__kernel void <name>(...)` with `__global const float*` inputs and `__global float*` outputs.
  - `BlockX/Y/Z` → `get_group_id(0/1/2)`, `ThreadX/Y/Z` → `get_local_id(0/1/2)`, `Shared` → `__local`, `Sync` → `barrier(CLK_LOCAL_MEM_FENCE)`.
  - `vector_width == 4` → `vload4`/`vstore4` (and `(float4)(...)` packing on register arrays), `BinOp::Max` → `fmax`, `#pragma unroll`.
- Invoke via CLI: `mkc compile --input examples/gemm_vec4.mkc --fuse bias_relu --target opencl --out build/gemm.cl`.
- Build & run live desktop OpenCL validation with `cmake -B build-ocl -DENABLE_CUDA=OFF -DENABLE_OPENCL=ON && cmake --build build-ocl --target mkc_opencl_runner && ./build-ocl/mkc_opencl_runner`.

---

## 9. Validation & Benchmark Harness

*Entry points:* `bench/cpu_ref.hpp`, `bench/harness.cu`, `src/common.cuh`.

- **CPU Reference (`bench/cpu_ref.hpp`):** FP64-accumulated row-major GEMM `cpu_matmul_ref()` and `validate_outputs()` using `|got - ref| <= 1e-3 * max(1.0, |ref|)` (reporting `max_abs_error` and rejecting `NaN`/`Inf`).
- **Median Timing (`src/common.cuh`):** `timeMS()` runs a warm-up launch followed by per-run CUDA event timing and returns the **median** latency in ms (NFR-05).
- **Benchmark Harness (`bench/harness.cu`) & Core Sweep (`MKC-014`):**
  1. Validates `mkc_naive_gen` on `64x64x64`, `73x117x59`, and `128x128x128`, plus all 4 runnable Core pass stages (`mkc_core_thread_mapped`, `mkc_core_smem`, `mkc_core_reg_blocked`, `mkc_core_unrolled`, compiled from `schedules/default_core.json`) on `128x128x128` against `cpu_matmul_ref`. Supports `--sanitizer-only` for fast `compute-sanitizer` (`memcheck` + `racecheck`) runs.
  2. Benchmarks `cublas`, `hand_naive`, `hand_warptiling`, `mkc_naive_gen`, and all 4 Core pass stages across `N = 512, 1024, 2048, 4096, 8192` (configurable via `--sizes`), validating every kernel against cuBLAS and rejecting failures.
  3. Writes standardized CSV (`--csv <path>`) with hardware/toolchain metadata header (`gpu_name`, `driver_version`, `cuda_runtime_version`, `nvcc_version`, `date_utc`) and columns `kernel,variant,schedule_id,N,time_ms_median,gflops,pct_of_cublas,max_abs_error`.
  4. Orchestrated end-to-end on Tesla T4 via `scripts/run_core_sweep.sh` (build -> ctest -> `compute-sanitizer` memcheck/racecheck -> `core_per_pass.csv` sweep -> optional Nsight Compute `ncu` capture).

---

## 10. Recorded Full-Tier GPU Results (Tesla T4, CUDA 13.0)

*Full CSV:* [`bench/results/full_autotuned.csv`](../bench/results/full_autotuned.csv) · *Core CSV:* [`bench/results/core_per_pass.csv`](../bench/results/core_per_pass.csv) · *Toolchain:* `nvcc 13.0.88`, GCC `13.3.0`, `sm_75`.

### Verification Summary
- **CPU-only unit tests:** `80/80` passing (verified on Tesla T4 Linux host plus Ubuntu & macOS CI).
- **`compute-sanitizer --tool memcheck`:** `0 errors` across all 7 compiler-generated kernels (including `float4`).
- **`compute-sanitizer --tool racecheck`:** `0 hazards` (`0 errors`, `0 warnings`).
- **Numerical accuracy:** `100% PASS` against FP64 `cpu_matmul_ref` and `cublasSgemm` across `N = 512..8192`.

### Per-Pass & Autotuned Throughput Progression (GFLOP/s)

| Kernel | 512 | 1024 | 2048 | 4096 | 8192 | % cuBLAS (4096) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `hand_naive` | 56.1 | 60.6 | 61.2 | 61.6 | 60.3 | 1.6% |
| `mkc_naive_gen` | 343.1 | 232.2 | 208.2 | 203.8 | 180.9 | 5.1% |
| `mkc_core_thread_mapped` | 39.0 | 39.6 | 41.8 | 39.4 | 33.2 | 1.0% |
| `mkc_core_smem` | 444.3 | 361.2 | 346.4 | 337.7 | 284.7 | 8.5% |
| `mkc_core_reg_blocked` | 1490.0 | 2389.0 | 2806.5 | 2605.6 | 2186.1 | 65.7% |
| `mkc_core_unrolled` | 1697.4 | 2798.1 | 3381.2 | 3134.6 | 2741.0 | 79.1% |
| `mkc_full_vec4` | 1957.2 | 3203.9 | 3763.4 | 3395.7 | 2847.1 | 85.7% |
| **`mkc_autotuned`** | **2842.6** | **3277.8** | **3799.0** | **3428.0** | **2844.5** | **86.5%** |
| `hand_warptiling` | 2247.8 | 4804.1 | 6132.2 | 4306.5 | 3535.3 | 108.7% |
| `cublas` | 4566.5 | 6250.2 | 7376.8 | 3963.7 | 3794.5 | 100.0% |

*Note: `hand_warptiling` reaching `108.7%` of cuBLAS at `N = 4096` is a Tesla T4 `70 W` TDP clock-throttling & harness-ordering effect (at full boost `N = 2048` it is `83.1%`, and at steady-state `N = 8192` it is `93.2%`). See [`docs/results.md`](results.md#21-why-hand_warptiling-exceeds-100-of-cublas-at-n--4096) for the full analysis.*

See [`docs/results.md`](results.md) for the full 4-way and per-pass charts and gap analysis.
