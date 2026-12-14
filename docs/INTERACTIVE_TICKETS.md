# Interactive Compiler Roadmap & Build Tickets (`MKC-024`–`MKC-035`)

**Specification:** [Interactive PRD](INTERACTIVE_PRD.md) · **Core Roadmap:** [TICKETS.md](TICKETS.md) · **Architecture:** [compiler.md](compiler.md)  
**Stack:** C++17 · CMake · GoogleTest · OpenCL 1.2+ (optional) · CUDA NVRTC & Driver API (optional)

---

## Overview

This roadmap tracks Milestones **M6–M9 (`MKC-024` through `MKC-035`)**, extending `mkc` from a batch CLI compiler into an interactive CPU/GPU compiler workbench (`mkc repl` and optional `mkc studio`).

### Definition of Done (for every ticket)
1. **CPU-only CI passes** (`cmake -B build -DENABLE_CUDA=OFF && ctest --test-dir build`) with zero regressions to the existing 80 tests (`INFR-02`, `INFR-07`).
2. **Correctness parity** — every live executor enforces `|got - ref| <= 1e-3 * max(1.0, |ref|)` and rejects `NaN`/`Inf` (`INFR-01`).
3. **Graceful error handling** — invalid schedules, parse errors, or device errors return structured messages without crashing the session (`INFR-03`).
4. **Living documentation** — `docs/compiler.md` and `docs/INTERACTIVE_TICKETS.md` updated as each ticket lands.

---

## Progress Summary

| Ticket | Title | Milestone | Tier | Pri | Status | Depends On |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| `MKC-024` | Unified `DeviceExecutor` interface, registry & promoted CPU IR interpreter | M6 | Runtime | P0 | ✅ Done | `MKC-023` |
| `MKC-025` | `CpuSimExecutor` with FP64 reference validation & large-size guardrail | M6 | Runtime | P0 | ✅ Done | `MKC-024` |
| `MKC-026` | `OpenClExecutor` for in-process Apple Silicon / desktop GPU JIT & timing | M6 | Runtime | P0 | ✅ Done | `MKC-024` |
| `MKC-027` | `CompilerSession` state engine (pass snapshots, unified IR diff, run history) | M6 | Runtime | P0 | ✅ Done | `MKC-025` |
| `MKC-028` | `mkc repl` interactive CLI shell (session, inspection & scripted mode) | M7 | REPL | P1 | ⬜ Todo | `MKC-027` |
| `MKC-029` | Live `run`, `bench`, baseline delta tracking & artifact `save` in REPL | M7 | REPL | P1 | ⬜ Todo | `MKC-026`, `MKC-028` |
| `MKC-030` | Hardware-in-the-loop `autotune --live` via `DeviceScheduleEvaluator` | M7 | REPL | P1 | ⬜ Todo | `MKC-029` |
| `MKC-031` | `CudaNvrtcExecutor` (in-process NVRTC CUDA C → PTX JIT & Driver launch) | M8 | NVIDIA JIT | P2 | ⬜ Todo | `MKC-024` |
| `MKC-032` | Live `cublasSgemm` validation & `% of cuBLAS` reporting in `CudaNvrtcExecutor` | M8 | NVIDIA JIT | P2 | ⬜ Todo | `MKC-031` |
| `MKC-033` | Localhost HTTP/JSON API server (`mkc serve`) wrapping `CompilerSession` | M9 | Web Studio | P3 | ⬜ Todo | `MKC-029`, `MKC-030` |
| `MKC-034` | Zero-build `studio/index.html` Web Playground (sliders, IR diff, live chart) | M9 | Web Studio | P3 | ⬜ Todo | `MKC-033` |
| `MKC-035` | CI workflow updates, interactive walkthrough docs & README refresh | M9 | Web Studio | P3 | ⬜ Todo | `MKC-030` |

---

## Milestone M6 — Unified Runtime & Session Foundation (P0)

### `MKC-024` — Unified `DeviceExecutor` Interface, Registry & Promoted CPU IR Interpreter
- **Status:** ✅ Done · **Tier / Pri:** Runtime / P0 · **PRD:** `IFR-01`, `INFR-02`, `INFR-07`
- **Goal:** Establish `compiler/runtime/` with the `DeviceExecutor` interface (`DeviceInfo`, `ExecutionRequest`, `ExecutionResult`), an auto-detecting `ExecutorRegistry`, and promote `eval_gemm_ir()` out of `tests/test_utils.hpp` into `compiler/runtime/` so both tests and interactive tools share one interpreter.
- **Files:** `compiler/runtime/executor.hpp`, `compiler/runtime/executor.cpp`, `compiler/runtime/ir_interpreter.hpp`, `compiler/runtime/ir_interpreter.cpp`, `tests/test_utils.hpp` (thin wrapper/re-export), `CMakeLists.txt`.
- **Acceptance Criteria:**
  - [x] `mkc_runtime` CMake library compiles cleanly with `-DENABLE_CUDA=OFF -DENABLE_OPENCL=OFF`.
  - [x] `ExecutorRegistry::discover()` always registers `cpu-sim` and conditionally registers GPU executors when enabled and present.
  - [x] All 80 existing GoogleTest cases pass unchanged after promoting `eval_gemm_ir()`.

### `MKC-025` — `CpuSimExecutor` with FP64 Reference Validation & Large-Size Guardrail
- **Status:** ✅ Done · **Tier / Pri:** Runtime / P0 · **PRD:** `IFR-02`, `INFR-01`, `INFR-05` · **Depends on:** `MKC-024`
- **Goal:** Implement `CpuSimExecutor` to execute any runnable `KernelIR` (naive, intermediate pass stages, vectorized, and fused `bias`/`relu`/`bias_relu`) on CPU, validate against `cpu_matmul_ref()`, and guard against accidental hangs on large matrix sizes.
- **Files:** `compiler/runtime/cpu_executor.hpp`, `compiler/runtime/cpu_executor.cpp`, `tests/test_runtime_cpu_executor.cpp`.
- **Acceptance Criteria:**
  - [x] Executes naive, `smem_staging`, `reg_blocking`, `unrolling`, `vectorize`, and `fusion` (`bias_relu`) IRs and reports `max_abs_error` + elapsed time.
  - [x] Rejects `M * N * K > 16,777,216` (`256³`) with an actionable message unless `force_large_cpu == true`.
  - [x] Unit tests cover PASS, FAIL (corrupted kernel), epilogue fusion, and the large-size guardrail.

### `MKC-026` — `OpenClExecutor` for In-Process Apple Silicon / Desktop GPU JIT & Timing
- **Status:** ✅ Done (live-verified on Apple Silicon GPU) · **Tier / Pri:** Runtime / P0 · **PRD:** `IFR-03`, `INFR-01`, `INFR-04` · **Depends on:** `MKC-024`
- **Goal:** Extract and generalize the OpenCL host runtime from `bench/opencl_runner.cpp` into `OpenClExecutor` (`-DENABLE_OPENCL=ON`), enabling in-process compilation of `emit_opencl()` output, cached FP64 reference validation, and warm-up + median kernel timing on macOS (Apple Silicon) and desktop OpenCL GPUs.
- **Files:** `compiler/runtime/opencl_executor.hpp`, `compiler/runtime/opencl_executor.cpp`, `CMakeLists.txt`.
- **Acceptance Criteria:**
  - [x] Auto-detects the default OpenCL GPU (falling back gracefully if no OpenCL platform/device exists).
  - [x] Compiles generated `.cl` source in-memory via `clBuildProgram`, returning compiler build logs cleanly in `ExecutionResult::error` on failure.
  - [x] Supports `none`, `bias`, `relu`, and `bias_relu` epilogues and validates `|got - ref| <= 1e-3 * max(1, |ref|)`.
  - [x] Verified live on Apple Silicon GPU with `0.000e+00` max error.

### `MKC-027` — `CompilerSession` State Engine (Pass Snapshots, Unified IR Diff, Run History)
- **Status:** ✅ Done · **Tier / Pri:** Runtime / P0 · **PRD:** `IFR-04`, `INFR-03`, `INFR-04` · **Depends on:** `MKC-025`
- **Goal:** Build the reusable `CompilerSession` class that owns active shape `(M, N, K)`, `Schedule`, `EpilogueKind`, target backend, active `DeviceExecutor`, cached pass-by-pass IR dumps, unified line-by-line diffing between any two stages, and timestamped benchmark history.
- **Files:** `compiler/interactive/session.hpp`, `compiler/interactive/session.cpp`, `tests/test_interactive_session.cpp`.
- **Acceptance Criteria:**
  - [x] Recompiles IR + captures all numbered pass snapshots (`00_initial` .. `07_fusion`) in `< 10 ms`.
  - [x] Illegal schedule updates report detailed legality errors without corrupting or crashing the session.
  - [x] `diff_stages(stage_a, stage_b)` produces a clean unified diff (`-` / `+` lines with context).
  - [x] Tracks `RunRecord` history and computes `% speedup` relative to the previous valid run on the same shape/device.

> ### Milestone M6 Gate (Runtime & Session Foundation) — Complete
> `mkc_runtime` and `CompilerSession` build cleanly on CPU-only CI and macOS OpenCL, pass all 87 unit tests, and execute live kernels on both `cpu-sim` and `opencl-gpu`.

---

## Milestone M7 — Interactive REPL & Live Autotuner (P1)

### `MKC-028` — `mkc repl` Interactive CLI Shell (Session, Inspection & Scripted Mode)
- **Status:** ⬜ Todo · **Tier / Pri:** REPL / P1 · **PRD:** `IFR-05`, `IFR-06`, `IFR-08`, `INFR-03` · **Depends on:** `MKC-027`
- **Goal:** Wire `CompilerSession` into a `./build/mkc repl` subcommand supporting interactive prompts, help text, session mutations (`shape`, `set`, `load`, `fuse`, `target`, `device`, `status`), compiler inspection (`passes`, `ir`, `diff`, `emit`), and non-interactive `--script <file>` / `stdin` execution.
- **Files:** `compiler/interactive/repl.hpp`, `compiler/interactive/repl.cpp`, `compiler/cli/mkc.cpp`, `tests/test_interactive_repl.cpp`.
- **Acceptance Criteria:**
  - [ ] `./build/mkc repl` starts up showing detected devices, active device, shape, schedule, and legality status.
  - [ ] Supports `set tile_m 64 tile_n 64 ...`, `load examples/gemm_vec4.mkc`, `load schedules/small_vec4.json`, `ir <pass>`, `diff <p1> <p2>`, `emit <cuda|llvm-nvptx|opencl>`.
  - [ ] `--script <file>` and piped `stdin` run deterministically and return non-zero exit code on script command errors when `--strict` is set.
  - [ ] Unit tests in `tests/test_interactive_repl.cpp` cover every command and invalid-input recovery.

### `MKC-029` — Live `run`, `bench`, Baseline Delta Tracking & Artifact `save` in REPL
- **Status:** ⬜ Todo · **Tier / Pri:** REPL / P1 · **PRD:** `IFR-07`, `INFR-01` · **Depends on:** `MKC-026`, `MKC-028`
- **Goal:** Add `run [--stage <pass>]`, `bench [--runs N] [--no-verify]`, `history`, and `save <path>` (saving `.ir`, `.cuh`, `.ll`, `.cl`, or `.json` by extension) to `mkc repl`.
- **Files:** `compiler/interactive/repl.cpp`, `compiler/interactive/session.cpp`, `tests/test_interactive_repl.cpp`.
- **Acceptance Criteria:**
  - [ ] `run` compiles, executes on active device, validates against reference, and prints `compile_ms`, `max_abs_error`, PASS/FAIL, `median_ms`, and `GFLOP/s`.
  - [ ] `bench` runs warm-up + `N` timed iterations (default 5), logs to `history`, and prints `% speedup` vs. previous run.
  - [ ] `run --stage <pass>` works on `cpu-sim` for any intermediate pass stage.
  - [ ] `save <file>` exports the current IR, emitted target code, or schedule JSON cleanly.

### `MKC-030` — Hardware-in-the-Loop `autotune --live` via `DeviceScheduleEvaluator`
- **Status:** ⬜ Todo · **Tier / Pri:** REPL / P1 · **PRD:** `IFR-09`, `INFR-01` · **Depends on:** `MKC-029`
- **Goal:** Implement `DeviceScheduleEvaluator` adapting any `DeviceExecutor` to `mkc::autotune::ScheduleEvaluator`, enabling live GPU/CPU autotuning inside `mkc repl` (`autotune --live [--max N] [--cache <file>]`) and CLI (`mkc autotune --live`).
- **Files:** `compiler/runtime/device_evaluator.hpp`, `compiler/runtime/device_evaluator.cpp`, `compiler/interactive/repl.cpp`, `compiler/cli/mkc.cpp`, `tests/test_live_autotuner.cpp`.
- **Acceptance Criteria:**
  - [ ] Prunes 100% of illegal schedules before JIT compilation.
  - [ ] Streams live per-candidate progress (`[k/N] <schedule_id> -> <GFLOP/s> (PASS/FAIL)`).
  - [ ] Rejects any candidate failing numerical verification and persists the winning schedule to the per-size JSON cache.
  - [ ] Automatically applies the winning schedule to the active `CompilerSession`.

> ### Milestone M7 Gate (Interactive REPL & Live Autotuner)
> Users can launch `./build/mkc repl` on macOS or Linux, interactively tune schedules, diff IR passes, inspect all 3 backends, benchmark live on CPU or Apple Silicon OpenCL GPU, and run live hardware autotuning.

---

## Milestone M8 — NVIDIA Live GPU Execution via NVRTC (P2)

### `MKC-031` — `CudaNvrtcExecutor` (In-Process NVRTC CUDA C → PTX JIT & Driver Launch)
- **Status:** ⬜ Todo · **Tier / Pri:** NVIDIA JIT / P2 · **PRD:** `IFR-10`, `INFR-04` · **Depends on:** `MKC-024`
- **Goal:** Implement `CudaNvrtcExecutor` (compiled when `-DENABLE_CUDA=ON` and `nvrtc` is detected) that compiles `emit_cuda()` kernel source to PTX in-memory via NVRTC, loads it with `cuModuleLoadDataEx`, launches with `cuLaunchKernel`, and times with CUDA events.
- **Files:** `compiler/runtime/cuda_nvrtc_executor.hpp`, `compiler/runtime/cuda_nvrtc_executor.cpp`, `CMakeLists.txt`.
- **Acceptance Criteria:**
  - [ ] Detects target GPU compute capability (`sm_75`, `sm_80`, `sm_86`, etc.) at runtime via `cuDeviceGetAttribute` and passes `--gpu-architecture=compute_XX` to NVRTC.
  - [ ] Strips host `launch_*` wrapper (or emits device-only kernel option) cleanly for NVRTC compilation.
  - [ ] Returns NVRTC compilation log in `ExecutionResult::error` on failure without crashing.
  - [ ] Verified live on NVIDIA Tesla T4 (`sm_75`) across naive, core, vectorized, and `bias_relu` fused kernels.

### `MKC-032` — Live `cublasSgemm` Validation & `% of cuBLAS` Reporting in `CudaNvrtcExecutor`
- **Status:** ⬜ Todo · **Tier / Pri:** NVIDIA JIT / P2 · **PRD:** `IFR-11`, `INFR-01` · **Depends on:** `MKC-031`
- **Goal:** Add live `cublasSgemm` reference validation and baseline timing inside `CudaNvrtcExecutor` so `bench` and `autotune --live` report exact `% of cuBLAS` directly inside `mkc repl`.
- **Files:** `compiler/runtime/cuda_nvrtc_executor.cpp`, `compiler/interactive/repl.cpp`.
- **Acceptance Criteria:**
  - [ ] Caches `cublasSgemm` reference output and baseline GFLOP/s per `(M, N, K)` inside the executor so repeated schedule tweaks don't re-pay cuBLAS setup cost.
  - [ ] Falls back to FP64 CPU reference (or GPU bias+ReLU post-op on cuBLAS output) when `EpilogueKind != None`.
  - [ ] Reports `pct_of_cublas` in `mkc repl` `bench` and `history` tables.

> ### Milestone M8 Gate (NVIDIA Live JIT)
> On an NVIDIA GPU host, `./build/mkc repl` compiles arbitrary legal schedules in-process via NVRTC in `< 500 ms`, validates against cuBLAS, and runs live `autotune --live` with `% of cuBLAS` reporting.

---

## Milestone M9 — Optional Local Web Studio & Documentation (P3)

### `MKC-033` — Localhost HTTP/JSON API Server (`mkc serve`)
- **Status:** ⬜ Todo · **Tier / Pri:** Web Studio / P3 · **PRD:** `IFR-12`, `INFR-06` · **Depends on:** `MKC-029`, `MKC-030`
- **Goal:** Add `./build/mkc serve [--port 8080]` serving a localhost-only (`127.0.0.1`) HTTP/JSON API over `CompilerSession` plus static assets from `studio/`.
- **Files:** `compiler/interactive/server.hpp`, `compiler/interactive/server.cpp`, `compiler/cli/mkc.cpp`, `tests/test_interactive_server.cpp`.
- **Acceptance Criteria:**
  - [ ] Binds strictly to `127.0.0.1` and never invokes shell commands from request payloads.
  - [ ] Exposes `GET /api/devices`, `GET /api/state`, `POST /api/compile`, `POST /api/diff`, `POST /api/run`, and `POST /api/autotune`.
  - [ ] JSON request/response handlers unit-tested without requiring live sockets on CI.

### `MKC-034` — Zero-Build `studio/index.html` Web Playground
- **Status:** ⬜ Todo · **Tier / Pri:** Web Studio / P3 · **PRD:** `IFR-13` · **Depends on:** `MKC-033`
- **Goal:** Build a self-contained single-page HTML/CSS/JS frontend (zero npm/Node build step) for interactive schedule tuning, pass-by-pass IR diffing, 3-backend codegen tabs, and live GFLOP/s history charting.
- **Files:** `studio/index.html`.
- **Acceptance Criteria:**
  - [ ] Interactive controls for `(M, N, K)`, schedule parameters, epilogue fusion, and active device selector.
  - [ ] Live legality badge with shared-memory and threads/block budget bars.
  - [ ] Pass stepper (`00_initial` .. `07_fusion`) with unified diff toggle and tabbed `CUDA C` / `LLVM NVPTX` / `OpenCL C` code viewer.
  - [ ] **Run / Benchmark** and **Autotune** buttons plotting GFLOP/s across session runs.

### `MKC-035` — CI Workflow Updates, Interactive Walkthrough Docs & README Refresh
- **Status:** ⬜ Todo · **Tier / Pri:** Web Studio / P3 · **PRD:** `IFR-14`, `INFR-02` · **Depends on:** `MKC-030`
- **Goal:** Add scripted `mkc repl` smoke tests to `.github/workflows/ci.yml` and document interactive workflows in `README.md` and `docs/compiler.md`.
- **Files:** `.github/workflows/ci.yml`, `README.md`, `docs/compiler.md`, `docs/INTERACTIVE_TICKETS.md`.
- **Acceptance Criteria:**
  - [ ] GitHub Actions runs scripted `mkc repl` smoke test (`shape`, `set`, `diff`, `emit`, `run` on `cpu-sim`) on both `ubuntu-latest` and `macos-latest`.
  - [ ] `README.md` Quick Start includes `./build/mkc repl` examples for CPU, Apple Silicon OpenCL, and NVIDIA CUDA.
