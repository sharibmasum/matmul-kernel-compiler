# Product Requirements Document: Interactive Matmul Kernel Compiler (`mkc repl` & `mkc studio`)

**Author:** Sharib Masum · **Date:** December 14, 2026  
**Related Docs:** [Core PRD](PRD.md) · [Interactive Tickets](INTERACTIVE_TICKETS.md) · [Compiler Architecture](compiler.md) · [Benchmark Results](results.md)

---

## 1. Overview

> **One-liner:** *An interactive compiler workbench and unified CPU/GPU JIT runtime for `mkc` that lets users edit schedules, step through IR passes, inspect CUDA/LLVM/OpenCL codegen, and execute, validate, and autotune kernels live on whichever CPU or GPU is connected.*

Milestones M0–M5 (`MKC-001` through `MKC-023`) delivered a complete batch matmul compiler: a typed loop-nest IR, 7 AST optimization passes, C++ Builder and `.mkc` text frontends, a legality-pruned autotuner, and 3 independent backends (`CUDA C`, `LLVM IR → NVPTX`, `OpenCL C`).

Today, however, using `mkc` requires a multi-step batch loop: edit a schedule or `.mkc` file, invoke `mkc compile`, manually wire the emitted `.cuh`/`.cl` file into a CMake target, recompile the benchmark harness, and re-run. This PRD defines **Milestones M6–M9 (`MKC-024`–`MKC-035`)** to turn `mkc` into an **interactive compiler workbench** backed by a unified `DeviceExecutor` runtime that works seamlessly on:
- **Any CPU** (`cpu-sim` cooperative IR interpreter — macOS/Linux/CI),
- **Apple Silicon & desktop GPUs** (`opencl-gpu` in-process OpenCL JIT), and
- **NVIDIA GPUs** (`cuda-gpu` in-process NVRTC CUDA C → PTX JIT + cuBLAS baseline).

```text
  Interactive User (mkc repl / mkc studio Web UI)
                      │
                      ▼
             CompilerSession
   (shape · schedule · fusion · pass history · IR diffs)
                      │
                      ▼
       Existing mkc Core (unchanged passes & backends)
   Parser ─► Legality ─► 7 AST Passes ─► CUDA / LLVM / OpenCL
                      │
                      ▼
           Unified DeviceExecutor (auto-detected)
      ┌───────────────┼───────────────┐
      ▼               ▼               ▼
  cpu-sim        opencl-gpu       cuda-gpu
 (IR interp)    (OpenCL JIT)    (NVRTC + cuBLAS)
```

### Milestone Tiers

| Tier | Milestone | Priority | Deliverable ("Done" Criteria) |
| :--- | :---: | :---: | :--- |
| **Runtime & Session** | M6 | P0 | Unified `DeviceExecutor` interface, `CpuSimExecutor` (promoted `eval_gemm_ir`), `OpenClExecutor` (in-process JIT), and `CompilerSession` with pass history & unified IR diffs |
| **Interactive REPL** | M7 | P1 | `./build/mkc repl` interactive shell with live schedule editing, pass stepping/diffs, 3-backend inspection, live `run`/`bench` with delta tracking, and hardware-in-the-loop `autotune --live` |
| **NVIDIA Live JIT** | M8 | P2 | `CudaNvrtcExecutor` compiling emitted CUDA C to PTX in-process via NVRTC + CUDA Driver API, with live CUDA event timing and `% of cuBLAS` baseline reporting |
| **Local Web Studio** | M9 | P3 | `./build/mkc serve` local HTTP/JSON server + single-page HTML/JS playground (schedule sliders, pass stepper, IR diff viewer, 3-backend tabs, live GFLOP/s chart) and updated docs/CI |

Each milestone is a standalone, shippable deliverable.

---

## 2. Scope

### In Scope
- A unified `compiler/runtime/` library decoupling kernel execution from unit tests and standalone benchmark binaries.
- Runtime device discovery (`cpu-sim`, `opencl-gpu`, `cuda-gpu`) with explicit user switching inside a session.
- A stateful `CompilerSession` managing problem dimensions `(M, N, K)`, active `Schedule`, epilogue fusion mode (`none`, `bias`, `relu`, `bias_relu`), target backend, pass-by-pass IR snapshots, unified text diffs, and run history.
- An interactive zero-dependency C++17 terminal REPL (`./build/mkc repl`) supporting scripted/piped commands (`--script` or `stdin`) for automated testing.
- Hardware-in-the-loop live autotuning by plugging `DeviceExecutor` into the existing `mkc::autotune::ScheduleEvaluator` interface.
- Optional in-process NVIDIA CUDA JIT execution via NVRTC (`-DENABLE_CUDA=ON`) so users can test arbitrary schedules on Tesla T4 / NVIDIA GPUs without invoking `nvcc` or CMake.
- Optional local browser workbench (`mkc serve`) served on `127.0.0.1` only.

### Non-Goals
- Multi-user hosted SaaS deployment, authentication, or remote untrusted code execution over the public internet.
- Replacing `bench/harness.cu` or `scripts/run_full_sweep.sh` (the batch harness remains the canonical publication benchmark tool).
- Adding new IR optimization passes (such as warptiling or double buffering) in this PRD; those remain independent compiler-pass workstreams.
- Heavy frontend build toolchains (React/Webpack/Node required to build `mkc`) — the optional Web Studio must be a self-contained static HTML/CSS/JS bundle with zero build step.

---

## 3. Architectural Decisions

| Topic | Decision | Rationale |
| :--- | :--- | :--- |
| **Core Reuse** | Keep all 7 AST passes and 3 backends untouched; wrap them via `CompilerSession` | Preserves 100% of existing 80/80 unit tests, golden IRs, and determinism guarantees. |
| **CPU Execution** | Promote `eval_gemm_ir()` from `tests/test_utils.hpp` into `compiler/runtime/cpu_executor.{hpp,cpp}` | Single source of truth for cooperative IR simulation shared by tests and `mkc repl`. |
| **Apple Silicon / Desktop GPU** | In-process OpenCL JIT (`clBuildProgram`) wrapped in `OpenClExecutor` (guarded by `-DENABLE_OPENCL=ON`) | Enables real GPU execution and timing on macOS (M1–M4) and Linux OpenCL drivers with ~15–30 ms compile latency. |
| **NVIDIA Live GPU** | In-process **NVRTC** (`libnvrtc`) + CUDA Driver API (`cuModuleLoadData` / `cuLaunchKernel`) guarded by `-DENABLE_CUDA=ON` | Compiles emitted CUDA C in-memory in ~50–150 ms without spawning `nvcc` or CMake; automatically falls back if NVRTC is unavailable. |
| **REPL Dependencies** | Standard C++17 (`std::getline`) with optional `linenoise`/POSIX TTY detection | Zero required third-party dependencies; builds cleanly on macOS and Linux CI. |
| **Live Autotuning** | Implement `DeviceScheduleEvaluator : public mkc::autotune::ScheduleEvaluator` | Directly reuses `Autotuner::tune()`, legality pruning, correctness gating, and JSON cache. |
| **Web Studio Backend** | Minimal localhost-only HTTP/JSON server (`127.0.0.1`) + zero-build static `studio/index.html` | No Node/npm build requirement; works immediately from `./build/mkc serve`. |

---

## 4. User Flows

### 4.1 CPU-Only Interactive Debugging (macOS / Linux — No GPU Required)
1. Launch `./build/mkc repl` (auto-selects `cpu-sim` if no GPU executor is compiled/available).
2. Set a small shape (`shape 64 64 64`) and edit schedule parameters (`set tile_m 32 tile_n 32 thread_m 4 thread_n 4 vector_width 4`).
3. Inspect legality immediately; if illegal (e.g., `thread_m 7`), receive the exact legality violation without crashing the session.
4. Step through passes (`passes`, `ir reg_blocking`, `diff smem_staging reg_blocking`) and inspect generated code (`emit cuda`, `emit llvm-nvptx`, `emit opencl`).
5. Run `run` (or `run --stage smem_staging`) to execute the IR on `cpu-sim` and verify `max_abs_error <= 1e-3 * max(1, |ref|)` against FP64 `cpu_matmul_ref`.

### 4.2 Apple Silicon / Desktop OpenCL Live GPU Exploration
1. Build with `-DENABLE_OPENCL=ON` and launch `./build/mkc repl` (auto-selects `opencl-gpu`, e.g., `Apple M1 Pro`).
2. Set `shape 512 512 512` (or `1024 1024 1024`) and `fuse bias_relu`.
3. Run `bench --runs 7` to JIT-compile the emitted OpenCL C kernel, validate against `cpu_matmul_ref` (or cached reference), and print median latency, GFLOP/s, and `% delta` vs. the previous run.
4. Run `autotune --live --max 12` to benchmark legal schedules on the live GPU, stream progress, and automatically apply and cache the fastest valid schedule.

### 4.3 NVIDIA GPU Live NVRTC Session (Tesla T4 / Linux GPU Host)
1. Build with `-DENABLE_CUDA=ON` and launch `./build/mkc repl` (auto-selects `cuda-gpu`).
2. Set `shape 2048 2048 2048` and compare `vector_width 1` vs. `vector_width 4` live via `bench`.
3. Each `bench` run JIT-compiles via NVRTC, validates against `cublasSgemm`, and reports median ms, GFLOP/s, `% of cuBLAS`, and speedup over the prior session run.
4. Run `autotune --live` to discover the optimal schedule on the live GPU and export it via `save tuned.cuh` or `save tuned.json`.

### 4.4 Local Web Studio (`mkc serve`, P3)
1. Launch `./build/mkc serve --port 8080` and open `http://127.0.0.1:8080`.
2. Adjust schedule sliders or edit `.mkc` code in the browser; legality and pass IR diffs update immediately.
3. Click **Run / Benchmark** to execute on the host's connected CPU or GPU and plot throughput across session iterations.

---

## 5. Functional Requirements

Areas: **RT** = Runtime & Executors · **SESS** = Session Engine · **REPL** = Terminal REPL · **TUNE** = Live Autotuner · **WEB** = Local Web Studio · **DOC** = Docs & CI

| ID | Requirement | Pri | Area |
| :--- | :--- | :---: | :---: |
| `IFR-01` | Unified `DeviceExecutor` interface and registry with automatic host device discovery (`cuda-gpu`, `opencl-gpu`, `cpu-sim`). | P0 | RT |
| `IFR-02` | `CpuSimExecutor` wrapping the promoted `eval_gemm_ir()` interpreter and FP64 `cpu_matmul_ref` validation for any runnable pass stage (including `bias`/`relu`/`bias_relu`). | P0 | RT |
| `IFR-03` | `OpenClExecutor` compiling emitted OpenCL C in-process (`clBuildProgram`), validating against FP64 reference, and measuring warm-up + median GPU kernel latency. | P0 | RT |
| `IFR-04` | `CompilerSession` holding mutable `(M, N, K)`, `Schedule`, `EpilogueKind`, target backend, active device, pass IR snapshots, unified line-by-line diffs, and run history. | P0 | SESS |
| `IFR-05` | Interactive `./build/mkc repl` subcommand supporting session commands (`shape`, `set`, `load`, `fuse`, `target`, `device`, `status`, `help`, `quit`). | P1 | REPL |
| `IFR-06` | Inspection commands in REPL (`passes`, `ir [stage]`, `diff <stageA> <stageB>`, `emit [target]`, `save <path>`) with deterministic output. | P1 | REPL |
| `IFR-07` | Execution commands in REPL (`run [--stage <pass>]`, `bench [--runs N]`, `history`) reporting compile time, `max_abs_error`, PASS/FAIL, median ms, GFLOP/s, and delta vs. previous run. | P1 | REPL |
| `IFR-08` | Non-interactive scripting mode (`mkc repl --script <file>` or piped `stdin`) with deterministic exit codes for CI testing. | P1 | REPL |
| `IFR-09` | `DeviceScheduleEvaluator` plugging any `DeviceExecutor` into `mkc::autotune::Autotuner` for `autotune --live`, with streaming per-candidate progress and JSON cache persistence. | P1 | TUNE |
| `IFR-10` | `CudaNvrtcExecutor` compiling emitted CUDA C to PTX in-process via NVRTC (`-DENABLE_CUDA=ON`), launching via CUDA Driver API, and timing via CUDA events. | P2 | RT |
| `IFR-11` | Live `cublasSgemm` validation and `% of cuBLAS` reporting inside `CudaNvrtcExecutor` (with FP64 CPU reference fallback for fused epilogues or small sizes). | P2 | RT |
| `IFR-12` | Localhost-only HTTP/JSON server (`./build/mkc serve --port <p>`) exposing `/api/state`, `/api/compile`, `/api/diff`, `/api/run`, `/api/autotune`, and `/api/devices`. | P3 | WEB |
| `IFR-13` | Zero-build static `studio/index.html` web playground consuming the `mkc serve` API (schedule sliders, pass stepper, IR diff, 3-backend viewer, GFLOP/s run chart). | P3 | WEB |
| `IFR-14` | Updated `README.md`, `docs/compiler.md`, and GitHub Actions CI covering `mkc repl` scripted smoke tests and runtime unit tests. | P3 | DOC |

---

## 6. Non-Functional Requirements

| ID | Requirement |
| :--- | :--- |
| `INFR-01` | **Correctness parity (`NFR-01`):** Every live execution (`cpu-sim`, `opencl-gpu`, `cuda-gpu`) enforces `\|got - ref\| <= 1e-3 * max(1.0, \|ref\|)` and rejects `NaN`/`Inf` before reporting throughput or accepting an autotuned schedule. |
| `INFR-02` | **CPU-only CI compatibility (`NFR-02`):** Default `-DENABLE_CUDA=OFF -DENABLE_OPENCL=OFF` builds and passes all unit tests + scripted `mkc repl` tests on Ubuntu & macOS CI with zero GPU hardware. |
| `INFR-03` | **Graceful error recovery:** Illegal schedules, parse errors, or device compilation failures never crash the interactive session; prior valid session state is preserved or clearly flagged. |
| `INFR-04` | **Interactive responsiveness:** IR recompilation + legality check completes in `< 10 ms`; OpenCL JIT in `< 200 ms`; NVRTC JIT in `< 500 ms`. |
| `INFR-05` | **CPU-sim safety guardrail:** Executing `cpu-sim` on large sizes (e.g., `M * N * K > 16,777,216`, i.e., `> 256³`) warns and requires `--force` so users don't accidentally hang their terminal. |
| `INFR-06` | **Local-only security (`mkc serve`):** HTTP server binds strictly to `127.0.0.1` (never `0.0.0.0` by default) and performs no shell execution of user input. |
| `INFR-07` | **Zero regression:** All 80 existing GoogleTest cases and golden IR snapshots continue passing unchanged. |

---

## 7. Architecture & Core Interfaces

### 7.1 Repository Additions

```text
compiler/
├── runtime/
│   ├── executor.hpp          # DeviceExecutor, DeviceInfo, ExecutionResult, ExecutorRegistry
│   ├── executor.cpp          # Auto-detection & registry
│   ├── cpu_executor.hpp/.cpp # Promoted eval_gemm_ir() + CpuSimExecutor
│   ├── opencl_executor.hpp/.cpp  # Optional (-DENABLE_OPENCL=ON) in-process OpenCL JIT
│   └── cuda_nvrtc_executor.hpp/.cpp # Optional (-DENABLE_CUDA=ON) in-process NVRTC JIT
├── interactive/
│   ├── session.hpp/.cpp      # CompilerSession (state, pass snapshots, unified diff, history)
│   ├── repl.hpp/.cpp         # Terminal REPL command parser & formatter
│   └── server.hpp/.cpp       # Optional localhost HTTP/JSON server (M9)
└── cli/
    └── mkc.cpp               # Adds `mkc repl` and `mkc serve` subcommands
studio/
└── index.html                # Self-contained zero-build Web Studio UI (M9)
```

### 7.2 `DeviceExecutor` Contract (`compiler/runtime/executor.hpp`)

```cpp
namespace mkc::runtime {

struct DeviceInfo {
    std::string id;          // "cpu-sim", "opencl-gpu", "cuda-gpu"
    std::string display_name;// e.g. "Apple M1 Pro (OpenCL)" or "NVIDIA Tesla T4 (NVRTC)"
    bool is_gpu = false;
    bool supports_intermediate_ir = false; // true for cpu-sim
};

struct ExecutionRequest {
    const mkc::ir::KernelIR* kernel = nullptr;
    mkc::passes::Schedule schedule;
    mkc::passes::EpilogueKind epilogue = mkc::passes::EpilogueKind::None;
    int M = 128, N = 128, K = 128;
    int warmup_runs = 1;
    int timed_runs = 5;
    bool verify_reference = true;
    bool force_large_cpu = false;
};

struct ExecutionResult {
    bool compiled_ok = false;
    bool executed_ok = false;
    bool verified_ok = false;
    double compile_ms = 0.0;
    double median_ms = 0.0;
    double gflops = 0.0;
    double pct_of_cublas = 0.0; // populated by cuda-gpu when cublas baseline enabled
    double max_abs_error = 0.0;
    std::string error;
};

class DeviceExecutor {
public:
    virtual ~DeviceExecutor() = default;
    virtual DeviceInfo info() const = 0;
    virtual ExecutionResult execute(const ExecutionRequest& req) = 0;
};

} // namespace mkc::runtime
```

---

## 8. Risks & Mitigations

| Risk | Impact | Mitigation |
| :--- | :---: | :--- |
| **NVRTC headers/libs missing on some CUDA setups** | Medium | Detect `NVRTC` in `CMakeLists.txt` via `find_library(CUDA_NVRTC_LIBRARY nvrtc)`; enable `CudaNvrtcExecutor` only when present and log clearly in `mkc repl`. |
| **OpenCL deprecation warnings on macOS** | Low | Define `CL_SILENCE_DEPRECATION` (already used in `bench/opencl_runner.cpp`). |
| **Slow FP64 CPU reference on large GPU runs (`N >= 1024`)** | Medium | On `cuda-gpu`, validate against `cublasSgemm`; on `opencl-gpu`, cache reference outputs per `(M, N, K, epilogue, seed)` and support `--no-verify` for pure timing iterations after initial pass. |
| **Scope creep in Web UI** | High | Gate M9 behind M6–M8 completion; keep `studio/index.html` a single vanilla HTML/JS file with zero npm dependencies. |

---

## 9. Verification Strategy

1. **Unit Tests (CPU-Only CI):**
   - `tests/test_runtime_cpu_executor.cpp`: verifies `CpuSimExecutor` across naive, core, vectorized, and `bias_relu` fused IRs + large-size guardrail.
   - `tests/test_interactive_session.cpp`: verifies `CompilerSession` state transitions, legality rejection preserving prior state, unified IR diffs, and run history.
   - `tests/test_interactive_repl.cpp`: drives `mkc repl` via scripted input streams covering all commands and error paths.
   - `tests/test_live_autotuner.cpp`: verifies `DeviceScheduleEvaluator` with a deterministic mock/CPU executor and cache persistence.
2. **Hardware Verification (Local Mac & Tesla T4):**
   - macOS (`-DENABLE_OPENCL=ON`): live `mkc repl` session running `bench` and `autotune --live` on Apple Silicon GPU with `0.000e+00` error.
   - Tesla T4 (`-DENABLE_CUDA=ON`): live `mkc repl` session running NVRTC `bench` and `autotune --live` across `N = 512–4096` with `% of cuBLAS` validation.
