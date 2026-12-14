# Testing, CPU IR Simulation, Sanitizer & Verification Guide

**Related Docs:** [Compiler Architecture](compiler.md) · [Loop-Nest IR Spec](ir_spec.md) · [Frontends & CLI](frontends_and_cli.md) · [Multi-Backend Codegen](backends.md) · [Benchmark Results](results.md)

`mkc` enforces a **correctness-first** verification pyramid: every pass and backend is verified on CPU without a GPU, and every GPU kernel is gated by numerical validation and NVIDIA `compute-sanitizer` before any benchmark number is accepted.

---

## 1. CPU-Only Unit Test Suite (`tests/` — 20 Suites, 80 Tests)

Build and run on macOS or Linux without CUDA or a GPU:
```bash
cmake -B build -DENABLE_CUDA=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
```

### Test Suite Coverage

| Category | Test Files | What Is Verified |
| :--- | :--- | :--- |
| **IR, Printer & Verifier** | `test_ir_basic.cpp`, `test_ir_printer_verifier.cpp` | AST construction, traversal, byte-identical `dump_ir()`, all `verify_ir()` rejection rules |
| **Schedule & Pass Manager** | `test_legality.cpp`, `test_pass_manager.cpp` | Positivity, divisibility, `sm_75` SMEM/thread caps, `vector_width` alignment, `stop_after`, numbered dumps |
| **7 Optimization Passes** | `test_pass_tiling.cpp`, `test_pass_thread_mapping.cpp`, `test_pass_smem_staging.cpp`, `test_pass_reg_blocking.cpp`, `test_pass_unrolling.cpp`, `test_pass_vectorize.cpp`, `test_pass_fusion.cpp` | Golden-IR snapshot diffs (`01_tiling.ir`–`07_fusion_bias_relu.ir`) + cooperative CPU IR numeric execution |
| **Frontends & Autotuner** | `test_frontend_builder.cpp`, `test_frontend_parser.cpp`, `test_autotuner.cpp` | C++ Builder API, `.mkc` parser & `line:col` diagnostics, 100% legality pruning, cache round-trip, correctness gating |
| **3 Codegen Backends** | `test_cuda_codegen_naive.cpp`, `test_llvm_nvptx_codegen.cpp`, `test_opencl_codegen.cpp` | Deterministic CUDA C, opaque-pointer LLVM NVPTX, and OpenCL C emission + invalid-IR rejection |
| **End-to-End & Reference** | `test_cpu_ref.cpp`, `test_core_pipeline_e2e.cpp`, `test_smoke.cpp` | FP64 CPU reference accuracy, NaN/Inf rejection, full Core + Full pipeline determinism |

---

## 2. Cooperative CPU IR Interpreter (`tests/test_utils.hpp`)

To verify optimization passes numerically **without a GPU**, `tests/test_utils.hpp` implements `eval_gemm_ir()`:
- **Block & thread simulation:** Iterates over every `(block.y, block.x)` tile, allocates block-scoped `shared` memory arrays (`As`, `Bs`), and executes thread-bound `(ty, tx)` loops across all threads in the block.
- **Barrier semantics (`Sync`):** Splits block-level execution at `Sync` phases inside `ko` so every thread finishes cooperative global → shared loads before any thread reads `As`/`Bs`, and every thread finishes inner compute before the next `ko` tile overwrites shared memory.
- **Vector lanes & fused epilogues:** Evaluates `vector_width == 4` loads/stores element-by-element across all 4 contiguous lanes and evaluates `BinOp::Max` (`max(x, 0.0)`) and optional `bias[N]` buffers.

---

## 3. Golden-IR Snapshot Workflow (`tests/golden/`)

Every pass has a canonical golden IR snapshot in `tests/golden/`:
- `01_tiling.ir` → `02_thread_mapping.ir` → `03_smem_staging.ir` → `04_reg_blocking.ir` → `05_unrolling.ir` → `06_vectorize.ir` → `07_fusion_bias_relu.ir`

`expect_matches_golden_ir()` compares `dump_ir(kernel)` line-by-line against the snapshot file and prints a unified diff on mismatch. Any intentional IR change requires updating the corresponding golden file and re-running the full 80-test suite.

---

## 4. Numerical Tolerance & FP64 Reference (`bench/cpu_ref.hpp`)

All CPU and GPU validations use the same tolerance gate (`NFR-01`):
$$|\text{got} - \text{ref}| \le 10^{-3} \cdot \max(1.0,\ |\text{ref}|)$$
- `cpu_matmul_ref()` accumulates dot products in **FP64 (`double`)** before casting back to `float`, preventing reference drift.
- `validate_outputs()` explicitly rejects `NaN` and `Inf` and reports `max_abs_error` and the first mismatching index.
- On GPU (`bench/harness.cu`), small/rectangular sizes (`64³`, `73×117×59`, `128³`) are checked against `cpu_matmul_ref()`, and large sweep sizes (`N = 512–8192`) are checked against `cublasSgemm`.

---

## 5. GPU Sanitizer & Automated CI

### NVIDIA `compute-sanitizer` (CUDA GPU Host)
`scripts/run_full_sweep.sh` gates every benchmark sweep with both memory and race checks:
```bash
compute-sanitizer --tool memcheck --error-exitcode 1 ./build-cuda/mkc_bench --sanitizer-only
compute-sanitizer --tool racecheck --error-exitcode 1 ./build-cuda/mkc_bench --sanitizer-only
```
All 7 compiler-generated CUDA stages (including `float4` loads/stores) are verified with **0 `memcheck` errors** and **0 `racecheck` hazards**.

### GitHub Actions CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml))
Runs automatically on every push and PR across **`ubuntu-latest`** and **`macos-latest`**:
1. Configures and builds `-DENABLE_CUDA=OFF -DCMAKE_BUILD_TYPE=Release`.
2. Runs all 80 GoogleTest unit tests via `ctest --test-dir build --output-on-failure`.
3. Smoke-tests `mkc emit-naive`, `mkc compile` across all 3 backends (`cuda`, `llvm-nvptx`, `opencl`) with `--fuse bias_relu`, and `mkc autotune`.
