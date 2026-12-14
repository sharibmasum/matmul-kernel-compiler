# Frontends, Schedule Schema, Autotuner & CLI Reference

**Related Docs:** [Compiler Architecture](compiler.md) · [Loop-Nest IR Spec](ir_spec.md) · [Multi-Backend Codegen](backends.md) · [Testing & Verification](testing_and_verification.md)

This guide covers all ways to drive `mkc`: the `.mkc` text DSL, the C++17 Builder API, decoupled JSON schedules, the legality-pruned schedule autotuner, and the `mkc` command-line tool.

---

## 1. `.mkc` Text Mini-Language (`compiler/frontend/parser.{hpp,cpp}`)

The `.mkc` frontend is a hand-written recursive-descent lexer and parser that separates the algorithm (`matmul`) from an optional inline `schedule { ... }` block and emits exact `line:col` diagnostics (`mkc::frontend::ParseError`).

### Grammar (EBNF)

```ebnf
program       := "kernel" IDENT "{" decl* matmul_stmt schedule_blk? "}"
decl          := ("in" | "out") IDENT ":" "f32" "[" dim "," dim "]"
dim           := IDENT | INT_LIT
matmul_stmt   := IDENT "=" "matmul" "(" IDENT "," IDENT ")"
schedule_blk  := "schedule" "{" sched_entry* "}"
sched_entry   := sched_key "=" INT_LIT
sched_key     := "tile_m" | "tile_n" | "tile_k"
               | "thread_m" | "thread_n" | "unroll_k" | "vector_width"
```

Line comments (`// ...`) are supported anywhere. Both symbolic (`f32[M, K]`) and concrete (`f32[64, 32]`) dimensions are accepted; inner `K` dimensions and output `[M, N]` shapes are validated at parse time.

### Example ([`examples/gemm_vec4.mkc`](../examples/gemm_vec4.mkc))

```text
kernel matmul_gen {
  in  A: f32[M, K]
  in  B: f32[K, N]
  out C: f32[M, N]

  C = matmul(A, B)

  schedule {
    tile_m = 128
    tile_n = 128
    tile_k = 8
    thread_m = 8
    thread_n = 8
    unroll_k = 8
    vector_width = 4
  }
}
```

---

## 2. C++17 Builder API (`compiler/frontend/builder.{hpp,cpp}`)

The Halide/TVM-style C++ API decouples tensor declarations and algorithm expressions from schedules:

```cpp
#include "compiler/frontend/builder.hpp"

using namespace mkc::frontend;
using namespace mkc::passes;

Buffer A("A", {"M", "K"});          // or concrete: Buffer A("A", {128, 64});
Buffer B("B", {"K", "N"});
MatmulExpr C = matmul(A, B, "C");

Schedule sched = load_schedule_file("schedules/default_vec4.json");
CompileOptions opts;
opts.kernel_name = "matmul_fused";
opts.epilogue = EpilogueKind::BiasRelu;
opts.dump_dir = "build/ir_dumps";   // optional numbered IR dumps

CompiledKernel out = compile(C, sched, opts);
// out.ir          -> verified mkc::ir::KernelIR
// out.ir_text     -> deterministic dump_ir(out.ir)
// out.cuda_source -> deterministic CUDA C (.cuh)
// out.pass_dumps  -> vector<PassDumpRecord> for every stage
```

- `compile_naive(C, name)` lowers directly to an unbound naive kernel without running optimization passes.
- `make_default_pass_manager()` builds the canonical 6-pass pipeline (`tiling → thread_mapping → smem_staging → reg_blocking → unrolling → vectorize`), with `EpilogueFusionPass` appended automatically when `opts.epilogue != EpilogueKind::None`.

---

## 3. Schedule Schema & Hardware Legality (`compiler/passes/schedule.*`, `legality.*`)

### Schedule Fields

| Field | Type | Description |
| :--- | :---: | :--- |
| `tile_m`, `tile_n`, `tile_k` | `int` | Threadblock tile dimensions (`BM × BN × BK`) |
| `thread_m`, `thread_n` | `int` | Per-thread register micro-tile (`TM × TN`) |
| `unroll_k` | `int` | Unroll factor for inner `ki` reduction loop |
| `vector_width` | `int` | Memory vectorization width (`1` = scalar `float`, `4` = `float4`) |

### Legality Gate Rules (`check_schedule_legality`)
Enforced **before any optimization pass runs**, parameterized by `TargetLimits` (defaults match NVIDIA Tesla T4 `sm_75`: `max_threads_per_block = 1024`, `max_shared_mem_bytes = 49152`):
1. **Positivity:** All 7 schedule parameters must be `> 0`; concrete `(M, N, K)` must be `>= 0`.
2. **Tile & thread divisibility:** `tile_m % thread_m == 0` and `tile_n % thread_n == 0`.
3. **Unroll divisibility:** `unroll_k <= tile_k` and `tile_k % unroll_k == 0`.
4. **Vector alignment:** `vector_width ∈ {1, 4}`; if `vector_width == 4`, requires `tile_k % 4 == 0` and `tile_n % 4 == 0`.
5. **Problem divisibility (when concrete dims > 0):** `M % tile_m == 0`, `N % tile_n == 0`, `K % tile_k == 0`.
6. **Hardware limits:**
   - Threads/block: `(tile_m / thread_m) * (tile_n / thread_n) <= max_threads_per_block` (`1024`).
   - Static shared memory: `(tile_m * tile_k + tile_k * tile_n) * 4 <= max_shared_mem_bytes` (`49,152` bytes).

### Included Schedule Presets (`schedules/`)
- [`schedules/default_core.json`](../schedules/default_core.json): `128×128×8`, `8×8` thread tile, `unroll_k=8`, `vector_width=1` (`256` threads/block, `8 KiB` SMEM).
- [`schedules/default_vec4.json`](../schedules/default_vec4.json): Same tile shape with `vector_width=4` (`float4`); used for `N >= 2048`.
- [`schedules/small_vec4.json`](../schedules/small_vec4.json): `64×64×8`, `4×4` thread tile, `unroll_k=8`, `vector_width=4` (`256` threads/block, `4 KiB` SMEM); selected by the autotuner for `N <= 1024` to increase SM occupancy on T4's 40 SMs.

---

## 4. Schedule Autotuner & Per-Size Cache (`compiler/autotune/`)

- **`SearchSpace::default_t4_space()`:** Enumerates `tile_m/n ∈ {32, 64, 128}`, `tile_k ∈ {8, 16}`, `thread_m/n ∈ {4, 8}`, `unroll_k ∈ {4, 8}`, `vector_width ∈ {1, 4}`.
- **100% pre-compile legality pruning:** `generate_legal_candidates()` filters every candidate through `check_schedule_legality()` before compiling a single kernel.
- **Pluggable `ScheduleEvaluator`:** Accepts any `std::function<EvalResult(const Schedule&, const CompiledKernel&)>`. Ships with `make_analytical_t4_evaluator(M, N, K)` for CPU-only/offline ranking (modeling T4 40-SM wave occupancy, arithmetic intensity, and `float4` bandwidth) and accepts live GPU benchmark evaluators.
- **Strict correctness gating (`NFR-01`):** Any candidate returning `eval.valid == false` is discarded regardless of reported throughput.
- **Deterministic JSON Cache (`ScheduleCache`):** Keyed by `MxNxK` (e.g., `4096x4096x4096`), storing the winning schedule, GFLOP/s, median ms, and target GPU. Pass `--force` to bypass cache hits.

---

## 5. `mkc` CLI Reference (`compiler/cli/mkc.cpp`)

### `mkc emit-naive`
Emit an unoptimized baseline matmul kernel.
```bash
./build/mkc emit-naive \
  [--name <kernel_name>] \
  [--M <m>] [--N <n>] [--K <k>] \
  [--target <cuda|llvm-nvptx|opencl>] \
  [--out <file>] \
  [--dump-ir <file.ir>]
```

### `mkc compile`
Compile a `.mkc` program and/or JSON schedule through the pass pipeline to any backend.
```bash
./build/mkc compile \
  [--input <file.mkc>] \
  [--schedule <schedule.json>] \
  [--name <kernel_name>] \
  [--M <m>] [--N <n>] [--K <k>] \
  [--fuse <none|bias|relu|bias_relu>] \
  [--target <cuda|llvm-nvptx|opencl>] \
  [--stop-after <tiling|thread_mapping|smem_staging|reg_blocking|unrolling|vectorize|epilogue_fusion>] \
  [--dump-dir <dir>] \
  [--dump-ir <file.ir>] \
  [--out <file>]
```
*Note: When both `--input` and `--schedule` are provided, `--schedule` overrides any inline `schedule { ... }` block in the `.mkc` file.*

### `mkc autotune`
Search legal schedules for `(M, N, K)`, read/write the JSON cache, and optionally emit the winning CUDA kernel.
```bash
./build/mkc autotune \
  --M <m> --N <n> --K <k> \
  [--cache <cache.json>] \
  [--out <best_schedule.json>] \
  [--emit-cuda <file.cuh>] \
  [--name <kernel_name>] \
  [--max-candidates <n>] \
  [--force]
```
