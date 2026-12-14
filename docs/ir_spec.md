# Loop-Nest IR Specification & Optimization Pass Guide

**Related Docs:** [Compiler Architecture](compiler.md) · [Frontends, Schedule & CLI](frontends_and_cli.md) · [Multi-Backend Codegen](backends.md) · [Testing & Verification](testing_and_verification.md)

This document specifies the `mkc::ir` loop-nest intermediate representation (IR), its structural verification invariants, and the exact AST-to-AST transformations performed by all 7 optimization passes in `compiler/passes/`.

---

## 1. IR Design Philosophy

Every optimization in `mkc` is a **real AST-to-AST transformation** over typed C++17 `std::variant` nodes (`compiler/ir/ir.hpp`)—never string templating. The IR is deliberately minimal and explicit:
- **Explicit loops & bounds:** No implicit tensor contractions after lowering; every memory access and index calculation is an inspectable AST expression.
- **Explicit memory hierarchy:** Every buffer declares its `MemoryScope` (`Global`, `Shared`, `Register`).
- **Explicit GPU execution mapping:** Loops carry optional `ThreadBinding` (`block.x/y/z`, `thread.x/y/z`) and `unroll_factor`, and synchronization is an explicit `Sync` statement.
- **100% deterministic:** `dump_ir()` never emits pointer addresses, unordered-map iteration order, or timestamps.

---

## 2. Core Data Structures (`compiler/ir/ir.hpp`)

### 2.1 Enumerations

| Enum | Values | Text Representation | Purpose |
| :--- | :--- | :--- | :--- |
| `DataType` | `FP32`, `FP32x4` | `f32`, `f32x4` | Scalar 32-bit float and 128-bit 4-wide vector float |
| `MemoryScope` | `Global`, `Shared`, `Register` | `global`, `shared`, `register` | Target address space / storage hierarchy |
| `BinOp` | `Add`, `Sub`, `Mul`, `Div`, `Mod`, `Max` | `+`, `-`, `*`, `/`, `%`, `max(a, b)` | Index arithmetic, FMA compute, and ReLU (`max(..., 0.0)`) |
| `ThreadBinding` | `None`, `BlockX/Y/Z`, `ThreadX/Y/Z` | `[block.x]`, `[thread.y]`, ... | Maps a `ForLoop` onto GPU block/thread coordinates |

### 2.2 Expressions (`mkc::ir::Expr`)
`Expr` wraps `std::variant<IntLit, FloatLit, Var, BinaryOp, Load>`:
- `IntLit { int64_t value }` — integer constant (bounds, strides, offsets).
- `FloatLit { float value }` — floating-point constant (e.g., `0.0` for init or ReLU).
- `Var { std::string name }` — scalar parameter (`M`, `N`, `K`) or enclosing loop induction variable (`bi`, `ty`, `ki`, ...).
- `BinaryOp { BinOp op; ExprPtr lhs; ExprPtr rhs }` — binary arithmetic or `Max`.
- `Load { std::string buffer; std::vector<ExprPtr> indices; int vector_width = 1 }` — buffer element load; when `vector_width == 4`, loads 4 contiguous elements along the innermost (last) dimension (`<f32x4>`).

### 2.3 Statements (`mkc::ir::Stmt`)
`Stmt` wraps `std::variant<ForLoop, Store, Accumulate, AllocBuffer, Sync, Block>`:
- `ForLoop { var, start, end, step, binding, unroll_factor, body }` — half-open loop `for var in start..end [step S] [binding] [unroll(U)]:`.
- `Store { buffer, indices, value, vector_width = 1 }` — `buf[i0, i1, ...] = val` (or `<f32x4>` when `vector_width == 4`).
- `Accumulate { buffer, indices, value }` — `buf[i0, i1, ...] += val`.
- `AllocBuffer { Buffer buffer; std::optional<float> init_value }` — lexically scoped `shared` or `register` tile allocation (e.g., `alloc C_reg: register f32[8, 8] = 0.0`).
- `Sync {}` — workgroup/threadblock barrier (`__syncthreads()`, `@llvm.nvvm.barrier0()`, `barrier(CLK_LOCAL_MEM_FENCE)`).
- `Block { std::vector<StmtPtr> stmts }` — ordered statement sequence introducing a lexical scope for `AllocBuffer` declarations.

### 2.4 Top-Level `KernelIR`
- `name`: kernel identifier (e.g., `matmul_gen`).
- `params`: scalar integer parameters (`{"M", "N", "K"}`).
- `problem_m`, `problem_n`, `problem_k`: optional concrete dimensions (`0` when symbolic/dynamic).
- `inputs`, `outputs`: `Global`-scoped `Buffer` descriptors (`is_const = true` on inputs).
- `root`: root `StmtPtr` (usually a `Block` or outer `ForLoop`).
- `launch_config`: optional `LaunchConfig { Dim3Expr grid; Dim3Expr block; }` populated by `ThreadMappingPass`.

---

## 3. Structural Verification (`compiler/ir/verifier.cpp`)

`verify_ir(const KernelIR&)` is executed **before** the pass pipeline and **after every single pass** inside `PassManager::run()`, as well as at the entry of every codegen backend. It enforces:
1. **Kernel & parameter hygiene:** Non-empty kernel name, non-null root statement, no duplicate parameter or I/O buffer names.
2. **Lexical variable scoping:** Every `Var` must refer to a kernel parameter or an enclosing `ForLoop::var`.
3. **Lexical buffer scoping & rank checking:** Every `Load`, `Store`, and `Accumulate` must target a declared I/O or in-scope `AllocBuffer` with `indices.size() == buffer.shape.size()`.
4. **Const-buffer immutability:** `Store` and `Accumulate` targeting a `const` input buffer are rejected.
5. **Loop well-formedness:** Constant `step <= 0` or constant `end < start` are rejected; `unroll_factor < 1` is rejected.
6. **Vector width consistency:** `Load::vector_width` and `Store::vector_width` must be `1` or `4`, and a vectorized `Store` (`vector_width == 4`) must have a matching `vector_width == 4` value (or scalar/register pack source as validated by the verifier).
7. **Barrier legality:** `Sync` is only valid inside a block-bound or thread-bound GPU context (rejected in unbound host/naive loops).

---

## 4. Pass Pipeline Walkthrough (`compiler/passes/`)

All passes implement `mkc::passes::Pass` (`name()`, `run(KernelIR&, const Schedule&)`) and are orchestrated by `PassManager`. Using `schedules/default_vec4.json` (`tile_m=128, tile_n=128, tile_k=8, thread_m=8, thread_n=8, unroll_k=8, vector_width=4`) with `--fuse bias_relu`:

| Stage | Pass Class | Golden IR | Core AST Transformation |
| :---: | :--- | :--- | :--- |
| `00` | *(Initial)* | `build_naive_matmul_ir` | Canonical 3-level loop nest `for i -> for j -> for k: C[i,j] += A[i,k] * B[k,j]` |
| `01` | `TilingPass` | [`01_tiling.ir`](../tests/golden/01_tiling.ir) | Splits `(i, j, k)` into 6-level `(bi, bj, ko, ti, tj, ki)` and rewrites `i -> bi*BM+ti`, `j -> bj*BN+tj`, `k -> ko*BK+ki` |
| `02` | `ThreadMappingPass` | [`02_thread_mapping.ir`](../tests/golden/02_thread_mapping.ir) | Binds `bi -> block.y`, `bj -> block.x`, splits `ti/tj` into `ty [thread.y]` / `tx [thread.x]` hoisted above `ko` + micro-tile loops `tm/tn`, sets `launch_config`, adds idempotent `C[...] = 0.0` prologue |
| `03` | `SmemStagingPass` | [`03_smem_staging.ir`](../tests/golden/03_smem_staging.ir) | Allocates `As[BM, BK]` and `Bs[BK, BN]` in `shared` scope under `(bi, bj)`, emits strided cooperative loads (`load_a`, `load_b`) inside `ko`, rewrites inner `A`/`B` loads to `As`/`Bs`, wraps compute with two `sync` barriers |
| `04` | `RegBlockingPass` | [`04_reg_blocking.ir`](../tests/golden/04_reg_blocking.ir) | Allocates `C_reg[TM, TN] = 0.0`, `A_reg[TM]`, `B_reg[TN]` in `register` scope under `(ty, tx)`, reorders inner compute to outer-product `ki -> load regs -> tm/tn FMA`, removes global `C = 0.0` prologue, appends post-`ko` global `C` write-back |
| `05` | `UnrollingPass` | [`05_unrolling.ir`](../tests/golden/05_unrolling.ir) | Annotates `ki` with `[unroll(unroll_k)]` and constant-trip-count `tm`/`tn` register loops with full unroll factors so hardware registers do not spill to local memory |
| `06` | `VectorizePass` | [`06_vectorize.ir`](../tests/golden/06_vectorize.ir) | When `vector_width == 4`, widens contiguous `load_a`/`load_b` cooperative transfers to `<f32x4>` (4× fewer loop iterations) and widens `C` write-back (`tn step 4`) when `thread_n % 4 == 0` |
| `07` | `EpilogueFusionPass` | [`07_fusion_bias_relu.ir`](../tests/golden/07_fusion_bias_relu.ir) | Adds optional `in bias: global f32[N]` and inserts register-level `C_reg[tm, tn] = max(C_reg[tm, tn] + bias[col], 0.0)` immediately before global `C` write-back, composing cleanly with `<f32x4>` stores |

### Final Post-Pass IR (`tests/golden/07_fusion_bias_relu.ir`)

```text
kernel matmul_gen(M, N, K) {
  in  A: global f32[M, K]
  in  B: global f32[K, N]
  in  bias: global f32[N]
  out C: global f32[M, N]
  launch grid=(N / 128, M / 128, 1) block=(16, 16, 1)

  for bi in 0..M / 128 [block.y]:
    for bj in 0..N / 128 [block.x]:
      alloc As: shared f32[128, 8]
      alloc Bs: shared f32[8, 128]
      for ty in 0..16 [thread.y]:
        for tx in 0..16 [thread.x]:
          alloc C_reg: register f32[8, 8] = 0.0
          alloc A_reg: register f32[8]
          alloc B_reg: register f32[8]
          for ko in 0..K / 8:
            for load_a in ty * 16 + tx..256 step 256:
              As[load_a / 2, load_a % 2 * 4]<f32x4> = A[bi * 128 + load_a / 2, ko * 8 + load_a % 2 * 4]<f32x4>
            for load_b in ty * 16 + tx..256 step 256:
              Bs[load_b / 32, load_b % 32 * 4]<f32x4> = B[ko * 8 + load_b / 32, bj * 128 + load_b % 32 * 4]<f32x4>
            sync
            for ki in 0..8 [unroll(8)]:
              for tm in 0..8 [unroll(8)]:
                A_reg[tm] = As[ty * 8 + tm, ki]
              for tn in 0..8 [unroll(8)]:
                B_reg[tn] = Bs[ki, tx * 8 + tn]
              for tm in 0..8 [unroll(8)]:
                for tn in 0..8 [unroll(8)]:
                  C_reg[tm, tn] += A_reg[tm] * B_reg[tn]
            sync
          for tm in 0..8 [unroll(8)]:
            for tn in 0..8 [unroll(8)]:
              C_reg[tm, tn] = max(C_reg[tm, tn] + bias[bj * 128 + tx * 8 + tn], 0.0)
          for tm in 0..8 [unroll(8)]:
            for tn in 0..8 step 4 [unroll(2)]:
              C[bi * 128 + ty * 8 + tm, bj * 128 + tx * 8 + tn]<f32x4> = C_reg[tm, tn]<f32x4>
}
```
