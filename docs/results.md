# Matmul Kernel Compiler (`mkc`) — Benchmark Results & Engineering Analysis

**Related Docs:** [README](../README.md) · [Compiler Architecture](compiler.md) · [PRD](PRD.md) · [Roadmap & Tickets](TICKETS.md)  
**Raw Data:** [`bench/results/core_per_pass.csv`](../bench/results/core_per_pass.csv) · **Plotter:** [`bench/plot_results.py`](../bench/plot_results.py)

---

## 1. Hardware, Toolchain & Methodology

| Field | Value |
| :--- | :--- |
| **GPU** | NVIDIA Tesla T4 (`sm_75`, Turing, 40 SMs, 48 KiB static SMEM/block) |
| **CUDA Runtime / Driver** | CUDA 13.0 |
| **CUDA Compiler** | `nvcc 13.0.88` with host compiler `GCC 13.3.0` (`-O3`, Release) |
| **Date Captured (UTC)** | `2026-12-02T05:48:18Z` |
| **Timing Hygiene (`NFR-05`)** | Warm-up launch + **median** CUDA event latency over 5–11 runs per size |
| **Validation Gate (`NFR-01`)** | `\|got - ref\| <= 1e-3 * max(1.0, \|ref\|)` vs. FP64 CPU ref (`64³`, `73×117×59`, `128³`) and `cublasSgemm` (`N = 512..8192`) |
| **Sanitizer Verification** | `compute-sanitizer --tool memcheck`: **0 errors** · `--tool racecheck`: **0 hazards** (0 errors, 0 warnings) |

---

## 2. Four-Way Comparison & Per-Pass Progression

![4-Way Benchmark Comparison](../bench/results/plots/four_way_comparison.png)

![Per-Pass Optimization Progression](../bench/results/plots/per_pass_progression.png)

### Recorded Tesla T4 Throughput (GFLOP/s, `N = 512–8192`)

| Kernel | 512 | 1024 | 2048 | 4096 | 8192 | Speedup vs. Naive (`N=4096`) | % cuBLAS (`N=8192`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hand_naive` *(handwritten)* | 56.1 | 60.6 | 61.3 | 61.6 | 59.4 | 1.0× | 1.6% |
| `mkc_naive_gen` *(compiler)* | 342.9 | 228.9 | 207.6 | 202.2 | 179.7 | 3.3× | 5.0% |
| `mkc_core_thread_mapped` | 39.2 | 39.6 | 41.8 | 38.7 | 33.8 | 0.6× | 0.9% |
| `mkc_core_smem` | 450.4 | 366.6 | 347.8 | 329.9 | 289.0 | 5.4× | 8.0% |
| `mkc_core_reg_blocked` | 1506.6 | 2335.6 | 2951.6 | 2524.9 | 2230.0 | 41.0× | 61.6% |
| **`mkc_core_unrolled`** | **1706.0** | **2759.4** | **3389.8** | **3061.4** | **2783.8** | **49.7×** | **76.9%** |
| `hand_warptiling` *(handwritten)* | 2241.2 | 4828.7 | 6150.8 | 4288.6 | 3540.5 | 69.7× | 97.8% |
| `cublas` *(vendor)* | 4694.2 | 6199.4 | 7373.9 | 4148.6 | 3619.6 | 67.4× | 100.0% |

*Core pass schedule: `tm128_tn128_tk8_rm8_rn8_uk8_vw1` (`73.8%` of cuBLAS at `N=4096`, `76.9%` at `N=8192`).*

---

## 3. Why Each Compiler Pass Moves the Needle

1. **`mkc_naive_gen` (202.2 GFLOP/s @ `N=4096`, 3.3× over `hand_naive`):**
   Even before any optimization pass, `cuda_codegen.cpp` maps outer `j` (row-major column) to `threadIdx.x`, giving coalesced `B` reads out of the box.
2. **Pass 1–2 (`tiling` + `thread_mapping`, 38.7 GFLOP/s):**
   An intentional intermediate trough: assigning each thread an `8×8` micro-tile before register blocking causes strided (`tx * 8 + tn`) global read-modify-writes to `C` on every K step.
3. **Pass 3 (`smem_staging`, 329.9 GFLOP/s — 8.5× over `thread_mapped`):**
   Stages `As[128, 8]` and `Bs[8, 128]` into `__shared__` memory using coalesced strided cooperative loads and two `__syncthreads()` barriers (verified 0 race hazards under `compute-sanitizer --tool racecheck`).
4. **Pass 4 (`reg_blocking`, 2,524.9 GFLOP/s — 7.7× over `smem`):**
   The single largest leap. Promotes `C_reg[8, 8]`, `A_reg[8]`, and `B_reg[8]` into thread-private registers and reorders the inner compute nest into an outer-product schedule (`ki → load regs → tm/tn FMA`), eliminating global `C` traffic inside `ko` and cutting shared-memory loads per FMA by `O(thread_m + thread_n)`.
5. **Pass 5 (`unrolling`, 3,061.4 GFLOP/s — +21.2% over `reg_blocked`):**
   Annotates `ki` with `#pragma unroll 8` and fully unrolls constant-trip-count `tm`/`tn` loops so `nvcc` resolves every `C_reg[tm][tn]` index statically and keeps all 64 accumulators in hardware registers with zero local-memory spilling.
6. **Pass 6 (`vectorize` — implemented in `MKC-015`, ready for Full T4 Sweep):**
   Lowers cooperative global→shared loads (`load_a`, `load_b`) to 128-bit `reinterpret_cast<const float4*>` / `reinterpret_cast<float4*>` with `alignas(16) __shared__`, and lowers `C` epilogue stores using `make_float4(...)` (zero register address-taking, preventing local-memory spills).

### Vectorized IR Stage (`06_vectorize.ir`)

```text
for ko in 0..K / 8:
  for load_a in ty * 16 + tx..256 step 256:
    As[load_a / 2, load_a % 2 * 4]<f32x4> = A[bi * 128 + load_a / 2, ko * 8 + load_a % 2 * 4]<f32x4>
  for load_b in ty * 16 + tx..256 step 256:
    Bs[load_b / 32, load_b % 32 * 4]<f32x4> = B[ko * 8 + load_b / 32, bj * 128 + load_b % 32 * 4]<f32x4>
  sync
  for ki in 0..8 [unroll(8)]:
    ...
  sync
for tm in 0..8 [unroll(8)]:
  for tn in 0..8 step 4 [unroll(2)]:
    C[bi * 128 + ty * 8 + tm, bj * 128 + tx * 8 + tn]<f32x4> = C_reg[tm, tn]<f32x4>
```

---

## 4. Honest Gap Analysis vs. Hand-Written Warptiling & cuBLAS

At `N = 4096` and `N = 8192`, the 5-pass Core compiler already reaches **73.8–76.9% of cuBLAS** and **71.4–78.6% of `hand_warptiling`** (matching Part 1's hand-written 2D blocktiling kernel). The remaining gap comes from four concrete architectural factors:

1. **Vectorized global/shared memory transactions (`MKC-015`):** The recorded Core sweep used scalar loads (`vector_width = 1`). `MKC-015` adds `float4` vectorization; running `./scripts/run_full_sweep.sh` on a Tesla T4 benchmarks `mkc_full_vec4` and `mkc_autotuned` head-to-head and regenerates both plots in `bench/results/plots/`.
2. **Small-matrix SM occupancy (`N = 512 / 1024`):** A fixed `128×128` block tile spawns only `4×4 = 16` thread blocks at `N = 512` on a 40-SM Tesla T4. `MKC-017` (`Autotuner`) + `schedules/small_vec4.json` (`64×64`) addresses this directly by choosing smaller tiles at `N <= 1024`.
3. **Shared-memory `As` layout & bank conflicts:** `hand_warptiling` and `06_vectorize.cuh` transpose `As` on write so inner shared reads can issue contiguous `LDS.128` instructions; `mkc` currently stores `As[tile_m, tile_k]` row-major.
4. **Warp-level tiling & double buffering:** `hand_warptiling` adds a warp-tile hierarchy (`WM × WN = 64 × 64`) for register-cache locality across warp lanes, while cuBLAS additionally overlaps global loads with FMA compute via software pipelining / double buffering.

---

## 5. Reproducing & Refreshing Plots on a Tesla T4

```bash
# Run full CUDA build, 71 unit tests, compute-sanitizer, full vec4 + autotuned sweep, and plots:
./scripts/run_full_sweep.sh
```
