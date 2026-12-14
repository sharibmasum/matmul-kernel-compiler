# Multi-Backend Code Generation Guide (`CUDA C`, `LLVM NVPTX`, `OpenCL C`)

**Related Docs:** [Compiler Architecture](compiler.md) · [Loop-Nest IR Spec](ir_spec.md) · [Frontends & CLI](frontends_and_cli.md) · [Testing & Verification](testing_and_verification.md)

A core architectural property of `mkc` is **target-independent optimization**: all 7 optimization passes operate strictly on `mkc::ir::KernelIR` without knowing which backend will lower the result. The exact same verified post-pass IR lowers deterministically to **CUDA C**, **LLVM IR → NVPTX**, or **OpenCL C**.

---

## 1. Side-by-Side IR Lowering Table

| IR Construct | CUDA C (`cuda_codegen.cpp`) | LLVM IR → NVPTX (`llvm_nvptx_codegen.cpp`) | OpenCL C (`opencl_codegen.cpp`) |
| :--- | :--- | :--- | :--- |
| **Entry Signature** | `__global__ void <name>(int M, int N, int K, const float* A, ...)` + `launch_<name>(...)` | `define ptx_kernel void @<name>(i32 %M, i32 %N, i32 %K, ptr addrspace(1) %A, ...)` + `!nvvm.annotations` | `__kernel void <name>(int M, int N, int K, __global const float* A, ...)` |
| **Block ID (`BlockX/Y/Z`)** | `blockIdx.x / y / z` | `@llvm.nvvm.read.ptx.sreg.ctaid.x / y / z()` | `get_group_id(0 / 1 / 2)` |
| **Thread ID (`ThreadX/Y/Z`)** | `threadIdx.x / y / z` | `@llvm.nvvm.read.ptx.sreg.tid.x / y / z()` | `get_local_id(0 / 1 / 2)` |
| **Global Memory** | `const float*` / `float*` | `ptr addrspace(1)` | `__global const float*` / `__global float*` |
| **Shared Memory (`AllocBuffer`)** | `alignas(16) __shared__ float As[M][K];` | Module-level `@<name>_As = internal addrspace(3) global [...] align 16` | `__local float As[M][K];` |
| **Register Tiles (`AllocBuffer`)** | `float C_reg[TM][TN] = {};` | Entry-block `alloca [TM x [TN x float]]` + `@llvm.memset.p0.i64` | `float C_reg[TM][TN];` + zero-init loops |
| **Barrier (`Sync`)** | `__syncthreads();` | `call void @llvm.nvvm.barrier0()` | `barrier(CLK_LOCAL_MEM_FENCE);` |
| **Vector Load/Store (`<f32x4>`)** | `reinterpret_cast<const float4*>(&A[...])[0]` / `make_float4(...)` for register packs | `load <4 x float>, ptr addrspace(1/3) ..., align 16` / `insertelement` + `store <4 x float>` | `vload4(0, &A[...])` / `vstore4((float4)(...), 0, &C[...])` |
| **ReLU (`BinOp::Max`)** | `fmaxf(a, b)` | `fcmp ogt float %a, %b` + `select i1` | `fmax(a, b)` |
| **Unrolling (`[unroll(N)]`)** | `#pragma unroll <N>` | `!llvm.loop.unroll.count` metadata on backedge | `#pragma unroll <N>` |

---

## 2. CUDA C Backend (`compiler/backend/cuda_codegen.{hpp,cpp}`)

- **API:** `emit_cuda(const KernelIR&, const CudaCodegenOptions&)`
- **Output:** Self-contained `.cuh` header with `#pragma once`, `#include <cuda_runtime.h>`, `__global__` kernel, and `inline void launch_<name>(..., cudaStream_t stream = 0)` computing `dim3 grid` and `dim3 block` directly from `KernelIR::launch_config`.
- **Register-spill avoidance on `float4` stores:** When storing `<f32x4>` from a register array (`C_reg[tm][tn..tn+3]`), `cuda_codegen.cpp` packs values with `make_float4(C_reg[tm][tn], C_reg[tm][tn+1], C_reg[tm][tn+2], C_reg[tm][tn+3])` instead of taking `&C_reg[tm][tn]`. This prevents `nvcc` from spilling `C_reg` to local memory while emitting 128-bit `STG.E.128` instructions.
- **Unbound naive lowering:** If `launch_config` is unset (e.g., `mkc emit-naive`), outer `(i, j)` loops map to `blockIdx.y * blockDim.y + threadIdx.y` and `blockIdx.x * blockDim.x + threadIdx.x` (default `16×16` blocks) with bounds guards and idempotent `C[i * N + j] = 0.0f` initialization.

### CLI Usage
```bash
./build/mkc compile --input examples/gemm_vec4.mkc --fuse bias_relu --target cuda --out build/gemm.cuh
```

---

## 3. LLVM IR → NVPTX Backend (`compiler/backend/llvm_nvptx_codegen.{hpp,cpp}`)

- **API:** `emit_llvm_nvptx(const KernelIR&, const LlvmNvptxOptions&)`
- **Target Triple & Data Layout:** Opaque-pointer LLVM IR targeting `nvptx64-nvidia-cuda` (LLVM 15+ opaque `ptr` syntax, default `sm_75`).
- **Key Lowering Details:**
  - Emits valid SSA form with explicit basic block labels (`for.cond`, `for.body`, `for.inc`, `for.end`) and entry-block `alloca` slots for loop counters and register tiles.
  - Emits NVVM declarations (`@llvm.nvvm.read.ptx.sreg.ctaid.*`, `@llvm.nvvm.read.ptx.sreg.tid.*`, `@llvm.nvvm.barrier0`) and `!nvvm.annotations` metadata marking the function as a PTX `"kernel"`.
  - Lowers `vector_width == 4` to native `<4 x float>` vector loads/stores with `align 16`.

### CLI Usage & Lowering to PTX
```bash
./build/mkc compile --input examples/gemm_vec4.mkc --fuse bias_relu --target llvm-nvptx --out build/gemm.ll
llc -march=nvptx64 -mcpu=sm_75 -O3 build/gemm.ll -o build/gemm.ptx
```

---

## 4. OpenCL C Backend (`compiler/backend/opencl_codegen.{hpp,cpp}`)

- **API:** `emit_opencl(const KernelIR&, const OpenClCodegenOptions&)`
- **Target:** Portable OpenCL C 1.2+ (`.cl`) runnable on Apple Silicon GPUs (macOS OpenCL framework), AMD, Intel, and NVIDIA OpenCL drivers without modifying a single optimization pass.
- **Vector Lowering:** Uses `vload4(0, ...)` / `vstore4(...)` (which are safe on any float-aligned pointer in OpenCL C) and packs register tiles with `(float4)(c0, c1, c2, c3)` to avoid taking addresses of private register arrays.
- **Live Validation Runner (`bench/opencl_runner.cpp`):** Builds optionally with `-DENABLE_OPENCL=ON`, compiles both standard `float4` GEMM and fused `bias_relu` OpenCL kernels in-process, and validates against FP64 `cpu_matmul_ref` (hardware-verified with `0.000e+00` max error on Apple M1 Pro GPU).

### CLI & Live Runner Usage
```bash
# Emit portable OpenCL C kernel
./build/mkc compile --input examples/gemm_vec4.mkc --fuse bias_relu --target opencl --out build/gemm.cl

# Build & run live OpenCL GPU validation (macOS / desktop OpenCL)
cmake -B build-ocl -DENABLE_CUDA=OFF -DENABLE_OPENCL=ON
cmake --build build-ocl --target mkc_opencl_runner -j
./build-ocl/mkc_opencl_runner
```
