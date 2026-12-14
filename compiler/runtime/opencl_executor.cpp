#include "compiler/runtime/opencl_executor.hpp"

#ifdef MKC_HAS_OPENCL

#define CL_SILENCE_DEPRECATION
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "bench/cpu_ref.hpp"
#include "compiler/backend/opencl_codegen.hpp"
#include "compiler/ir/verifier.hpp"

namespace mkc::runtime {

namespace {

int64_t eval_dim_expr(const ir::ExprPtr& expr, int M, int N, int K) {
    if (!expr) {
        return 1;
    }
    if (const auto* lit = std::get_if<ir::IntLit>(&expr->node)) {
        return lit->value;
    }
    if (const auto* var = std::get_if<ir::Var>(&expr->node)) {
        if (var->name == "M") return M;
        if (var->name == "N") return N;
        if (var->name == "K") return K;
        throw std::runtime_error("OpenClExecutor: unknown launch dim variable '" + var->name + "'");
    }
    if (const auto* bin = std::get_if<ir::BinaryOp>(&expr->node)) {
        int64_t l = eval_dim_expr(bin->lhs, M, N, K);
        int64_t r = eval_dim_expr(bin->rhs, M, N, K);
        switch (bin->op) {
            case ir::BinOp::Add:
                return l + r;
            case ir::BinOp::Sub:
                return l - r;
            case ir::BinOp::Mul:
                return l * r;
            case ir::BinOp::Div:
                return r != 0 ? l / r : 1;
            case ir::BinOp::Mod:
                return r != 0 ? l % r : 0;
            case ir::BinOp::Max:
                return std::max(l, r);
        }
    }
    throw std::runtime_error("OpenClExecutor: unsupported launch dim expression");
}

class OpenClExecutor final : public DeviceExecutor {
   public:
    OpenClExecutor(cl_device_id dev, cl_context ctx, cl_command_queue queue, std::string name)
        : dev_(dev), ctx_(ctx), queue_(queue), device_name_(std::move(name)) {}

    ~OpenClExecutor() override {
        if (queue_) clReleaseCommandQueue(queue_);
        if (ctx_) clReleaseContext(ctx_);
    }

    DeviceInfo info() const override {
        DeviceInfo di;
        di.id = "opencl-gpu";
        di.display_name = device_name_ + " (OpenCL)";
        di.is_gpu = true;
        di.supports_intermediate_ir = false;
        return di;
    }

    ExecutionResult execute(const ExecutionRequest& req) override {
        ExecutionResult res;
        if (req.kernel == nullptr) {
            res.error = "OpenClExecutor: null KernelIR pointer";
            return res;
        }
        if (req.M <= 0 || req.N <= 0 || req.K <= 0) {
            res.error = "OpenClExecutor: M, N, and K must be positive";
            return res;
        }

        const auto compile_t0 = std::chrono::steady_clock::now();
        std::string cl_src;
        try {
            cl_src = backend::emit_opencl(*req.kernel);
        } catch (const std::exception& ex) {
            res.error = std::string("OpenCL codegen failed: ") + ex.what();
            return res;
        }

        const char* src_ptr = cl_src.c_str();
        size_t src_len = cl_src.size();
        cl_int err = CL_SUCCESS;
        cl_program prog = clCreateProgramWithSource(ctx_, 1, &src_ptr, &src_len, &err);
        if (err != CL_SUCCESS || !prog) {
            res.error = "clCreateProgramWithSource failed (err=" + std::to_string(err) + ")";
            return res;
        }

        err = clBuildProgram(prog, 1, &dev_, nullptr, nullptr, nullptr);
        const auto compile_t1 = std::chrono::steady_clock::now();
        res.compile_ms =
            std::chrono::duration<double, std::milli>(compile_t1 - compile_t0).count();

        if (err != CL_SUCCESS) {
            size_t log_sz = 0;
            clGetProgramBuildInfo(prog, dev_, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
            std::string log(log_sz, '\0');
            if (log_sz > 0) {
                clGetProgramBuildInfo(prog, dev_, CL_PROGRAM_BUILD_LOG, log_sz, log.data(),
                                      nullptr);
            }
            clReleaseProgram(prog);
            res.error = "clBuildProgram failed (err=" + std::to_string(err) + "): " + log;
            return res;
        }

        cl_kernel kern = clCreateKernel(prog, req.kernel->name.c_str(), &err);
        if (err != CL_SUCCESS || !kern) {
            clReleaseProgram(prog);
            res.error = "clCreateKernel('" + req.kernel->name +
                        "') failed (err=" + std::to_string(err) + ")";
            return res;
        }
        res.compiled_ok = true;

        const bool use_bias = (req.epilogue == passes::EpilogueKind::BiasAdd ||
                               req.epilogue == passes::EpilogueKind::BiasRelu ||
                               req.kernel->find_io_buffer("bias") != nullptr);
        const bool use_relu = (req.epilogue == passes::EpilogueKind::Relu ||
                               req.epilogue == passes::EpilogueKind::BiasRelu);

        std::vector<float> h_A;
        std::vector<float> h_B;
        std::vector<float> h_bias;
        fill_deterministic_inputs(req.M, req.N, req.K, h_A, h_B, h_bias);

        const size_t out_elems = static_cast<size_t>(req.M) * static_cast<size_t>(req.N);
        std::vector<float> h_got(out_elems, -1.0f);

        cl_mem d_A = clCreateBuffer(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                    h_A.size() * sizeof(float), h_A.data(), &err);
        cl_mem d_B = (err == CL_SUCCESS)
                         ? clCreateBuffer(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                          h_B.size() * sizeof(float), h_B.data(), &err)
                         : nullptr;
        cl_mem d_bias = nullptr;
        if (err == CL_SUCCESS && use_bias) {
            d_bias = clCreateBuffer(ctx_, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                    h_bias.size() * sizeof(float), h_bias.data(), &err);
        }
        cl_mem d_C = (err == CL_SUCCESS)
                         ? clCreateBuffer(ctx_, CL_MEM_WRITE_ONLY, h_got.size() * sizeof(float),
                                          nullptr, &err)
                         : nullptr;

        auto cleanup = [&]() {
            if (d_A) clReleaseMemObject(d_A);
            if (d_B) clReleaseMemObject(d_B);
            if (d_bias) clReleaseMemObject(d_bias);
            if (d_C) clReleaseMemObject(d_C);
            if (kern) clReleaseKernel(kern);
            if (prog) clReleaseProgram(prog);
        };

        if (err != CL_SUCCESS) {
            cleanup();
            res.error = "OpenCL buffer allocation failed (err=" + std::to_string(err) + ")";
            return res;
        }

        cl_uint arg = 0;
        err |= clSetKernelArg(kern, arg++, sizeof(int), &req.M);
        err |= clSetKernelArg(kern, arg++, sizeof(int), &req.N);
        err |= clSetKernelArg(kern, arg++, sizeof(int), &req.K);
        err |= clSetKernelArg(kern, arg++, sizeof(cl_mem), &d_A);
        err |= clSetKernelArg(kern, arg++, sizeof(cl_mem), &d_B);
        if (use_bias) {
            err |= clSetKernelArg(kern, arg++, sizeof(cl_mem), &d_bias);
        }
        err |= clSetKernelArg(kern, arg++, sizeof(cl_mem), &d_C);
        if (err != CL_SUCCESS) {
            cleanup();
            res.error = "clSetKernelArg failed (err=" + std::to_string(err) + ")";
            return res;
        }

        size_t local[2] = {16, 16};
        size_t global[2] = {0, 0};
        try {
            if (req.kernel->launch_config.has_value()) {
                const auto& lc = *req.kernel->launch_config;
                int64_t lx = eval_dim_expr(lc.block.x, req.M, req.N, req.K);
                int64_t ly = eval_dim_expr(lc.block.y, req.M, req.N, req.K);
                int64_t gx = eval_dim_expr(lc.grid.x, req.M, req.N, req.K);
                int64_t gy = eval_dim_expr(lc.grid.y, req.M, req.N, req.K);
                local[0] = static_cast<size_t>(std::max<int64_t>(1, lx));
                local[1] = static_cast<size_t>(std::max<int64_t>(1, ly));
                global[0] = static_cast<size_t>(std::max<int64_t>(1, gx)) * local[0];
                global[1] = static_cast<size_t>(std::max<int64_t>(1, gy)) * local[1];
            } else {
                global[0] = ((static_cast<size_t>(req.N) + local[0] - 1) / local[0]) * local[0];
                global[1] = ((static_cast<size_t>(req.M) + local[1] - 1) / local[1]) * local[1];
            }
        } catch (const std::exception& ex) {
            cleanup();
            res.error = ex.what();
            return res;
        }

        const int warmups = req.warmup_runs > 0 ? req.warmup_runs : 0;
        const int timed = req.timed_runs > 0 ? req.timed_runs : 1;

        for (int w = 0; w < warmups; ++w) {
            err = clEnqueueNDRangeKernel(queue_, kern, 2, nullptr, global, local, 0, nullptr,
                                         nullptr);
            if (err != CL_SUCCESS) {
                cleanup();
                res.error =
                    "clEnqueueNDRangeKernel warmup failed (err=" + std::to_string(err) + ")";
                return res;
            }
        }
        err = clFinish(queue_);
        if (err != CL_SUCCESS) {
            cleanup();
            res.error = "clFinish warmup failed (err=" + std::to_string(err) + ")";
            return res;
        }

        std::vector<double> samples_ms;
        samples_ms.reserve(static_cast<size_t>(timed));
        for (int r = 0; r < timed; ++r) {
            const auto t0 = std::chrono::steady_clock::now();
            err = clEnqueueNDRangeKernel(queue_, kern, 2, nullptr, global, local, 0, nullptr,
                                         nullptr);
            if (err == CL_SUCCESS) {
                err = clFinish(queue_);
            }
            const auto t1 = std::chrono::steady_clock::now();
            if (err != CL_SUCCESS) {
                cleanup();
                res.error = "clEnqueueNDRangeKernel timed run failed (err=" +
                            std::to_string(err) + ")";
                return res;
            }
            samples_ms.push_back(
                std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        err = clEnqueueReadBuffer(queue_, d_C, CL_TRUE, 0, h_got.size() * sizeof(float),
                                  h_got.data(), 0, nullptr, nullptr);
        cleanup();
        if (err != CL_SUCCESS) {
            res.error = "clEnqueueReadBuffer failed (err=" + std::to_string(err) + ")";
            return res;
        }

        res.executed_ok = true;
        res.median_ms = compute_median_ms(std::move(samples_ms));
        res.gflops = compute_gemm_gflops(req.M, req.N, req.K, res.median_ms);

        if (req.verify_reference) {
            const auto& h_ref =
                get_or_compute_ref(req.M, req.N, req.K, use_bias, use_relu, h_A, h_B, h_bias);
            bench::ValidationResult val =
                bench::validate_outputs(h_got.data(), h_ref.data(), out_elems);
            res.max_abs_error = val.max_abs_error;
            res.verified_ok = val.ok;
            if (!val.ok) {
                res.error = "OpenCL numerical validation failed (max_abs_error=" +
                            std::to_string(val.max_abs_error) + ", mismatch at index " +
                            std::to_string(val.first_bad_index) + ")";
            }
        } else {
            res.verified_ok = true;
        }

        return res;
    }

   private:
    using RefKey = std::tuple<int, int, int, bool, bool>;

    const std::vector<float>& get_or_compute_ref(int M,
                                                 int N,
                                                 int K,
                                                 bool use_bias,
                                                 bool use_relu,
                                                 const std::vector<float>& h_A,
                                                 const std::vector<float>& h_B,
                                                 const std::vector<float>& h_bias) {
        RefKey key{M, N, K, use_bias, use_relu};
        auto it = ref_cache_.find(key);
        if (it != ref_cache_.end()) {
            return it->second;
        }
        std::vector<float> ref(static_cast<size_t>(M) * static_cast<size_t>(N), 0.0f);
        bench::cpu_matmul_epilogue_ref(M, N, K, h_A.data(), h_B.data(),
                                       use_bias ? h_bias.data() : nullptr, use_relu, ref.data());
        auto [inserted, _] = ref_cache_.emplace(key, std::move(ref));
        return inserted->second;
    }

    cl_device_id dev_ = nullptr;
    cl_context ctx_ = nullptr;
    cl_command_queue queue_ = nullptr;
    std::string device_name_;
    std::map<RefKey, std::vector<float>> ref_cache_;
};

}  // namespace

std::unique_ptr<DeviceExecutor> create_opencl_executor() {
    cl_uint num_platforms = 0;
    if (clGetPlatformIDs(0, nullptr, &num_platforms) != CL_SUCCESS || num_platforms == 0) {
        return nullptr;
    }
    std::vector<cl_platform_id> platforms(num_platforms);
    if (clGetPlatformIDs(num_platforms, platforms.data(), nullptr) != CL_SUCCESS) {
        return nullptr;
    }

    cl_device_id dev = nullptr;
    for (cl_platform_id p : platforms) {
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr) == CL_SUCCESS && dev) {
            break;
        }
    }
    if (!dev) {
        for (cl_platform_id p : platforms) {
            if (clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 1, &dev, nullptr) == CL_SUCCESS && dev) {
                break;
            }
        }
    }
    if (!dev) {
        return nullptr;
    }

    char name_buf[256] = {};
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(name_buf) - 1, name_buf, nullptr);
    std::string dev_name(name_buf);
    if (dev_name.empty()) {
        dev_name = "OpenCL Device";
    }

    cl_int err = CL_SUCCESS;
    cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    if (err != CL_SUCCESS || !ctx) {
        return nullptr;
    }
    cl_command_queue queue = clCreateCommandQueue(ctx, dev, 0, &err);
    if (err != CL_SUCCESS || !queue) {
        clReleaseContext(ctx);
        return nullptr;
    }
    return std::make_unique<OpenClExecutor>(dev, ctx, queue, std::move(dev_name));
}

}  // namespace mkc::runtime

#else

namespace mkc::runtime {

std::unique_ptr<DeviceExecutor> create_opencl_executor() { return nullptr; }

}  // namespace mkc::runtime

#endif
