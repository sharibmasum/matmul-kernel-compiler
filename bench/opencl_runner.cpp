// Standalone OpenCL host validation runner for mkc-generated OpenCL C kernels.
// Build on macOS or Linux with OpenCL ICD via:
//   cmake -B build-ocl -DENABLE_CUDA=OFF -DENABLE_OPENCL=ON
//   cmake --build build-ocl --target mkc_opencl_runner
//   ./build-ocl/mkc_opencl_runner

#define CL_SILENCE_DEPRECATION
#ifdef __APPLE__
#include <OpenCL/opencl.h>
#else
#include <CL/cl.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "bench/cpu_ref.hpp"
#include "compiler/backend/opencl_codegen.hpp"
#include "compiler/frontend/builder.hpp"
#include "compiler/passes/fusion.hpp"
#include "compiler/passes/schedule.hpp"

namespace {

void check_cl(cl_int err, const char* what) {
    if (err != CL_SUCCESS) {
        std::cerr << "OpenCL error (" << err << ") at: " << what << "\n";
        std::exit(1);
    }
}

bool run_opencl_case(cl_context ctx,
                     cl_device_id dev,
                     cl_command_queue queue,
                     const std::string& label,
                     const mkc::ir::KernelIR& kernel_ir,
                     int M,
                     int N,
                     int K,
                     size_t local_x,
                     size_t local_y,
                     bool use_bias,
                     bool use_relu) {
    std::string cl_src = mkc::backend::emit_opencl(kernel_ir);
    const char* src_ptr = cl_src.c_str();
    size_t src_len = cl_src.size();

    cl_int err = CL_SUCCESS;
    cl_program prog = clCreateProgramWithSource(ctx, 1, &src_ptr, &src_len, &err);
    check_cl(err, "clCreateProgramWithSource");

    err = clBuildProgram(prog, 1, &dev, nullptr, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        size_t log_sz = 0;
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, 0, nullptr, &log_sz);
        std::string log(log_sz, '\0');
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, log_sz, log.data(), nullptr);
        std::cerr << "OpenCL build failed for " << label << ":\n" << log << "\n";
        clReleaseProgram(prog);
        return false;
    }

    cl_kernel kern = clCreateKernel(prog, kernel_ir.name.c_str(), &err);
    check_cl(err, "clCreateKernel");

    std::vector<float> h_A(static_cast<size_t>(M) * K);
    std::vector<float> h_B(static_cast<size_t>(K) * N);
    std::vector<float> h_bias(static_cast<size_t>(N));
    std::vector<float> h_ref(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> h_got(static_cast<size_t>(M) * N, -1.0f);

    for (size_t i = 0; i < h_A.size(); ++i) {
        h_A[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.25f;
    }
    for (size_t i = 0; i < h_B.size(); ++i) {
        h_B[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.25f;
    }
    for (size_t j = 0; j < h_bias.size(); ++j) {
        h_bias[j] = static_cast<float>(static_cast<int>(j % 7) - 3) * 0.5f;
    }

    mkc::bench::cpu_matmul_epilogue_ref(M, N, K, h_A.data(), h_B.data(),
                                        use_bias ? h_bias.data() : nullptr, use_relu,
                                        h_ref.data());

    cl_mem d_A = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                h_A.size() * sizeof(float), h_A.data(), &err);
    check_cl(err, "clCreateBuffer A");
    cl_mem d_B = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                h_B.size() * sizeof(float), h_B.data(), &err);
    check_cl(err, "clCreateBuffer B");
    cl_mem d_bias = nullptr;
    if (use_bias) {
        d_bias = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                h_bias.size() * sizeof(float), h_bias.data(), &err);
        check_cl(err, "clCreateBuffer bias");
    }
    cl_mem d_C =
        clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, h_got.size() * sizeof(float), nullptr, &err);
    check_cl(err, "clCreateBuffer C");

    cl_uint arg = 0;
    check_cl(clSetKernelArg(kern, arg++, sizeof(int), &M), "arg M");
    check_cl(clSetKernelArg(kern, arg++, sizeof(int), &N), "arg N");
    check_cl(clSetKernelArg(kern, arg++, sizeof(int), &K), "arg K");
    check_cl(clSetKernelArg(kern, arg++, sizeof(cl_mem), &d_A), "arg A");
    check_cl(clSetKernelArg(kern, arg++, sizeof(cl_mem), &d_B), "arg B");
    if (use_bias) {
        check_cl(clSetKernelArg(kern, arg++, sizeof(cl_mem), &d_bias), "arg bias");
    }
    check_cl(clSetKernelArg(kern, arg++, sizeof(cl_mem), &d_C), "arg C");

    size_t local[2] = {local_x, local_y};
    size_t global[2] = {0, 0};
    if (kernel_ir.launch_config.has_value()) {
        // Group count * local work-group size
        size_t groups_x = static_cast<size_t>(N) / (local_x * (N / (local_x * (N / 64))));
        (void)groups_x;
        // For 64x64 tiles with 4x4 thread tiles -> local=(16,16), groups=(N/64, M/64)
        global[0] = (static_cast<size_t>(N) / 64) * local_x;
        global[1] = (static_cast<size_t>(M) / 64) * local_y;
    } else {
        global[0] = ((static_cast<size_t>(N) + local_x - 1) / local_x) * local_x;
        global[1] = ((static_cast<size_t>(M) + local_y - 1) / local_y) * local_y;
    }

    err = clEnqueueNDRangeKernel(queue, kern, 2, nullptr, global, local, 0, nullptr, nullptr);
    check_cl(err, "clEnqueueNDRangeKernel");
    check_cl(clFinish(queue), "clFinish");

    check_cl(clEnqueueReadBuffer(queue, d_C, CL_TRUE, 0, h_got.size() * sizeof(float), h_got.data(),
                                 0, nullptr, nullptr),
             "clEnqueueReadBuffer");

    auto val = mkc::bench::validate_outputs(h_got.data(), h_ref.data(), h_ref.size());
    std::printf("[OpenCL] %-26s M=%d N=%d K=%d  status=%s  max_abs_error=%.3e\n", label.c_str(),
                M, N, K, val.ok ? "PASS" : "FAIL", val.max_abs_error);

    clReleaseMemObject(d_A);
    clReleaseMemObject(d_B);
    if (d_bias) {
        clReleaseMemObject(d_bias);
    }
    clReleaseMemObject(d_C);
    clReleaseKernel(kern);
    clReleaseProgram(prog);
    return val.ok;
}

}  // namespace

int main() {
    cl_uint num_platforms = 0;
    check_cl(clGetPlatformIDs(0, nullptr, &num_platforms), "clGetPlatformIDs count");
    if (num_platforms == 0) {
        std::cerr << "No OpenCL platforms available.\n";
        return 1;
    }
    std::vector<cl_platform_id> platforms(num_platforms);
    check_cl(clGetPlatformIDs(num_platforms, platforms.data(), nullptr), "clGetPlatformIDs");

    cl_device_id dev = nullptr;
    cl_int err = clGetDeviceIDs(platforms[0], CL_DEVICE_TYPE_GPU, 1, &dev, nullptr);
    if (err != CL_SUCCESS) {
        err = clGetDeviceIDs(platforms[0], CL_DEVICE_TYPE_CPU, 1, &dev, nullptr);
    }
    check_cl(err, "clGetDeviceIDs");

    char dev_name[256] = {};
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dev_name), dev_name, nullptr);
    std::printf("Running mkc OpenCL backend validation on device: %s\n", dev_name);

    cl_context ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    check_cl(err, "clCreateContext");
    cl_command_queue queue = clCreateCommandQueue(ctx, dev, 0, &err);
    check_cl(err, "clCreateCommandQueue");

    const int M = 128, N = 128, K = 64;
    auto expr = mkc::frontend::matmul(mkc::frontend::Buffer("A", {M, K}),
                                      mkc::frontend::Buffer("B", {K, N}));
    mkc::passes::Schedule sched{64, 64, 8, 4, 4, 8, 4};

    bool ok = true;
    auto naive = mkc::frontend::compile_naive(expr, "matmul_ocl_naive");
    ok &= run_opencl_case(ctx, dev, queue, "mkc_opencl_naive", naive.ir, M, N, K, 16, 16, false,
                          false);

    mkc::frontend::CompileOptions vec_opts;
    vec_opts.kernel_name = "matmul_ocl_vec4";
    auto vec4 = mkc::frontend::compile(expr, sched, vec_opts);
    ok &= run_opencl_case(ctx, dev, queue, "mkc_opencl_full_vec4", vec4.ir, M, N, K, 16, 16, false,
                          false);

    mkc::frontend::CompileOptions fused_opts;
    fused_opts.kernel_name = "matmul_ocl_fused_bias_relu";
    fused_opts.epilogue = mkc::passes::EpilogueKind::BiasRelu;
    auto fused = mkc::frontend::compile(expr, sched, fused_opts);
    ok &= run_opencl_case(ctx, dev, queue, "mkc_opencl_fused_bias_relu", fused.ir, M, N, K, 16, 16,
                          true, true);

    clReleaseCommandQueue(queue);
    clReleaseContext(ctx);
    return ok ? 0 : 1;
}
