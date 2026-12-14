cmake_minimum_required(VERSION 3.20)
project(matmul_kernel_compiler VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ENABLE_CUDA "Enable CUDA targets (requires nvcc)" OFF)
option(ENABLE_OPENCL "Enable OpenCL host runner target (requires OpenCL ICD/framework)" OFF)
option(MKC_BUILD_TESTS "Build CPU-only unit tests" ON)

# Compiler warnings for our own C++ targets
add_library(mkc_warnings INTERFACE)
target_compile_options(mkc_warnings INTERFACE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic>
)

# ---------------------------------------------------------------------------
# Core compiler library (CPU-only, no CUDA dependency)
# ---------------------------------------------------------------------------
set(MKC_SOURCES
    compiler/ir/ir.cpp
    compiler/ir/printer.cpp
    compiler/ir/verifier.cpp
    compiler/passes/schedule.cpp
    compiler/passes/legality.cpp
    compiler/passes/pass_manager.cpp
    compiler/passes/tiling.cpp
    compiler/passes/thread_mapping.cpp
    compiler/passes/smem_staging.cpp
    compiler/passes/reg_blocking.cpp
    compiler/passes/unrolling.cpp
    compiler/passes/vectorize.cpp
    compiler/passes/fusion.cpp
    compiler/frontend/builder.cpp
    compiler/frontend/parser.cpp
    compiler/autotune/cache.cpp
    compiler/autotune/autotuner.cpp
    compiler/backend/cuda_codegen.cpp
    compiler/backend/llvm_nvptx_codegen.cpp
    compiler/backend/opencl_codegen.cpp
)

add_library(mkc_compiler STATIC ${MKC_SOURCES})
target_include_directories(mkc_compiler PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(mkc_compiler PUBLIC mkc_warnings)

# ---------------------------------------------------------------------------
# Unified execution runtime (CPU IR interpreter + optional GPU JIT executors)
# ---------------------------------------------------------------------------
set(MKC_RUNTIME_SOURCES
    compiler/runtime/ir_interpreter.cpp
    compiler/runtime/executor.cpp
    compiler/runtime/cpu_executor.cpp
    compiler/runtime/opencl_executor.cpp
)
add_library(mkc_runtime STATIC ${MKC_RUNTIME_SOURCES})
target_include_directories(mkc_runtime PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(mkc_runtime PUBLIC mkc_compiler mkc_warnings)

# ---------------------------------------------------------------------------
# Interactive compiler session & workbench library
# ---------------------------------------------------------------------------
set(MKC_INTERACTIVE_SOURCES
    compiler/interactive/session.cpp
)
add_library(mkc_interactive STATIC ${MKC_INTERACTIVE_SOURCES})
target_include_directories(mkc_interactive PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(mkc_interactive PUBLIC mkc_runtime mkc_compiler mkc_warnings)

# ---------------------------------------------------------------------------
# Compiler CLI (CPU-only)
# ---------------------------------------------------------------------------
add_executable(mkc compiler/cli/mkc.cpp)
target_link_libraries(mkc PRIVATE mkc_interactive mkc_runtime mkc_compiler mkc_warnings)

# ---------------------------------------------------------------------------
# Optional CUDA targets (requires nvcc / CUDA Toolkit)
# ---------------------------------------------------------------------------
if(ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        # Default to Tesla T4 (Turing, sm_75)
        set(CMAKE_CUDA_ARCHITECTURES 75)
    endif()

    # Original hand-written SGEMM benchmark binary (untouched)
    add_executable(sgemm_legacy src/main.cu)
    target_include_directories(sgemm_legacy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(sgemm_legacy PRIVATE CUDA::cublas)

    # Generated naive, Core, and Full (vec4) kernel headers produced by mkc CLI at build time
    set(MKC_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
    set(MKC_CORE_SCHED "${CMAKE_CURRENT_SOURCE_DIR}/schedules/default_core.json")
    set(MKC_VEC4_SCHED "${CMAKE_CURRENT_SOURCE_DIR}/schedules/default_vec4.json")
    set(MKC_SMALL_VEC4_SCHED "${CMAKE_CURRENT_SOURCE_DIR}/schedules/small_vec4.json")
    set(MKC_GEN_NAIVE_CUH "${MKC_GEN_DIR}/mkc_naive.cuh")
    set(MKC_GEN_THREAD_MAP_CUH "${MKC_GEN_DIR}/mkc_core_thread_mapped.cuh")
    set(MKC_GEN_SMEM_CUH "${MKC_GEN_DIR}/mkc_core_smem.cuh")
    set(MKC_GEN_REG_CUH "${MKC_GEN_DIR}/mkc_core_reg_blocked.cuh")
    set(MKC_GEN_UNROLL_CUH "${MKC_GEN_DIR}/mkc_core_unrolled.cuh")
    set(MKC_GEN_VEC4_CUH "${MKC_GEN_DIR}/mkc_full_vec4.cuh")
    set(MKC_GEN_SMALL_VEC4_CUH "${MKC_GEN_DIR}/mkc_full_small_vec4.cuh")

    add_custom_command(
        OUTPUT "${MKC_GEN_NAIVE_CUH}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${MKC_GEN_DIR}"
        COMMAND mkc emit-naive --out "${MKC_GEN_NAIVE_CUH}" --dump-ir "${MKC_GEN_DIR}/mkc_naive.ir"
        DEPENDS mkc
        COMMENT "Generating CUDA naive matmul kernel with mkc"
    )
    add_custom_command(
        OUTPUT "${MKC_GEN_THREAD_MAP_CUH}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${MKC_GEN_DIR}"
        COMMAND mkc compile --schedule "${MKC_CORE_SCHED}" --name matmul_core_thread_mapped --stop-after thread_mapping --out "${MKC_GEN_THREAD_MAP_CUH}"
        DEPENDS mkc "${MKC_CORE_SCHED}"
        COMMENT "Generating CUDA thread-mapped kernel with mkc"
    )
    add_custom_command(
        OUTPUT "${MKC_GEN_SMEM_CUH}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${MKC_GEN_DIR}"
        COMMAND mkc compile --schedule "${MKC_CORE_SCHED}" --name matmul_core_smem --stop-after smem_staging --out "${MKC_GEN_SMEM_CUH}"
        DEPENDS mkc "${MKC_CORE_SCHED}"
        COMMENT "Generating CUDA smem-staged kernel with mkc"
    )
    add_custom_command(
        OUTPUT "${MKC_GEN_REG_CUH}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${MKC_GEN_DIR}"
        COMMAND mkc compile --schedule "${MKC_CORE_SCHED}" --name matmul_core_reg_blocked --stop-after reg_blocking --out "${MKC_GEN_REG_CUH}"
        DEPENDS mkc "${MKC_CORE_SCHED}"
        COMMENT "Generating CUDA register-blocked kernel with mkc"
    )
    add_custom_command(
        OUTPUT "${MKC_GEN_UNROLL_CUH}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${MKC_GEN_DIR}"
        COMMAND mkc compile --schedule "${MKC_CORE_SCHED}" --name matmul_core_unrolled --stop-after unrolling --dump-dir "${MKC_GEN_DIR}/ir_dumps" --out "${MKC_GEN_UNROLL_CUH}"
        DEPENDS mkc "${MKC_CORE_SCHED}"
        COMMENT "Generating CUDA unrolled Core kernel and numbered IR dumps with mkc"
    )
    add_custom_command(
        OUTPUT "${MKC_GEN_VEC4_CUH}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${MKC_GEN_DIR}"
        COMMAND mkc compile --schedule "${MKC_VEC4_SCHED}" --name matmul_full_vec4 --out "${MKC_GEN_VEC4_CUH}"
        DEPENDS mkc "${MKC_VEC4_SCHED}"
        COMMENT "Generating CUDA vectorized float4 kernel with mkc"
    )
    add_custom_command(
        OUTPUT "${MKC_GEN_SMALL_VEC4_CUH}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${MKC_GEN_DIR}"
        COMMAND mkc compile --schedule "${MKC_SMALL_VEC4_SCHED}" --name matmul_full_small_vec4 --out "${MKC_GEN_SMALL_VEC4_CUH}"
        DEPENDS mkc "${MKC_SMALL_VEC4_SCHED}"
        COMMENT "Generating CUDA small-tile vectorized float4 kernel with mkc"
    )
    add_custom_target(mkc_gen_kernels DEPENDS
        "${MKC_GEN_NAIVE_CUH}"
        "${MKC_GEN_THREAD_MAP_CUH}"
        "${MKC_GEN_SMEM_CUH}"
        "${MKC_GEN_REG_CUH}"
        "${MKC_GEN_UNROLL_CUH}"
        "${MKC_GEN_VEC4_CUH}"
        "${MKC_GEN_SMALL_VEC4_CUH}"
    )

    # Benchmark & validation harness (CPU ref + cuBLAS + hand-written + generated)
    add_executable(mkc_bench bench/harness.cu)
    add_dependencies(mkc_bench mkc_gen_kernels)
    target_include_directories(mkc_bench PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${MKC_GEN_DIR}
    )
    target_link_libraries(mkc_bench PRIVATE CUDA::cublas)
endif()

# ---------------------------------------------------------------------------
# Optional OpenCL host validation runner (macOS OpenCL.framework / Linux ICD)
# ---------------------------------------------------------------------------
if(ENABLE_OPENCL)
    find_package(OpenCL REQUIRED)
    target_compile_definitions(mkc_runtime PUBLIC MKC_HAS_OPENCL=1)
    target_link_libraries(mkc_runtime PUBLIC OpenCL::OpenCL)
    add_executable(mkc_opencl_runner bench/opencl_runner.cpp)
    target_link_libraries(mkc_opencl_runner PRIVATE mkc_compiler OpenCL::OpenCL mkc_warnings)
    target_include_directories(mkc_opencl_runner PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
endif()

# ---------------------------------------------------------------------------
# Unit tests (CPU-only, GoogleTest via FetchContent)
# ---------------------------------------------------------------------------
if(MKC_BUILD_TESTS)
    include(CTest)
    enable_testing()

    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG        v1.14.0
    )
    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(googletest)

    include(GoogleTest)

    function(mkc_add_test target_name source_file)
        add_executable(${target_name} ${source_file})
        target_link_libraries(${target_name} PRIVATE mkc_interactive mkc_runtime mkc_compiler GTest::gtest_main mkc_warnings)
        target_include_directories(${target_name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        target_compile_definitions(${target_name} PRIVATE MKC_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
        gtest_discover_tests(${target_name})
    endfunction()

    mkc_add_test(test_smoke tests/test_smoke.cpp)
    mkc_add_test(test_ir_basic tests/test_ir_basic.cpp)
    mkc_add_test(test_ir_printer_verifier tests/test_ir_printer_verifier.cpp)
    mkc_add_test(test_cuda_codegen_naive tests/test_cuda_codegen_naive.cpp)
    mkc_add_test(test_llvm_nvptx_codegen tests/test_llvm_nvptx_codegen.cpp)
    mkc_add_test(test_opencl_codegen tests/test_opencl_codegen.cpp)
    mkc_add_test(test_cpu_ref tests/test_cpu_ref.cpp)
    mkc_add_test(test_legality tests/test_legality.cpp)
    mkc_add_test(test_pass_manager tests/test_pass_manager.cpp)
    mkc_add_test(test_pass_tiling tests/test_pass_tiling.cpp)
    mkc_add_test(test_pass_thread_mapping tests/test_pass_thread_mapping.cpp)
    mkc_add_test(test_pass_smem_staging tests/test_pass_smem_staging.cpp)
    mkc_add_test(test_pass_reg_blocking tests/test_pass_reg_blocking.cpp)
    mkc_add_test(test_pass_unrolling tests/test_pass_unrolling.cpp)
    mkc_add_test(test_pass_vectorize tests/test_pass_vectorize.cpp)
    mkc_add_test(test_pass_fusion tests/test_pass_fusion.cpp)
    mkc_add_test(test_frontend_builder tests/test_frontend_builder.cpp)
    mkc_add_test(test_frontend_parser tests/test_frontend_parser.cpp)
    mkc_add_test(test_autotuner tests/test_autotuner.cpp)
    mkc_add_test(test_core_pipeline_e2e tests/test_core_pipeline_e2e.cpp)
    mkc_add_test(test_runtime_cpu_executor tests/test_runtime_cpu_executor.cpp)
    mkc_add_test(test_runtime_opencl_executor tests/test_runtime_opencl_executor.cpp)
    mkc_add_test(test_interactive_session tests/test_interactive_session.cpp)
endif()
