#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include "compiler/autotune/autotuner.hpp"
#include "compiler/backend/cuda_codegen.hpp"
#include "compiler/backend/llvm_nvptx_codegen.hpp"
#include "compiler/backend/opencl_codegen.hpp"
#include "compiler/frontend/builder.hpp"
#include "compiler/frontend/parser.hpp"
#include "compiler/ir/ir.hpp"
#include "compiler/ir/printer.hpp"
#include "compiler/ir/verifier.hpp"
#include "compiler/passes/fusion.hpp"
#include "compiler/passes/pass_manager.hpp"
#include "compiler/passes/reg_blocking.hpp"
#include "compiler/passes/schedule.hpp"
#include "compiler/passes/smem_staging.hpp"
#include "compiler/passes/thread_mapping.hpp"
#include "compiler/passes/tiling.hpp"
#include "compiler/passes/unrolling.hpp"
#include "compiler/passes/vectorize.hpp"

namespace {

void print_usage(const char* prog) {
    std::cerr << "Usage:\n"
              << "  " << prog
              << " emit-naive [--name <kernel_name>] [--M <m>] [--N <n>] [--K <k>]"
              << " [--target <cuda|llvm-nvptx|opencl>] [--out <file>] [--dump-ir <file.ir>]\n"
              << "  " << prog
              << " compile [--input <file.mkc>] [--schedule <schedule.json>] [--name <kernel_name>]"
              << " [--M <m>] [--N <n>] [--K <k>] [--fuse <none|bias|relu|bias_relu>]"
              << " [--target <cuda|llvm-nvptx|opencl>] [--stop-after <pass>]"
              << " [--dump-dir <dir>] [--dump-ir <file.ir>] [--out <file>]\n"
              << "  " << prog
              << " autotune --M <m> --N <n> --K <k> [--cache <cache.json>]"
              << " [--out <best_schedule.json>] [--emit-cuda <file.cuh>]"
              << " [--name <kernel_name>] [--max-candidates <n>] [--force]\n";
}

bool write_text_file(const std::string& path, const std::string& content) {
    std::ofstream ofs(path, std::ios::out | std::ios::trunc);
    if (!ofs) {
        std::cerr << "Error: failed to open output file '" << path << "'\n";
        return false;
    }
    ofs << content;
    return ofs.good();
}

std::string emit_for_target(const mkc::ir::KernelIR& kernel, const std::string& target) {
    if (target == "cuda" || target.empty()) {
        return mkc::backend::emit_cuda(kernel);
    }
    if (target == "llvm-nvptx" || target == "nvptx" || target == "llvm") {
        return mkc::backend::emit_llvm_nvptx(kernel);
    }
    if (target == "opencl" || target == "cl") {
        return mkc::backend::emit_opencl(kernel);
    }
    throw std::runtime_error("Unknown backend target '" + target +
                             "' (expected cuda, llvm-nvptx, or opencl)");
}

int run_emit_naive(int argc, char** argv) {
    std::string kernel_name = "matmul_naive_gen";
    std::string out_path;
    std::string dump_ir_path;
    std::string target = "cuda";
    int M = 0;
    int N = 0;
    int K = 0;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Error: missing value for " << flag << "\n";
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "--name") {
            kernel_name = next_val(arg);
        } else if (arg == "--out") {
            out_path = next_val(arg);
        } else if (arg == "--dump-ir") {
            dump_ir_path = next_val(arg);
        } else if (arg == "--target") {
            target = next_val(arg);
        } else if (arg == "--M") {
            M = std::stoi(next_val(arg));
        } else if (arg == "--N") {
            N = std::stoi(next_val(arg));
        } else if (arg == "--K") {
            K = std::stoi(next_val(arg));
        } else {
            std::cerr << "Error: unknown argument '" << arg << "'\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    mkc::ir::KernelIR kernel = mkc::ir::build_naive_matmul_ir(M, N, K, kernel_name);
    mkc::ir::VerifyResult check = mkc::ir::verify_ir(kernel);
    if (!check.ok) {
        std::cerr << "IR verification failed:\n";
        for (const auto& e : check.errors) {
            std::cerr << "  - " << e << "\n";
        }
        return 2;
    }

    std::string ir_text = mkc::ir::dump_ir(kernel);
    if (!dump_ir_path.empty()) {
        if (!write_text_file(dump_ir_path, ir_text)) {
            return 3;
        }
    }

    std::string generated_src;
    try {
        generated_src = emit_for_target(kernel, target);
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 2;
    }
    if (!out_path.empty()) {
        if (!write_text_file(out_path, generated_src)) {
            return 3;
        }
    } else {
        std::cout << generated_src;
    }
    return 0;
}

int run_compile(int argc, char** argv) {
    std::string input_mkc_path;
    std::string schedule_path;
    std::string kernel_name;
    std::string stop_after;
    std::string dump_dir;
    std::string dump_ir_path;
    std::string out_path;
    std::string fuse_kind_str;
    std::string target = "cuda";
    int M = 0;
    int N = 0;
    int K = 0;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Error: missing value for " << flag << "\n";
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "--input") {
            input_mkc_path = next_val(arg);
        } else if (arg == "--schedule") {
            schedule_path = next_val(arg);
        } else if (arg == "--name") {
            kernel_name = next_val(arg);
        } else if (arg == "--stop-after") {
            stop_after = next_val(arg);
        } else if (arg == "--dump-dir") {
            dump_dir = next_val(arg);
        } else if (arg == "--dump-ir") {
            dump_ir_path = next_val(arg);
        } else if (arg == "--out") {
            out_path = next_val(arg);
        } else if (arg == "--fuse") {
            fuse_kind_str = next_val(arg);
        } else if (arg == "--target") {
            target = next_val(arg);
        } else if (arg == "--M") {
            M = std::stoi(next_val(arg));
        } else if (arg == "--N") {
            N = std::stoi(next_val(arg));
        } else if (arg == "--K") {
            K = std::stoi(next_val(arg));
        } else {
            std::cerr << "Error: unknown argument '" << arg << "'\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    mkc::ir::KernelIR kernel;
    mkc::passes::Schedule sched;
    bool has_sched = false;

    if (!input_mkc_path.empty()) {
        try {
            auto prog = mkc::frontend::load_mkc_file(input_mkc_path);
            std::string kname = kernel_name.empty() ? prog.kernel_name : kernel_name;
            kernel = prog.expr.to_ir(kname);
            if (M > 0) {
                kernel.problem_m = M;
            }
            if (N > 0) {
                kernel.problem_n = N;
            }
            if (K > 0) {
                kernel.problem_k = K;
            }
            if (prog.schedule.has_value()) {
                sched = *prog.schedule;
                has_sched = true;
            }
        } catch (const std::exception& ex) {
            std::cerr << "Parse error: " << ex.what() << "\n";
            return 2;
        }
    } else {
        std::string kname = kernel_name.empty() ? "matmul_core_gen" : kernel_name;
        kernel = mkc::ir::build_naive_matmul_ir(M, N, K, kname);
    }

    if (!schedule_path.empty()) {
        try {
            sched = mkc::passes::load_schedule_file(schedule_path);
            has_sched = true;
        } catch (const std::exception& ex) {
            std::cerr << "Error: " << ex.what() << "\n";
            return 2;
        }
    }

    if (!has_sched) {
        std::cerr << "Error: 'compile' requires --schedule <schedule.json> or an inline schedule "
                     "block in --input <file.mkc>\n";
        print_usage(argv[0]);
        return 1;
    }

    mkc::passes::PassManager pm;
    pm.add_pass(std::make_unique<mkc::passes::TilingPass>());
    pm.add_pass(std::make_unique<mkc::passes::ThreadMappingPass>());
    pm.add_pass(std::make_unique<mkc::passes::SmemStagingPass>());
    pm.add_pass(std::make_unique<mkc::passes::RegBlockingPass>());
    pm.add_pass(std::make_unique<mkc::passes::UnrollingPass>());
    pm.add_pass(std::make_unique<mkc::passes::VectorizePass>());
    if (!fuse_kind_str.empty()) {
        try {
            auto kind = mkc::passes::parse_epilogue_kind(fuse_kind_str);
            if (kind != mkc::passes::EpilogueKind::None) {
                pm.add_pass(std::make_unique<mkc::passes::EpilogueFusionPass>(kind));
            }
        } catch (const std::exception& ex) {
            std::cerr << "Error: " << ex.what() << "\n";
            return 1;
        }
    }

    mkc::passes::PassManagerOptions opts;
    opts.dump_dir = dump_dir;
    opts.stop_after = stop_after;

    mkc::passes::PassRunResult res = pm.run(kernel, sched, opts);
    if (!res.ok) {
        std::cerr << res.error << "\n";
        return 2;
    }

    if (!dump_ir_path.empty()) {
        if (!write_text_file(dump_ir_path, mkc::ir::dump_ir(kernel))) {
            return 3;
        }
    }

    std::string generated_src;
    try {
        generated_src = emit_for_target(kernel, target);
    } catch (const std::exception& ex) {
        std::cerr << "Error: " << ex.what() << "\n";
        return 2;
    }
    if (!out_path.empty()) {
        if (!write_text_file(out_path, generated_src)) {
            return 3;
        }
    } else {
        std::cout << generated_src;
    }
    return 0;
}

int run_autotune(int argc, char** argv) {
    int M = 0;
    int N = 0;
    int K = 0;
    std::string cache_path;
    std::string out_sched_path;
    std::string emit_cuda_path;
    std::string kernel_name = "matmul_autotuned_gen";
    size_t max_candidates = 0;
    bool force_retune = false;

    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Error: missing value for " << flag << "\n";
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "--M") {
            M = std::stoi(next_val(arg));
        } else if (arg == "--N") {
            N = std::stoi(next_val(arg));
        } else if (arg == "--K") {
            K = std::stoi(next_val(arg));
        } else if (arg == "--cache") {
            cache_path = next_val(arg);
        } else if (arg == "--out") {
            out_sched_path = next_val(arg);
        } else if (arg == "--emit-cuda") {
            emit_cuda_path = next_val(arg);
        } else if (arg == "--name") {
            kernel_name = next_val(arg);
        } else if (arg == "--max-candidates") {
            max_candidates = static_cast<size_t>(std::stoul(next_val(arg)));
        } else if (arg == "--force") {
            force_retune = true;
        } else {
            std::cerr << "Error: unknown argument '" << arg << "'\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (M <= 0 || N <= 0 || K <= 0) {
        std::cerr << "Error: 'autotune' requires positive --M, --N, and --K\n";
        print_usage(argv[0]);
        return 1;
    }

    auto expr = mkc::frontend::matmul(mkc::frontend::Buffer("A", {M, K}),
                                      mkc::frontend::Buffer("B", {K, N}));
    mkc::autotune::AutotuneOptions opts;
    opts.cache_path = cache_path;
    opts.max_candidates = max_candidates;
    opts.force_retune = force_retune;

    mkc::autotune::Autotuner tuner;
    auto res = tuner.tune(expr, M, N, K, opts, mkc::autotune::make_analytical_t4_evaluator(M, N, K));
    if (!res.ok) {
        std::cerr << "Autotune failed: " << res.error << "\n";
        return 2;
    }

    std::string sched_json = mkc::passes::serialize_schedule_json(res.best_schedule);
    if (!out_sched_path.empty()) {
        if (!write_text_file(out_sched_path, sched_json)) {
            return 3;
        }
    } else {
        std::cout << sched_json;
    }

    if (!emit_cuda_path.empty()) {
        mkc::frontend::CompileOptions copts;
        copts.kernel_name = kernel_name;
        auto compiled = mkc::frontend::compile(expr, res.best_schedule, copts);
        if (!write_text_file(emit_cuda_path, compiled.cuda_source)) {
            return 3;
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::string cmd = argv[1];
    if (cmd == "--help" || cmd == "-h") {
        print_usage(argv[0]);
        return 0;
    }
    if (cmd == "emit-naive") {
        return run_emit_naive(argc, argv);
    }
    if (cmd == "compile") {
        return run_compile(argc, argv);
    }
    if (cmd == "autotune") {
        return run_autotune(argc, argv);
    }

    std::cerr << "Error: unknown subcommand '" << cmd << "'\n";
    print_usage(argv[0]);
    return 1;
}
