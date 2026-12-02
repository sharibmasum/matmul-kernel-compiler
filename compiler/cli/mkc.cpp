#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

#include "compiler/backend/cuda_codegen.hpp"
#include "compiler/ir/ir.hpp"
#include "compiler/ir/printer.hpp"
#include "compiler/ir/verifier.hpp"

namespace {

void print_usage(const char* prog) {
    std::cerr << "Usage:\n"
              << "  " << prog
              << " emit-naive [--name <kernel_name>] [--M <m>] [--N <n>] [--K <k>]"
              << " [--out <file.cuh>] [--dump-ir <file.ir>]\n";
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

    if (cmd != "emit-naive") {
        std::cerr << "Error: unknown subcommand '" << cmd << "'\n";
        print_usage(argv[0]);
        return 1;
    }

    std::string kernel_name = "matmul_naive_gen";
    std::string out_path;
    std::string dump_ir_path;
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

    std::string cuda_src = mkc::backend::emit_cuda(kernel);
    if (!out_path.empty()) {
        if (!write_text_file(out_path, cuda_src)) {
            return 3;
        }
    } else {
        std::cout << cuda_src;
    }

    return 0;
}
