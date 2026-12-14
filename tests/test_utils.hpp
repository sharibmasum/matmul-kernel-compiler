#pragma once

#include <gtest/gtest.h>

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "compiler/ir/ir.hpp"
#include "compiler/runtime/ir_interpreter.hpp"

namespace mkc::test {

// ---------------------------------------------------------------------------
// Golden-IR file helpers and readable line-by-line diffing
// ---------------------------------------------------------------------------

inline std::string golden_ir_path(const std::string& filename) {
#ifdef MKC_SOURCE_DIR
    return std::string(MKC_SOURCE_DIR) + "/tests/golden/" + filename;
#else
    return "tests/golden/" + filename;
#endif
}

inline std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Failed to read file '" + path + "'");
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

inline std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        lines.push_back(line);
    }
    return lines;
}

// Produce a readable unified-style line diff between expected and actual IR text.
inline std::string diff_ir_text(const std::string& expected, const std::string& actual) {
    auto exp_lines = split_lines(expected);
    auto act_lines = split_lines(actual);
    const size_t max_lines = std::max(exp_lines.size(), act_lines.size());

    std::ostringstream oss;
    oss << "Golden IR mismatch (expected " << exp_lines.size() << " lines, got "
        << act_lines.size() << " lines):\n";
    for (size_t i = 0; i < max_lines; ++i) {
        bool has_exp = i < exp_lines.size();
        bool has_act = i < act_lines.size();
        if (has_exp && has_act && exp_lines[i] == act_lines[i]) {
            oss << "  " << (i + 1) << " | " << exp_lines[i] << "\n";
        } else {
            if (has_exp) {
                oss << "- " << (i + 1) << " | " << exp_lines[i] << "\n";
            }
            if (has_act) {
                oss << "+ " << (i + 1) << " | " << act_lines[i] << "\n";
            }
        }
    }
    return oss.str();
}

inline void expect_matches_golden_ir(const std::string& actual_ir,
                                     const std::string& golden_filename) {
    std::string expected = read_text_file(golden_ir_path(golden_filename));
    EXPECT_EQ(actual_ir, expected) << diff_ir_text(expected, actual_ir);
}

// Re-export the promoted CPU IR interpreter for existing unit tests.
inline void eval_gemm_ir(const ir::KernelIR& kernel,
                         int M,
                         int N,
                         int K,
                         const float* A,
                         const float* B,
                         float* C,
                         const float* bias = nullptr) {
    mkc::runtime::eval_gemm_ir(kernel, M, N, K, A, B, C, bias);
}

}  // namespace mkc::test
