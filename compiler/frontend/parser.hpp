#pragma once

#include <optional>
#include <stdexcept>
#include <string>

#include "compiler/frontend/builder.hpp"
#include "compiler/passes/schedule.hpp"

namespace mkc::frontend {

class ParseError : public std::runtime_error {
   public:
    ParseError(int line, int col, const std::string& msg)
        : std::runtime_error(std::to_string(line) + ":" + std::to_string(col) + ": " + msg),
          line_(line),
          col_(col) {}

    int line() const { return line_; }
    int col() const { return col_; }

   private:
    int line_;
    int col_;
};

struct ParsedProgram {
    std::string kernel_name;
    MatmulExpr expr;
    std::optional<passes::Schedule> schedule;
};

// Parse an .mkc text program (matmul declaration + optional inline schedule block)
// using a recursive-descent parser with line:col diagnostics.
ParsedProgram parse_mkc_program(const std::string& source);

// Load and parse an .mkc file from disk.
ParsedProgram load_mkc_file(const std::string& path);

}  // namespace mkc::frontend
