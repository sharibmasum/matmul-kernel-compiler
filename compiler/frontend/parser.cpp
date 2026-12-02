#include "compiler/frontend/parser.hpp"

#include <cctype>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace mkc::frontend {

namespace {

enum class TokenKind {
    Ident,
    IntLit,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    LParen,
    RParen,
    Colon,
    Comma,
    Equal,
    EndOfFile,
};

struct Token {
    TokenKind kind;
    std::string text;
    int line = 1;
    int col = 1;
};

std::vector<Token> tokenize(const std::string& src) {
    std::vector<Token> tokens;
    size_t i = 0;
    int line = 1;
    int col = 1;

    auto advance = [&]() -> char {
        char c = src[i++];
        if (c == '\n') {
            ++line;
            col = 1;
        } else {
            ++col;
        }
        return c;
    };

    while (i < src.size()) {
        char c = src[i];
        if (std::isspace(static_cast<unsigned char>(c))) {
            advance();
            continue;
        }
        // Line comments: // ... or # ...
        if (c == '#' || (c == '/' && i + 1 < src.size() && src[i + 1] == '/')) {
            while (i < src.size() && src[i] != '\n') {
                advance();
            }
            continue;
        }

        int tok_line = line;
        int tok_col = col;

        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            std::string ident;
            while (i < src.size() &&
                   (std::isalnum(static_cast<unsigned char>(src[i])) || src[i] == '_')) {
                ident.push_back(advance());
            }
            tokens.push_back(Token{TokenKind::Ident, std::move(ident), tok_line, tok_col});
            continue;
        }

        if (std::isdigit(static_cast<unsigned char>(c)) ||
            (c == '-' && i + 1 < src.size() && std::isdigit(static_cast<unsigned char>(src[i + 1])))) {
            std::string num;
            num.push_back(advance());
            while (i < src.size() && std::isdigit(static_cast<unsigned char>(src[i]))) {
                num.push_back(advance());
            }
            tokens.push_back(Token{TokenKind::IntLit, std::move(num), tok_line, tok_col});
            continue;
        }

        advance();
        switch (c) {
            case '{':
                tokens.push_back(Token{TokenKind::LBrace, "{", tok_line, tok_col});
                break;
            case '}':
                tokens.push_back(Token{TokenKind::RBrace, "}", tok_line, tok_col});
                break;
            case '[':
                tokens.push_back(Token{TokenKind::LBracket, "[", tok_line, tok_col});
                break;
            case ']':
                tokens.push_back(Token{TokenKind::RBracket, "]", tok_line, tok_col});
                break;
            case '(':
                tokens.push_back(Token{TokenKind::LParen, "(", tok_line, tok_col});
                break;
            case ')':
                tokens.push_back(Token{TokenKind::RParen, ")", tok_line, tok_col});
                break;
            case ':':
                tokens.push_back(Token{TokenKind::Colon, ":", tok_line, tok_col});
                break;
            case ',':
                tokens.push_back(Token{TokenKind::Comma, ",", tok_line, tok_col});
                break;
            case '=':
                tokens.push_back(Token{TokenKind::Equal, "=", tok_line, tok_col});
                break;
            default:
                throw ParseError(tok_line, tok_col,
                                 std::string("unexpected character '") + c + "'");
        }
    }

    tokens.push_back(Token{TokenKind::EndOfFile, "", line, col});
    return tokens;
}

class Parser {
   public:
    explicit Parser(std::vector<Token> tokens) : tokens_(std::move(tokens)) {}

    ParsedProgram parse_program() {
        expect_keyword("kernel");
        Token name_tok = expect(TokenKind::Ident, "kernel name");
        expect(TokenKind::LBrace, "'{'");

        std::map<std::string, Buffer> inputs;
        std::map<std::string, Buffer> outputs;
        std::optional<std::tuple<std::string, std::string, std::string, int, int>> matmul_stmt;
        std::optional<passes::Schedule> sched;

        while (peek().kind != TokenKind::RBrace && peek().kind != TokenKind::EndOfFile) {
            const Token& tok = peek();
            if (tok.kind == TokenKind::Ident && tok.text == "in") {
                advance();
                Buffer buf = parse_buffer_decl();
                if (inputs.count(buf.name()) || outputs.count(buf.name())) {
                    throw ParseError(tok.line, tok.col,
                                     "duplicate buffer declaration '" + buf.name() + "'");
                }
                inputs.emplace(buf.name(), std::move(buf));
            } else if (tok.kind == TokenKind::Ident && tok.text == "out") {
                advance();
                Buffer buf = parse_buffer_decl();
                if (inputs.count(buf.name()) || outputs.count(buf.name())) {
                    throw ParseError(tok.line, tok.col,
                                     "duplicate buffer declaration '" + buf.name() + "'");
                }
                outputs.emplace(buf.name(), std::move(buf));
            } else if (tok.kind == TokenKind::Ident && tok.text == "schedule") {
                if (sched.has_value()) {
                    throw ParseError(tok.line, tok.col, "duplicate 'schedule' block");
                }
                advance();
                sched = parse_schedule_block();
            } else if (tok.kind == TokenKind::Ident) {
                if (matmul_stmt.has_value()) {
                    throw ParseError(tok.line, tok.col,
                                     "multiple matmul statements are not supported");
                }
                Token out_tok = advance();
                expect(TokenKind::Equal, "'='");
                expect_keyword("matmul");
                expect(TokenKind::LParen, "'('");
                Token lhs_tok = expect(TokenKind::Ident, "LHS buffer name");
                expect(TokenKind::Comma, "','");
                Token rhs_tok = expect(TokenKind::Ident, "RHS buffer name");
                expect(TokenKind::RParen, "')'");
                matmul_stmt = std::make_tuple(out_tok.text, lhs_tok.text, rhs_tok.text,
                                              out_tok.line, out_tok.col);
            } else {
                throw ParseError(tok.line, tok.col,
                                 "unexpected token '" + tok.text + "' in kernel body");
            }
        }

        expect(TokenKind::RBrace, "'}'");
        if (peek().kind != TokenKind::EndOfFile) {
            throw ParseError(peek().line, peek().col,
                             "unexpected trailing token '" + peek().text + "'");
        }

        if (!matmul_stmt.has_value()) {
            throw ParseError(name_tok.line, name_tok.col,
                             "kernel '" + name_tok.text + "' is missing a 'C = matmul(A, B)' statement");
        }

        const std::string& out_name = std::get<0>(*matmul_stmt);
        const std::string& lhs_name = std::get<1>(*matmul_stmt);
        const std::string& rhs_name = std::get<2>(*matmul_stmt);
        const int stmt_line = std::get<3>(*matmul_stmt);
        const int stmt_col = std::get<4>(*matmul_stmt);
        auto lhs_it = inputs.find(lhs_name);
        if (lhs_it == inputs.end()) {
            throw ParseError(stmt_line, stmt_col, "undeclared input buffer '" + lhs_name + "'");
        }
        auto rhs_it = inputs.find(rhs_name);
        if (rhs_it == inputs.end()) {
            throw ParseError(stmt_line, stmt_col, "undeclared input buffer '" + rhs_name + "'");
        }
        auto out_it = outputs.find(out_name);
        if (out_it == outputs.end()) {
            throw ParseError(stmt_line, stmt_col, "undeclared output buffer '" + out_name + "'");
        }

        MatmulExpr expr = [&]() {
            try {
                return matmul(lhs_it->second, rhs_it->second, out_name);
            } catch (const std::invalid_argument& ex) {
                throw ParseError(stmt_line, stmt_col, ex.what());
            }
        }();

        // Validate declared output buffer shape matches (M, N).
        const Buffer& out_buf = out_it->second;
        if (out_buf.rank() != 2 || out_buf.shape()[0] != expr.dim_m() ||
            out_buf.shape()[1] != expr.dim_n()) {
            throw ParseError(stmt_line, stmt_col,
                             "output buffer '" + out_name + "' shape does not match matmul result [" +
                                 expr.dim_m().to_string() + ", " + expr.dim_n().to_string() + "]");
        }

        return ParsedProgram{name_tok.text, std::move(expr), sched};
    }

   private:
    std::vector<Token> tokens_;
    size_t pos_ = 0;

    const Token& peek() const { return tokens_[pos_]; }
    const Token& advance() {
        const Token& t = tokens_[pos_];
        if (pos_ + 1 < tokens_.size()) {
            ++pos_;
        }
        return t;
    }

    Token expect(TokenKind kind, const std::string& desc) {
        const Token& t = peek();
        if (t.kind != kind) {
            throw ParseError(t.line, t.col,
                             "expected " + desc + ", got '" +
                                 (t.kind == TokenKind::EndOfFile ? "<eof>" : t.text) + "'");
        }
        return advance();
    }

    Token expect_keyword(const std::string& kw) {
        const Token& t = peek();
        if (t.kind != TokenKind::Ident || t.text != kw) {
            throw ParseError(t.line, t.col,
                             "expected keyword '" + kw + "', got '" +
                                 (t.kind == TokenKind::EndOfFile ? "<eof>" : t.text) + "'");
        }
        return advance();
    }

    Dim parse_dim() {
        const Token& t = peek();
        if (t.kind == TokenKind::IntLit) {
            advance();
            int64_t val = std::stoll(t.text);
            if (val <= 0) {
                throw ParseError(t.line, t.col, "dimension must be > 0, got " + t.text);
            }
            return Dim(val);
        }
        if (t.kind == TokenKind::Ident) {
            advance();
            return Dim(t.text);
        }
        throw ParseError(t.line, t.col, "expected dimension (identifier or positive integer)");
    }

    Buffer parse_buffer_decl() {
        Token name_tok = expect(TokenKind::Ident, "buffer name");
        expect(TokenKind::Colon, "':'");
        Token dtype_tok = expect(TokenKind::Ident, "element type (f32)");
        if (dtype_tok.text != "f32") {
            throw ParseError(dtype_tok.line, dtype_tok.col,
                             "unsupported buffer dtype '" + dtype_tok.text + "' (expected 'f32')");
        }
        expect(TokenKind::LBracket, "'['");
        std::vector<Dim> dims;
        dims.push_back(parse_dim());
        while (peek().kind == TokenKind::Comma) {
            advance();
            dims.push_back(parse_dim());
        }
        expect(TokenKind::RBracket, "']'");
        try {
            return Buffer(name_tok.text, std::move(dims), ir::DataType::FP32);
        } catch (const std::invalid_argument& ex) {
            throw ParseError(name_tok.line, name_tok.col, ex.what());
        }
    }

    passes::Schedule parse_schedule_block() {
        expect(TokenKind::LBrace, "'{'");
        passes::Schedule sched;
        std::set<std::string> seen;

        while (peek().kind != TokenKind::RBrace && peek().kind != TokenKind::EndOfFile) {
            Token key = expect(TokenKind::Ident, "schedule field name");
            if (!seen.insert(key.text).second) {
                throw ParseError(key.line, key.col,
                                 "duplicate schedule field '" + key.text + "'");
            }
            expect(TokenKind::Equal, "'='");
            Token val_tok = expect(TokenKind::IntLit, "integer value");
            int val = std::stoi(val_tok.text);

            if (key.text == "tile_m") {
                sched.tile_m = val;
            } else if (key.text == "tile_n") {
                sched.tile_n = val;
            } else if (key.text == "tile_k") {
                sched.tile_k = val;
            } else if (key.text == "thread_m") {
                sched.thread_m = val;
            } else if (key.text == "thread_n") {
                sched.thread_n = val;
            } else if (key.text == "unroll_k") {
                sched.unroll_k = val;
            } else if (key.text == "vector_width") {
                sched.vector_width = val;
            } else {
                throw ParseError(key.line, key.col,
                                 "unknown schedule field '" + key.text + "'");
            }

            if (peek().kind == TokenKind::Comma) {
                advance();
            }
        }
        expect(TokenKind::RBrace, "'}'");
        return sched;
    }
};

}  // namespace

ParsedProgram parse_mkc_program(const std::string& source) {
    auto tokens = tokenize(source);
    Parser parser(std::move(tokens));
    return parser.parse_program();
}

ParsedProgram load_mkc_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Failed to open .mkc source file '" + path + "'");
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_mkc_program(oss.str());
}

}  // namespace mkc::frontend
