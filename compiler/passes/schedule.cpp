#include "compiler/passes/schedule.hpp"

#include <cctype>
#include <cstdint>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>

namespace mkc::passes {

namespace {

class JsonScheduleParser {
   public:
    explicit JsonScheduleParser(const std::string& input) : text_(input), pos_(0) {}

    Schedule parse() {
        Schedule sched;
        std::set<std::string> seen_keys;

        skip_ws();
        expect('{');
        skip_ws();

        if (peek() == '}') {
            ++pos_;
            skip_ws();
            if (pos_ != text_.size()) {
                fail("unexpected trailing characters after JSON object");
            }
            return sched;
        }

        while (true) {
            skip_ws();
            std::string key = parse_string();
            if (!seen_keys.insert(key).second) {
                fail("duplicate schedule key '" + key + "'");
            }

            skip_ws();
            expect(':');
            skip_ws();
            int value = parse_int();
            assign_key(sched, key, value);

            skip_ws();
            char ch = peek();
            if (ch == ',') {
                ++pos_;
                continue;
            }
            if (ch == '}') {
                ++pos_;
                break;
            }
            fail("expected ',' or '}' in JSON object");
        }

        skip_ws();
        if (pos_ != text_.size()) {
            fail("unexpected trailing characters after JSON object");
        }
        return sched;
    }

   private:
    const std::string& text_;
    size_t pos_;

    [[noreturn]] void fail(const std::string& msg) const {
        throw std::runtime_error("Schedule JSON parse error at byte " + std::to_string(pos_) +
                                 ": " + msg);
    }

    char peek() const {
        if (pos_ >= text_.size()) {
            return '\0';
        }
        return text_[pos_];
    }

    void skip_ws() {
        while (pos_ < text_.size() &&
               std::isspace(static_cast<unsigned char>(text_[pos_])) != 0) {
            ++pos_;
        }
    }

    void expect(char expected) {
        if (peek() != expected) {
            fail(std::string("expected '") + expected + "'");
        }
        ++pos_;
    }

    std::string parse_string() {
        expect('"');
        std::string result;
        while (pos_ < text_.size()) {
            char ch = text_[pos_++];
            if (ch == '"') {
                return result;
            }
            if (ch == '\\') {
                if (pos_ >= text_.size()) {
                    fail("unterminated escape sequence in string");
                }
                char esc = text_[pos_++];
                switch (esc) {
                    case '"':
                    case '\\':
                    case '/':
                        result.push_back(esc);
                        break;
                    case 'n':
                        result.push_back('\n');
                        break;
                    case 't':
                        result.push_back('\t');
                        break;
                    default:
                        fail("unsupported escape sequence in string");
                }
            } else {
                result.push_back(ch);
            }
        }
        fail("unterminated string literal");
    }

    int parse_int() {
        size_t start = pos_;
        if (peek() == '-') {
            ++pos_;
        }
        if (pos_ >= text_.size() || std::isdigit(static_cast<unsigned char>(text_[pos_])) == 0) {
            fail("expected integer value");
        }
        while (pos_ < text_.size() && std::isdigit(static_cast<unsigned char>(text_[pos_])) != 0) {
            ++pos_;
        }
        if (peek() == '.' || peek() == 'e' || peek() == 'E') {
            fail("expected integer value, got floating-point number");
        }

        std::string token = text_.substr(start, pos_ - start);
        try {
            long long parsed = std::stoll(token);
            if (parsed < std::numeric_limits<int>::min() ||
                parsed > std::numeric_limits<int>::max()) {
                fail("integer out of 32-bit range: " + token);
            }
            return static_cast<int>(parsed);
        } catch (const std::exception&) {
            fail("invalid integer literal: " + token);
        }
    }

    void assign_key(Schedule& sched, const std::string& key, int value) const {
        if (key == "tile_m") {
            sched.tile_m = value;
        } else if (key == "tile_n") {
            sched.tile_n = value;
        } else if (key == "tile_k") {
            sched.tile_k = value;
        } else if (key == "thread_m") {
            sched.thread_m = value;
        } else if (key == "thread_n") {
            sched.thread_n = value;
        } else if (key == "unroll_k") {
            sched.unroll_k = value;
        } else if (key == "vector_width") {
            sched.vector_width = value;
        } else {
            fail("unknown schedule field '" + key + "'");
        }
    }
};

}  // namespace

std::string Schedule::id() const {
    std::ostringstream oss;
    oss << "tm" << tile_m << "_tn" << tile_n << "_tk" << tile_k << "_rm" << thread_m << "_rn"
        << thread_n << "_uk" << unroll_k << "_vw" << vector_width;
    return oss.str();
}

bool Schedule::operator==(const Schedule& other) const {
    return tile_m == other.tile_m && tile_n == other.tile_n && tile_k == other.tile_k &&
           thread_m == other.thread_m && thread_n == other.thread_n &&
           unroll_k == other.unroll_k && vector_width == other.vector_width;
}

Schedule parse_schedule_json(const std::string& json_text) {
    JsonScheduleParser parser(json_text);
    return parser.parse();
}

Schedule load_schedule_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Failed to open schedule file '" + path + "'");
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_schedule_json(oss.str());
}

std::string serialize_schedule_json(const Schedule& sched) {
    std::ostringstream oss;
    oss << "{\n"
        << "  \"tile_m\": " << sched.tile_m << ",\n"
        << "  \"tile_n\": " << sched.tile_n << ",\n"
        << "  \"tile_k\": " << sched.tile_k << ",\n"
        << "  \"thread_m\": " << sched.thread_m << ",\n"
        << "  \"thread_n\": " << sched.thread_n << ",\n"
        << "  \"unroll_k\": " << sched.unroll_k << ",\n"
        << "  \"vector_width\": " << sched.vector_width << "\n"
        << "}\n";
    return oss.str();
}

}  // namespace mkc::passes
