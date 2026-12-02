#include "compiler/autotune/cache.hpp"

#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

namespace mkc::autotune {

namespace {

class JsonCursor {
   public:
    explicit JsonCursor(const std::string& src) : s_(src) {}

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
    }

    bool eof() {
        skip_ws();
        return pos_ >= s_.size();
    }

    char peek() {
        skip_ws();
        if (pos_ >= s_.size()) {
            throw std::runtime_error("Unexpected end of schedule cache JSON");
        }
        return s_[pos_];
    }

    void expect(char c) {
        char got = peek();
        if (got != c) {
            throw std::runtime_error(std::string("Expected '") + c + "' in schedule cache JSON, got '" +
                                     got + "'");
        }
        ++pos_;
    }

    std::string parse_string() {
        expect('"');
        std::string out;
        while (pos_ < s_.size() && s_[pos_] != '"') {
            if (s_[pos_] == '\\' && pos_ + 1 < s_.size()) {
                ++pos_;
            }
            out.push_back(s_[pos_++]);
        }
        if (pos_ >= s_.size()) {
            throw std::runtime_error("Unterminated string in schedule cache JSON");
        }
        ++pos_;
        return out;
    }

    int parse_int() {
        skip_ws();
        size_t start = pos_;
        if (pos_ < s_.size() && (s_[pos_] == '-' || s_[pos_] == '+')) {
            ++pos_;
        }
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) {
            ++pos_;
        }
        if (pos_ == start) {
            throw std::runtime_error("Expected integer in schedule cache JSON");
        }
        return std::stoi(s_.substr(start, pos_ - start));
    }

    double parse_double() {
        skip_ws();
        size_t start = pos_;
        if (pos_ < s_.size() && (s_[pos_] == '-' || s_[pos_] == '+')) {
            ++pos_;
        }
        while (pos_ < s_.size() &&
               (std::isdigit(static_cast<unsigned char>(s_[pos_])) || s_[pos_] == '.' ||
                s_[pos_] == 'e' || s_[pos_] == 'E' || s_[pos_] == '+' || s_[pos_] == '-')) {
            ++pos_;
        }
        if (pos_ == start) {
            throw std::runtime_error("Expected number in schedule cache JSON");
        }
        return std::stod(s_.substr(start, pos_ - start));
    }

    std::string extract_object_slice() {
        skip_ws();
        size_t start = pos_;
        expect('{');
        int depth = 1;
        bool in_str = false;
        while (pos_ < s_.size() && depth > 0) {
            char c = s_[pos_++];
            if (c == '"' && (pos_ < 2 || s_[pos_ - 2] != '\\')) {
                in_str = !in_str;
            } else if (!in_str) {
                if (c == '{') {
                    ++depth;
                } else if (c == '}') {
                    --depth;
                }
            }
        }
        if (depth != 0) {
            throw std::runtime_error("Unterminated nested JSON object in schedule cache");
        }
        return s_.substr(start, pos_ - start);
    }

   private:
    const std::string& s_;
    size_t pos_ = 0;
};

ProblemShape parse_shape_key(const std::string& key) {
    size_t x1 = key.find('x');
    size_t x2 = (x1 == std::string::npos) ? std::string::npos : key.find('x', x1 + 1);
    if (x1 == std::string::npos || x2 == std::string::npos) {
        throw std::runtime_error("Invalid problem shape key '" + key + "' (expected MxNxK)");
    }
    ProblemShape shape;
    shape.M = std::stoi(key.substr(0, x1));
    shape.N = std::stoi(key.substr(x1 + 1, x2 - x1 - 1));
    shape.K = std::stoi(key.substr(x2 + 1));
    return shape;
}

}  // namespace

std::optional<CacheEntry> ScheduleCache::find(int M, int N, int K) const {
    ProblemShape shape{M, N, K};
    auto it = entries_.find(shape.key());
    if (it == entries_.end()) {
        return std::nullopt;
    }
    return it->second;
}

void ScheduleCache::put(const CacheEntry& entry) {
    entries_[entry.shape.key()] = entry;
}

std::string ScheduleCache::serialize_json() const {
    std::ostringstream oss;
    oss << std::fixed;
    oss << "{\n";
    size_t idx = 0;
    for (const auto& [key, e] : entries_) {
        oss << "  \"" << key << "\": {\n";
        oss << "    \"M\": " << e.shape.M << ",\n";
        oss << "    \"N\": " << e.shape.N << ",\n";
        oss << "    \"K\": " << e.shape.K << ",\n";
        oss << "    \"target_gpu\": \"" << e.target_gpu << "\",\n";
        oss << "    \"best_gflops\": " << std::setprecision(2) << e.best_gflops << ",\n";
        oss << "    \"median_ms\": " << std::setprecision(4) << e.median_ms << ",\n";
        oss << "    \"schedule\": {\n";
        oss << "      \"tile_m\": " << e.best_schedule.tile_m << ",\n";
        oss << "      \"tile_n\": " << e.best_schedule.tile_n << ",\n";
        oss << "      \"tile_k\": " << e.best_schedule.tile_k << ",\n";
        oss << "      \"thread_m\": " << e.best_schedule.thread_m << ",\n";
        oss << "      \"thread_n\": " << e.best_schedule.thread_n << ",\n";
        oss << "      \"unroll_k\": " << e.best_schedule.unroll_k << ",\n";
        oss << "      \"vector_width\": " << e.best_schedule.vector_width << "\n";
        oss << "    }\n";
        oss << "  }";
        if (++idx < entries_.size()) {
            oss << ",";
        }
        oss << "\n";
    }
    oss << "}\n";
    return oss.str();
}

ScheduleCache ScheduleCache::parse_json(const std::string& json_text) {
    ScheduleCache cache;
    JsonCursor cur(json_text);
    cur.expect('{');

    if (cur.peek() == '}') {
        cur.expect('}');
        if (!cur.eof()) {
            throw std::runtime_error("Trailing tokens after schedule cache JSON");
        }
        return cache;
    }

    while (true) {
        std::string key = cur.parse_string();
        cur.expect(':');
        cur.expect('{');

        CacheEntry entry;
        entry.shape = parse_shape_key(key);
        bool has_schedule = false;

        if (cur.peek() != '}') {
            while (true) {
                std::string field = cur.parse_string();
                cur.expect(':');
                if (field == "M") {
                    entry.shape.M = cur.parse_int();
                } else if (field == "N") {
                    entry.shape.N = cur.parse_int();
                } else if (field == "K") {
                    entry.shape.K = cur.parse_int();
                } else if (field == "target_gpu") {
                    entry.target_gpu = cur.parse_string();
                } else if (field == "best_gflops") {
                    entry.best_gflops = cur.parse_double();
                } else if (field == "median_ms") {
                    entry.median_ms = cur.parse_double();
                } else if (field == "schedule") {
                    std::string sched_json = cur.extract_object_slice();
                    entry.best_schedule = passes::parse_schedule_json(sched_json);
                    has_schedule = true;
                } else {
                    throw std::runtime_error("Unknown field '" + field +
                                             "' in schedule cache entry '" + key + "'");
                }
                if (cur.peek() == ',') {
                    cur.expect(',');
                } else {
                    break;
                }
            }
        }
        cur.expect('}');
        if (!has_schedule) {
            throw std::runtime_error("Missing 'schedule' field in cache entry '" + key + "'");
        }
        cache.put(entry);

        if (cur.peek() == ',') {
            cur.expect(',');
        } else {
            break;
        }
    }

    cur.expect('}');
    if (!cur.eof()) {
        throw std::runtime_error("Trailing tokens after schedule cache JSON");
    }
    return cache;
}

void ScheduleCache::save_file(const std::string& path) const {
    std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::out | std::ios::trunc);
    if (!ofs) {
        throw std::runtime_error("Failed to open schedule cache file for writing: '" + path + "'");
    }
    ofs << serialize_json();
    if (!ofs.good()) {
        throw std::runtime_error("Failed writing schedule cache file: '" + path + "'");
    }
}

ScheduleCache ScheduleCache::load_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("Failed to open schedule cache file: '" + path + "'");
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_json(oss.str());
}

}  // namespace mkc::autotune
