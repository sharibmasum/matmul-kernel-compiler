#pragma once

#include <map>
#include <optional>
#include <string>

#include "compiler/passes/schedule.hpp"

namespace mkc::autotune {

struct ProblemShape {
    int M = 0;
    int N = 0;
    int K = 0;

    std::string key() const {
        return std::to_string(M) + "x" + std::to_string(N) + "x" + std::to_string(K);
    }

    bool operator==(const ProblemShape& other) const {
        return M == other.M && N == other.N && K == other.K;
    }
    bool operator!=(const ProblemShape& other) const { return !(*this == other); }
};

struct CacheEntry {
    ProblemShape shape;
    passes::Schedule best_schedule;
    double best_gflops = 0.0;
    double median_ms = 0.0;
    std::string target_gpu = "sm_75";
};

// Deterministic per-problem-shape schedule cache serialized as JSON.
class ScheduleCache {
   public:
    std::optional<CacheEntry> find(int M, int N, int K) const;
    void put(const CacheEntry& entry);
    bool empty() const { return entries_.empty(); }
    size_t size() const { return entries_.size(); }
    const std::map<std::string, CacheEntry>& entries() const { return entries_; }

    std::string serialize_json() const;
    static ScheduleCache parse_json(const std::string& json_text);

    void save_file(const std::string& path) const;
    static ScheduleCache load_file(const std::string& path);

   private:
    std::map<std::string, CacheEntry> entries_;
};

}  // namespace mkc::autotune
