#pragma once

#include <string>

namespace mkc::passes {

// Hardware- and algorithm-decoupled schedule specification for FP32 GEMM passes.
struct Schedule {
    int tile_m = 64;
    int tile_n = 64;
    int tile_k = 8;
    int thread_m = 4;
    int thread_n = 4;
    int unroll_k = 1;
    int vector_width = 1;

    int threads_y() const { return (thread_m > 0) ? (tile_m / thread_m) : 0; }
    int threads_x() const { return (thread_n > 0) ? (tile_n / thread_n) : 0; }
    int threads_per_block() const { return threads_x() * threads_y(); }
    int shared_mem_bytes() const {
        return (tile_m * tile_k + tile_k * tile_n) * static_cast<int>(sizeof(float));
    }

    // Deterministic compact identifier suitable for benchmark CSV schedule_id columns.
    std::string id() const;

    bool operator==(const Schedule& other) const;
    bool operator!=(const Schedule& other) const { return !(*this == other); }
};

// Parse a Schedule from a JSON object string.
// Throws std::runtime_error on syntax errors, unknown/duplicate fields, or non-integer values.
Schedule parse_schedule_json(const std::string& json_text);

// Load and parse a Schedule from a JSON file on disk.
// Throws std::runtime_error if the file cannot be opened or contains invalid JSON.
Schedule load_schedule_file(const std::string& path);

// Deterministically serialize a Schedule to pretty-printed JSON.
std::string serialize_schedule_json(const Schedule& sched);

}  // namespace mkc::passes
