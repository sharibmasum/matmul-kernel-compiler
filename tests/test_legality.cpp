#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>

#include "compiler/ir/ir.hpp"
#include "compiler/passes/legality.hpp"
#include "compiler/passes/schedule.hpp"

using namespace mkc::passes;

TEST(ScheduleJsonTest, ParsesValidPrdSchedule) {
    const std::string json = R"({
      "tile_m": 128,
      "tile_n": 128,
      "tile_k": 8,
      "thread_m": 8,
      "thread_n": 8,
      "unroll_k": 8,
      "vector_width": 4
    })";

    Schedule sched = parse_schedule_json(json);
    EXPECT_EQ(sched.tile_m, 128);
    EXPECT_EQ(sched.tile_n, 128);
    EXPECT_EQ(sched.tile_k, 8);
    EXPECT_EQ(sched.thread_m, 8);
    EXPECT_EQ(sched.thread_n, 8);
    EXPECT_EQ(sched.unroll_k, 8);
    EXPECT_EQ(sched.vector_width, 4);
    EXPECT_EQ(sched.threads_y(), 16);
    EXPECT_EQ(sched.threads_x(), 16);
    EXPECT_EQ(sched.threads_per_block(), 256);
    EXPECT_EQ(sched.shared_mem_bytes(), 8192);
    EXPECT_EQ(sched.id(), "tm128_tn128_tk8_rm8_rn8_uk8_vw4");
}

TEST(ScheduleJsonTest, RoundTripSerializationIsDeterministic) {
    Schedule orig;
    orig.tile_m = 64;
    orig.tile_n = 128;
    orig.tile_k = 16;
    orig.thread_m = 4;
    orig.thread_n = 8;
    orig.unroll_k = 4;
    orig.vector_width = 4;

    std::string j1 = serialize_schedule_json(orig);
    std::string j2 = serialize_schedule_json(orig);
    EXPECT_EQ(j1, j2);

    Schedule parsed = parse_schedule_json(j1);
    EXPECT_EQ(parsed, orig);
}

TEST(ScheduleJsonTest, RejectsMalformedAndUnknownFields) {
    EXPECT_THROW(parse_schedule_json("{"), std::runtime_error);
    EXPECT_THROW(parse_schedule_json(R"({"tile_m": 64.5})"), std::runtime_error);
    EXPECT_THROW(parse_schedule_json(R"({"tile_m": "64"})"), std::runtime_error);
    EXPECT_THROW(parse_schedule_json(R"({"unknown_key": 1})"), std::runtime_error);
    EXPECT_THROW(parse_schedule_json(R"({"tile_m": 64, "tile_m": 128})"), std::runtime_error);
    EXPECT_THROW(parse_schedule_json(R"({"tile_m": 64} extra)"), std::runtime_error);
}

TEST(ScheduleJsonTest, LoadsScheduleFromFileAndRejectsMissingFile) {
    const std::string path = "test_tmp_schedule.json";
    {
        std::ofstream ofs(path);
        ofs << R"({"tile_m": 32, "tile_n": 32, "tile_k": 8, "thread_m": 2, "thread_n": 2})";
    }
    Schedule loaded = load_schedule_file(path);
    std::remove(path.c_str());

    EXPECT_EQ(loaded.tile_m, 32);
    EXPECT_EQ(loaded.tile_n, 32);
    EXPECT_EQ(loaded.tile_k, 8);
    EXPECT_EQ(loaded.thread_m, 2);
    EXPECT_EQ(loaded.thread_n, 2);
    EXPECT_EQ(loaded.unroll_k, 1);
    EXPECT_EQ(loaded.vector_width, 1);

    EXPECT_THROW(load_schedule_file("/nonexistent/path/schedule.json"), std::runtime_error);
}

TEST(LegalityCheckerTest, AcceptsValidScheduleAndKernelIR) {
    Schedule sched{128, 128, 8, 8, 8, 8, 4};
    auto kernel = mkc::ir::build_naive_matmul_ir(1024, 1024, 1024);

    LegalityResult res = check_schedule_legality(sched, kernel);
    EXPECT_TRUE(res.ok);
    EXPECT_TRUE(res.errors.empty());
}

TEST(LegalityCheckerTest, RejectsNonPositiveValues) {
    Schedule sched{0, -64, 0, -4, 0, 0, 1};
    LegalityResult res = check_schedule_legality(sched);
    EXPECT_FALSE(res.ok);
    EXPECT_GE(res.errors.size(), 6u);
}

TEST(LegalityCheckerTest, RejectsNonDivisibleTileByThread) {
    Schedule sched{64, 64, 8, 6, 5, 1, 1};
    LegalityResult res = check_schedule_legality(sched);
    EXPECT_FALSE(res.ok);
    ASSERT_EQ(res.errors.size(), 2u);
    EXPECT_NE(res.errors[0].find("tile_m"), std::string::npos);
    EXPECT_NE(res.errors[1].find("tile_n"), std::string::npos);
}

TEST(LegalityCheckerTest, RejectsInvalidUnrollFactor) {
    Schedule too_big{64, 64, 8, 4, 4, 16, 1};
    LegalityResult r1 = check_schedule_legality(too_big);
    EXPECT_FALSE(r1.ok);
    EXPECT_NE(r1.errors[0].find("unroll_k"), std::string::npos);

    Schedule non_div{64, 64, 8, 4, 4, 3, 1};
    LegalityResult r2 = check_schedule_legality(non_div);
    EXPECT_FALSE(r2.ok);
    EXPECT_NE(r2.errors[0].find("unroll_k"), std::string::npos);
}

TEST(LegalityCheckerTest, RejectsExcessiveThreadsPerBlock) {
    // 64/1 * 64/1 = 4096 threads > 1024
    Schedule sched{64, 64, 8, 1, 1, 1, 1};
    LegalityResult res = check_schedule_legality(sched);
    EXPECT_FALSE(res.ok);
    ASSERT_FALSE(res.errors.empty());
    EXPECT_NE(res.errors[0].find("threads per block"), std::string::npos);
}

TEST(LegalityCheckerTest, RejectsExcessiveSharedMemory) {
    // (256*64 + 64*256) * 4 = 131072 bytes > 49152 bytes
    Schedule sched{256, 256, 64, 16, 16, 1, 1};
    LegalityResult res = check_schedule_legality(sched);
    EXPECT_FALSE(res.ok);
    ASSERT_FALSE(res.errors.empty());
    EXPECT_NE(res.errors[0].find("shared memory"), std::string::npos);
}

TEST(LegalityCheckerTest, RejectsInvalidVectorWidthAndMisalignment) {
    Schedule bad_vw{64, 64, 8, 4, 4, 1, 2};
    LegalityResult r1 = check_schedule_legality(bad_vw);
    EXPECT_FALSE(r1.ok);
    EXPECT_NE(r1.errors[0].find("vector_width"), std::string::npos);

    Schedule unaligned{64, 62, 6, 4, 2, 1, 4};
    LegalityResult r2 = check_schedule_legality(unaligned);
    EXPECT_FALSE(r2.ok);
    EXPECT_GE(r2.errors.size(), 2u);
}

TEST(LegalityCheckerTest, RejectsNonDivisibleProblemDimensions) {
    Schedule sched{64, 64, 8, 4, 4, 1, 1};
    LegalityResult res = check_schedule_legality(sched, 100, 128, 30);
    EXPECT_FALSE(res.ok);
    ASSERT_EQ(res.errors.size(), 2u);
    EXPECT_NE(res.errors[0].find("problem M"), std::string::npos);
    EXPECT_NE(res.errors[1].find("problem K"), std::string::npos);
}
