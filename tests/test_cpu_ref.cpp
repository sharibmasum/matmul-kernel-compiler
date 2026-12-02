#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "bench/cpu_ref.hpp"

using namespace mkc::bench;

TEST(CpuRefTest, IdentityMultiplication) {
    const int N = 16;
    std::vector<float> A(N * N, 0.0f), I(N * N, 0.0f), C(N * N, 0.0f);
    for (int i = 0; i < N; ++i) {
        I[i * N + i] = 1.0f;
        for (int j = 0; j < N; ++j) {
            A[i * N + j] = static_cast<float>(i * N + j) * 0.25f;
        }
    }

    cpu_matmul_ref(N, N, N, A.data(), I.data(), C.data());
    ValidationResult res = validate_outputs(C.data(), A.data(), C.size());
    EXPECT_TRUE(res.ok);
    EXPECT_DOUBLE_EQ(res.max_abs_error, 0.0);
}

TEST(CpuRefTest, RectangularMatmul) {
    // 2x3 * 3x2
    const std::vector<float> A = {1, 2, 3, 4, 5, 6};
    const std::vector<float> B = {7, 8, 9, 10, 11, 12};
    const std::vector<float> expected = {58, 64, 139, 154};
    std::vector<float> C(4, 0.0f);

    cpu_matmul_ref(2, 2, 3, A.data(), B.data(), C.data());
    ValidationResult res = validate_outputs(C.data(), expected.data(), C.size());
    EXPECT_TRUE(res.ok);
    EXPECT_NEAR(res.max_abs_error, 0.0, 1e-6);
}

TEST(CpuRefTest, ValidationRejectsOutOfToleranceAndNaN) {
    const std::vector<float> ref = {1.0f, 100.0f, -5.0f};
    const std::vector<float> ok_got = {1.0005f, 100.05f, -5.002f};
    const std::vector<float> bad_got = {1.0f, 100.2f, -5.0f};
    const std::vector<float> nan_got = {1.0f, NAN, -5.0f};

    ValidationResult ok_res = validate_outputs(ok_got.data(), ref.data(), ref.size());
    EXPECT_TRUE(ok_res.ok);
    EXPECT_GT(ok_res.max_abs_error, 0.0);

    ValidationResult bad_res = validate_outputs(bad_got.data(), ref.data(), ref.size());
    EXPECT_FALSE(bad_res.ok);
    EXPECT_EQ(bad_res.first_bad_index, 1u);

    ValidationResult nan_res = validate_outputs(nan_got.data(), ref.data(), ref.size());
    EXPECT_FALSE(nan_res.ok);
    EXPECT_EQ(nan_res.first_bad_index, 1u);
}
