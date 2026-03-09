#include <gtest/gtest.h>
#include "simple_conv.hpp"
#include <vector>
#include <cmath>

TEST(SimpleConvTest, ElementWise) {
    std::vector<float> a = {1.f, 2.f, 3.f};
    std::vector<float> b = {2.f, 3.f, 4.f};
    std::vector<float> out(3);
    emb_ai::simple_conv(a.data(), b.data(), out.data(), 3);
    EXPECT_FLOAT_EQ(out[0], 2.f);
    EXPECT_FLOAT_EQ(out[1], 6.f);
    EXPECT_FLOAT_EQ(out[2], 12.f);
}

TEST(SimpleConvTest, BoxFilter1D) {
    std::vector<float> in = {1.f, 2.f, 3.f, 4.f, 5.f};
    std::vector<float> out(5);
    emb_ai::box_filter_1d(in.data(), out.data(), 5, 3);
    // kernel_size=3: at index 0: (1)/1=1, at 1: (1+2+3)/3=2, at 2: (1+2+3+...)/3 etc
    EXPECT_NEAR(out[0], 1.f, 1e-5f);
    EXPECT_NEAR(out[1], 2.f, 1e-5f);
    EXPECT_NEAR(out[2], 3.f, 1e-5f);
}

TEST(SimpleConvTest, BoxFilterEmptyKernel) {
    std::vector<float> in = {1.f, 2.f}, out(2);
    emb_ai::box_filter_1d(in.data(), out.data(), 2, 0);
    // Should not crash; output may be unchanged
}
