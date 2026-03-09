#include <gtest/gtest.h>
#include "preprocess.hpp"
#include <opencv2/opencv.hpp>
#include <cmath>
#include <cstring>

namespace {

TEST(PreprocessTest, BufferSize) {
    EXPECT_EQ(emb_ai::preprocess_buffer_size(), 224u * 224u * 3u);
}

TEST(PreprocessTest, OutputShapeAndNormalization) {
    cv::Mat frame(480, 640, CV_8UC3);
    frame.setTo(cv::Scalar(0, 0, 0));  // black

    const std::size_t buf_size = emb_ai::preprocess_buffer_size();
    std::unique_ptr<float[]> buf(new float[buf_size]);
    std::memset(buf.get(), 0, buf_size * sizeof(float));

    emb_ai::preprocess(frame, buf.get());

    // After resize to 224x224, convert to float /255 -> 0, then normalize: (0 - mean) / std
    // So we expect negative values for first channel around -0.485/0.229
    float first_pixel_r = buf.get()[0];
    float first_pixel_g = buf.get()[224 * 224];
    float first_pixel_b = buf.get()[224 * 224 * 2];
    EXPECT_NEAR(first_pixel_r, (0.f - 0.485f) / 0.229f, 0.01f);
    EXPECT_NEAR(first_pixel_g, (0.f - 0.456f) / 0.224f, 0.01f);
    EXPECT_NEAR(first_pixel_b, (0.f - 0.406f) / 0.225f, 0.01f);
}

TEST(PreprocessTest, NonEmptyOutput) {
    cv::Mat frame(100, 100, CV_8UC3);
    frame.setTo(cv::Scalar(128, 128, 128));
    const std::size_t buf_size = emb_ai::preprocess_buffer_size();
    std::unique_ptr<float[]> buf(new float[buf_size]);
    emb_ai::preprocess(frame, buf.get());
    // At least one value should differ from zero after normalization
    bool has_non_zero = false;
    for (std::size_t i = 0; i < buf_size && !has_non_zero; ++i)
        has_non_zero = (std::fabs(buf.get()[i]) > 1e-6f);
    EXPECT_TRUE(has_non_zero);
}

}  // namespace
