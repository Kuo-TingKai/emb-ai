#include <gtest/gtest.h>
#include "inference_pipeline.hpp"
#include "preprocess.hpp"
#include <opencv2/opencv.hpp>
#include <thread>
#include <chrono>
#include <atomic>

// Manual mock (no gmock dependency): simulates NPU/GPU accelerator for unit test
class MockAccelerator : public emb_ai::IAccelerator {
public:
    std::atomic<int> call_count{0};
    int runInference(const float* /*data*/, std::size_t /*buffer_size*/) override {
        call_count++;
        return 0;
    }
};

TEST(MockInferenceTest, PipelineCallsAccelerator) {
    MockAccelerator mock;
    emb_ai::InferencePipeline pipeline(mock);
    pipeline.start();
    cv::Mat frame(224, 224, CV_8UC3);
    frame.setTo(cv::Scalar(100, 100, 100));
    pipeline.pushFrame(frame);

    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    pipeline.stop();
    EXPECT_GE(mock.call_count.load(), 1);
}

TEST(MockInferenceTest, ProcessSuccessLogic) {
    MockAccelerator mock;
    int callback_count = 0;
    emb_ai::InferencePipeline pipeline(mock);
    pipeline.setCallback([&callback_count](const cv::Mat&, int result) {
        if (result == 0) ++callback_count;
    });
    pipeline.start();
    pipeline.pushFrame(cv::Mat(100, 100, CV_8UC3));
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    pipeline.stop();
    EXPECT_GE(callback_count, 1);
}
