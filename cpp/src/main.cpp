/**
 * System integration demo: main thread could capture camera frames,
 * push to pipeline; inference runs in worker thread (simulate NPU/GPU).
 */
#include "inference_pipeline.hpp"
#include "preprocess.hpp"
#include <iostream>
#include <chrono>

// Dummy accelerator for demo (no real TensorRT/NPU); replace with real backend
class DummyAccelerator : public emb_ai::IAccelerator {
public:
    int runInference(const float* input_buffer, std::size_t buffer_size) override {
        (void)input_buffer;
        (void)buffer_size;
        // Simulate inference delay
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        return 0;
    }
};

int main() {
    DummyAccelerator accelerator;
    emb_ai::InferencePipeline pipeline(accelerator);

    pipeline.setCallback([](const cv::Mat&, int result) {
        std::cout << "Frame processed on AI accelerator, result=" << result << std::endl;
    });

    pipeline.start();

    // Simulate main loop: push a few test frames (in real app: capture from camera)
    cv::Mat frame = cv::Mat(480, 640, CV_8UC3);
    for (int i = 0; i < 3; ++i) {
        frame.setTo(cv::Scalar(i * 50, 100, 150));
        pipeline.pushFrame(frame);
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(500));
    pipeline.stop();
    std::cout << "Done." << std::endl;
    return 0;
}
