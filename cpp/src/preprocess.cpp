#include "preprocess.hpp"
#include <cmath>

namespace emb_ai {

constexpr float MEAN[] = {0.485f, 0.456f, 0.406f};
constexpr float STD[] = {0.229f, 0.224f, 0.225f};

std::size_t preprocess_buffer_size() {
    return static_cast<std::size_t>(CHANNELS * INPUT_H * INPUT_W);
}

void preprocess(const cv::Mat& frame, float* input_buffer) {
    cv::Mat resized;
    cv::Mat floated;
    // 1. Resize to model input size
    cv::resize(frame, resized, cv::Size(INPUT_W, INPUT_H));
    // 2. Convert to float and scale [0,255] -> [0,1]
    resized.convertTo(floated, CV_32FC3, 1.0 / 255.0);

    const int channel_size = INPUT_H * INPUT_W;
    const float* data = reinterpret_cast<const float*>(floated.data);

    // 3. HWC -> CHW and normalize (match Python: Normalize(mean, std))
    for (int c = 0; c < CHANNELS; ++c) {
        for (int i = 0; i < channel_size; ++i) {
            float v = data[i * CHANNELS + c];
            input_buffer[c * channel_size + i] = (v - MEAN[c]) / STD[c];
        }
    }
}

}  // namespace emb_ai
