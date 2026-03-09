#ifndef EMB_AI_PREPROCESS_HPP
#define EMB_AI_PREPROCESS_HPP

#include <opencv2/opencv.hpp>
#include <cstddef>

namespace emb_ai {

// ImageNet normalization (must match Python: mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
constexpr int INPUT_H = 224;
constexpr int INPUT_W = 224;
constexpr int CHANNELS = 3;

// Preprocess frame: resize, normalize, HWC -> CHW into pre-allocated buffer.
// input_buffer must have size at least CHANNELS * INPUT_H * INPUT_W * sizeof(float).
void preprocess(const cv::Mat& frame, float* input_buffer);

// Optional: allocate buffer with unique_ptr (avoids manual delete / memory leak)
std::size_t preprocess_buffer_size();

}  // namespace emb_ai

#endif
