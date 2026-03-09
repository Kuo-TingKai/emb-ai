/**
 * 3. Embedded system implementation - Algorithm porting
 * Simple convolution-style element-wise op (concept only; real conv has 2D kernel).
 */
#include "simple_conv.hpp"
#include <vector>
#include <cstddef>
#include <cmath>

namespace emb_ai {

// Element-wise multiply (simplified "conv" concept for algorithm porting demo)
void simple_conv(const float* input, const float* filter, float* output, std::size_t size) {
    for (std::size_t i = 0; i < size; ++i) {
        output[i] = input[i] * filter[i];
    }
}

// Optional: 1D box filter (moving average) - common in embedded signal processing
void box_filter_1d(const float* input, float* output, std::size_t len, std::size_t kernel_size) {
    if (kernel_size == 0 || kernel_size > len) return;
    const std::size_t half = kernel_size / 2;
    for (std::size_t i = 0; i < len; ++i) {
        float sum = 0;
        std::size_t count = 0;
        for (std::size_t k = (i >= half ? i - half : 0); k <= i + half && k < len; ++k) {
            sum += input[k];
            ++count;
        }
        output[i] = count ? (sum / static_cast<float>(count)) : input[i];
    }
}

}  // namespace emb_ai
