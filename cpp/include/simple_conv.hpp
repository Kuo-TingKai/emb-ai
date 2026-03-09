#ifndef EMB_AI_SIMPLE_CONV_HPP
#define EMB_AI_SIMPLE_CONV_HPP

#include <cstddef>

namespace emb_ai {

void simple_conv(const float* input, const float* filter, float* output, std::size_t size);
void box_filter_1d(const float* input, float* output, std::size_t len, std::size_t kernel_size);

}  // namespace emb_ai

#endif
