#include "preprocess.hpp"
#include "inference_pipeline.hpp"
#include <iostream>

namespace emb_ai {

InferencePipeline::InferencePipeline(IAccelerator& accelerator)
    : accelerator_(accelerator) {}

InferencePipeline::~InferencePipeline() {
    stop();
}

void InferencePipeline::start() {
    if (running_.exchange(true)) return;
    worker_ = std::make_unique<std::thread>(&InferencePipeline::workerThread, this);
}

void InferencePipeline::stop() {
    if (!running_.exchange(false)) return;
    cv_.notify_all();
    if (worker_ && worker_->joinable()) worker_->join();
}

void InferencePipeline::pushFrame(cv::Mat frame) {
    if (!running_.load()) return;
    {
        std::lock_guard<std::mutex> lock(mtx_);
        queue_.push(FrameJob{frame.clone()});
    }
    cv_.notify_one();
}

void InferencePipeline::workerThread() {
    const std::size_t buf_size = preprocess_buffer_size();
    std::unique_ptr<float[]> input_buffer(new float[buf_size]);

    while (running_.load()) {
        FrameJob job;
        {
            std::unique_lock<std::mutex> lock(mtx_);
            cv_.wait(lock, [this] { return !queue_.empty() || !running_.load(); });
            if (!running_.load() && queue_.empty()) break;
            if (queue_.empty()) continue;
            job = std::move(queue_.front());
            queue_.pop();
        }

        preprocess(job.frame, input_buffer.get());
        int ret = accelerator_.runInference(input_buffer.get(), buf_size);
        if (callback_) callback_(job.frame, ret);
        // Optional: std::cout << "Inference processing... result=" << ret << std::endl;
    }
}

}  // namespace emb_ai
