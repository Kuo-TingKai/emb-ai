#ifndef EMB_AI_INFERENCE_PIPELINE_HPP
#define EMB_AI_INFERENCE_PIPELINE_HPP

#include <thread>
#include <queue>
#include <mutex>
#include <condition_variable>
#include <opencv2/opencv.hpp>
#include <atomic>
#include <functional>
#include <memory>

namespace emb_ai {

// Frame + optional metadata for inference queue
struct FrameJob {
    cv::Mat frame;
    // Add timestamp, camera id, etc. if needed
};

// Abstract interface for accelerator (NPU/GPU/TensorRT); can be mocked in tests
class IAccelerator {
public:
    virtual ~IAccelerator() = default;
    // Run inference on preprocessed buffer; return 0 on success
    virtual int runInference(const float* input_buffer, std::size_t buffer_size) = 0;
};

// Pipeline: producer pushes frames, worker thread runs preprocessing + inference
class InferencePipeline {
public:
    using InferenceCallback = std::function<void(const cv::Mat& frame, int result)>;

    explicit InferencePipeline(IAccelerator& accelerator);
    ~InferencePipeline();

    void start();
    void stop();
    void pushFrame(cv::Mat frame);
    void setCallback(InferenceCallback cb) { callback_ = std::move(cb); }

private:
    void workerThread();

    IAccelerator& accelerator_;
    std::queue<FrameJob> queue_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::atomic<bool> running_{false};
    std::unique_ptr<std::thread> worker_;
    InferenceCallback callback_;
};

}  // namespace emb_ai

#endif
