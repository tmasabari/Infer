#pragma once

#include "kernels.hpp"

#include <condition_variable>
#include <mutex>
#include <thread>

namespace cpuinfer {

class Workers {
public:
    explicit Workers(std::size_t threads);
    ~Workers();
    Workers(const Workers&) = delete;
    Workers& operator=(const Workers&) = delete;

    template<class Task> void run(std::size_t count, const Task& task) {
        execute(count, &task, [](const void* context, std::size_t begin, std::size_t end) {
            (*static_cast<const Task*>(context))(begin, end);
        });
    }

private:
    using Work = void (*)(const void*, std::size_t, std::size_t);
    void execute(std::size_t count, const void* context, Work work);
    void partition(std::size_t index) const;
    void worker(std::size_t index);
    void shutdown();

    const std::size_t thread_count_;
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable ready_, done_;
    bool stopping_{};
    std::size_t generation_{}, pending_{}, count_{};
    const void* context_{};
    Work work_{};
};

class Executor {
public:
    Executor(const Model& model, Kernels kernels, std::size_t context, std::size_t threads);
    static std::size_t kv_bytes(std::size_t context);
    static std::size_t state_bytes(std::size_t context);

    // An empty result means this prompt position does not need LM-head logits.
    std::span<const float> forward(int token, bool need_logits);

private:
    struct Projection { const Tensor& weights; float* output; };
    void project(const float* input, std::span<const Projection> projections);
    void attention(const float* keys, const float* values);
    float* cache(std::size_t layer, std::size_t kind);
    void rotate(float* input, std::size_t heads);

    const Model& model_;
    Kernels kernels_;
    std::size_t capacity_, position_{};
    std::vector<float> kv_;
    std::vector<float> scores_;
    alignas(64) std::array<float, qwen::width> hidden_, normalized_, residual_;
    alignas(64) std::array<float, qwen::query_width> query_, attended_;
    alignas(64) std::array<float, qwen::kv_width> key_, value_;
    alignas(64) std::array<float, qwen::feed_forward> gate_, up_;
    alignas(64) std::array<float, qwen::vocabulary> logits_;
    std::array<float, qwen::head_dim / 2> frequency_, cosines_, sines_;
    Workers workers_;
};

}
