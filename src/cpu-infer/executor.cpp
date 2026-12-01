#include "executor.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace cpuinfer {

Workers::Workers(std::size_t threads) : thread_count_(threads) {
    if (threads < 1 || threads > 16) {
        throw Error("invalid_config", "threads must be between 1 and 16");
    }
    workers_.reserve(threads - 1);
    try {
        for (std::size_t i = 1; i < threads; ++i) {
            workers_.emplace_back([this, i] { worker(i); });
        }
    } catch (...) {
        shutdown();
        throw;
    }
}

Workers::~Workers() { shutdown(); }

void Workers::shutdown() {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    ready_.notify_all();
    for (auto& thread : workers_) {
        thread.join();
    }
}

void Workers::partition(std::size_t index) const {
    work_(context_, count_ * index / thread_count_, count_ * (index + 1) / thread_count_);
}

void Workers::worker(std::size_t index) {
    std::size_t local_generation = 0;
    std::unique_lock lock(mutex_);
    while (true) {
        ready_.wait(lock, [&] { return stopping_ || local_generation != generation_; });
        if (stopping_) {
            return;
        }
        local_generation = generation_;
        lock.unlock();
        partition(index);
        lock.lock();
        if (--pending_ == 0) {
            done_.notify_one();
        }
    }
}

void Workers::execute(std::size_t count, const void* context, Work work) {
    if (workers_.empty() || count < thread_count_) {
        work(context, 0, count);
        return;
    }
    {
        std::lock_guard lock(mutex_);
        count_ = count;
        context_ = context;
        work_ = work;
        pending_ = workers_.size();
        ++generation_;
    }
    ready_.notify_all();
    partition(0);
    std::unique_lock lock(mutex_);
    done_.wait(lock, [&] { return pending_ == 0; });
    context_ = nullptr;
}

using namespace qwen;

std::size_t Executor::kv_bytes(std::size_t context) {
    return checked_mul(context, qwen::layers * 2 * kv_width * sizeof(float));
}

std::size_t Executor::state_bytes(std::size_t context) {
    return checked_add(checked_add(sizeof(Executor), kv_bytes(context)),
                       checked_mul(context, heads * sizeof(float)));
}

Executor::Executor(const Model& model, Kernels kernels, std::size_t context, std::size_t threads)
    : model_(model), kernels_(kernels), capacity_(context), kv_(kv_bytes(context) / sizeof(float)),
      scores_(checked_mul(heads, context)), workers_(threads) {
    for (std::size_t i = 0; i < frequency_.size(); ++i) {
        frequency_[i] = std::pow(rope_base, -2.0f * static_cast<float>(i) / head_dim);
    }
}

void Executor::project(const float* input, std::span<const Projection> projections) {
    std::size_t total = 0;
    for (const auto& projection : projections) {
        total += projection.weights.rows;
    }
    workers_.run(total, [&](std::size_t begin, std::size_t end) {
        std::size_t base = 0;
        for (const auto& [weights, output] : projections) {
            const auto limit = base + weights.rows;
            if (begin < limit && end > base) {
                for (std::size_t i = std::max(begin, base) - base; i < std::min(end, limit) - base; ++i) {
                    output[i] = kernels_.q8_dot(weights.row(i), input, weights.columns);
                }
            }
            base = limit;
        }
    });
}

float* Executor::cache(std::size_t layer, std::size_t kind) {
    return kv_.data() + (layer * 2 + kind) * capacity_ * kv_width;
}

void Executor::rotate(float* input, std::size_t count) {
    for (std::size_t head = 0; head < count; ++head) {
        rope_neox(input + head * head_dim, cosines_.data(), sines_.data(), head_dim / 2);
    }
}

void Executor::attention(const float* keys, const float* values) {
    const float factor = 1.0f / std::sqrt(static_cast<float>(head_dim));
    workers_.run(heads, [&](std::size_t begin, std::size_t end) {
        for (std::size_t head = begin; head < end; ++head) {
            const float* q = query_.data() + head * head_dim;
            const auto kv_offset = (head / (heads / kv_heads)) * head_dim;
            float* scores = scores_.data() + head * capacity_;
            float maximum = -INFINITY;
            for (std::size_t pos = 0; pos <= position_; ++pos) {
                scores[pos] = factor * kernels_.float_dot(q, keys + pos * kv_width + kv_offset, head_dim);
                maximum = std::max(maximum, scores[pos]);
            }
            double sum = 0;
            for (std::size_t pos = 0; pos <= position_; ++pos) {
                scores[pos] = std::exp(scores[pos] - maximum);
                sum += scores[pos];
            }
            const float scale = 1.0f / static_cast<float>(sum);
            float* out = attended_.data() + head * head_dim;
            std::fill_n(out, head_dim, 0.0f);
            for (std::size_t pos = 0; pos <= position_; ++pos) {
                const float* value = values + pos * kv_width + kv_offset;
                const float probability = scores[pos] * scale;
                for (std::size_t i = 0; i < head_dim; ++i) {
                    out[i] += probability * value[i];
                }
            }
        }
    });
}

std::span<const float> Executor::forward(int token, bool need_logits) {
    if (token < 0 || static_cast<std::size_t>(token) >= vocabulary) {
        throw Error("invalid_token", "token is outside the model vocabulary");
    }
    if (position_ >= capacity_) {
        throw Error("context_exhausted", "KV cache capacity exhausted");
    }
    for (std::size_t i = 0; i < frequency_.size(); ++i) {
        const float angle = static_cast<float>(position_) * frequency_[i];
        cosines_[i] = std::cos(angle);
        sines_[i] = std::sin(angle);
    }
    unpack_q8(model_.embedding.row(token), hidden_);
    for (std::size_t index = 0; index < model_.layers.size(); ++index) {
        const auto& layer = model_.layers[index];
        rms_norm(normalized_.data(), hidden_.data(), layer.attention_norm, norm_epsilon);
        const Projection qkv[] = {{layer.q, query_.data()}, {layer.k, key_.data()}, {layer.v, value_.data()}};
        project(normalized_.data(), qkv);
        for (std::size_t head = 0; head < heads; ++head) {
            auto* q = query_.data() + head * head_dim;
            rms_norm(q, q, layer.q_norm, norm_epsilon);
        }
        for (std::size_t head = 0; head < kv_heads; ++head) {
            auto* k = key_.data() + head * head_dim;
            rms_norm(k, k, layer.k_norm, norm_epsilon);
        }
        rotate(query_.data(), heads);
        rotate(key_.data(), kv_heads);
        auto* keys = cache(index, 0);
        auto* values = cache(index, 1);
        std::ranges::copy(key_, keys + position_ * kv_width);
        std::ranges::copy(value_, values + position_ * kv_width);
        attention(keys, values);
        const Projection attention_output[] = {{layer.attention_output, residual_.data()}};
        project(attended_.data(), attention_output);
        for (std::size_t i = 0; i < width; ++i) {
            hidden_[i] += residual_[i];
        }
        rms_norm(normalized_.data(), hidden_.data(), layer.feed_forward_norm, norm_epsilon);
        const Projection gate_up[] = {{layer.gate, gate_.data()}, {layer.up, up_.data()}};
        project(normalized_.data(), gate_up);
        for (std::size_t i = 0; i < feed_forward; ++i) {
            gate_[i] = (gate_[i] / (1.0f + std::exp(-gate_[i]))) * up_[i];
        }
        const Projection down[] = {{layer.down, residual_.data()}};
        project(gate_.data(), down);
        for (std::size_t i = 0; i < width; ++i) {
            hidden_[i] += residual_[i];
        }
    }
    ++position_;
    if (!need_logits) {
        return {};
    }
    rms_norm(normalized_.data(), hidden_.data(), model_.output_norm, norm_epsilon);
    const Projection head[] = {{model_.embedding, logits_.data()}};
    project(normalized_.data(), head);
    return logits_;
}
}
