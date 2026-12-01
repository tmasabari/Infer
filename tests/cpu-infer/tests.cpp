#include "executor.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <new>
#include <random>

using namespace cpuinfer;

namespace {
std::atomic<bool> track_allocations{};
std::atomic<unsigned> allocations{};

void* allocate(std::size_t bytes, std::size_t alignment) {
    if (track_allocations.load(std::memory_order_relaxed)) {
        ++allocations;
    }
    void* pointer;
    if (posix_memalign(&pointer, alignment, bytes ? bytes : 1) != 0) {
        throw std::bad_alloc{};
    }
    return pointer;
}
}

void* operator new(std::size_t bytes) { return allocate(bytes, alignof(std::max_align_t)); }
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void* operator new(std::size_t bytes, std::align_val_t align) {
    return allocate(bytes, static_cast<std::size_t>(align));
}
void* operator new[](std::size_t bytes, std::align_val_t align) { return ::operator new(bytes, align); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }

namespace {
void check(bool success, const char* message) {
    if (!success) {
        throw std::runtime_error(message);
    }
}

template<typename Function> void rejects(const char* code, Function function) {
    try {
        function();
    } catch (const Error& e) {
        check(std::string_view(e.code) == code, "unexpected diagnostic");
        return;
    }
    throw std::runtime_error("expected diagnostic");
}

void test_operators() {
    const std::array<float, 4> weights = {1.0f, 0.5f, 2.0f, -1.0f};
    const Tensor view{4, 1, DType::f32, std::as_bytes(std::span{weights})};
    std::array<float, 4> input = {1, -2, 3, 4};
    rms_norm(input.data(), input.data(), view, 0.01f);
    const auto norm = std::sqrt(7.51f);
    for (std::size_t i = 0; i < input.size(); ++i) {
        const float expected[] = {1, -1, 6, -4};
        check(std::abs(input[i] - expected[i] / norm) < 1e-6f, "RMSNorm");
    }
    float values[] = {1, 2, 3, 4};
    const float cos[] = {0, 1}, sin[] = {1, 0};
    rope_neox(values, cos, sin, 2);
    check(values[0] == -3 && values[1] == 2 && values[2] == 1 && values[3] == 4, "NeoX RoPE layout");
    check(greedy(std::array{0.0f, 2.0f, 2.0f}) == 1, "greedy tie policy");
    rejects("invalid_logits", [] { greedy(std::array{std::numeric_limits<float>::infinity()}); });
    rejects("invalid_logits", [] { greedy({}); });
}

void test_kernels() {
    const auto scalar = select_kernels(Isa::scalar, {});
    check(select_kernels(Isa::automatic, {}).q8_dot == scalar.q8_dot, "automatic fallback");
    rejects("unsupported_isa", [] { select_kernels(Isa::avx512, {}); });
    rejects("unsupported_isa", [] { select_kernels(Isa::avx2, {}); });

    std::minstd_rand random(879);
    const auto features = cpu_features();
    std::vector<Kernels> kernels{scalar};
    if (features.avx2 && features.fma && features.f16c) {
        kernels.push_back(select_kernels(Isa::avx2, features));
    }
    if (features.avx512f && features.avx512bw && features.fma && features.f16c) {
        kernels.push_back(select_kernels(Isa::avx512, features));
    }
    for (const std::size_t blocks : {1, 2, 3, 32, 96}) {
        std::vector<std::byte> backing(blocks * 34 + 1);
        auto* bytes = backing.data() + 1; // deliberately unaligned
        std::vector<float> input(blocks * 32 + 1), decoded(blocks * 32);
        double exact = 0;
        for (std::size_t offset = 0; offset < blocks; ++offset) {
            constexpr std::uint16_t half[] = {0x0000, 0x3400, 0xbc00, 0x0001, 0x3c00};
            constexpr float scale[] = {0, 0.25f, -1, 1.0f / (1 << 24), 1};
            const auto variant = (blocks + offset) % 5;
            std::memcpy(bytes + offset * 34, &half[variant], 2);
            for (std::size_t j = 0; j < 32; ++j) {
                const auto index = offset * 32 + j;
                const auto q = static_cast<int>(random() % 256) - 128;
                bytes[offset * 34 + 2 + j] = static_cast<std::byte>(static_cast<unsigned char>(q));
                input[index + 1] = (static_cast<int>(random() % 1024) - 512) / 128.0f;
                exact += q * scale[variant] * input[index + 1];
            }
        }
        unpack_q8(bytes, decoded);
        for (const auto kernel : kernels) {
            const auto q = kernel.q8_dot(bytes, input.data() + 1, decoded.size());
            check(std::abs(q - exact) < 0.015 + 2e-5 * std::abs(exact), "Q8_0 dot");
            for (const auto count : {1U, 7U, 8U, 15U, 16U, 17U, 31U, 32U}) {
                const auto actual = kernel.float_dot(decoded.data(), input.data() + 1, count);
                const auto expected = scalar.float_dot(decoded.data(), input.data() + 1, count);
                check(std::abs(actual - expected) < 0.002f, "F32 dot including tail");
            }
        }
    }
}

void test_workers() {
    for (const auto threads : {1, 2, 4, 8, 16}) {
        Workers workers(threads);
        for (const auto count : {1U, 16U, 113U}) {
            std::array<std::atomic<unsigned>, 113> hits{};
            for (int repeat = 0; repeat < 10; ++repeat) {
                workers.run(count, [&](std::size_t begin, std::size_t end) {
                    for (std::size_t i = begin; i < end; ++i) {
                        ++hits[i];
                    }
                });
            }
            for (std::size_t i = 0; i < hits.size(); ++i) {
                check(hits[i] == (i < count ? 10U : 0U), "worker partition");
            }
        }
    }
    check(Executor::kv_bytes(32) == 7340032, "KV budget");
    rejects("size_overflow", [] { Executor::kv_bytes(std::numeric_limits<std::size_t>::max()); });
}

void test_model(const char* path) {
    const Model model(path);
    Tokenizer tokenizer(model);
    const auto prompt = tokenizer.encode("The capital of France is", 6);
    check(prompt == std::vector{785, 6722, 315, 9625, 374}, "Qwen tokenizer reference");
    check(tokenizer.piece(12095) == " Paris", "Qwen vocabulary rendering");
    rejects("context_exhausted", [&] { tokenizer.encode("The capital of France is", 4); });
    rejects("invalid_prompt", [&] { tokenizer.encode("\xff", 4); });
    const auto kernels = select_kernels(Isa::automatic, cpu_features());
    auto executor = std::make_unique<Executor>(model, kernels, prompt.size() + 1, 2);
    for (std::size_t i = 0; i < prompt.size(); ++i) {
        const auto result = executor->forward(prompt[i], i + 1 == prompt.size());
        if (i + 1 == prompt.size()) {
            check(greedy(result) == 12095, "first greedy token reference");
        }
    }
    allocations = 0;
    track_allocations = true;
    const auto result = executor->forward(12095, true);
    const auto token = greedy(result);
    track_allocations = false;
    check(allocations == 0, "steady-state executor and sampler performed a C++ heap allocation");
    check(token == 13, "second greedy token reference");
    rejects("context_exhausted", [&] { executor->forward(13, false); });
}
}

int main(int argc, char** argv) {
    try {
        test_operators();
        test_kernels();
        test_workers();
        if (argc == 2) {
            test_model(argv[1]);
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
