#pragma once

#include "system.hpp"

#include <array>
#include <filesystem>
#include <vector>

namespace cpuinfer {

namespace qwen {
inline constexpr std::size_t layers = 28;
inline constexpr std::size_t width = 1024;
inline constexpr std::size_t feed_forward = 3072;
inline constexpr std::size_t heads = 16;
inline constexpr std::size_t kv_heads = 8;
inline constexpr std::size_t head_dim = 128;
inline constexpr std::size_t query_width = heads * head_dim;
inline constexpr std::size_t kv_width = kv_heads * head_dim;
inline constexpr std::size_t vocabulary = 151936;
inline constexpr std::size_t max_context = 40960;
inline constexpr float norm_epsilon = 1.0e-6f;
inline constexpr float rope_base = 1.0e6f;
inline constexpr int end_of_text = 151643;
inline constexpr int end_of_message = 151645;
// End-of-generation IDs for this exact artifact, including the FIM separators.
inline constexpr std::array stop_tokens{128247, end_of_text, end_of_message, 151662, 151663, 151664};
inline constexpr auto revision = "23749fefcc72300e3a2ad315e1317431b06b590a";
}

class Mapping {
public:
    explicit Mapping(const std::filesystem::path& path);
    ~Mapping();
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;

    std::span<const std::byte> bytes() const { return {data_, size_}; }
    std::string cache_state() const;

private:
    const std::byte* data_{};
    std::size_t size_{};
};

enum class DType : std::uint32_t { f32 = 0, q8_0 = 8 };

struct Tensor {
    std::size_t columns{};
    std::size_t rows{};
    DType type{};
    std::span<const std::byte> data;

    [[nodiscard]] const std::byte* row(std::size_t index) const {
        return data.data() + index * (data.size() / rows);
    }
};

struct Layer {
    Tensor attention_norm, q, k, v, q_norm, k_norm, attention_output;
    Tensor feed_forward_norm, gate, up, down;
};

struct Model {
    explicit Model(const std::filesystem::path& path);

    Mapping mapping;
    Tensor embedding, output_norm;
    std::array<Layer, qwen::layers> layers;
    std::vector<std::string_view> tokens, merges;
    std::vector<std::int32_t> token_types;
    std::string cache_state_before_load;
    std::string hash;
    double validation_ms{}, hash_ms{};
};

}
