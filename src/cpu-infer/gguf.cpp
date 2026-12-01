#include "gguf.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <variant>

namespace cpuinfer {
namespace {
constexpr std::size_t mib = 1024 * 1024;
constexpr std::size_t artifact_bytes = 639446688;
constexpr std::string_view artifact_hash =
    "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031";
constexpr std::size_t tensor_count = 2 + qwen::layers * 11;
constexpr std::size_t merge_count = 151387;
static_assert(std::endian::native == std::endian::little);

enum class ValueType : std::uint32_t {
    u8, i8, u16, i16, u32, i32, f32, boolean, text, array, u64, i64, f64
};

class Reader {
public:
    explicit Reader(std::span<const std::byte> bytes)
        : bytes_(bytes.first(std::min(bytes.size(), 32 * mib))) {}

    std::span<const std::byte> read(std::size_t count) {
        if (count > bytes_.size() - pos_) {
            throw Error("invalid_gguf", "truncated GGUF header or oversized metadata/tensor directory");
        }
        auto result = bytes_.subspan(pos_, count);
        pos_ += count;
        return result;
    }

    template <typename T> T number() {
        T result;
        std::memcpy(&result, read(sizeof(T)).data(), sizeof(T));
        return result;
    }

    std::string_view string() {
        const auto size = number<std::uint64_t>();
        if (size > mib) {
            throw Error("invalid_gguf", "GGUF string exceeds the 1 MiB metadata limit");
        }
        return {reinterpret_cast<const char*>(read(size).data()), size};
    }

    std::size_t position() const { return pos_; }

private:
    std::span<const std::byte> bytes_;
    std::size_t pos_{};
};

using Metadata = std::variant<std::monostate, std::uint32_t, float, bool, std::string_view,
                              std::vector<std::string_view>, std::vector<std::int32_t>>;
using MetadataMap = std::unordered_map<std::string_view, Metadata>;

Metadata value(Reader& reader, ValueType type, std::string_view key) {
    switch (type) {
    case ValueType::text: return reader.string();
    case ValueType::u32: return reader.number<std::uint32_t>();
    case ValueType::f32: return reader.number<float>();
    case ValueType::boolean: {
        const auto bit = reader.number<std::uint8_t>();
        if (bit > 1) {
            throw Error("invalid_gguf", "invalid GGUF boolean");
        }
        return bit == 1;
    }
    case ValueType::u8: case ValueType::i8: reader.read(1); return {};
    case ValueType::u16: case ValueType::i16: reader.read(2); return {};
    case ValueType::i32: reader.read(4); return {};
    case ValueType::u64: case ValueType::i64: case ValueType::f64: reader.read(8); return {};
    case ValueType::array: {
        const auto element = reader.number<ValueType>();
        const auto count = reader.number<std::uint64_t>();
        if (element == ValueType::array || element > ValueType::f64) {
            throw Error("invalid_gguf", "unsupported GGUF array element type");
        }
        if (count > qwen::vocabulary) {
            throw Error("invalid_gguf", "GGUF metadata array exceeds the MVP limit");
        }
        const bool is_tokens = key == "tokenizer.ggml.tokens";
        if ((is_tokens || key == "tokenizer.ggml.merges") && element == ValueType::text) {
            const auto expected = is_tokens ? qwen::vocabulary : merge_count;
            if (count != expected) {
                throw Error("unsupported_model", "unexpected count in " + std::string(key));
            }
            std::vector<std::string_view> strings;
            strings.reserve(count);
            for (std::size_t i = 0; i < count; ++i) {
                strings.push_back(reader.string());
            }
            return strings;
        }
        if (key == "tokenizer.ggml.token_type" && element == ValueType::i32) {
            if (count != qwen::vocabulary) {
                throw Error("unsupported_model", "unexpected tokenizer token-type count");
            }
            std::vector<std::int32_t> types(count);
            for (auto& token_type : types) {
                token_type = reader.number<std::int32_t>();
            }
            return types;
        }
        for (std::size_t i = 0; i < count; ++i) {
            value(reader, element, {});
        }
        return {};
    }
    }
    throw Error("invalid_gguf", "unknown GGUF metadata value type");
}

template <class T> T& get(MetadataMap& metadata, std::string_view key) {
    auto entry = metadata.find(key);
    auto* found = entry == metadata.end() ? nullptr : std::get_if<T>(&entry->second);
    if (!found) {
        throw Error("unsupported_model", "missing or invalid GGUF metadata: " + std::string(key));
    }
    return *found;
}

template <class T> void require(MetadataMap& metadata, std::string_view key, T expected) {
    if (get<T>(metadata, key) != expected) {
        throw Error("unsupported_model", "unexpected " + std::string(key) +
                                         "; use the official Qwen3-0.6B Q8_0 GGUF");
    }
}

struct Descriptor {
    std::string_view name;
    std::size_t dimensions, columns, rows;
    DType type;
    std::size_t offset, size;
};

Descriptor read_descriptor(Reader& reader) {
    Descriptor d{};
    d.name = reader.string();
    d.dimensions = reader.number<std::uint32_t>();
    if (d.name.empty() || d.dimensions < 1 || d.dimensions > 2) {
        throw Error("invalid_gguf", "invalid GGUF tensor name or rank");
    }
    d.columns = reader.number<std::uint64_t>();
    d.rows = d.dimensions == 2 ? reader.number<std::uint64_t>() : 1;
    d.type = reader.number<DType>();
    d.offset = reader.number<std::uint64_t>();
    if (d.columns == 0 || d.rows == 0) {
        throw Error("invalid_gguf", "zero tensor dimension: " + std::string(d.name));
    }
    if (d.type == DType::q8_0) {
        if (d.columns % 32 != 0) {
            throw Error("invalid_gguf", "Q8_0 row is not a multiple of 32: " + std::string(d.name));
        }
        d.size = checked_mul(checked_mul(d.columns / 32, 34), d.rows);
    } else if (d.type == DType::f32) {
        d.size = checked_mul(checked_mul(d.columns, sizeof(float)), d.rows);
    } else {
        throw Error("unsupported_quantization", "only F32 and Q8_0 are supported; tensor: " +
                                                std::string(d.name));
    }
    return d;
}
}

Mapping::Mapping(const std::filesystem::path& path) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd < 0) {
        throw Error("model_io", "cannot open " + path.string() + ": " + std::strerror(errno));
    }
    struct stat info {};
    if (fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) ||
        info.st_size <= 0 || static_cast<std::uint64_t>(info.st_size) > 1024 * mib) {
        close(fd);
        throw Error("model_io", "model must be a nonempty regular file of at most 1 GiB");
    }
    size_ = static_cast<std::size_t>(info.st_size);
    void* address = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    const int failure = errno;
    close(fd);
    if (address == MAP_FAILED) {
        throw Error("model_io", std::string("cannot map model: ") + std::strerror(failure));
    }
    data_ = static_cast<const std::byte*>(address);
}

Mapping::~Mapping() { munmap(const_cast<std::byte*>(data_), size_); }

std::string Mapping::cache_state() const {
    const auto page = static_cast<std::size_t>(getpagesize());
    std::vector<unsigned char> residency((size_ + page - 1) / page);
    if (mincore(const_cast<std::byte*>(data_), size_, residency.data()) != 0) {
        return "unknown";
    }
    const auto resident = std::count_if(residency.begin(), residency.end(),
                                       [](unsigned char b) { return (b & 1) != 0; });
    if (resident == 0) {
        return "cold";
    }
    return static_cast<std::size_t>(resident) == residency.size() ? "warm" : "partial";
}

Model::Model(const std::filesystem::path& path) : mapping(path) {
    cache_state_before_load = mapping.cache_state();
    const auto start = Clock::now();
    Reader reader(mapping.bytes());
    const auto magic = reader.read(4);
    if (std::memcmp(magic.data(), "GGUF", 4) != 0 || reader.number<std::uint32_t>() != 3) {
        throw Error("invalid_gguf", "expected a little-endian GGUF v3 file");
    }
    const auto tensors = reader.number<std::uint64_t>();
    const auto items = reader.number<std::uint64_t>();
    if (items > 256) {
        throw Error("invalid_gguf", "too many GGUF metadata keys for the MVP");
    }
    MetadataMap metadata;
    for (std::size_t i = 0; i < items; ++i) {
        const auto key = reader.string();
        const auto type = reader.number<ValueType>();
        if (key.empty() || !metadata.emplace(key, value(reader, type, key)).second) {
            throw Error("invalid_gguf", "empty or duplicate GGUF metadata key: " + std::string(key));
        }
    }
    using namespace qwen;
    require(metadata, "general.architecture", std::string_view{"qwen3"});
    require(metadata, "general.type", std::string_view{"model"});
    require(metadata, "general.file_type", 7U);
    require(metadata, "general.quantization_version", 2U);
    require(metadata, "qwen3.block_count", static_cast<std::uint32_t>(qwen::layers));
    require(metadata, "qwen3.embedding_length", static_cast<std::uint32_t>(width));
    require(metadata, "qwen3.feed_forward_length", static_cast<std::uint32_t>(feed_forward));
    require(metadata, "qwen3.context_length", static_cast<std::uint32_t>(max_context));
    require(metadata, "qwen3.attention.head_count", static_cast<std::uint32_t>(heads));
    require(metadata, "qwen3.attention.head_count_kv", static_cast<std::uint32_t>(kv_heads));
    require(metadata, "qwen3.attention.key_length", static_cast<std::uint32_t>(head_dim));
    require(metadata, "qwen3.attention.value_length", static_cast<std::uint32_t>(head_dim));
    require(metadata, "qwen3.attention.layer_norm_rms_epsilon", norm_epsilon);
    require(metadata, "qwen3.rope.freq_base", rope_base);
    require(metadata, "tokenizer.ggml.model", std::string_view{"gpt2"});
    require(metadata, "tokenizer.ggml.pre", std::string_view{"qwen2"});
    require(metadata, "tokenizer.ggml.add_bos_token", false);
    require(metadata, "tokenizer.ggml.eos_token_id", static_cast<std::uint32_t>(end_of_message));
    require(metadata, "tokenizer.ggml.bos_token_id", static_cast<std::uint32_t>(end_of_text));
    tokens = std::move(get<decltype(tokens)>(metadata, "tokenizer.ggml.tokens"));
    merges = std::move(get<decltype(merges)>(metadata, "tokenizer.ggml.merges"));
    token_types = std::move(get<decltype(token_types)>(metadata, "tokenizer.ggml.token_type"));

    if (tensors != tensor_count) {
        throw Error("unsupported_model", "expected exactly 310 tensors with a tied embedding/output head");
    }
    if (metadata.contains("general.alignment")) {
        require(metadata, "general.alignment", 32U);
    }
    std::vector<Descriptor> directory;
    directory.reserve(tensors);
    for (std::size_t i = 0; i < tensors; ++i) {
        directory.push_back(read_descriptor(reader));
    }
    const auto data_offset = (reader.position() + 31) & ~std::size_t{31};
    if (data_offset > mapping.bytes().size()) {
        throw Error("invalid_gguf", "GGUF tensor data is missing");
    }
    const auto data = mapping.bytes().subspan(data_offset);
    std::ranges::sort(directory, {}, &Descriptor::offset);
    std::size_t previous_end = 0;
    std::unordered_map<std::string_view, Descriptor> indexes;
    for (const auto& d : directory) {
        if (!indexes.emplace(d.name, d).second) {
            throw Error("invalid_gguf", "duplicate tensor: " + std::string(d.name));
        }
        if (d.offset % 32 != 0 || d.offset < previous_end || d.offset > data.size() ||
            d.size > data.size() - d.offset) {
            throw Error("invalid_gguf", "unaligned, overlapping or out-of-range tensor: " +
                                        std::string(d.name));
        }
        previous_end = d.offset + d.size;
    }
    const auto tensor = [&](const std::string& name, std::size_t columns, std::size_t rows) {
        const auto entry = indexes.find(name);
        if (entry == indexes.end()) {
            throw Error("unsupported_model", "missing tensor: " + name);
        }
        const auto& d = entry->second;
        const auto type = rows == 1 ? DType::f32 : DType::q8_0;
        if (d.dimensions != (rows == 1 ? 1U : 2U) || d.columns != columns ||
            d.rows != rows || d.type != type) {
            throw Error("unsupported_model", "unexpected tensor shape or type: " + name);
        }
        return Tensor{columns, rows, d.type, data.subspan(d.offset, d.size)};
    };
    embedding = tensor("token_embd.weight", width, vocabulary);
    output_norm = tensor("output_norm.weight", width, 1);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto prefix = "blk." + std::to_string(i) + ".";
        layers[i] = {
            tensor(prefix + "attn_norm.weight", width, 1),
            tensor(prefix + "attn_q.weight", width, query_width),
            tensor(prefix + "attn_k.weight", width, kv_width),
            tensor(prefix + "attn_v.weight", width, kv_width),
            tensor(prefix + "attn_q_norm.weight", head_dim, 1),
            tensor(prefix + "attn_k_norm.weight", head_dim, 1),
            tensor(prefix + "attn_output.weight", query_width, width),
            tensor(prefix + "ffn_norm.weight", width, 1),
            tensor(prefix + "ffn_gate.weight", width, feed_forward),
            tensor(prefix + "ffn_up.weight", width, feed_forward),
            tensor(prefix + "ffn_down.weight", feed_forward, width),
        };
    }
    validation_ms = milliseconds(Clock::now() - start);
    const auto start_hash = Clock::now();
    if (mapping.bytes().size() != artifact_bytes || (hash = sha256(mapping.bytes())) != artifact_hash) {
        throw Error("unsupported_artifact", "GGUF bytes differ from the pinned official artifact; "
                                            "check the model URL and SHA-256 in the CPUInfer README");
    }
    hash_ms = milliseconds(Clock::now() - start_hash);
}
}
