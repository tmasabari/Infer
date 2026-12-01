#pragma once

#include "gguf.hpp"

#include <memory>
#include <unordered_map>

namespace cpuinfer {

class Tokenizer {
public:
    explicit Tokenizer(const Model& model);
    ~Tokenizer();

    std::vector<int> encode(std::string_view input, std::size_t limit) const;
    std::string_view piece(int token) const { return pieces_.at(token); }

private:
    struct Regex;
    struct Merge { unsigned rank; int token; };
    void encode_part(std::string_view input, std::vector<int>& out, std::size_t limit) const;

    std::unique_ptr<Regex> regex_;
    std::vector<std::string> pieces_;
    std::array<int, 256> byte_tokens_{};
    std::unordered_map<std::uint64_t, Merge> merges_;
};

int greedy(std::span<const float> logits);

}
