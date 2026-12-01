#include "tokenizer.hpp"

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <cmath>
#include <algorithm>
#include <queue>

namespace cpuinfer {
namespace {
std::uint64_t pair_key(int left, int right) {
    return (static_cast<std::uint64_t>(left) << 32) | static_cast<std::uint32_t>(right);
}

void append(std::vector<int>& out, int token, std::size_t limit) {
    if (out.size() >= limit) {
        throw Error("context_exhausted", "prompt and reserved output exceed the requested context");
    }
    out.push_back(token);
}

bool direct_byte(unsigned b) {
    return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
}

std::string decode_byte_alphabet(std::string_view token, const std::array<int, 324>& inverse) {
    std::string result;
    for (std::size_t i = 0; i < token.size();) {
        unsigned code = static_cast<unsigned char>(token[i++]);
        if (code >= 0xc0 && code <= 0xdf && i < token.size()) {
            code = ((code & 0x1f) << 6) | (static_cast<unsigned char>(token[i++]) & 0x3f);
        }
        if (code >= inverse.size() || inverse[code] < 0) {
            throw Error("unsupported_tokenizer", "normal vocabulary token contains an unknown byte symbol");
        }
        result.push_back(static_cast<char>(inverse[code]));
    }
    return result;
}
}

struct Tokenizer::Regex {
    Regex() {
        // Qwen2/Qwen3's byte-level BPE split. Digits are separate pieces.
        constexpr PCRE2_UCHAR pattern[] =
            R"regex((?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)regex";
        int error;
        PCRE2_SIZE offset;
        code = pcre2_compile(pattern, PCRE2_ZERO_TERMINATED, PCRE2_UTF | PCRE2_UCP,
                             &error, &offset, nullptr);
        if (!code) {
            throw Error("tokenizer_init", "could not compile the Qwen pretokenizer");
        }
    }
    ~Regex() { pcre2_code_free(code); }
    pcre2_code* code{};
};

Tokenizer::Tokenizer(const Model& model) : regex_(std::make_unique<Regex>()) {
    std::array<int, 324> inverse;
    inverse.fill(-1);
    unsigned next = 256;
    for (unsigned b = 0; b < 256; ++b) {
        inverse[direct_byte(b) ? b : next++] = b;
    }

    byte_tokens_.fill(-1);
    pieces_.resize(model.tokens.size());
    std::unordered_map<std::string_view, int> ids;
    ids.reserve(pieces_.size());
    for (std::size_t token = 0; token < pieces_.size(); ++token) {
        if (model.token_types[token] != 1) {
            continue;
        }
        const auto text = model.tokens[token];
        if (!ids.emplace(text, token).second) {
            throw Error("unsupported_tokenizer", "duplicate ordinary vocabulary token");
        }
        auto& piece = pieces_[token];
        piece = decode_byte_alphabet(text, inverse);
        if (piece.size() == 1) {
            byte_tokens_[static_cast<unsigned char>(piece[0])] = token;
        }
    }
    for (int token : byte_tokens_) {
        if (token < 0) {
            throw Error("unsupported_tokenizer", "vocabulary lacks a byte token");
        }
    }

    merges_.reserve(model.merges.size());
    std::string combined;
    for (std::size_t rank = 0; rank < model.merges.size(); ++rank) {
        const auto merge = model.merges[rank];
        const auto split = merge.find(' ');
        if (split == merge.npos) {
            throw Error("unsupported_tokenizer", "invalid BPE merge entry");
        }
        const auto left_text = merge.substr(0, split);
        const auto right_text = merge.substr(split + 1);
        const auto left = ids.find(left_text);
        const auto right = ids.find(right_text);
        combined.assign(left_text);
        combined.append(right_text);
        const auto merged = ids.find(combined);
        if (left == ids.end() || right == ids.end() || merged == ids.end() ||
            !merges_.emplace(pair_key(left->second, right->second),
                             Merge{static_cast<unsigned>(rank), merged->second}).second) {
            throw Error("unsupported_tokenizer", "BPE merge does not match the supported vocabulary");
        }
    }
}

Tokenizer::~Tokenizer() = default;

std::vector<int> Tokenizer::encode(std::string_view input, std::size_t limit) const {
    if (input.empty() || input.size() > 65536) {
        throw Error("invalid_prompt", "supply a nonempty UTF-8 prompt of at most 64 KiB");
    }
    std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)> match(
        pcre2_match_data_create_from_pattern(regex_->code, nullptr), pcre2_match_data_free);
    if (!match) {
        throw std::bad_alloc();
    }
    std::vector<int> tokens;
    tokens.reserve(std::min(input.size(), limit));
    for (std::size_t start = 0; start < input.size();) {
        const auto result = pcre2_match(regex_->code, reinterpret_cast<PCRE2_SPTR>(input.data()),
                                        input.size(), start, PCRE2_ANCHORED |
                                        (start ? PCRE2_NO_UTF_CHECK : 0), match.get(), nullptr);
        if (result < 1) {
            throw Error("invalid_prompt", "cannot tokenize prompt; provide valid UTF-8");
        }
        const auto* bounds = pcre2_get_ovector_pointer(match.get());
        encode_part(input.substr(start, bounds[1] - start), tokens, limit);
        start = bounds[1];
    }
    return tokens;
}

void Tokenizer::encode_part(std::string_view input, std::vector<int>& out, std::size_t limit) const {
    if (input.size() == 1) {
        append(out, byte_tokens_[static_cast<unsigned char>(input[0])], limit);
        return;
    }
    struct Node { int token, prev, next; unsigned version{}; };
    struct Candidate {
        unsigned rank;
        int left, right, merged;
        unsigned left_version, right_version;
        bool operator<(const Candidate& other) const {
            return rank != other.rank ? rank > other.rank : left > other.left;
        }
    };
    std::vector<Node> nodes;
    nodes.reserve(input.size());
    for (unsigned char byte : input) {
        const int i = static_cast<int>(nodes.size());
        nodes.push_back({byte_tokens_[byte], i - 1, i + 1});
    }
    nodes.back().next = -1;
    std::priority_queue<Candidate> candidates;
    const auto offer = [&](int left) {
        if (left < 0 || nodes[left].next < 0) {
            return;
        }
        const auto right = nodes[left].next;
        const auto merge = merges_.find(pair_key(nodes[left].token, nodes[right].token));
        if (merge != merges_.end()) {
            candidates.push({merge->second.rank, left, right, merge->second.token,
                             nodes[left].version, nodes[right].version});
        }
    };
    for (std::size_t i = 0; i + 1 < nodes.size(); ++i) {
        offer(static_cast<int>(i));
    }
    while (!candidates.empty()) {
        const auto best = candidates.top();
        candidates.pop();
        auto& left = nodes[best.left];
        auto& right = nodes[best.right];
        if (left.version != best.left_version || right.version != best.right_version ||
            left.next != best.right) {
            continue;
        }
        left.token = best.merged;
        left.next = right.next;
        ++left.version;
        ++right.version;
        if (left.next >= 0) {
            nodes[left.next].prev = best.left;
        }
        offer(left.prev);
        offer(best.left);
    }
    for (int i = 0; i >= 0; i = nodes[i].next) {
        append(out, nodes[i].token, limit);
    }
}

int greedy(std::span<const float> logits) {
    int token = -1;
    float best{};
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) {
            throw Error("invalid_logits", "model produced a nonfinite logit");
        }
        if (token < 0 || logits[i] > best) {
            best = logits[i];
            token = static_cast<int>(i);
        }
    }
    if (token < 0) {
        throw Error("invalid_logits", "cannot sample an empty logit vector");
    }
    return token;
}
}
