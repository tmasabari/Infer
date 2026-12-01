// Standalone acceptance fixture. Built against a separately pinned llama.cpp checkout.
#include "llama.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <fstream>
#include <iostream>
#include <memory>
#include <string_view>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 6) {
        std::cerr << "usage: reference MODEL PROMPT N LOGITS THREADS\n";
        return 2;
    }
    const auto number = [](std::string_view text) {
        int n = 0;
        const auto end = text.data() + text.size();
        const auto parsed = std::from_chars(text.data(), end, n);
        return parsed.ec == std::errc{} && parsed.ptr == end ? n : 0;
    };
    const auto count = number(argv[3]);
    const auto threads = number(argv[5]);
    if (count < 1 || threads < 1) {
        return 2;
    }
    llama_log_set([](ggml_log_level level, const char* message, void*) {
        if (level >= GGML_LOG_LEVEL_WARN) {
            std::cerr << message;
        }
    }, nullptr);
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], model_params), llama_model_free);
    if (!model) {
        return 2;
    }
    const auto* vocab = llama_model_get_vocab(model.get());
    auto params = llama_context_default_params();
    params.n_ctx = 512;
    params.n_batch = params.n_ubatch = 1;
    params.n_threads = params.n_threads_batch = threads;
    params.type_k = params.type_v = GGML_TYPE_F32;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> context(
        llama_init_from_model(model.get(), params), llama_free);
    if (!context) {
        return 2;
    }
    const std::string_view prompt = argv[2];
    std::vector<llama_token> tokens(prompt.size());
    const auto length = llama_tokenize(vocab, prompt.data(), prompt.size(), tokens.data(),
                                       tokens.size(), false, false);
    if (length <= 0 || length + count > 512) {
        return 2;
    }
    tokens.resize(length);
    std::ofstream out(argv[4], std::ios::binary);
    if (!out) {
        return 2;
    }
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(context.get()), llama_batch_ext_free);
    if (!batch) {
        return 2;
    }
    const auto decode = [&](llama_token token, llama_pos position, bool logits) {
        llama_batch_ext_clear(batch.get());
        return llama_batch_ext_add_token(batch.get(), 0, token) == 0 &&
               llama_batch_ext_set_pos(batch.get(), 0, &position) &&
               llama_batch_ext_set_output_logits(batch.get(), 0, logits) &&
               llama_process(context.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
    };
    std::cout << "{\"prompt\":[";
    for (int i = 0; i < length; ++i) {
        std::cout << (i ? "," : "") << tokens[i];
        if (!decode(tokens[i], i, i + 1 == length)) {
            return 2;
        }
    }
    std::cout << "],\"eog_ids\":[";
    int eog = 0;
    const auto vocab_size = llama_vocab_n_tokens(vocab);
    for (int token = 0; token < vocab_size; ++token) {
        if (llama_vocab_is_eog(vocab, token)) {
            std::cout << (eog++ ? "," : "") << token;
        }
    }
    std::cout << "],\"greedy\":[";
    for (int i = 0; i < count; ++i) {
        const float* logits = llama_get_logits_ith(context.get(), 0);
        if (!logits) {
            return 2;
        }
        out.write(reinterpret_cast<const char*>(logits), vocab_size * sizeof(float));
        const auto token = static_cast<llama_token>(std::max_element(logits, logits + vocab_size) - logits);
        std::cout << (i ? "," : "") << token;
        if (llama_vocab_is_eog(vocab, token)) {
            break;
        }
        if (i + 1 < count && !decode(token, length + i, true)) {
            return 2;
        }
    }
    std::cout << "]}\n";
    out.close();
    return out ? 0 : 2;
}
