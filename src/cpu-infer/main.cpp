#include "build_info.hpp"
#include "executor.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <openssl/opensslv.h>
#include <sstream>
#include <sys/resource.h>

namespace {
using namespace cpuinfer;
constexpr std::size_t mib = 1024 * 1024;
std::atomic<int> stop_signal{};
static_assert(std::atomic<int>::is_always_lock_free);

void cancel(int signal) { stop_signal.store(signal, std::memory_order_relaxed); }
int stopping() { return stop_signal.load(std::memory_order_relaxed); }

constexpr auto usage = R"(CPUInfer 0.1
  cpuinfer features
  cpuinfer inspect --model FILE
  cpuinfer tokenize --model FILE --prompt TEXT
  cpuinfer run --model FILE --prompt TEXT [options]
  cpuinfer benchmark --model FILE --prompt TEXT [options]

Options
  --config FILE       Read key=value defaults (then CPUINFER_* env, then CLI)
  --context N         Context capacity in tokens (default 512)
  --max-tokens N      Maximum new tokens with greedy sampling (default 32)
  --threads N         Total CPU threads including caller (default 1, max 16)
  --isa MODE          auto, scalar, avx2 or avx512 (default auto)
  --memory-mib N      Working-set budget including mapped weights (default 2048)
  --manifest FILE     Append JSONL records to FILE (run defaults to stderr)
  --logits FILE       Write F32LE logits per greedy step (run only, diagnostic)
  --warmup N          Untimed benchmark requests (default 1)
  --repeats N         Timed benchmark requests (default 3)
)";

enum class Command { features, inspect, tokenize, run, benchmark };
struct Config {
    Command command;
    std::string model, prompt, manifest, logits;
    std::size_t context, max_tokens, threads, memory, warmup, repeats;
    Isa isa;
};

struct Setting {
    std::string_view key;
    const char* environment;
};
constexpr Setting settings[] = {
    {"model", "CPUINFER_MODEL"}, {"prompt", "CPUINFER_PROMPT"},
    {"manifest", "CPUINFER_MANIFEST"}, {"logits", "CPUINFER_LOGITS"},
    {"context", "CPUINFER_CONTEXT"}, {"max-tokens", "CPUINFER_MAX_TOKENS"},
    {"threads", "CPUINFER_THREADS"}, {"memory-mib", "CPUINFER_MEMORY_MIB"},
    {"warmup", "CPUINFER_WARMUP"}, {"repeats", "CPUINFER_REPEATS"}, {"isa", "CPUINFER_ISA"},
};

bool known(std::string_view key) {
    return std::ranges::any_of(settings, [&](Setting setting) { return setting.key == key; });
}

std::string_view trim(std::string_view input) {
    const auto first = input.find_first_not_of(" \t\r");
    if (first == input.npos) {
        return {};
    }
    return input.substr(first, input.find_last_not_of(" \t\r") - first + 1);
}

using Options = std::map<std::string, std::string, std::less<>>;

void read_config(Options& options, const std::string& path) {
    std::ifstream file(path);
    if (!file) {
        throw Error("invalid_config", "cannot open configuration file");
    }
    for (std::string line; std::getline(file, line);) {
        const auto input = trim(line);
        if (input.empty() || input.starts_with('#')) {
            continue;
        }
        const auto split = input.find('=');
        const auto key = trim(input.substr(0, split));
        if (split == input.npos || !known(key)) {
            throw Error("invalid_config", "expected a documented key=value in the configuration file");
        }
        if (!options.emplace(key, trim(input.substr(split + 1))).second) {
            throw Error("invalid_config", "duplicate configuration key " + std::string(key));
        }
    }
    if (!file.eof()) {
        throw Error("invalid_config", "could not read configuration file");
    }
}

std::size_t number(const Options& options, std::string_view name, std::size_t fallback,
                   std::size_t low, std::size_t high) {
    const auto entry = options.find(name);
    if (entry == options.end()) {
        return fallback;
    }
    const auto& input = entry->second;
    std::size_t value;
    auto parsed = std::from_chars(input.data(), input.data() + input.size(), value);
    if (parsed.ec != std::errc{} || parsed.ptr != input.data() + input.size() ||
        value < low || value > high) {
        throw Error("invalid_config", std::string(name) + " must be between " +
                                     std::to_string(low) + " and " + std::to_string(high));
    }
    return value;
}

Config config(int argc, char** argv) {
    const std::map<std::string_view, Command> commands = {
        {"features", Command::features}, {"inspect", Command::inspect}, {"tokenize", Command::tokenize},
        {"run", Command::run}, {"benchmark", Command::benchmark},
    };
    const auto cmd = commands.find(argv[1]);
    if (cmd == commands.end()) {
        throw Error("invalid_config", "unknown command; use cpuinfer --help");
    }

    Options cli, options;
    for (int i = 2; i < argc; i += 2) {
        std::string_view flag = argv[i];
        if (!flag.starts_with("--") || i + 1 >= argc) {
            throw Error("invalid_config", "each option requires --name followed by a value");
        }
        flag.remove_prefix(2);
        if ((!known(flag) && flag != "config") || !cli.emplace(flag, argv[i + 1]).second) {
            throw Error("invalid_config", "unknown or duplicate command option; use cpuinfer --help");
        }
    }
    if (const auto file = cli.find("config"); file != cli.end()) {
        read_config(options, file->second);
        cli.erase(file);
    }
    for (const auto& [key, environment] : settings) {
        if (const auto* value = std::getenv(environment)) {
            options.insert_or_assign(std::string(key), value);
        }
    }
    for (const auto& [key, value] : cli) {
        options.insert_or_assign(key, value);
    }
    const auto mode = options.contains("isa") ? options.at("isa") : "auto";
    const std::map<std::string_view, Isa> modes = {
        {"auto", Isa::automatic}, {"scalar", Isa::scalar}, {"avx2", Isa::avx2}, {"avx512", Isa::avx512},
    };
    const auto isa = modes.find(mode);
    if (isa == modes.end()) {
        throw Error("invalid_config", "isa must be auto, scalar, avx2 or avx512");
    }

    const bool runs = cmd->second == Command::run || cmd->second == Command::benchmark;
    Config resolved{
        cmd->second, options["model"], options["prompt"], options["manifest"], options["logits"],
        number(options, "context", 512, 2, qwen::max_context),
        number(options, "max-tokens", 32, 1, qwen::max_context - 1),
        number(options, "threads", 1, 1, 16),
        number(options, "memory-mib", 2048, 1, 65536) * mib,
        number(options, "warmup", 1, 0, 20), number(options, "repeats", 3, 1, 100),
        isa->second
    };
    if (resolved.command != Command::features && resolved.model.empty()) {
        throw Error("invalid_config", "supply --model with the official Qwen3-0.6B Q8_0 GGUF path");
    }
    if ((runs || resolved.command == Command::tokenize) &&
        (resolved.prompt.empty() || resolved.prompt.size() > 65536)) {
        throw Error("invalid_prompt", "supply a nonempty UTF-8 prompt of at most 64 KiB");
    }
    if (runs && resolved.max_tokens >= resolved.context) {
        throw Error("invalid_config", "max-tokens must be smaller than context to leave room for the prompt");
    }
    if (!resolved.logits.empty() && resolved.command != Command::run) {
        throw Error("invalid_config", "logits are available for run only");
    }
    return resolved;
}

std::string model_json(const Model& model) {
    std::ostringstream out;
    out << "{\"artifact\":\"Qwen3-0.6B-Q8_0.gguf\",\"architecture\":\"qwen3\","
        << "\"artifact_revision\":" << quote(qwen::revision) << ",\"sha256\":" << quote(model.hash)
        << ",\"mapped_pageable_bytes\":" << model.mapping.bytes().size() << ",\"pinned_bytes\":0"
        << ",\"packed_bytes\":0,\"weights_quantization\":\"Q8_0\",\"norm_dtype\":\"F32\","
        << "\"layers\":" << qwen::layers << ",\"vocabulary\":" << qwen::vocabulary
        << ",\"model_context\":" << qwen::max_context
        << ",\"page_cache_before_load\":" << quote(model.cache_state_before_load)
        << ",\"validation_ms\":" << model.validation_ms << ",\"hash_ms\":" << model.hash_ms << "}";
    return out.str();
}

std::string build_json() {
    return "{\"version\":" + quote(build_version) + ",\"revision\":" + quote(build_revision) +
           ",\"profile\":" + quote(build_config) + ",\"compiler\":" + quote(__VERSION__) +
           ",\"flags\":" + quote(build_flags) + ",\"openssl\":" + quote(OPENSSL_VERSION_TEXT) +
           ",\"pcre2\":" + quote(PCRE2_VERSION_STRING) + "}";
}

void distinct_files(const std::string& first, const std::string& second) {
    std::error_code ignored;
    if (!first.empty() && !second.empty() &&
        (std::filesystem::equivalent(first, second, ignored) ||
         std::filesystem::absolute(first).lexically_normal() == std::filesystem::absolute(second).lexically_normal())) {
        throw Error("invalid_config", "model, logits and manifest paths must refer to different files");
    }
}

struct Result {
    const char* status = "completed";
    const char* stop = "max_tokens";
    std::size_t prefills = 0;
    std::size_t generated = 0;
    std::uint64_t token_checksum = 14695981039346656037ULL;
    double preparation_ms = 0, prefill_ms = 0, total_ms = 0, decode_ms = 0;
    double first_ms = -1, median_ms = -1, p95_ms = -1;
    std::size_t intervals = 0;
    struct rusage usage_before {}, usage_after {};
};

Result generate(const Config& cfg, const Model& model, Kernels kernels, const Tokenizer& tokenizer,
                std::span<const int> prompt, std::ofstream* logits_file, bool stream) {
    Result result;
    getrusage(RUSAGE_SELF, &result.usage_before);
    if (stopping()) {
        result.status = "cancelled";
        result.stop = "signal";
        result.usage_after = result.usage_before;
        return result;
    }
    const auto start = Clock::now();
    auto execute = std::make_unique<Executor>(model, kernels, cfg.context, cfg.threads);
    std::vector<double> intervals;
    intervals.reserve(cfg.max_tokens);
    const auto prefill_start = Clock::now();
    result.preparation_ms = milliseconds(prefill_start - start);

    std::span<const float> logits;
    for (std::size_t i = 0; i < prompt.size() && !stopping(); ++i) {
        logits = execute->forward(prompt[i], i + 1 == prompt.size());
        ++result.prefills;
    }
    result.prefill_ms = milliseconds(Clock::now() - prefill_start);
    auto previous = Clock::now();
    while (!stopping() && result.generated < cfg.max_tokens) {
        const int token = greedy(logits);
        if (logits_file) {
            logits_file->write(reinterpret_cast<const char*>(logits.data()),
                               static_cast<std::streamsize>(logits.size_bytes()));
            if (!*logits_file) {
                throw Error("output_io", "could not write logits");
            }
        }
        if (std::ranges::find(qwen::stop_tokens, token) != qwen::stop_tokens.end()) {
            result.stop = "eos";
            break;
        }
        const auto now = Clock::now();
        if (result.generated == 0) {
            result.first_ms = milliseconds(now - start);
        } else {
            intervals.push_back(milliseconds(now - previous));
        }
        previous = now;
        result.token_checksum = (result.token_checksum ^ static_cast<unsigned>(token)) * 1099511628211ULL;
        ++result.generated;
        if (stream) {
            const auto piece = tokenizer.piece(token);
            std::cout.write(piece.data(), static_cast<std::streamsize>(piece.size()));
            std::cout.flush();
            if (!std::cout) {
                throw Error("output_io", "could not stream generated text");
            }
        }
        if (!stopping() && result.generated < cfg.max_tokens) {
            logits = execute->forward(token, true);
        }
    }
    result.total_ms = milliseconds(Clock::now() - start);
    if (stopping()) {
        result.status = "cancelled";
        result.stop = "signal";
    }
    if (!intervals.empty()) {
        result.intervals = intervals.size();
        for (const auto time : intervals) {
            result.decode_ms += time;
        }
        std::ranges::sort(intervals);
        const auto mid = intervals.size() / 2;
        result.median_ms = intervals.size() % 2 ? intervals[mid] : (intervals[mid - 1] + intervals[mid]) / 2;
        result.p95_ms = intervals[(intervals.size() * 95 + 99) / 100 - 1];
    }
    getrusage(RUSAGE_SELF, &result.usage_after);
    return result;
}

void manifest(std::ostream& out, const Config& cfg, const Model& model, const Kernels& kernels,
              CpuFeatures features, const Result& r, std::size_t iteration, std::size_t prompt_tokens,
              double tokenizer_ms, double tokenization_ms, std::string_view hardware) {
    const auto metric = [](double v) { return v < 0 ? "null" : std::to_string(v); };
    out << std::setprecision(10) << "{\"schema\":1,\"status\":" << quote(r.status)
        << ",\"termination\":" << quote(r.stop) << ",\"iteration\":" << iteration
        << ",\"model\":" << model_json(model) << ",\"build\":" << build_json()
        << ",\"hardware\":" << hardware << ",\"isa\":" << features_json(features)
        << ",\"kernel\":" << quote(kernels.name) << ",\"kernel_reason\":" << quote(kernels.reason)
        << ",\"threads\":" << cfg.threads << ",\"wait_policy\":\"blocking\",\"thread_placement\":\"process-mask-inherited\""
        << ",\"context\":" << cfg.context << ",\"prompt_tokens\":" << prompt_tokens
        << ",\"prefill_tokens\":" << r.prefills << ",\"max_new_tokens\":" << cfg.max_tokens
        << ",\"generated_tokens\":" << r.generated << ",\"token_checksum\":" << quote(std::to_string(r.token_checksum))
        << ",\"kv_bytes\":" << Executor::kv_bytes(cfg.context) << ",\"kv_layout\":\"layer-kv-position-head-f32-v1\""
        << ",\"request_state_bytes\":" << Executor::state_bytes(cfg.context)
        << ",\"memory_budget_bytes\":" << cfg.memory << ",\"peak_rss_kib\":" << r.usage_after.ru_maxrss
        << ",\"page_faults_minor\":" << r.usage_after.ru_minflt - r.usage_before.ru_minflt
        << ",\"page_faults_major\":" << r.usage_after.ru_majflt - r.usage_before.ru_majflt
        << ",\"voluntary_switches\":" << r.usage_after.ru_nvcsw - r.usage_before.ru_nvcsw
        << ",\"involuntary_switches\":" << r.usage_after.ru_nivcsw - r.usage_before.ru_nivcsw
        << ",\"tokenizer\":\"qwen2-byte-bpe\",\"template\":\"raw\",\"sampler\":\"greedy-first-max\","
        << "\"tokenizer_init_ms\":" << tokenizer_ms << ",\"tokenization_ms\":" << tokenization_ms
        << ",\"request_prepare_ms\":" << r.preparation_ms << ",\"request_ms\":" << r.total_ms
        << ",\"prefill_ms\":" << r.prefill_ms
        << ",\"prefill_tok_s\":" << (r.prefills && r.prefill_ms > 0 ? metric(1000.0 * r.prefills / r.prefill_ms) : "null")
        << ",\"decode_ms\":" << r.decode_ms << ",\"decode_intervals\":" << r.intervals
        << ",\"decode_tok_s\":" << (r.intervals && r.decode_ms > 0 ? metric(1000.0 * r.intervals / r.decode_ms) : "null")
        << ",\"ttft_ms\":" << metric(r.first_ms) << ",\"itl_median_ms\":" << metric(r.median_ms)
        << ",\"itl_p95_ms\":" << metric(r.p95_ms) << ",\"warmup_requests\":"
        << (cfg.command == Command::benchmark ? cfg.warmup : 0)
        << ",\"logits_capture\":" << (cfg.logits.empty() ? "false" : "true") << "}\n";
    out.flush();
    if (!out) {
        throw Error("output_io", "could not write the run manifest");
    }
}

void check_memory(const Config& cfg, std::size_t mapped_bytes) {
    constexpr std::size_t overhead = 64 * mib;
    const auto mutable_bytes = checked_add(Executor::state_bytes(cfg.context), overhead);
    if (checked_add(mutable_bytes, mapped_bytes) > cfg.memory) {
        throw Error("memory_budget", "model and request exceed memory-mib; reduce context or raise the budget");
    }
    if (mutable_bytes > available_memory()) {
        throw Error("memory_capacity", "insufficient available host/cgroup memory for the request; reduce context");
    }
}

int run(const Config& cfg, CpuFeatures features) {
    if (cfg.command == Command::features) {
        std::cout << "{\"hardware\":" << system_json() << ",\"isa\":" << features_json(features)
                  << ",\"build\":" << build_json() << "}\n";
        return 0;
    }
    if (cfg.command == Command::inspect) {
        std::cout << model_json(Model(cfg.model)) << '\n';
        return 0;
    }
    if (cfg.command == Command::tokenize) {
        const Model model(cfg.model);
        const auto tokens = Tokenizer(model).encode(cfg.prompt, cfg.context);
        std::cout << '[';
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            std::cout << (i ? "," : "") << tokens[i];
        }
        std::cout << "]\n";
        return 0;
    }

    const auto kernels = select_kernels(cfg.isa, features);
    distinct_files(cfg.model, cfg.manifest);
    distinct_files(cfg.model, cfg.logits);
    distinct_files(cfg.manifest, cfg.logits);
    std::ofstream manifest_file;
    const bool stream = cfg.command == Command::run;
    std::ostream* output = stream ? &std::cerr : &std::cout;
    if (!cfg.manifest.empty()) {
        manifest_file.open(cfg.manifest, std::ios::app);
        if (!manifest_file) {
            throw Error("output_io", "cannot open the run manifest for append");
        }
        output = &manifest_file;
    }

    try {
        check_memory(cfg, 0);
        const Model model(cfg.model);
        check_memory(cfg, model.mapping.bytes().size());
        const auto tokenizer_start = Clock::now();
        const Tokenizer tokenizer(model);
        const auto encode_start = Clock::now();
        const auto prompt = tokenizer.encode(cfg.prompt, cfg.context - cfg.max_tokens);
        const double tokenizer_ms = milliseconds(encode_start - tokenizer_start);
        const double tokenization_ms = milliseconds(Clock::now() - encode_start);
        const auto hardware = system_json();

        std::ofstream logits_file;
        if (!cfg.logits.empty()) {
            logits_file.open(cfg.logits, std::ios::binary | std::ios::trunc);
            if (!logits_file) {
                throw Error("output_io", "cannot open logits output");
            }
        }
        if (!stream) {
            for (std::size_t i = 0; i < cfg.warmup && !stopping(); ++i) {
                generate(cfg, model, kernels, tokenizer, prompt, nullptr, false);
            }
        }
        for (std::size_t i = 1; i <= (stream ? 1 : cfg.repeats); ++i) {
            const auto result = generate(cfg, model, kernels, tokenizer, prompt,
                                         cfg.logits.empty() ? nullptr : &logits_file, stream);
            if (!cfg.logits.empty()) {
                logits_file.close();
                if (!logits_file) {
                    throw Error("output_io", "could not close logits output");
                }
            }
            manifest(*output, cfg, model, kernels, features, result, i, prompt.size(),
                     tokenizer_ms, tokenization_ms, hardware);
            if (stopping()) {
                return 128 + stopping();
            }
        }
        return 0;
    } catch (const Error& e) {
        if (*output) {
            *output << "{\"schema\":1,\"status\":\"failed\",\"error\":" << quote(e.code) << "}\n";
        }
        throw;
    }
}
}

int main(int argc, char** argv) {
    std::signal(SIGINT, cancel);
    std::signal(SIGTERM, cancel);
    std::signal(SIGPIPE, SIG_IGN);
    if (argc == 1 || std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h") {
        std::cout << usage;
        return argc == 1 ? 2 : 0;
    }
    try {
        return run(config(argc, argv), cpu_features());
    } catch (const Error& e) {
        std::cerr << "cpuinfer [" << e.code << "] " << e.what() << '\n';
        return 2;
    } catch (const std::bad_alloc&) {
        std::cerr << "cpuinfer [out_of_memory] allocation failed; reduce context or threads\n";
        return 3;
    } catch (const std::exception& e) {
        std::cerr << "cpuinfer [runtime_error] " << e.what() << '\n';
        return 3;
    }
}
