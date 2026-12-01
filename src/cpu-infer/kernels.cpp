#include "kernels.hpp"

#include <bit>
#include <cmath>
#include <cpuid.h>
#include <cstring>
#include <immintrin.h>

namespace cpuinfer {
namespace {
constexpr std::size_t q8_block = 34;

std::uint16_t half_bits(const std::byte* block) {
    std::uint16_t bits;
    std::memcpy(&bits, block, sizeof(bits));
    return bits;
}

float half_scale(const std::byte* block) {
    const std::uint32_t bits = half_bits(block);
    const auto sign = (bits & 0x8000U) << 16;
    const auto exponent = (bits >> 10) & 31U;
    const auto mantissa = bits & 1023U;
    if (exponent == 0) {
        const float subnormal = std::ldexp(static_cast<float>(mantissa), -24);
        return std::bit_cast<float>(std::bit_cast<std::uint32_t>(subnormal) | sign);
    }
    const auto widened = exponent == 31 ? 255U : exponent + 112U;
    return std::bit_cast<float>(sign | (widened << 23) | (mantissa << 13));
}

float dot_q8_scalar(const std::byte* weight, const float* input, std::size_t length) {
    float total = 0;
    for (std::size_t j = 0; j < length; j += 32, weight += q8_block) {
        const auto* qs = reinterpret_cast<const signed char*>(weight + 2);
        float sum = 0;
        for (std::size_t i = 0; i < 32; ++i) {
            sum += qs[i] * input[j + i];
        }
        total += half_scale(weight) * sum;
    }
    return total;
}

float dot_float_scalar(const float* left, const float* right, std::size_t length) {
    float total = 0;
    for (std::size_t i = 0; i < length; ++i) {
        total += left[i] * right[i];
    }
    return total;
}

__attribute__((target("avx2")))
__m256 widen_avx2(const std::byte* bytes) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
        reinterpret_cast<const __m128i*>(bytes))));
}

__attribute__((target("avx512f,avx512bw")))
__m512 widen_avx512(const std::byte* bytes) {
    return _mm512_maskz_cvtepi32_ps(0xffff, _mm512_maskz_cvtepi8_epi32(0xffff,
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(bytes))));
}

__attribute__((target("avx2,fma,f16c")))
float dot_q8_avx2(const std::byte* weight, const float* input, std::size_t length) {
    auto acc = _mm256_setzero_ps();
    auto acc2 = acc;
    for (std::size_t j = 0; j < length; j += 32, weight += q8_block) {
        const auto scale = _mm256_set1_ps(_cvtsh_ss(half_bits(weight)));
        const auto* qs = weight + 2;
        auto first = _mm256_mul_ps(widen_avx2(qs), _mm256_loadu_ps(input + j));
        first = _mm256_fmadd_ps(widen_avx2(qs + 8), _mm256_loadu_ps(input + j + 8), first);
        auto second = _mm256_mul_ps(widen_avx2(qs + 16), _mm256_loadu_ps(input + j + 16));
        second = _mm256_fmadd_ps(widen_avx2(qs + 24), _mm256_loadu_ps(input + j + 24), second);
        acc = _mm256_fmadd_ps(scale, first, acc);
        acc2 = _mm256_fmadd_ps(scale, second, acc2);
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, _mm256_add_ps(acc, acc2));
    float sum = 0;
    for (float lane : lanes) {
        sum += lane;
    }
    return sum;
}

__attribute__((target("avx512f,avx512bw,fma,f16c")))
float dot_q8_avx512(const std::byte* weight, const float* input, std::size_t length) {
    auto acc = _mm512_setzero_ps();
    for (std::size_t j = 0; j < length; j += 32, weight += q8_block) {
        const auto scale = _mm512_set1_ps(_cvtsh_ss(half_bits(weight)));
        const auto* qs = weight + 2;
        const auto first = _mm512_mul_ps(widen_avx512(qs), _mm512_loadu_ps(input + j));
        const auto product = _mm512_fmadd_ps(widen_avx512(qs + 16), _mm512_loadu_ps(input + j + 16), first);
        acc = _mm512_fmadd_ps(scale, product, acc);
    }
    alignas(64) float lanes[16];
    _mm512_store_ps(lanes, acc);
    float sum = 0;
    for (float lane : lanes) {
        sum += lane;
    }
    return sum;
}

__attribute__((target("avx2,fma")))
float dot_float_avx2(const float* left, const float* right, std::size_t length) {
    auto acc = _mm256_setzero_ps();
    std::size_t i = 0;
    for (; length - i >= 8; i += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(left + i), _mm256_loadu_ps(right + i), acc);
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, acc);
    float total = dot_float_scalar(left + i, right + i, length - i);
    for (float lane : lanes) {
        total += lane;
    }
    return total;
}

__attribute__((target("avx512f,fma")))
float dot_float_avx512(const float* left, const float* right, std::size_t length) {
    auto acc = _mm512_setzero_ps();
    std::size_t i = 0;
    for (; length - i >= 16; i += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(left + i), _mm512_loadu_ps(right + i), acc);
    }
    alignas(64) float lanes[16];
    _mm512_store_ps(lanes, acc);
    float total = dot_float_scalar(left + i, right + i, length - i);
    for (float lane : lanes) {
        total += lane;
    }
    return total;
}
}

CpuFeatures cpu_features() {
    __builtin_cpu_init();
    const bool avx512f = __builtin_cpu_supports("avx512f");
    unsigned eax{}, ebx{}, ecx{}, edx{};
    __get_cpuid(1, &eax, &ebx, &ecx, &edx);
    const bool f16c = (ecx & bit_F16C) != 0 && __builtin_cpu_supports("avx");
    eax = ebx = ecx = edx = 0;
    __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx);
    const bool vnni = avx512f && (ecx & (1U << 11));
    const bool fp16 = avx512f && (edx & (1U << 23));
    const unsigned max_subleaf = eax;
    eax = ebx = ecx = edx = 0;
    if (max_subleaf >= 1) {
        __get_cpuid_count(7, 1, &eax, &ebx, &ecx, &edx);
    }
    return {
        static_cast<bool>(__builtin_cpu_supports("avx2")), avx512f,
        static_cast<bool>(__builtin_cpu_supports("avx512bw")),
        static_cast<bool>(__builtin_cpu_supports("fma")), f16c, vnni,
        avx512f && (eax & (1U << 5)), fp16
    };
}

std::string features_json(CpuFeatures f) {
    const auto boolean = [](bool v) -> std::string { return v ? "true" : "false"; };
    return "{\"avx2\":" + boolean(f.avx2) + ",\"avx512f\":" + boolean(f.avx512f) +
           ",\"avx512bw\":" + boolean(f.avx512bw) + ",\"fma\":" + boolean(f.fma) +
           ",\"f16c\":" + boolean(f.f16c) + ",\"avx512_vnni\":" + boolean(f.vnni) +
           ",\"avx512_bf16\":" + boolean(f.bf16) + ",\"avx512_fp16\":" + boolean(f.fp16) + "}";
}

Kernels select_kernels(Isa mode, CpuFeatures f) {
    if ((mode == Isa::automatic || mode == Isa::avx512) && f.avx512f && f.avx512bw && f.fma && f.f16c) {
        return {dot_q8_avx512, dot_float_avx512, "native-avx512", "AVX-512F/BW, FMA and F16C available"};
    }
    if ((mode == Isa::automatic || mode == Isa::avx2) && f.avx2 && f.fma && f.f16c) {
        return {dot_q8_avx2, dot_float_avx2, "native-avx2", "AVX2, FMA and F16C available"};
    }
    if (mode == Isa::avx2 || mode == Isa::avx512) {
        throw Error("unsupported_isa", "requested SIMD kernel is unavailable on this CPU/OS; use auto or scalar");
    }
    return {dot_q8_scalar, dot_float_scalar, "native-scalar",
            mode == Isa::scalar ? "explicitly requested" : "SIMD prerequisites unavailable"};
}

void unpack_q8(const std::byte* source, std::span<float> output) {
    for (std::size_t j = 0; j < output.size(); j += 32, source += q8_block) {
        const auto* qs = reinterpret_cast<const signed char*>(source + 2);
        const float scale = half_scale(source);
        for (std::size_t i = 0; i < 32; ++i) {
            output[j + i] = qs[i] * scale;
        }
    }
}

void rms_norm(float* output, const float* input, const Tensor& weight, float epsilon) {
    double sum = 0;
    for (std::size_t i = 0; i < weight.columns; ++i) {
        sum += input[i] * input[i];
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(sum / weight.columns) + epsilon);
    for (std::size_t i = 0; i < weight.columns; ++i) {
        float factor;
        std::memcpy(&factor, weight.data.data() + i * sizeof(factor), sizeof(factor));
        output[i] = (input[i] * scale) * factor;
    }
}

void rope_neox(float* values, const float* cosines, const float* sines, std::size_t half) {
    for (std::size_t i = 0; i < half; ++i) {
        const float a = values[i];
        const float b = values[i + half];
        values[i] = a * cosines[i] - b * sines[i];
        values[i + half] = a * sines[i] + b * cosines[i];
    }
}
}
