#pragma once

#include "gguf.hpp"

namespace cpuinfer {

enum class Isa { automatic, scalar, avx2, avx512 };

struct CpuFeatures {
    bool avx2, avx512f, avx512bw, fma, f16c, vnni, bf16, fp16;
};

CpuFeatures cpu_features();
std::string features_json(CpuFeatures features);

using Q8Dot = float (*)(const std::byte*, const float*, std::size_t);
using FloatDot = float (*)(const float*, const float*, std::size_t);

struct Kernels {
    Q8Dot q8_dot;
    FloatDot float_dot;
    const char* name;
    const char* reason;
};

Kernels select_kernels(Isa mode, CpuFeatures features);
void unpack_q8(const std::byte* source, std::span<float> output);
void rms_norm(float* output, const float* input, const Tensor& weight, float epsilon);
void rope_neox(float* values, const float* cosines, const float* sines, std::size_t half);

}
