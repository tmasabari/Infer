# CPUInfer backend research

**Status:** Research synthesis; upstream revisions and exact APIs must be pinned before implementation.

## 1. Summary

The preferred design is not a direct clone of one engine. It combines the smallest useful execution model with specialized kernels and optional vendor operator libraries.

| Project | What to study | Reuse strategy | Main caution |
|---|---|---|---|
| [llm.asm](https://github.com/alesha-pro/llm.asm) | Minimal transformer, memory, KV and threading | Design reference; selectively port concepts | Narrow model/ISA coverage; benchmark claims are platform-specific |
| [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) | Quantized kernels, packing, AVX-512, GEMV/GEMM | Kernel and layout reference; compare source revisions | Large evolving codebase and format-specific assumptions |
| [openset-llm](https://github.com/opensetlabs/openset-llm) | Specialized low-bit kernels, MTP, prompt reuse | Concepts and model-specific kernels where compatible | Specialized model/quantization; published speedups are not general |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | GGUF, model semantics, correctness baseline | Compatibility/reference runtime | Broad runtime is larger than CPUInfer's desired minimal core |
| [AMD ZenDNN](https://github.com/amd/ZenDNN) | LowOHA direct operators, dispatch, grouped GEMM, SDPA, GDN | Optional backend and API design reference | Validate exact Ryzen 9700X support, dependencies and operation coverage |
| [AOCL-DLP](https://github.com/amd/aocl-dlp) | Low-precision GEMM, packing, fused operations | Optional GEMM backend | Verify exact API, supported format and build/runtime requirements |
| [AOCL-BLAS](https://github.com/amd/AOCL-LibBLAS) | Dense GEMM and BLAS kernels | Optional dense math backend | Generic BLAS may not win for quantized single-token GEMV |
| [BitNet.cpp](https://github.com/microsoft/BitNet) | Ternary arithmetic and specialized SIMD | Separate quantization research | Not a drop-in backend for ordinary GGUF Q4/Q6 |

## 2. llm.asm — simplicity reference

Repository: https://github.com/alesha-pro/llm.asm

Study:

- smallest complete inference execution path;
- explicit tensor and memory ownership;
- direct KV-cache management;
- simple tokenizer and sampling boundaries;
- SIMD microkernels;
- persistent workers and synchronization.

Extract the architecture and useful kernel patterns, not necessarily the assembly implementation. The published results use different CPUs and model configurations; reproduce all comparisons on the target Ryzen before drawing conclusions.

## 3. ik_llama.cpp — quantized CPU kernel reference

Repository: https://github.com/ikawrakow/ik_llama.cpp

Study:

- CPU-specific quantized dot products;
- IQ and other quantization-format implementations;
- packed/interleaved weight layouts;
- repacking and preparation costs;
- AVX-512 feature guards and dispatch;
- GEMV versus GEMM selection;
- fused operators and MoE execution;
- speculative decoding integrations where present.

For each candidate kernel, record the exact source file, commit SHA, compile flags, supported quantization IDs, shape constraints and numerical behavior. Do not assume that a compile-time AVX-512 macro set proves the running CPU or VM exposes those features.

## 4. openset-llm — specialized execution concepts

Repository: https://github.com/opensetlabs/openset-llm

Study:

- low-bit/ternary weight representations and corresponding kernels;
- fused attention or other fused operator paths;
- MTP/speculative verification;
- prompt-prefix reuse and state continuation;
- model-specific execution shortcuts.

Its reported benchmark improvements are tied to its model, quantization, CPU and workload. Treat them as a hypothesis generator. MTP and prefix reuse are later features; they should not obscure the initial dense decode baseline.

## 5. ZenDNN / LowOHA — AMD operator architecture

Repository: https://github.com/amd/ZenDNN

Research questions:

1. Which LowOHA APIs are public and stable in the selected release?
2. What are the exact pointer, descriptor, stride, workspace and lifetime contracts?
3. Which operations build and run on Ryzen 7 9700X under Ubuntu 26.04?
4. Which paths dispatch to AVX-512 and which use other implementations?
5. What is the per-call and initialization overhead?
6. Can contexts, packed weights and primitive plans be reused across tokens?
7. Are grouped GEMM, SDPA and Gated DeltaNet available for the chosen release and CPU?
8. What threading runtime does it use, and how does it interact with CPUInfer's worker pool?

Potentially valuable operators:

- direct matrix multiplication;
- grouped matrix multiplication for MoE;
- SDPA;
- normalization and softmax;
- tensor reorder;
- Gated DeltaNet and recurrent-state operations, if exposed and validated.

ZenDNN's library capability and the subset integrated by llama.cpp are not necessarily the same. Inspect both the library release and the exact llama.cpp backend revision before deciding what can be reused.

## 6. AOCL-DLP and AOCL-BLAS

Repositories:

- https://github.com/amd/aocl-dlp
- https://github.com/amd/AOCL-LibBLAS

Evaluate separately:

### AOCL-DLP

Candidate use cases include supported INT8, INT4/weight-only and floating-point deep-learning GEMM paths, batch/grouped operations and fused pre/post operations. Confirm each capability against the actual release's headers, documentation and example code.

Do not pass GGUF Q4_K, Q4_0, IQ4_XS or other packed tensors directly to an API unless its documented layout is identical. Usually an explicit, validated repacking/conversion layer will be needed. Include conversion time and extra memory in measurements.

### AOCL-BLAS

Use as a baseline for dense GEMM and other supported BLAS operations. Do not assume conventional BLAS is optimal for quantized batch-one GEMV. Measure library dispatch overhead, thread scaling and small-matrix behavior.

## 7. AMD Zen 5 hardware implications

Ryzen 7 9700X is an 8-core Zen 5 desktop CPU. The target machine should be probed at runtime for visible ISA features, including relevant AVX-512 subsets, VNNI, BF16 and FP16 support.

Important distinctions:

- AVX-512 is a family of extensions; check each required feature.
- BF16/FP16 acceleration applies to those data types, not automatically to GGUF Q4/Q6 formats.
- VNNI can accelerate suitable integer dot-product representations, but unpacking, scales and accumulation semantics matter.
- Wider SIMD does not guarantee faster execution for every shape.
- Memory bandwidth and cache behavior can dominate large-weight decode.
- Small-model decode can be limited by synchronization, dispatch, sampling and allocation overhead.

Record actual `/proc/cpuinfo` flags and compiler runtime detection results. Do not use a generic Zen 5 label as a substitute for capability detection.

## 8. Decision matrix

| Candidate workload | First backend to test | Comparison |
|---|---|---|
| Q4/Q6 batch-one GEMV | Native AVX-512 quantized kernel | ik_llama.cpp kernel |
| INT8 GEMV/GEMM | Native VNNI kernel | AOCL-DLP |
| BF16/FP16 prefill GEMM | AOCL-DLP | ZenDNN LowOHA and AOCL-BLAS |
| FP32 GEMM | AOCL-BLAS | ZenDNN / native |
| MoE grouped GEMM | Native grouped kernel | ZenDNN / AOCL-DLP |
| Attention / SDPA | Native reference | ZenDNN LowOHA |
| Gated DeltaNet | Native reference later | ZenDNN GDN if supported |
| Ternary model | Specialized implementation | BitNet / openset-llm concepts |

No backend is selected by brand preference. It wins only for a measured operation/shape/type combination.

## 9. Source-review record template

For each upstream technique, capture:

| Field | Required value |
|---|---|
| Project and URL | Exact repository |
| Revision | Commit SHA or release tag |
| Source location | File and symbol |
| Operation | GEMV, GEMM, SDPA, etc. |
| Supported formats | Exact types/quant IDs |
| ISA requirements | Exact feature list |
| Shape constraints | M/N/K, batch, alignment, strides |
| Threading | Internal/external runtime |
| Preparation | Packing, allocation, autotuning |
| Correctness | Reference and tolerance |
| Benchmark | Local run manifest |
| Decision | Adopt, adapt, benchmark more, reject |

## 10. Research conclusions

1. Use llm.asm to keep the execution core small.
2. Use ik_llama.cpp as the main reference for practical quantized CPU kernels.
3. Use native AVX-512 as the controllable path for GGUF formats and decode.
4. Evaluate AOCL-DLP/AOCL-BLAS for exact supported dense/low-precision operations.
5. Treat ZenDNN LowOHA as an optional operator backend, especially for grouped GEMM and newer hybrid operators.
6. Defer speculative decoding, persistent prompt reuse and MoE until baseline correctness and profiling are established.
