# CPUInfer research

**Status:** Research and design baseline; no CPU runtime implementation is implied.  
**Branch:** `CPUInfer`  
**Target validation host:** AMD Ryzen 7 9700X, 64 GB DDR5, native Ubuntu Linux.  
**Primary objective:** identify the smallest high-performance CPU inference architecture and reusable kernel techniques for Infer.

## Goals

CPUInfer is a research and implementation track for a CPU-native inference path. It complements the existing RX 9070/HIP direction; it does not replace or weaken the GPU-first product baseline.

The first target is a small dense Qwen model, with Qwen3-0.6B and Qwen3.5-0.8B as candidate fixtures. The initial performance objective is to establish a correct, reproducible baseline and investigate the user's 150+ decode tokens/s aspiration. That number is a target to test, not a promised result.

## Research synthesis

The preferred combination from the research is:

- **llm.asm simplicity:** study the smallest viable transformer execution path, explicit memory ownership, direct KV-cache management and a compact thread pool.
- **ik_llama.cpp kernels:** study quantized tensor layouts, CPU-specific repacking, AVX-512 paths, GEMV/GEMM selection and fused operations.
- **openset-llm concepts:** study specialized ternary/low-bit kernels, speculative decoding/MTP and reusable prompt state. Treat its published performance as model- and platform-specific, not a general speedup.
- **AMD ZenDNN / LowOHA:** study low-overhead raw-pointer operator APIs, operator selection, grouped GEMM, SDPA and Gated DeltaNet implementations.
- **AOCL-DLP / AOCL-BLAs:** evaluate AMD's optimized deep-learning and numerical kernels as optional backends, not mandatory runtime dependencies.
- **Native AVX-512:** retain custom kernels for GGUF quantization formats and decode shapes not served efficiently by external libraries.

## Documents

| Document | Purpose |
|---|---|
| [Product requirements](PRODUCT_REQUIREMENTS.md) | CPU MVP user outcomes, scope and acceptance criteria |
| [Architecture](ARCHITECTURE.md) | Scope, layers, ownership, dispatch and execution design |
| [MVP design context](MVP_DESIGN_CONTEXT.md) | Module responsibilities, interfaces, lifecycle, comics and execution diagrams for the first CPU implementation milestone |
| [Backend research](BACKEND_RESEARCH.md) | Comparison of llm.asm, ik_llama.cpp, openset-llm, ZenDNN and AOCL |
| [Kernel design](KERNEL_DESIGN.md) | SIMD, quantization, GEMV/GEMM, attention, memory and threading |
| [Benchmark plan](BENCHMARK_PLAN.md) | Controlled Ryzen measurements and acceptance criteria |
| [Implementation roadmap](IMPLEMENTATION_ROADMAP.md) | Phased work packages, dependencies and exit criteria |

## Non-goals for the first CPU milestone

- Replacing ggml/llama.cpp across every model family.
- Implementing a generic graph compiler.
- Supporting every GGUF quantization type immediately.
- Making ZenDNN/AOCL mandatory.
- MTP, prompt-cache persistence or MoE before the dense baseline is correct.
- Claiming performance from cross-platform vendor benchmarks.

## Evidence policy

Every statement in this track must be labelled as one of:

1. **Documented capability** — supported by upstream documentation or source.
2. **Source observation** — verified in a pinned upstream source revision.
3. **Local measurement** — reproduced on the Ryzen 7 9700X with complete run metadata.
4. **Hypothesis** — a candidate requiring implementation and measurement.

Published benchmark results from other CPUs, model formats or quantizations are contextual evidence only.

## Upstream references

- [llm.asm](https://github.com/alesha-pro/llm.asm)
- [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp)
- [openset-llm](https://github.com/opensetlabs/openset-llm)
- [llama.cpp](https://github.com/ggml-org/llama.cpp)
- [AMD ZenDNN](https://github.com/amd/ZenDNN)
- [AMD AOCL-DLP](https://github.com/amd/aocl-dlp)
- [AMD AOCL-LibBLAS](https://github.com/amd/AOCL-LibBLAS)
- [Microsoft BitNet](https://github.com/microsoft/BitNet)

## Decision summary

Start with a minimal native CPU executor and a narrow kernel dispatch boundary. Keep GGUF parsing and quantization semantics explicit. Benchmark native AVX-512 kernels against AOCL-DLP, AOCL-BLAS and ZenDNN LowOHA for each shape/dtype. Use the winning backend per operation, not one library for the entire model.
