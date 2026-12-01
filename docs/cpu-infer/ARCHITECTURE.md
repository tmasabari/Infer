# CPUInfer architecture

**Status:** Proposed architecture
**Scope:** CPU inference track on AMD Zen 5; design only.

## 1. Design objective

Build a small, independently understandable CPU execution path that prioritizes decode latency for small models while retaining a route to high prefill throughput and later MoE/hybrid architectures.

The architecture combines:

- the minimal execution and lifecycle discipline studied in `llm.asm`;
- quantized CPU kernel and repacking techniques studied in `ik_llama.cpp`;
- optional specialized decoding and reusable prompt-state concepts studied in `openset-llm`;
- optional operator backends from ZenDNN LowOHA and AOCL-DLP/AOCL-BLAS.

Do not copy entire upstream runtimes. Extract and validate techniques behind a narrow boundary.

## 2. Target host and workload

Initial validation host:

| Item         | Target                                                  |
| ------------ | ------------------------------------------------------- |
| CPU          | AMD Ryzen 7 9700X, Zen 5, 8 cores / 16 threads          |
| Memory       | 64 GB DDR5 dual-channel                                 |
| OS           | Native Ubuntu Linux                                     |
| Compiler     | Clang/LLVM with Ninja; GCC may be used for cross-checks |
| ISA          | Runtime-detected AVX2 and available AVX-512 extensions  |
| First model  | Qwen3-0.6B or Qwen3.5-0.8B                              |
| Input format | GGUF initially                                          |
| Workload     | Single-stream prompt prefill and autoregressive decode  |

Do not hard-code an ISA assumption based only on the CPU model string. Detect the actual process-visible feature set at runtime and retain a scalar fallback. Record BIOS, kernel, compiler and microcode context in benchmark manifests.

## 3. Architectural layers

```text
CLI / benchmark harness
        |
Model metadata + tokenizer + GGUF reader
        |
Model-neutral transformer executor
        |
Kernel dispatch (shape + dtype + quant + ISA + workload)
        |
+----------------------+---------------------------+
| Native kernels       | Optional AMD libraries    |
| scalar / AVX2        | ZenDNN LowOHA              |
| AVX-512 VNNI/BF16    | AOCL-DLP                   |
| quantized GEMV/GEMM  | AOCL-BLAS                  |
+----------------------+---------------------------+
        |
Memory arena + KV cache + persistent worker pool
        |
AMD Ryzen CPU
```

Keep model parsing, operator semantics, backend selection and kernel implementation separate. Avoid per-element virtual dispatch or heap allocation in the token-generation hot path.

## 4. Core responsibilities

### Model and format layer

- Parse GGUF metadata and tensor descriptors.
- Validate architecture, tensor names, shapes, tokenizer assets and quantization IDs.
- Keep quantization block layout and scale semantics exact.
- Expose read-only tensor views; do not silently reinterpret unsupported types.
- Support mmap-backed weights where safe and beneficial.
- Repack selected tensors into CPU-specific layouts during load or an explicit preparation phase.

### Executor

- Implement the verified model's fixed execution sequence first; do not introduce a general graph compiler prematurely.
- Separate prefill and decode execution modes.
- Keep operator semantics independent of the selected kernel backend.
- Pre-plan scratch requirements and avoid allocations in the decode loop.
- Keep sampling and tokenizer work outside numerical kernels.

### Kernel dispatch

Dispatch using a compact key:

- operation (GEMV, GEMM, grouped GEMM, attention, norm);
- M/N/K and batch/group geometry;
- input, weight and output types;
- quantization format and block/group size;
- available ISA;
- prefill versus decode;
- alignment and stride constraints.

Select once per layer/shape where possible, cache the selected implementation and expose the reason for the selection in diagnostics.

### Memory

- Use aligned, preallocated arenas for scratch and activations.
- Keep immutable weights read-only.
- Use a contiguous, capacity-reserved KV cache for the first single-sequence milestone.
- Make KV layout explicit: layer, sequence, head, token and feature dimensions.
- Avoid allocation, reallocation and tensor copies in the steady-state decode loop.
- Measure cache misses and memory bandwidth; do not assume L3 residency for model weights.

### Threading

- Start with a single-thread reference path.
- Add a persistent worker pool only after kernel correctness is stable.
- Benchmark 1, 2, 4, 8 and 16 threads; physical-core scaling and SMT scaling must be reported separately.
- Use static partitioning for regular work where it avoids scheduler overhead.
- Use barriers only at real dependency boundaries.
- Do not spin aggressively by default; compare wait policies and CPU power.

## 5. Backend strategy

The native backend is always available and owns formats not supported by external libraries.

Optional backends:

| Backend        | Intended role                                                 |
| -------------- | ------------------------------------------------------------- |
| Native scalar  | Correctness oracle and fallback                               |
| Native AVX2    | Portable optimized fallback                                   |
| Native AVX-512 | Zen 5 optimized quantized and floating-point kernels          |
| AOCL-DLP       | Evaluate supported low-precision and fused deep-learning GEMM |
| AOCL-BLAS      | Evaluate dense GEMM and relevant BLAS operations              |
| ZenDNN LowOHA  | Evaluate direct operators, grouped GEMM, SDPA and GDN         |

A backend is selected only when it supports the exact tensor format, strides, alignment and operation semantics. Unsupported combinations fall back explicitly; no implicit lossy conversion.

## 6. Proposed minimal interfaces

Illustrative interfaces, not frozen ABI:

```cpp
enum class Isa { Scalar, AVX2, AVX512 };
enum class Workload { Prefill, Decode };

struct MatmulShape {
    int64_t m, n, k;
    int64_t batch;
};

struct MatmulSpec {
    MatmulShape shape;
    DataType input_type;
    DataType weight_type;
    DataType output_type;
    QuantType quant_type;
    Workload workload;
};

struct KernelSelection {
    KernelId id;
    BackendId backend;
    const char* reason;
};

bool supports(const MatmulSpec&, CpuFeatures);
void matmul(const MatmulSpec&, TensorView input,
            PackedWeightView weights, MutableTensorView output);
```

Do not introduce a large class hierarchy unless multiple real implementations require it. A C-style function table or small static dispatch table may be simpler and faster.

## 7. Decode and prefill are different products

### Decode

For batch size one, linear projections are often GEMV-like. Priorities:

1. minimize weight bytes read;
2. fuse unpack/dequantize with dot-product accumulation;
3. avoid intermediate buffers;
4. minimize thread coordination;
5. preserve cache locality and predictable memory access.

### Prefill

For multiple input tokens, projections become GEMM-like. Priorities:

1. cache-blocked matrix multiplication;
2. packed/reordered weights;
3. multi-row quantized kernels;
4. fused epilogues where supported;
5. efficient threading and memory bandwidth.

Do not use a prefill-winning GEMM backend automatically for single-token decode.

## 8. Correctness and numerical policy

- Scalar kernels define the initial reference semantics.
- Compare optimized kernels against scalar/reference outputs with documented tolerances.
- Test edge dimensions, tails, non-unit strides, alignment and quantization block boundaries.
- Validate logits and generated tokens against a trusted runtime using identical model files, templates, sampler settings and context.
- Any approximate quantization conversion must be an explicit format choice with quality measurements.
- Never trade correctness for a benchmark improvement without documenting the numerical change.

## 9. Extension points (deferred)

- MoE grouped GEMM and expert dispatch.
- MTP/speculative decoding.
- Prefix/KV reuse across requests.
- GQA and optimized SDPA.
- Gated DeltaNet / recurrent state.
- Multi-sequence batching.
- NUMA-aware placement for larger multi-socket systems.

These features are added only after the dense single-sequence baseline and measurements are stable.
