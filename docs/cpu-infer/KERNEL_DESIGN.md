# CPUInfer kernel design

**Status:** Proposed kernel strategy; no kernel is implemented by this document.

## 1. Kernel priorities

| Priority | Kernel or mechanism | Reason |
|---|---|---|
| P0 | Quantized GEMV | Dominant candidate for batch-one decode |
| P0 | Quantized multi-row GEMV/GEMM | Prefill throughput |
| P0 | Weight packing/repacking | Enables efficient SIMD loads and reuse |
| P0 | RMSNorm and RoPE | Required transformer operations |
| P0 | Attention + KV cache | Required correctness path |
| P0 | Persistent worker pool | Avoid repeated thread creation |
| P1 | Fused activation / FFN | Reduce intermediate traffic |
| P1 | Grouped GEMM | MoE support |
| P1 | SDPA | Larger context and prefill |
| P2 | MTP/speculative verification | Decode acceleration if model supports it |
| P2 | Prefix state reuse | Repeated agent/system prompts |
| P2 | Gated DeltaNet | Hybrid/recurrent model family support |

## 2. Quantized GEMV

Target: one or a small number of input rows multiplied by quantized weights.

Design requirements:

- fuse block unpack/dequantization with dot-product accumulation;
- avoid expanding the entire weight matrix into FP32;
- use aligned loads and handle tails safely;
- minimize temporary buffers;
- keep scales, zero points and group metadata close to their blocks;
- use a scalar reference for each supported quantization format;
- specialize only after profiling identifies hot formats.

For each format, document block bytes, values per block, scale representation, signedness, zero-point semantics, accumulation type and tail rules. GGUF quantization names are not sufficient as a kernel contract.

## 3. GEMM and prefill

For multiple input tokens:

- compare row-major and packed/interleaved layouts;
- block M/N/K for L1/L2/L3 reuse;
- amortize weight unpacking across multiple rows;
- evaluate AOCL-DLP and AOCL-BLAS for exact supported dtypes/layouts;
- compare ZenDNN LowOHA direct calls;
- include packing/preparation time and persistent packed-memory cost;
- measure cold and warm runs separately.

A backend that wins a large prefill matrix may lose for batch-one decode. Dispatch must consider M as well as N/K and dtype.

## 4. AVX-512 implementation policy

Implement a runtime-dispatched kernel family:

- scalar reference;
- AVX2 fallback;
- AVX-512 integer/quantized path where exact instructions and data representation apply;
- AVX-512 BF16/FP16 paths for those native types.

Do not equate VNNI with arbitrary Q4 acceleration. Quantized low-bit kernels may require unpacking, widening, signed dot products, scale application and higher-precision accumulation. The best sequence depends on the exact quant format.

Build flags must not make the entire binary unusable on a CPU without the selected extension. Prefer separate target-attributed functions or separately compiled translation units and runtime feature checks.

## 5. Repacking

Repacking is an explicit preparation phase:

1. inspect original tensor type and dimensions;
2. verify the target kernel supports the exact format;
3. allocate aligned packed storage;
4. transform blocks into the kernel's expected layout;
5. validate dequantized values against the source representation;
6. benchmark the packed kernel;
7. retain original data or a reload path for fallback.

Track repack duration, packed bytes, peak load memory and whether the packed representation can be persisted safely. Do not hide one-time preparation costs in steady-state numbers.

## 6. Operator fusion

Potential fusions include:

- dequantize + dot-product;
- bias + activation;
- gate/up projections where the backend supports an appropriate grouped operation;
- SwiGLU/SiLU epilogues;
- normalization and adjacent scaling where numerically valid.

Fusion is accepted only when it reduces end-to-end latency or memory traffic without unacceptable numerical drift. Avoid fusing across operations that require a full tensor dependency or complicate correctness unnecessarily.

## 7. Attention and KV cache

Initial implementation should favor simple, explicit semantics:

- contiguous preallocated K and V storage;
- explicit sequence position and capacity;
- GQA geometry from validated model metadata;
- RoPE applied with exact model parameters;
- stable append/read operations;
- no allocation in token decode;
- clear separation of attention KV from recurrent/SSM state.

Later evaluate tiled SDPA and ZenDNN's direct attention operator. Measure attention separately at 1K, 4K and 8K context. Record cache layout, element type, bytes/token and bandwidth.

## 8. Threading

A persistent worker pool should be introduced only after single-thread kernels are correct.

Compare:

- 1, 2, 4, 8 and 16 workers;
- physical-core and SMT configurations;
- static versus dynamic work partitioning;
- spin, yield and blocking wait policies;
- affinity and NUMA information;
- internal library threading versus CPUInfer-owned threading.

Avoid nested oversubscription. If AOCL or ZenDNN owns a parallel region, configure CPUInfer not to create a second competing pool for the same operation.

## 9. ZenDNN LowOHA integration boundary

Treat LowOHA as an optional provider, not as the executor.

The provider adapter must:

- isolate ZenDNN headers and ABI;
- translate CPUInfer descriptors to the exact versioned LowOHA descriptors;
- own contexts, packed weights and workspace lifetimes;
- report supported operations and datatypes;
- avoid repeated initialization or weight preparation per token;
- return explicit unsupported status for unhandled combinations;
- expose timing for setup, packing and execution separately.

Do not copy illustrative function signatures from design notes. Compile against the selected release's public headers and examples.

## 10. Correctness tests

For every kernel:

- random and adversarial input vectors;
- dimensions below, equal to and above SIMD/block boundaries;
- odd and non-aligned dimensions;
- aligned and unaligned input;
- supported strides and batches;
- quantization block boundary and tail tests;
- NaN/Inf behavior where relevant;
- comparison to scalar/reference outputs;
- multithreaded race and repeatability tests.

Track maximum absolute error, relative error and cosine similarity where useful. For full-model tests, compare logits before comparing generated text.

## 11. Kernel acceptance

A kernel is eligible for default dispatch only when:

1. it passes correctness tests;
2. it supports the exact runtime feature set;
3. it improves a representative workload beyond measurement noise;
4. preparation and memory overhead are included in the decision;
5. fallback behavior is tested;
6. the selected backend and reason are observable.
