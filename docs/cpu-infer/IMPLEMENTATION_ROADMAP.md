# CPUInfer implementation roadmap

**Status:** Phase 1 dense baseline implemented; Phase 2 native CPU implementation in progress. Qwen3.5 hybrid support is experimental. See [Phase 2 review and acceptance](PHASE2_REVIEW.md) for evidence and outstanding gates. The work packages below remain requirements, not claims of measured acceptance.

## Guiding rule

Deliver a correct, measurable tiny-model CPU path before adding advanced execution features. Keep the GPU/HIP Infer architecture independent. CPUInfer is an additional backend/track, not a rewrite of the existing product baseline.

## Phase 0 — Source and environment audit

### WP-00.1: Pin research sources
- Record commit SHA/release for llm.asm, ik_llama.cpp, openset-llm, ZenDNN, AOCL-DLP and AOCL-BLAS.
- Identify exact source files and public APIs for candidate kernels.
- Record licensing and redistribution constraints before copying code.
- Separate documented support from observed local support.

**Acceptance:** source-review table completed; no unpinned source copied.

### WP-00.2: Ryzen capability and toolchain probe
- Capture CPU flags and compiler runtime feature detection.
- Verify AVX2, AVX-512 subsets, VNNI, BF16 and FP16 individually.
- Record Ubuntu/kernel/compiler versions and memory configuration.
- Build a scalar and ISA-dispatched smoke test.

**Acceptance:** runtime feature report and reproducible build.

## Phase 1 — Minimal correct dense executor

### WP-01.1: GGUF metadata and tensor views
- Parse model metadata, tensor descriptors, quantization IDs and tokenizer references.
- Validate tensor shapes and architecture.
- Expose immutable mapped/read tensor views.
- Reject unsupported quantization explicitly.

**Acceptance:** metadata tests and exact model validation; no model inference required yet.

### WP-01.2: Scalar operator reference
- Implement or adapt minimal RMSNorm, RoPE, linear projection, activation, attention and KV append/read for one selected dense architecture.
- Use simple fixed execution sequence.
- Keep sampler/tokenizer separate.

**Acceptance:** operator unit tests and reference logits for a tiny fixture.

### WP-01.3: Minimal model execution
- Execute one selected Qwen tiny model in single-thread scalar mode.
- Compare logits/tokens against a trusted reference.
- Add CLI prompt/decode path.

**Acceptance:** repeatable correct output for fixed prompts and bounded memory.

## Phase 2 — Native CPU performance

### WP-02.1: Quantized AVX2/AVX-512 kernels
- Implement one quant format at a time, beginning with the selected model's dominant weight format.
- Fuse unpack/dequantize and dot-product accumulation.
- Add safe tails and aligned/unaligned paths.
- Add runtime dispatch with scalar fallback.

**Acceptance:** kernel tests pass; measured decode improvement over scalar.

### WP-02.2: Weight packing and memory
- Introduce aligned packed representation only for measured hot tensors.
- Measure load/repack time and memory overhead.
- Preallocate scratch and KV buffers.
- Remove decode-loop allocations.

**Acceptance:** no per-token allocation in steady-state path; end-to-end benefit documented.

### WP-02.3: Persistent threading
- Add a small worker pool and static partitioning.
- Benchmark 1/2/4/8/16 threads.
- Prevent nested oversubscription with external libraries.

**Acceptance:** correctness under concurrency and documented best thread configuration.

## Phase 3 — Optional AMD operator backends

### WP-03.1: AOCL-DLP adapter
- Verify public headers, exact APIs, supported formats and CPU support.
- Implement one operation behind the kernel dispatch boundary.
- Include packing and initialization costs in benchmarks.

**Acceptance:** optional build/runtime path; fallback works when library unavailable.

### WP-03.2: AOCL-BLAS adapter
- Evaluate dense GEMM and supported operations.
- Compare with native kernels across prefill shapes.
- Configure thread ownership to avoid oversubscription.

**Acceptance:** backend selected only for proven winning shapes.

### WP-03.3: ZenDNN LowOHA adapter
- Inspect selected release's LowOHA public API and examples.
- Verify build and runtime on Ryzen 9700X / Ubuntu 26.
- Prototype direct GEMM, then grouped GEMM/SDPA if available.
- Reuse contexts, descriptors, workspaces and packed weights.
- Verify GDN API and model applicability separately.

**Acceptance:** supported operations documented and correctness-tested on target hardware. No mandatory ZenDNN dependency.

## Phase 4 — Model and execution expansion

### WP-04.1: Prefill optimization
- Multi-row quantized GEMM.
- Tiled attention/SDPA.
- Fused epilogues.
- Compare AOCL/ZenDNN and native paths.

### WP-04.2: MoE
- Grouped GEMM and expert routing.
- Expert-weight packing/cache only when model support is ready.
- Measure routing, dispatch and memory costs.

### WP-04.3: Hybrid/recurrent architectures
- Study Gated DeltaNet/GDN operator and recurrent-state lifecycle.
- Validate exact model metadata and equations.
- Reuse ZenDNN only when its API and numerical semantics match.

## Phase 5 — Decode acceleration and agent workloads

### WP-05.1: Speculative decoding/MTP
- First support a known compatible draft/target or MTP architecture.
- Measure acceptance rate, verification cost and end-to-end decode.
- Keep ordinary decode fallback.

### WP-05.2: Prefix/KV reuse
- Cache state keyed by model hash, adapter/version, template, token prefix and execution configuration.
- Validate cache state before reuse.
- Define eviction and memory budget.
- Measure avoided prefill work and cache overhead.

## Dependency order

```text
Hardware/toolchain audit
        |
GGUF metadata + scalar reference
        |
Correct tiny dense model
        |
AVX2/AVX-512 quantized kernels
        |
Packing + memory + worker pool
        |
AOCL / ZenDNN optional adapters
        |
Prefill + MoE + hybrid models
        |
MTP + prefix reuse
```

## Definition of done for the first CPU MVP

- One selected tiny dense model loads and runs on CPU.
- GGUF metadata and quantization are validated, not guessed.
- Scalar reference and optimized kernel outputs pass correctness tests.
- Runtime ISA dispatch has a safe fallback.
- Decode loop performs no avoidable allocations.
- Prefill and decode are measured separately.
- 1/2/4/8/16-thread results are recorded.
- All measurements include exact model/build/hardware provenance.
- Optional AMD libraries are not required to build or run the baseline.
- No performance claim is made without reproducible local evidence.
