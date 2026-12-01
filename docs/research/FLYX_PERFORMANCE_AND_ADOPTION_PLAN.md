# FLYX Performance Study and Cross-Architecture Adoption Plan

**Status:** Research and adoption context  
**Version:** 1.0  
**Date:** 2026-12-01  
**Target:** [Infer](https://github.com/tmasabari/Infer)  
**Reference:** [enwove/flyx](https://github.com/enwove/flyx)  
**Decision type:** Learning roadmap and candidate design inputs; not an implementation commitment

## 1. Purpose

This document captures the FLYX inference-engine study and converts its reported performance techniques into a staged learning and adoption plan for Infer.

The goal is not to copy FLYX wholesale. It is to distinguish portable algorithms from NVIDIA-specific execution techniques, then evaluate equivalent implementations behind Infer's existing model-neutral execution, memory and backend boundaries.

Infer's initial target remains one AMD Radeon RX 9070 (gfx1201, 16 GB VRAM) on native Linux with ROCm/HIP. CPU inference on the Ryzen 7 9700X is a separate research track. CUDA and Intel are portability considerations, not initial delivery targets.

### Outcomes

1. Understand which FLYX performance gains are algorithmic, runtime-level or hardware-specific.
2. Identify techniques that can improve decode, prefill, long-context behavior and memory efficiency.
3. Define an AMD-first adoption sequence and document CPU/Intel mappings.
4. Preserve Infer's modular-monolith architecture and narrow ggml/llama.cpp interoperability boundary.
5. Require reproducible benchmarks and correctness evidence before accepting optimizations.

## 2. Executive assessment

FLYX's reported performance is a combination of several layers:

- speculative decoding: MTP, DFlash2, DSpark and prompt lookup;
- multi-row target verification and GPU graph replay;
- architecture-specific quantized matrix, attention and recurrent-state kernels;
- adaptive selection of draft method and round width;
- memory budgeting, KV precision and tiered residency;
- prompt/session reuse and checkpointing;
- model-specific execution for hybrid attention, recurrent blocks, MoE and auxiliary lookup data.

These techniques have different portability profiles. Speculative algorithms, adaptive planning, prompt reuse, resource accounting and numerical verification are broadly portable. CUDA graph capture, NVFP4 kernels, CUDA memory mechanisms and per-SKU tuning tables require backend-specific equivalents and fresh measurements.

**Architectural conclusion:** adopt the ideas and contracts, not FLYX's CUDA implementation. Keep policy in Infer, low-level compute in the selected backend, and enable features only when both the model adapter and backend declare support.

## 3. FLYX identity and published performance

FLYX describes itself as a local inference engine with a CUDA 13 production backend. Its published support is NVIDIA-centric and includes selected Qwen families, Inkling-2-Mini and selected additional model paths, with features such as MTP, DFlash2, DSpark, prompt lookup, long context and vision. Exact model/quantization combinations are release-specific.

The repository contains a CPU reference backend. This is useful for numerical/reference behavior; it must **not** be mistaken for a production-optimized CPU inference backend.

### 3.1 Published Qwen3.8-27B + DFlash2 examples

| GPU / quantization | Plain decode | Speculative chat | Speculative code | Chat speed-up | Code speed-up |
|---|---:|---:|---:|---:|---:|
| RTX 5090 / NVFP4 | 93.8 tok/s | 315.5 tok/s | 565.5 tok/s | 3.36x | 6.03x |
| RTX 4090 / UD-Q4_K_XL | 49.4 tok/s | 171.6 tok/s | 305.7 tok/s | 3.47x | 6.18x |
| RTX 3090 / UD-Q4_K_XL | 42.8 tok/s | 131.2 tok/s | 234.1 tok/s | 3.06x | 5.46x |
| RTX 5070 Ti / UD-IQ3_XXS | 68.8 tok/s | 154.4 tok/s | 332.8 tok/s | 2.24x | 4.84x |

The README also reports Inkling-2-Mini + DSpark examples:

| GPU | Plain decode | Speculative chat | Speculative code |
|---|---:|---:|---:|
| RTX 5090 | 225.5 tok/s | 259.8 tok/s | 438.9 tok/s |
| RTX 4090 | 166.7 tok/s | 202.9 tok/s | 322.4 tok/s |
| RTX 3090 | 126.2 tok/s | 136.5 tok/s | 222.0 tok/s |
| RTX 5070 Ti | 150.9 tok/s | 169.3 tok/s | 276.2 tok/s |

These are **developer-published results**, not independent reproduction or a controlled comparison against llama.cpp, SGLang, vLLM or another engine. Workloads, quantizations, draft methods, prompt composition, GPU and software versions matter. The results demonstrate large reported gains on selected workloads; they do not predict performance on an RX 9070 or CPU.

### 3.2 Benchmark interpretation

- Speculative speed-up depends on draft cost, acceptance, verification width, prompt and output distribution.
- Code and natural-language chat can have different acceptance behavior.
- Quantization and GPU SKU affect both baseline and speculative performance.
- Record prompt tokens, generated tokens, warm-up, repetitions, sampling, context, quantization and exact software revisions.
- Report TTFT, prefill throughput, decode throughput and inter-token latency separately.
- Validate output/token equivalence under the intended sampling configuration.
- Compare engines only with identical model artifact, quantization, prompt, output limit, sampling, context and hardware/software conditions.

## 4. Performance mechanisms to learn

### 4.1 Speculative decoding

A drafter proposes future tokens. The target model verifies the proposals in a multi-row pass. The runtime commits the verified accepted prefix; rejected suffix state must be discarded or rolled back correctly.

Potential methods:

- **MTP:** model-provided multi-token prediction heads or associated training structure, when supported by the model and runtime.
- **DFlash2:** a learned/auxiliary draft path reported by FLYX for supported model families.
- **DSpark:** another model/runtime-specific draft path used in FLYX's Inkling results.
- **Prompt lookup / n-gram reuse:** proposes tokens by matching repeated spans in prompt or generated context; potentially useful for repeated or structured text.

These methods are not interchangeable. Model metadata, weights, training support, tokenizer/template and verifier implementation determine compatibility.

**Portable principle:** separate the draft provider from the target verifier. The core path must remain correct when no drafter exists or speculation is disabled.

Speculation wins only when verification amortizes drafting. Increasing width may improve acceptance opportunity but also increases draft latency, verification work, activation/workspace demand and memory traffic. Optimize measured committed tokens per unit time, not acceptance rate alone.

Required metrics: proposed and accepted tokens per round, acceptance by position, draft latency, verify latency, committed tokens per round, end-to-end decode throughput, inter-token latency, extra memory and fallback reason.

### 4.2 Multi-row verification and weight reuse

Ordinary decode often processes one token at a time. Verification of several candidate tokens creates a multi-row workload. This may reuse model weights across token rows and turn narrow GEMV-like work into more efficient GEMM-like work.

This is also a CPU research hypothesis: batched verification may improve weight reuse. It is not guaranteed to win on CPU because draft generation, verification, activation traffic and cache pressure add costs.

Benchmark widths including one-token ordinary decode. Keep a dynamic fallback to width one.

### 4.3 GPU graph capture and replay

FLYX describes captured rounds combining draft, verify, sampling/acceptance and state commit. Capturing stable GPU work can reduce repeated host dispatch overhead.

The portable concept is **preplanned, replayable execution rounds**, not CUDA Graphs themselves:

- NVIDIA: CUDA Graphs.
- AMD: evaluate HIP Graph support and limitations in the installed ROCm version.
- Intel: evaluate command-list/graph facilities of the selected runtime.
- CPU: prebuilt execution plans, persistent worker pools and preallocated buffers; do not imitate GPU graph APIs.

Graph capture must handle shape changes, sequence count, buffer addresses, dynamic branches, cancellation and resource lifetime. Begin with fixed-shape rounds and measure capture/replay overhead and invalidation.

### 4.4 Quantized matrix and attention kernels

Decode performance is strongly influenced by model-weight movement and matrix operations. Specialized low-bit kernels can reduce traffic, but depend on quantization format, block layout, dimensions, GPU architecture and accumulation precision.

FLYX's NVIDIA NVFP4 W4A4 path is not directly portable to AMD. Infer should:

1. retain ggml/llama.cpp formats and kernels where they are effective;
2. profile hot operations before rewriting;
3. benchmark existing HIP, rocBLAS, hipBLASLt and ggml kernels on gfx1201;
4. add custom HIP kernels only for demonstrated bottlenecks and supported formats;
5. maintain reference comparisons and per-format tolerances.

Distinguish weight storage quantization, compute operand formats, accumulation precision and KV precision. They are separate compatibility and correctness dimensions.

### 4.5 Hybrid models and recurrent state

Some models combine attention with recurrent/state-space blocks, MoE experts, auxiliary lookup tensors or other state. These must not be treated as ordinary attention KV.

Infer already separates attention KV, recurrent state, experts, PLE/lookup data and workspace. Express model-specific behavior through adapter capabilities and resource classes, not special cases in generic core.

### 4.6 KV precision and memory hierarchy

Long-context inference is constrained by weights, attention KV, recurrent state, experts, lookup tensors, workspace and transfer staging.

Study FLYX's memory budgeting and KV precision in the context of Infer's explicit tiers:

1. device VRAM;
2. pinned host RAM;
3. pageable host RAM;
4. file/mmap backing.

Reserve capacity before allocation, track leases and completion fences, and prevent eviction while work is in flight. Host-backed data must become device-accessible before the consuming kernel executes.

KV quantization is a capability to validate per model/backend. Measure memory savings, attention throughput and output quality. Never assume a precision mode is supported or numerically acceptable because another runtime implements it.

### 4.7 Prompt and session reuse

Prefix reuse avoids recomputing tokens already processed under a compatible model and execution configuration. Checkpoint reuse can also avoid expensive prefill or recurrent-state initialization.

Cache identity should include model artifact/tensor metadata, tokenizer and chat-template identity, adapter semantics version, relevant execution/RoPE configuration, KV/state format and precision, and prefix content/hash and position.

Start with in-process exact-prefix reuse and explicit invalidation. Persistence and cross-process snapshots are later work. Never reuse stale or cross-model state.

## 5. FLYX architecture observations

The FLYX source/docs separate a model-neutral runtime/core from model families and backend implementations. The core owns request/session behavior, prompt reuse, prefill chunking, scheduling and round orchestration; CUDA-specific kernels live in the CUDA backend.

Useful source-reading entry points (pin a commit before relying on paths or symbols):

- [Architecture design](https://github.com/enwove/flyx/blob/main/docs/design/architecture.md)
- [Numerical design](https://github.com/enwove/flyx/blob/main/docs/design/numerics.md)
- [Tree verification design](https://github.com/enwove/flyx/blob/main/docs/design/tree-verification.md)
- [Benchmark methodology](https://github.com/enwove/flyx/blob/main/docs/benchmarks.md)
- [Model support matrix](https://github.com/enwove/flyx/blob/main/docs/models.md)
- [Speculation chooser](https://github.com/enwove/flyx/blob/main/core/speculation/chooser.cpp)
- [Round cost model](https://github.com/enwove/flyx/blob/main/core/speculation/round_costs.cpp)
- [CUDA backend](https://github.com/enwove/flyx/tree/main/backends/cuda)
- [CPU reference backend](https://github.com/enwove/flyx/tree/main/backends/cpu_ref)

### 5.1 Adaptive round selection

The most reusable idea is a controller using measured draft/verify costs and live acceptance behavior to choose a useful method and round width.

A first Infer controller can remain simple:

- maintain an exponentially weighted estimate of draft latency;
- measure verify latency by candidate width;
- track accepted tokens per round and by position;
- estimate committed tokens per millisecond;
- choose the best measured width within memory/workspace limits;
- fall back to ordinary decode when speculation is not profitable;
- use bounded exploration to avoid unstable oscillation.

Do not build a complex online optimizer before metrics and baseline are trustworthy.

### 5.2 Numerical contracts

A speculative engine must preserve generation semantics. Test target-only versus speculative output under deterministic/greedy settings, accepted/rejected token handling, logits/sampled-token agreement where promised, cache/state rollback, recurrent-state commit at the accepted position, chunked versus unchunked prefill, graph replay versus fresh execution, and each supported quantization/KV mode.

A higher-precision reference path is valuable for small deterministic fixtures. A float64 reference backend is for validation, not production inference throughput.

## 6. Cross-architecture portability matrix

| Mechanism | NVIDIA CUDA | AMD RX 9070 / HIP | CPU / Ryzen 7 9700X | Intel GPU |
|---|---|---|---|---|
| Speculative algorithm/controller | Native implementation | Portable policy; backend support needed | Portable policy; CPU cost model | Portable policy; backend support |
| MTP / DFlash2 / DSpark | Model/runtime dependent | Model/runtime and kernels dependent | Model/runtime and CPU kernels dependent | Model/runtime and kernels dependent |
| Multi-row verification | CUDA kernels | HIP/ggml kernels | SIMD GEMM/batched execution | oneDNN/oneAPI or ggml |
| Captured rounds | CUDA Graphs | HIP Graphs, version-gated | Prebuilt plans/persistent pools | Runtime-specific graphs/command lists |
| Quantized GEMM | CUDA-specialized kernels | HIP/rocBLAS/hipBLASLt/custom HIP | AVX-512/VNNI where available; cache-aware kernels | oneDNN/oneAPI/ggml |
| Attention/GDN | CUDA kernels | HIP kernels and supported libraries | SIMD/vectorized CPU kernels; memory-bound | Backend-specific kernels |
| KV precision | Supported CUDA formats | Validate format/kernel support | Validate decode cost and quality | Validate backend support |
| Tiered residency | CUDA memory/runtime APIs | HIP/HSA and host-memory mechanisms | NUMA/cache/page-aware host memory | Level Zero/runtime memory |
| Prompt/session reuse | Portable policy | Portable policy | Portable policy | Portable policy |
| Hardware autotuning | Per-SKU tables | Per-gfx measurements | Per-CPU/ISA measurements | Per-device measurements |

This matrix identifies candidate mappings, not confirmed support. Every mapping needs validation against exact device, runtime and software versions.

## 7. Proposed adoption architecture in Infer

Infer already separates model semantics, execution planning, memory policy and compute execution. Preserve that design.

| Infer area | Owns | FLYX-inspired addition |
|---|---|---|
| Model adapter | Model topology and state semantics | Declare draft, verification, attention/recurrent and cache capabilities |
| Execution planner | Logical work and backend binding | Select ordinary/speculative plan and legal verification widths |
| Scheduler/runtime | Request and round lifecycle | Schedule draft/verify rounds and safe state commit/rollback |
| Memory coordinator | Budgets, residency, leases and transfers | Account for draft buffers and verification workspace |
| Compute backend | Graphs and kernels | Multi-row verification, graph replay, quantized GEMM and model kernels |
| Observability | Metrics and run manifests | Draft/verify/acceptance/round metrics and strategy decisions |

No CUDA, HIP or model-family implementation details should leak into Infer core crates. Backend-specific tuning belongs in backend configuration and is resolved at plan/dispatch boundaries, not inside tensor hot loops.

### 7.1 Conceptual contracts

The following sketch illustrates responsibilities; it is not a finalized Rust API.

~~~rust
struct SpeculationCapabilities {
    methods: Vec<DraftMethod>,
    max_draft_width: usize,
    supports_multi_row_verify: bool,
    supports_state_rollback: bool,
}

struct RoundObservation {
    draft_time: Duration,
    verify_time: Duration,
    proposed_tokens: usize,
    accepted_tokens: usize,
    workspace_bytes: u64,
}

trait DraftProvider {
    fn capabilities(&self) -> DraftCapabilities;
    fn propose(&mut self, context: &DraftContext, max_tokens: usize)
        -> Result<DraftProposal>;
}

trait VerificationExecutor {
    fn verify(&mut self, proposal: &DraftProposal)
        -> Result<VerificationResult>;
}
~~~

Contract requirements:

- A draft proposal is not committed output.
- The target model performs verification.
- Runtime commits only the verified accepted prefix.
- Rejected suffix state is rolled back or safely discarded.
- Ordinary single-token decode is always available.
- Capability negotiation happens before execution.
- Infer's resource lease/fence rules govern all state lifetimes.

Do not add these interfaces until a real model/backend vertical slice needs them.

## 8. Staged adoption roadmap

### Stage 0 — Research and baseline

**Goals:** pin FLYX revision; read architecture, numerics, speculation and benchmark documents; capture Infer baseline on RX 9070; freeze test prompts and model artifacts.

**Deliverables:** this context file, benchmark protocol/run manifest and a source-reading note.

**Exit:** reproducible plain decode/prefill and known reference behavior for a selected model.

### Stage 1 — Instrumentation and execution-plan foundation

Measure operation and request costs separately: prefill, decode, transfer, sampling and synchronization. Record memory by resource class/tier and expose backend capabilities.

**Exit:** benchmark output explains where time and memory are spent; repeated runs include complete provenance.

### Stage 2 — AMD multi-row verification research

Validate whether a candidate model exposes a usable MTP/draft path. Prototype multi-row target verification through existing ggml/HIP infrastructure. Measure candidate widths and workspace. Keep target-only generation as oracle.

**Exit:** committed tokens/s improves on a representative workload without correctness regressions; width one remains available.

### Stage 3 — Adaptive controller

Add a small online cost/acceptance estimator. Select width and draft method from measured behavior, bound memory and exploration, and log strategy decisions.

**Exit:** policy falls back safely when speculation loses and improves on a fixed-width baseline for at least one representative workload suite.

### Stage 4 — Backend execution optimizations

Evaluate HIP Graph replay for stable rounds. Profile hot quantized GEMM/attention/GDN operations. Retain ggml kernels unless custom kernels demonstrate an advantage. Store gfx1201 tuning outside core.

**Exit:** measured dispatch/kernel improvement without memory instability or numerical drift.

### Stage 5 — Memory and session optimizations

Integrate speculative buffers with global memory accounting. Evaluate supported KV precision and host-backed KV. Add exact-prefix reuse and safe checkpoint identity.

**Exit:** stable long-context runs with bounded memory and verified state correctness.

### Stage 6 — CPU backend research (separate track)

Evaluate multi-row verification on the Ryzen 7 9700X. Profile weight bandwidth, cache behavior, SIMD utilization and thread scheduling. Compare ordinary decode, batched verification and speculative decode.

Candidate techniques: AVX-512 and available VNNI instructions (verify actual runtime support), fused dequantization/accumulation, cache-aware quantized GEMM/GEMV, batched multi-row verification, persistent worker pools, preallocated buffers and CPU-specific adaptive scheduling.

**Exit:** measured improvement for a named workload; otherwise retain simpler decode.

### Stage 7 — Intel backend evaluation

Only after AMD/CPU contracts stabilize and a concrete Intel target exists. Avoid speculative implementation without a test device and benchmark environment.

## 9. Benchmark and validation plan

### 9.1 Workload suite

Retain representative cases for short chat, long-form generation, code, structured JSON, repeated-prefix prompts, long-context retrieval and a hybrid attention/recurrent model where supported.

Each case must define prompt, prompt token count, output limit, sampling, context and correctness expectation.

### 9.2 Required metrics

| Category | Metrics |
|---|---|
| User experience | TTFT, median/p95 inter-token latency, total latency |
| Throughput | Prefill tok/s, decode tok/s, committed tok/s |
| Speculation | Draft/verify time, accepted/proposed tokens, tokens/round, fallback rate |
| Compute | Kernel time by operation, dispatch overhead, synchronization wait |
| Memory | VRAM/host peak, workspace, KV bytes, transfer bytes, cache hit/miss |
| CPU | Utilization, cycles, instructions, cache misses, bandwidth, thread scaling |
| Correctness | Output/token equivalence, logits tolerance, state rollback/commit |
| Reproducibility | Model/prompt hashes, source revisions, compiler/runtime/driver, flags, clocks |

Do not report only aggregate tokens/s. Throughput may improve while TTFT, tail latency or memory use worsens.

### 9.3 Experimental controls

- Freeze model hashes, quantization, tokenizer, template and prompts.
- Record exact source revisions and build flags.
- Warm up and run multiple repetitions.
- Separate cold start, warm prefill and steady-state decode.
- Record GPU clocks/power/temperature where available.
- Report median and spread, not only best run.
- Run correctness tests before accepting performance results.
- Keep baseline and optimized runs on the same environment.

### 9.4 Acceptance rule

Accept an optimization only when correctness remains within contract, gains repeat, the named workload/configuration is clear, memory/latency regressions are documented and fallback behavior is safe. Never copy FLYX benchmark numbers into Infer performance claims.

## 10. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Treat NVIDIA numbers as AMD predictions | Benchmark on RX 9070; publish device-specific results |
| Assume every model supports a draft method | Capability probe and explicit adapter support |
| Speculation increases latency | Adaptive controller and ordinary-decode fallback |
| Incorrect state rollback | Explicit commit/rollback contract and reference tests |
| CUDA assumptions leak into core | Backend execution capabilities and model-neutral plans |
| Custom low-bit kernels alter numerics | Reference comparisons and per-format validation |
| Speculative memory oversubscription | Global reservations, leases and workspace limits |
| Premature abstraction | Implement only after a real vertical slice exists |
| CPU speculation is assumed to help | Separate CPU experiments and cost model |
| Benchmark cherry-picking | Fixed suite, full run manifest and repetitions |

## 11. Constraints and non-goals

- Do not port FLYX wholesale.
- Do not replace ggml/llama.cpp compute reuse without evidence.
- Do not implement CUDA as part of the AMD-first product baseline.
- Do not treat FLYX's CPU reference backend as optimized CPU inference.
- Do not implement MTP/DFlash2/DSpark before model and backend validation.
- Do not put GPU-specific kernel selection or SKU tuning in Infer core.
- Do not weaken ownership, lease, fence or numerical correctness for speed.
- Do not make speculation mandatory.
- Do not set targets based only on upstream marketing or benchmark tables.

## 12. Immediate learning checklist

- [ ] Pin and record the FLYX commit/release.
- [ ] Read architecture and runtime ownership documentation.
- [ ] Trace the round chooser and cost model.
- [ ] Trace draft → verify → accept/reject → state commit.
- [ ] Read numerical tests for output and recurrent-state equivalence.
- [ ] Reproduce a published workload if compatible hardware is available.
- [ ] Record Infer baseline for representative dense and MoE/hybrid models where supported.
- [ ] Verify draft/MTP metadata in candidate model artifacts.
- [ ] Prototype multi-row verification without changing production APIs.
- [ ] Document measured AMD-specific limitations and opportunities.

## 13. References

### FLYX upstream

- [Repository and README](https://github.com/enwove/flyx)
- [Architecture design](https://github.com/enwove/flyx/blob/main/docs/design/architecture.md)
- [Numerical design](https://github.com/enwove/flyx/blob/main/docs/design/numerics.md)
- [Tree verification design](https://github.com/enwove/flyx/blob/main/docs/design/tree-verification.md)
- [Benchmark methodology](https://github.com/enwove/flyx/blob/main/docs/benchmarks.md)
- [Model support matrix](https://github.com/enwove/flyx/blob/main/docs/models.md)
- [Speculation chooser](https://github.com/enwove/flyx/blob/main/core/speculation/chooser.cpp)
- [Round cost model](https://github.com/enwove/flyx/blob/main/core/speculation/round_costs.cpp)
- [CUDA backend](https://github.com/enwove/flyx/tree/main/backends/cuda)
- [CPU reference backend](https://github.com/enwove/flyx/tree/main/backends/cpu_ref)

### Infer design

- [Reference architecture](../REFERENCE_ARCHITECTURE.md)
- [Technical requirements](../TECHNICAL_REQUIREMENTS.md)
- [Phase 1 MVP design](../PHASE_1_MVP_DESIGN.md)
- [Phase 1 component designs](../PHASE_1_COMPONENT_DESIGNS.md)

Upstream paths, symbols, model support and benchmark values can change. Inspect the pinned FLYX release/commit before implementation. Treat README/benchmark values as project-reported evidence, not independent validation.

## 14. Decision summary

**Adopt as learning priorities:** adaptive speculative cost model, multi-row verification, numerical/state correctness contracts, prompt reuse and explicit memory accounting.

**Evaluate on AMD first:** model-supported MTP/drafter integration, HIP multi-row verification, HIP Graph replay, quantized GEMM/attention/GDN hot spots and KV precision.

**Keep as a separate CPU research track:** AVX-512 quantized kernels, batched verification, persistent execution plans and CPU-specific adaptive scheduling.

**Defer:** custom low-bit kernels, persistent snapshots, complex tree speculation, Intel GPU implementation and multi-GPU design until a measured use case justifies them.

Guiding principle: **portable policy, backend-specific execution, model-declared capabilities, and measured optimization guarded by correctness.**
