# CPUInfer language and framework context

- **Status** Rust runtime implemented with target-host performance acceptance pending
- **Scope** CPUInfer on Linux x86-64, with the Ryzen 7 9700X and 64 GB DDR5-5600 as the primary validation system

## Decision

CPUInfer uses **stable Rust and Cargo** for the runtime, CLI, tests, and benchmark tools. The Cargo package provides a library and a CLI. Modules separate model and kernel responsibilities. Extract a crate when a component gains an independent consumer or needs a separate dependency boundary. [Developer setup](RUST_IMPLEMENTATION_WALKTHROUGH.md)

## Current evidence and performance

The MVP maps a pinned Qwen3-0.6B Q8_0 GGUF read-only, preallocates request state, and uses a persistent worker pool. Its dense executor prefills one token at a time. Scalar, AVX2, and AVX-512 passed the recorded correctness fixtures on the available EPYC environment. Throughput and physical-core versus SMT scaling on the Ryzen 9700X still require measurement. [Validation instructions](README.md) · [Executor](../../src/model/qwen.rs) · [Kernels](../../src/kernels.rs)

Stable Rust has the x86 intrinsics and runtime feature detection needed to implement the existing SIMD kernels. Rust 1.89 stabilized relevant AVX-512 intrinsics and target features. Use a pinned stable toolchain, compile the application for a portable x86-64 baseline, and apply `#[target_feature]` to specialized functions with runtime checks for every required feature. Keep the fallback available wherever the baseline binary runs. [Rust release notes](https://doc.rust-lang.org/releases.html#version-1890-2025-08-07) · [Rust x86 feature detection](https://doc.rust-lang.org/std/arch/macro.is_x86_feature_detected.html) · [Rust F16C conversion](https://doc.rust-lang.org/core/arch/x86_64/fn._mm_cvtph_ps.html)

Measure throughput on the target host. Reading approximately 0.64 GB from DRAM per decode token at 150 tokens/s would require roughly 96 GB/s. Dual-channel DDR5-5600 has a theoretical peak of 89.6 GB/s. File size is a proxy and cache reuse affects actual traffic. Profile weight reads, KV access, and synchronization before changing decode kernels. For prefill, evaluate processing multiple prompt tokens per matrix operation to reuse weights. Measure each change separately so the evidence identifies which improvement affected throughput.

## Runtime components and dependencies

| Responsibility | Implementation | Invariants |
|---|---|---|
| GGUF loading and hashing | Checked parser over read-only mapped bytes with `memmap2` and RustCrypto `sha2` | Pinned artifact and hash, bounded and checked tensor offsets and strides, rejection diagnostics, and borrowed weights. The model owns the mapping and its backing file stays immutable during use. |
| Tokenization and detokenization | Qwen pre-splitting with `fancy-regex` and byte-level BPE | Preserve exact token IDs, including Unicode, whitespace, digits, and punctuation. |
| Scalar, AVX2, and AVX-512 kernels | Safe scalar code and isolated `std::arch` modules with validated Q8_0 and F32 views | Maintain binary16 scale conversion, signed weight bytes, alignment, tails, SIMD feature gates, and scalar fallback. |
| Execution and state | Qwen3 executor, persistent worker pool, and per-session KV and scratch buffers | Preserve bounded memory, cancellation boundaries, deterministic greedy sampling, and allocation-free steady-state decode. |
| CLI, diagnostics, and JSONL | Cargo binary, typed configuration, `serde`, `serde_json`, and a small Linux platform module | Preserve streaming, error codes, build provenance, phase timings, and affinity-aware thread sweeps. |
| Regression tests | Cargo unit and integration tests | Validate pinned token and greedy-output fixtures. Compare full SIMD logits against the scalar session within fixed tolerances. |

Optional vendor libraries can be integrated through a Rust adapter to their published interfaces. Decide based on the specific operation, library version, and measured workload. [memmap2](https://docs.rs/memmap2/latest/memmap2/struct.MmapOptions.html) · [RustCrypto sha2](https://docs.rs/sha2/latest/sha2/) · [fancy-regex](https://docs.rs/fancy-regex/latest/fancy_regex/) · [Cargo dependencies](../../Cargo.toml)

## Extendability with one language

| Extension point | Default boundary | Lifecycle |
|---|---|---|
| Model architecture, format, tokenizer | Typed Rust adapters | Register built-in options explicitly. A model adapter declares its computation and state layouts. Validate the file and prepare state before generation. |
| Compute providers | Rust trait for capabilities and preparation, and a prepared function table or concrete implementation for execution | Pick the provider using operation, shape, dtype, quantization layout, available ISA, memory constraints, and thread policy. Invoke it with borrowed views and preallocated outputs. Choose fallback during preparation. |
| Sampling and stopping | Rust strategies | Run against native logits and session state with deterministic defaults. |
| AOCL-DLP, AOCL-BLAS, or ZenDNN | Optional Rust provider adapter | Add only for a concrete supported operation. Use current library headers for bindings if needed. Confirm layouts, quantization semantics, threading, preparation costs, and target-host benefit. |
| Independently installed reporters and request-level hooks | Optional Extism host in Rust, with Rust plugins as the first-party convention | Pass small, versioned messages outside inference loops. The first candidate is a benchmark reporter using completed JSONL records. Keep the built-in report available when an extension fails. |

Use the DeepSeek Harness pattern of explicit registration and declared capabilities. The native registry satisfies model and compute extensibility as soon as callers can add a Rust implementation and recompile. Extism provides independent deployment when there is a concrete hook to expose. Its buffer-based interface is suitable for small request-level messages. Use Rust PDK plugins if first-party runtime extensions are needed. Keep Extism disabled in the default build and set guest access and execution bounds when enabling it. Defer a public shared-library ABI until an independently versioned native provider needs one. [DeepSeek Harness services](https://deepseek-harness.github.io/deepseek-harness/en/develop/framework/service) · [Extism plugin development](https://extism.org/docs/quickstart/plugin-quickstart/) · [Extism memory](https://extism.org/docs/concepts/memory/) · [Backend research](../research/BACKEND_RESEARCH.md)

## Validation and performance gates

| Gate | Evidence |
|---|---|
| Model and CLI correctness | Token IDs and greedy output match pinned fixtures. Malformed artifacts, context and memory limits, cancellation, and logit capture pass the real-model suite. |
| Native kernel correctness | Scalar and SIMD kernels pass edge-case tests. Supported SIMD sessions preserve greedy tokens and match scalar logits within fixed tolerances. Test fallback and allocation-free steady-state decode. |
| Ryzen performance | Measure prefill, decode, p95 inter-token latency, startup, and peak RSS on the Ryzen 9700X. Use the 1/2/4/8/16-thread sweep and save the raw JSONL. |
| Further optimization | Evaluate tiled prefill, decode kernels, weight packing, or optional providers against a measured baseline. Record end-to-end gains, preparation costs, memory, and numerical differences. |

Use matching model hash, sampler, prompt and generation lengths, context, CPU affinity, and thread settings when comparing builds. Record warm runs and startup separately. [Benchmark plan](BENCHMARK_PLAN.md) · [Implementation roadmap](IMPLEMENTATION_ROADMAP.md)
