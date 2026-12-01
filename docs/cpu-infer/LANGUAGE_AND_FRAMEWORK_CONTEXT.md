# CPUInfer language and framework context

- **Status** Rust port implemented with target-host performance acceptance pending
- **Scope** CPUInfer on Linux x86-64, with the Ryzen 7 9700X and 64 GB DDR5-5600 as the primary validation system
- **Implementation baseline** C++20 CPUInfer at [commit `127e610`](https://github.com/tmasabari/Infer/commit/127e61088cefe1fc95a35e7143e3ea4c0e966d0a)

## Decision

Use **stable Rust and Cargo as the sole maintained implementation language and build system for CPUInfer**. Port the CLI, GGUF loader, tokenizer, executor, worker pool, scalar and SIMD kernels, and first-party test and benchmark tools. Start with one Cargo package with a library and a CLI. Use modules and an explicit provider registry. Extract a crate when a component gains an independent consumer or needs a separate dependency boundary.

The C++ MVP is the migration reference. Keep its pinned revision available for side-by-side validation. Once the Rust engine passes the parity and performance gates, make it the default and remove the first-party C++ and CMake build path from the active branch. Move the Python acceptance and thread-sweep scripts into Rust tests and benchmark commands so repository contributors can use one toolchain. llama.cpp remains an external reference tool for fixture regeneration and comparison.

## Current evidence and performance

The MVP maps a pinned Qwen3-0.6B Q8_0 GGUF read-only, preallocates request state, and uses a persistent worker pool. Its dense executor prefills one token at a time. Scalar, AVX2, and AVX-512 passed the recorded correctness fixtures on the available EPYC environment. Throughput and physical-core versus SMT scaling on the Ryzen 9700X still require measurement. [MVP validation instructions](README.md) · [Baseline executor](https://github.com/tmasabari/Infer/blob/127e61088cefe1fc95a35e7143e3ea4c0e966d0a/src/cpu-infer/executor.cpp) · [Baseline kernels](https://github.com/tmasabari/Infer/blob/127e61088cefe1fc95a35e7143e3ea4c0e966d0a/src/cpu-infer/kernels.cpp)

Stable Rust has the x86 intrinsics and runtime feature detection needed to implement the existing SIMD kernels. Rust 1.89 stabilized relevant AVX-512 intrinsics and target features. Use a pinned stable toolchain, compile the application for a portable x86-64 baseline, and apply `#[target_feature]` to specialized functions with runtime checks for every required feature. Keep the fallback available wherever the baseline binary runs. [Rust release notes](https://doc.rust-lang.org/releases.html#version-1890-2025-08-07) · [Rust x86 feature detection](https://doc.rust-lang.org/std/arch/macro.is_x86_feature_detected.html) · [Rust F16C conversion](https://doc.rust-lang.org/core/arch/x86_64/fn._mm_cvtph_ps.html)

Measure throughput on the target host. Reading approximately 0.64 GB from DRAM per decode token at 150 tokens/s would require roughly 96 GB/s. Dual-channel DDR5-5600 has a theoretical peak of 89.6 GB/s. File size is a proxy and cache reuse affects actual traffic. Profile weight reads, KV access, and synchronization before changing decode kernels. For prefill, evaluate processing multiple prompt tokens per matrix operation to reuse weights. Measure those improvements separately from porting so changes can be attributed.

## Port inventory and dependencies

| Current responsibility | Rust implementation | Preserve in the port |
|---|---|---|
| GGUF parsing, `mmap`, and OpenSSL SHA-256 | Checked parser over read-only mapped bytes, `memmap2` for mapping, and RustCrypto `sha2` for artifact identity | Pinned artifact and hash, file and metadata limits, checked offsets and strides, rejection diagnostics, and borrowed weight views. An owner keeps the mapping alive while tensor views are in use and documents the requirement for immutable backing storage. |
| PCRE2 and byte-level BPE | Port the Qwen pretokenization rules and BPE algorithm. Evaluate `fancy-regex` as the Rust implementation of the existing Unicode split pattern. | Anchored splitting with negative lookahead, byte mapping, merge ranks, endings, and exact token IDs. Test English, Tamil, combining characters, whitespace, digits, and punctuation. Treat regex crate support as a starting point for compatibility testing. |
| Scalar, AVX2, and AVX-512 kernels | Safe scalar code and isolated `std::arch` modules with prevalidated Q8_0 and F32 views | Operation order where relevant, binary16 scale conversion, signed weight bytes, alignment, tails, SIMD feature gates, and the scalar fallback. Preserve FMA behavior within fixture tolerances. Use Rust's F16C vector conversion and extract the needed lane if the C++ scalar intrinsic has a different Rust API. |
| Execution, work distribution, and state | Rust executor and one persistent worker pool. The model owns its mapping, and each session owns preallocated KV and scratch buffers. | Fixed dense model computation, bounded state, cancellation boundaries, deterministic greedy sampling, and zero avoidable allocations or tensor copies during steady-state decode. |
| CLI, process diagnostics, and JSONL | Cargo binary, typed configuration, `serde` and `serde_json`, and a small Linux platform module | Current commands, flags and precedence, stdout streaming, error categories and exit behavior, provenance, phase timings, and affinity-aware thread sweeps. |
| C++ test binaries and Python harnesses | Cargo unit and integration tests plus the benchmark CLI | Checked-in fixture metadata and expected outputs. Refresh full-logit fixtures using the pinned upstream llama.cpp build and the reference helper at the baseline revision. Record model hashes, tool revisions, and comparison tolerances. |

The Cargo build uses Rust dependencies for SHA-256 and tokenizer pre-splitting. Linux system libraries remain available through the Rust standard library or a platform adapter. Optional vendor libraries can be consumed through a feature-gated Rust adapter to their published interfaces. Vendor binaries are external dependencies, so their integration adds an ABI and compatibility responsibility without requiring a first-party C or C++ implementation. [memmap2](https://docs.rs/memmap2/latest/memmap2/struct.MmapOptions.html) · [RustCrypto sha2](https://docs.rs/sha2/latest/sha2/) · [fancy-regex](https://docs.rs/fancy-regex/latest/fancy_regex/) · [Cargo workspaces](https://doc.rust-lang.org/cargo/reference/workspaces.html)

## Extendability with one language

| Extension point | Default boundary | Lifecycle |
|---|---|---|
| Model architecture, format, tokenizer | Typed Rust adapters | Register built-in options explicitly. A model adapter declares its computation and state layouts. Validate the file and prepare state before generation. |
| Compute providers | Rust trait for capabilities and preparation, and a prepared function table or concrete implementation for execution | Pick the provider using operation, shape, dtype, quantization layout, available ISA, memory constraints, and thread policy. Invoke it with borrowed views and preallocated outputs. Choose fallback during preparation. |
| Sampling and stopping | Rust strategies | Run against native logits and session state with deterministic defaults. |
| AOCL-DLP, AOCL-BLAS, or ZenDNN | Optional Rust provider adapter | Add only for a concrete supported operation. Use current library headers for bindings if needed. Confirm layouts, quantization semantics, threading, preparation costs, and target-host benefit. |
| Independently installed reporters and request-level hooks | Optional Extism host in Rust, with Rust plugins as the first-party convention | Pass small, versioned messages outside inference loops. The first candidate is a benchmark reporter using completed JSONL records. Keep the built-in report available when an extension fails. |

Use the DeepSeek Harness pattern of explicit registration and declared capabilities. The native registry satisfies model and compute extensibility as soon as callers can add a Rust implementation and recompile. Extism provides independent deployment when there is a concrete hook to expose. Its buffer-based interface is suitable for small request-level messages. Use Rust PDK plugins if first-party runtime extensions are needed. Keep Extism disabled in the default build and set guest access and execution bounds when enabling it. Defer a public shared-library ABI until an independently versioned native provider needs one. [DeepSeek Harness services](https://deepseek-harness.github.io/deepseek-harness/en/develop/framework/service) · [Extism plugin development](https://extism.org/docs/quickstart/plugin-quickstart/) · [Extism memory](https://extism.org/docs/concepts/memory/) · [Backend research](../research/BACKEND_RESEARCH.md)

## Migration order and acceptance gates

| Step | Change | Evidence |
|---|---|---|
| 1. Capture the baseline | Pin the artifact, C++ build, fixture inputs, expected tokens, and baseline run records. | Reproducible release benchmarks and a 1/2/4/8/16-thread sweep on the Ryzen 9700X. Preserve raw JSONL and reference-fixture provenance. |
| 2. Implement a scalar Rust path | Port loading, tokenization, session state, scalar operators, and CLI behavior. | The supported model opens and produces matching token IDs and greedy output. Invalid artifacts, configured memory and context limits, cancellation, and output formats have equivalent behavior. Compare logits against the published fixture tolerances. |
| 3. Port the SIMD and threading paths | Implement the baseline AVX2 and AVX-512 kernels and their dispatch. Port the worker pool and phase diagnostics. | Compare scalar and SIMD on kernel edge cases and full-model fixtures. Confirm fallback and forced-ISA behavior, cancellation, and allocation-free steady-state decode. Compare prefill, decode, p95 inter-token latency, startup, and peak RSS with the pinned C++ run. |
| 4. Switch the default | Make Cargo the maintained build and migrate first-party test and benchmark tooling. | The default Rust build and tests require no C++ compiler, OpenSSL, PCRE2, or optional compute library. The target-host measurements show equivalent or better performance for the representative workloads, within observed run-to-run variation. |
| 5. Improve and extend | Introduce separately measured tiled prefill, decode kernel or quantization work, or an optional provider or reporter where a real use case warrants it. | Record correctness, end-to-end throughput, peak memory, preparation costs, and the overhead of any new boundary with the applicable feature enabled and disabled. |

Measure the port and the C++ baseline on the same host with matching model hash, sampler, prompt and generation lengths, context, CPU affinity, and thread settings. Compare warm runs and startup separately. Keep numerical, performance, and maintainability evidence in the existing benchmark format. [Benchmark plan](BENCHMARK_PLAN.md) · [Implementation roadmap](IMPLEMENTATION_ROADMAP.md)
