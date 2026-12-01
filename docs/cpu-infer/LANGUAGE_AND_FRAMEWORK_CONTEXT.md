# CPUInfer language and framework context

- **Status** Proposed architecture decision
- **Date** 2026-12-01
- **Scope** CPUInfer on Linux x86-64, with the Ryzen 7 9700X and 64 GB DDR5-5600 as the primary validation system
- **Implementation baseline** C++20 CPUInfer at commit [`127e610`](https://github.com/tmasabari/Infer/commit/127e61088cefe1fc95a35e7143e3ea4c0e966d0a)

## Decision

Use **Rust and Cargo for the application and provider contracts**, **the existing C++20 engine for the first native backend**, and **Extism as an optional runtime for independently installed extensions**. Keep Qwen3 inference on the built-in native path. Put plugin boundaries where an implementation has a reason to vary, and choose each implementation before entering the inference loop.

This approach makes the engine easier to extend while preserving a measured baseline for the cost of the Rust boundary. Rust owns application policy and resource lifetimes. The C++ backend initially retains the GGUF parser, model execution, kernels, scratch buffers, KV cache, and worker pool. New Rust-native compute can evolve behind the same contracts after there is evidence for a port.

## Current evidence and performance constraints

The MVP loads a pinned Qwen3-0.6B Q8_0 GGUF, maps weights read-only, and preallocates request state. Its dense executor prefills one token at a time and projects groups of matrix rows through a persistent worker pool. Scalar, AVX2, and AVX-512 modes passed the recorded correctness fixtures on the available EPYC environment. Target-host performance and physical-core versus SMT scaling still require measurements on the 9700X. [MVP and validation instructions](README.md) · [Executor](../../src/cpu-infer/executor.cpp) · [Kernel interface](../../src/cpu-infer/kernels.hpp)

Decode and prefill have different bottlenecks. For batch-one decode, quantify weight traffic, KV access, worker synchronization, and kernel time. As a sizing example, reading roughly 0.64 GB of model data from DRAM for each token at 150 tokens/s would require about 96 GB/s. Dual-channel DDR5-5600 has a theoretical peak of 89.6 GB/s. The file size is a proxy for weight traffic, and cache reuse changes actual DRAM traffic. This estimate explains why the target needs a measured weight-traffic strategy. For prefill, prototype processing multiple prompt tokens per matrix operation so those tokens can reuse weight reads.

## Language choices

| Language | Recommended role | Performance and maintenance considerations |
|---|---|---|
| **Rust** | CLI, configuration, request lifecycle, provider registration, safe tensor and session interfaces | Ownership and lifetimes can express mapped-weight borrows and session cleanup. Stable Rust supports runtime x86 capability detection and AVX-512 intrinsics. Keep unsafe SIMD and FFI code within audited modules. |
| **C++20** | Existing native runtime, SIMD kernels, and adapters to native compute libraries | Preserves the validated numerical path and model fixtures. A single small bridge keeps ownership and exception handling reviewable during the migration. |
| **C** | Interoperability contract for Rust, C++, and future separately shipped native providers | Use a versioned C ABI, fixed-width fields, `repr(C)` structures, and opaque handles. Keep rich native types within the language that owns them. |
| **Assembly** | Individual kernels with a demonstrated target-host advantage | Consider only after profiling and inspecting compiler output. Cover the ISA-specific implementation with the same correctness and tail tests as the portable path. |
| **Python** | Benchmark orchestration and reference checks | The existing scripts are practical for repetition, affinity, correctness comparison, and report generation. The application executes inference in native code. |

Rust 1.89 stabilized AVX-512 target features and intrinsics. Use a supported stable toolchain pinned by the implementation and keep process-wide target flags compatible with the scalar fallback. Select SIMD implementations using the instruction features available to the running process. [Rust release notes](https://doc.rust-lang.org/releases.html#version-1890-2025-08-07) · [Rust x86 feature detection](https://doc.rust-lang.org/std/arch/macro.is_x86_feature_detected.html) · [Rust FFI layout guidance](https://doc.rust-lang.org/nomicon/other-reprs.html)

## Framework and dependency choices

| Layer | Choice | Adoption criteria |
|---|---|---|
| Application and packaging | Cargo workspace, ordinary Rust modules, typed traits, and an explicit startup registry | Begin with CLI, core, and native bridge boundaries. Use crates where a boundary needs isolated dependencies, ownership, or independent tests. Pin the Rust toolchain and commit the application lockfile. |
| Native build | Existing CMake targets and Ninja for C++ | Cargo can invoke or consume the CMake-built native library. Keep one source and build definition for the existing kernels so both CLIs exercise the same code. |
| Default inference | Specialized native executor and its scalar/SIMD kernels | Keep runtime dispatch, mapped weights, preallocated scratch and KV, and a single owner of compute threads. Specialization remains appropriate for the current dense model. |
| Optional native math | AOCL-DLP, AOCL-BLAS, ZenDNN LowOHA | Benchmark AOCL-DLP for candidate low-precision GEMM, AOCL-BLAS for dense GEMM, and ZenDNN for candidate direct primitives. Verify exact data types, GGUF block/scale layout, strides, alignment, operator semantics, and thread behavior for the selected library version. Account for packing, conversion, and temporary memory in every comparison. |
| Broader inference libraries | llama.cpp for reference comparisons, Candle as a candidate for a future parallel backend | Evaluate a broader backend when model coverage warrants it. Test the precise model and quantization and keep provider-specific layouts behind its adapter. |
| Sandboxed extensions | Extism Rust host SDK behind a Cargo feature | Load a configured plugin for coarse-grained hooks such as completed benchmark reporting. Small, versioned messages are appropriate for Extism's buffer-based call interface. |
| Typed component ecosystem | Wasmtime Component Model and WIT as a future option | Revisit if independently published plugins need several typed import/export interfaces or composition. A single report hook is a sufficient initial contract. |

Framework documentation and upstream references are linked here. [Cargo workspaces](https://doc.rust-lang.org/cargo/reference/workspaces.html) · [AOCL-DLP](https://www.amd.com/en/developer/aocl/dlp.html) · [AOCL-BLAS](https://github.com/amd/AOCL-LibBLAS) · [ZenDNN](https://github.com/amd/ZenDNN) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · [Candle](https://github.com/huggingface/candle) · [Extism host SDK](https://extism.org/docs/quickstart/host-quickstart/) · [WIT](https://component-model.bytecodealliance.org/design/wit.html)

## Extension boundaries

| Responsibility | Initial boundary | Ownership and execution rules |
|---|---|---|
| Request lifecycle, cancellation, limits, and diagnostics | Native application core | The host validates configuration and budgets. The backend owns its worker pool, model resources, and mutable session state. Cancellation is handled at safe operation or token boundaries, with workers drained before state is released. |
| Model architecture, artifact reader, tokenizer, and execution policy | Built-in typed adapters | Keep model-specific shape and state semantics in adapters. Validate them before preparing a session. Use native sampling and stopping strategies for per-token work and preserve the existing deterministic behavior during migration. |
| Native compute providers | Built-in functions or function tables selected during preparation | Match operation, tensor and quantization layouts, shape, ISA, memory placement, and thread policy. Give each provider borrowed views and preallocated outputs. Select a compatible implementation before state mutation. |
| Reporters and exporters | Optional Extism hooks at request or benchmark boundaries | Pass limited metadata or completed run records. Keep model buffers, KV state, and full logits native. Optional extension failures are reported separately so completed inference results remain available. |
| Separately distributed native libraries | Future versioned C ABI | Load only trusted native code. Pin the library for the lifetime of its handles. Check API version and declared capabilities before binding it to a session. |

DeepSeek Harness provides a useful pattern for explicit registration, declared dependencies, and lifecycle. Apply that pattern to model and provider selection at startup and to a small set of named extension hooks. Extism manages and copies byte buffers at its call boundary, so invoke a reporter once per completed benchmark run outside measured inference intervals. Keep the extension feature off by default. When enabled, apply configured memory and execution bounds and grant only the access required by the hook. A local benchmark reporter needs no filesystem or network access from the guest. [DeepSeek Harness services](https://deepseek-harness.github.io/deepseek-harness/en/develop/framework/service) · [Extism memory](https://extism.org/docs/concepts/memory/) · [Extism manifest](https://extism.org/docs/concepts/manifest/)

## Native bridge contract

- Expose model open and close, session create and release, tokenization and detokenization, prefill, and one decode step. Include sampling and stop decisions on the native side initially so ordinary decode calls can return token IDs and bounded output chunks. Make full logits available through a separate validation path.
- Each handle has one allocator and one corresponding destructor. A model outlives its sessions. Document pointer lifetimes, lengths, alignment, and whether output remains valid across another call. Convert native exceptions and errors to explicit status values at the boundary.
- Resolve optional providers before executing an operation. If an execution error leaves session state uncertain, fail the request and release the session. Initialize one thread-pool owner for each execution path to avoid oversubscription.
- A per-row dot product may remain an internal native function. Any published compute-provider ABI should pass a matrix operation or a range of rows per call. Keep runtime discovery, logging, serialization, and heap allocation outside steady-state decode.

## Implementation order and evidence

| Step | Change | Evidence to collect |
|---|---|---|
| 1. Capture the baseline | Build the pinned C++ MVP in release mode on the 9700X. Run the reference fixtures and the physical-core/SMT thread sweep. | Model hash, compiler and flags, ISA, thread affinity, context, prompt and generation lengths, raw run records, and repeated measurements. |
| 2. Introduce the Rust host | Add the narrow native bridge and run the same C++ backend through a Rust CLI and registry. | Compare token IDs, greedy output, logits, diagnostics, context and memory rejection, and cancellation. Confirm that the bridge adds no steady-state tensor copies or avoidable allocations. |
| 3. Improve the two inference paths | Prototype tiled or multi-token prefill using native GEMM. Profile decode and test weight packing, Q8 dot kernels, and different worker counts before investigating alternate quantization. | Record changes in prefill throughput and TTFT, decode throughput and p95 inter-token latency, peak RSS, and preparation costs. Compare exact kernel semantics and model output within the existing fixture tolerances. |
| 4. Add one optional plugin | Run a versioned Extism benchmark reporter on completed records. | The default build works without Extism. A compatible reporter can be enabled independently, and an invalid or failing reporter leaves the built-in result available. |
| 5. Revisit additional ports and providers | Evaluate selected Rust intrinsics, assembly, or vendor math when profiling identifies a specific operation and shape. | Adopt based on measured improvements in relevant model workloads, plus correctness and maintainability of the proposed integration. |

For bridge comparisons, use the same artifact, templates, sampler, compiler settings for native code, workload lengths, and CPU affinity. Measure warm and cold startup separately, run paired repetitions on the same host, and review any throughput or resource change outside normal run-to-run variation. Validate short and longer prompts and contexts as described in the benchmark plan. Record provider and configuration in the run output so results remain attributable. [Benchmark plan](BENCHMARK_PLAN.md) · [Implementation roadmap](IMPLEMENTATION_ROADMAP.md)
