# Infer CPU Inference — Product Requirements

**Status:** Proposed product baseline | **Version:** 0.1 | **Date:** 2026-12-01

**Scope:** CPU-native inference. This track complements the [GPU product requirements](../gpuinfer/PRODUCT_REQUIREMENTS.md) and does not replace the GPU-first product baseline. Requirements and acceptance below describe intended behavior, not implemented capabilities.

## 1. Product vision

Enable developers and local-AI enthusiasts to run a supported small language model locally on a consumer CPU with predictable memory use, useful diagnostics, and reproducible performance measurements. The first target is one dense model and one interactive sequence on an AMD Ryzen 7 9700X running native Ubuntu Linux.

The first model artifact and its precise GGUF architecture and quantization remain to be selected and validated. Qwen3.5-0.8B is a candidate, not claims of compatibility.

## 2. Users and jobs

The primary user is a technically capable local-AI developer who wants to run and evaluate a small model on available CPU and RAM. The product should let them inspect model compatibility, generate text, understand memory and latency, and compare configurations without requiring a GPU or cloud service.

## 3. Product principles

1. **Local-first:** inference and default diagnostics require no remote service; prompt text is not logged by default.
2. **Correctness before speed:** compare model outputs with a trusted reference before accepting an optimized path.
3. **Explicit support:** validate the exact model, tensor types, quantization and tokenizer; reject unsupported combinations with actionable errors.
4. **Bounded resources:** set context and generation limits and check memory capacity before execution.
5. **Evidence-led performance:** separate prefill and decode and retain model, hardware, configuration and build provenance.
6. **Portable fallback:** detect process-visible CPU features at runtime and retain a scalar execution path.
7. **Performance with evidence:** optimize end-to-end workloads, not isolated kernel numbers.
8. **Memory is a product capability:** pinned RAM, pageable RAM and storage are distinct tiers.
9. **Predictability over magic:** expose residency, budgets and transfer costs; prevent pathological paging.
10. **Model independence:** model-specific behavior belongs behind adapters and declared capabilities.
11. **Backend independence:** product/core logic must not depend directly on HIP, CUDA or platform APIs.
12. **Simple first release:** one process, one host, one CPU, one loaded model.
13. **Reproducibility:** benchmarks identify model, quantization, build, hardware, workload, cache state and memory minima.

## 4. MVP requirements

CPU identifiers are independent of GPU `PR-*` identifiers.

| ID         | Requirement                               | Acceptance outcome                                                                                                                                                                         |
| ---------- | ----------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| CPU-PR-001 | Load one selected dense GGUF model on CPU | Named artifact, architecture, required tensors and quantization validate; unsupported or malformed inputs fail with a useful diagnostic.                                                   |
| CPU-PR-002 | Generate locally for one request          | Fixed prompt is tokenized, prefilled and decoded with incremental output, EOS and a configured output limit; resources are released on completion or failure.                              |
| CPU-PR-003 | Preserve model behavior                   | Scalar operators and full-model fixture logits match a trusted reference within documented tolerances using identical model, tokens and settings; deterministic greedy tokens are checked. |
| CPU-PR-004 | Bound memory and context                  | Context and KV capacity are checked before execution; request allocations are bounded and steady-state decode performs no avoidable allocations.                                           |
| CPU-PR-005 | Select safe CPU execution paths           | Runtime feature detection selects only supported kernels; scalar fallback works and selected kernel and reason are observable.                                                             |
| CPU-PR-006 | Support reproducible local operation      | CLI exposes model path, prompt, limits and thread count; invalid configuration and unsupported models fail clearly; cancellation ends at a safe token boundary.                            |
| CPU-PR-007 | Report performance and provenance         | Record prefill and decode separately, including latency, token counts, memory, model hash, quantization, hardware, build, thread settings and selected kernels.                            |
| CPU-PR-008 | Validate useful threading choices         | Correct output is checked and measurements recorded for 1, 2, 4, 8 and 16 threads on the target host; physical-core and SMT results are distinguished.                                     |
| CPU-PR-009 | Run without optional vendor libraries     | Baseline builds and runs without AOCL or ZenDNN; optional providers must match exact operation semantics and fall back explicitly.                                                         |

## 5. Target environment

| Dimension        | Initial validation target                                                       |
| ---------------- | ------------------------------------------------------------------------------- |
| CPU              | AMD Ryzen 7 9700X, Zen 5, 8 cores / 16 threads                                  |
| Memory           | 64 GB DDR5 dual-channel                                                         |
| OS and toolchain | Native Ubuntu Linux; Clang/LLVM and Ninja, with GCC cross-checks where useful   |
| Input            | One validated GGUF artifact and its tokenizer assets                            |
| Deployment       | One local process, one loaded model, one active sequence                        |
| ISA              | Runtime-detected features, with scalar fallback; no ISA assumed from model name |

## 6. User experience and quality

The operator can inspect a model before generation, configure limits and threading, see incremental output, cancel a run, and retrieve a structured run record. A failed load or exhausted context must report its cause rather than silently changing model semantics. Model and request resources must have predictable lifetimes and shutdown must wait for active work to finish.

Measurements should include time to first token, prompt throughput, decode throughput, inter-token latency, peak memory, KV bytes and preparation costs. The 150+ decode tokens/s ambition in the research track is an investigation target, not an acceptance guarantee; any claim must identify the model, quantization, context, workload and host.

## 7. Deferred capabilities

Multiple concurrent sequences, a serving API, broad model and quantization coverage, generic graph compilation, MoE, speculative decoding, persistent prefix reuse, hybrid/recurrent models, multi-socket placement and mandatory external math libraries are outside this MVP. Reconsider them after the dense baseline is correct and measured.

## 8. MVP success and design links

The MVP succeeds when all CPU requirements above have recorded acceptance evidence for one named model artifact on the target host. A successful documentation review alone does not satisfy those requirements.

- [Module-wise MVP design context](MVP_DESIGN_CONTEXT.md)
- [CPU architecture](ARCHITECTURE.md)
- [Kernel design](KERNEL_DESIGN.md)
- [Benchmark plan](BENCHMARK_PLAN.md)
- [Implementation roadmap](IMPLEMENTATION_ROADMAP.md)
