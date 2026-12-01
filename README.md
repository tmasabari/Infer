# Infer

A modular, local-first inference engine for constrained hardware.

## Project baseline

The initial product targets one AMD Radeon RX 9070 (16 GB VRAM) on native Linux with ROCm/HIP. The engine is implemented in Rust and reuses selected ggml/llama.cpp compute infrastructure through a narrow native interoperability boundary.

The first delivery is a generic inference foundation. Qwen3.8-Flash-Next is the first model adapter after the core contracts and memory lifecycle are validated.

## Context and design documents

- [FLYX performance study and adoption plan](docs/research/FLYX_PERFORMANCE_AND_ADOPTION_PLAN.md) — analysis of FLYX's reported performance mechanisms, portability across NVIDIA/AMD/CPU/Intel, and a staged learning/adoption roadmap for Infer.

- [Product requirements](docs/gpuinfer/PRODUCT_REQUIREMENTS.md) — user value, Pareto priorities, scope and success criteria.
- [Technical requirements](docs/gpuinfer/TECHNICAL_REQUIREMENTS.md) — functional/non-functional requirements, Rust/FFI constraints and verification.
- [Reference architecture](docs/gpuinfer/REFERENCE_ARCHITECTURE.md) — subsystem boundaries, model adapters, tiered memory and execution flow.
- [Phase 1 MVP design](docs/gpuinfer/PHASE_1_MVP_DESIGN.md) — implementation-level design, contracts, native boundary, execution flow, testing, work packages and exit criteria.
- [Phase 1 component designs](docs/gpuinfer/PHASE_1_COMPONENT_DESIGNS.md) — detailed designs for every Phase 1 component, with comic-style walkthroughs, activity diagrams, flowcharts, lifecycle rules and verification criteria.
- [CPUInfer MVP](docs/cpu-infer/README.md) — build instructions, model artifact, validation, benchmarking, and CPU design documents.

## Core architectural direction

- Infer owns model-neutral request scheduling, adapters, execution/residency planning, global memory budgets, telemetry and product lifecycle.
- ggml/llama.cpp supplies selected tensor, graph, quantized-kernel and backend capabilities.
- HIP/ROCm is the first compute path.
- VRAM, pinned host RAM, pageable host RAM and mmap/file backing are explicit memory tiers.
- Attention KV, recurrent state, experts, PLE and workspaces have different lifecycle and residency policies.
- The first release is a modular monolith: one process, one host, one GPU and one loaded model.

## CPUInfer track

The `CPUInfer` branch contains a standalone Rust implementation for one dense Qwen3-0.6B Q8_0 GGUF on Linux x86-64. The original C++ MVP serves as the migration benchmark reference. It supports offline greedy text generation and thread scaling measurements using native CPU kernels. See the [CPUInfer quickstart](docs/cpu-infer/README.md) for the pinned model, build commands, and current validation status.

## Development principle

Apply the Pareto principle in every phase: build the smallest set of capabilities that creates the greatest value for users. Preserve correctness and observability before optimizing.
