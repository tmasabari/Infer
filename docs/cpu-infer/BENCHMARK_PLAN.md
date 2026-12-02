# CPUInfer benchmark plan

**Status:** Benchmark protocol; no performance result is asserted here.

## 1. Objective

Establish a reproducible baseline on AMD Ryzen 7 9700X and compare native kernels, ik_llama.cpp references, ZenDNN LowOHA, AOCL-DLP and AOCL-BLAS for matched operations and model workloads.

The 150+ decode tokens/s objective for a tiny model is an aspiration to investigate, not an acceptance claim until measured on a named model, quantization, context and build.

## 2. Record the environment

Every run must record:

- CPU model, stepping and microcode;
- visible ISA flags;
- BIOS version and power settings where available;
- RAM configuration and speed;
- OS, kernel and scheduler;
- compiler and exact flags;
- library versions and commit SHAs;
- thread count, affinity and wait policy;
- CPU governor/frequency policy and temperature;
- model SHA, GGUF metadata and quantization;
- tokenizer/template and sampler;
- context length, prompt and generated token counts;
- warm/cold state and cache policy.

Use a machine-readable JSONL manifest. Never compare runs with different model artifacts or sampling settings as though they were equivalent.

## 3. Test matrix

For reusable end-to-end prompts and recorded outputs, including SVG, code, mathematics and a synthetic 50 KiB summary, see the [workload suite](../../benchmarks/README.md). Its measurements complement rather than replace the controlled kernel and scaling matrix below.

### Microbenchmarks

| Operation | Candidate dimensions | Purpose |
|---|---|---|
| GEMV | M=1, K/N=1024, 2048, 4096, 8192 | Decode-like |
| GEMM | M=16, 64, 128, 512; N/K=1024–8192 | Prefill-like |
| Group GEMM | 2, 4, 8, 16 groups | MoE preparation |
| RMSNorm | 512–8192 features | Norm overhead |
| RoPE | 1–512 positions | Position encoding |
| Attention | GQA at 1K, 4K, 8K context | KV/cache behavior |
| Reorder | Actual GGUF formats | Packing cost |

Use exact shapes from target model layers in addition to synthetic dimensions.

### Backend matrix

- Scalar reference.
- Native AVX2.
- Native AVX-512.
- ik_llama.cpp equivalent kernel/runtime where possible.
- AOCL-DLP for supported formats and shapes.
- AOCL-BLAS for supported dense operations.
- ZenDNN LowOHA for supported direct operators.

Unsupported combinations must be marked unsupported, not silently converted.

### Model benchmarks

| Model | Purpose |
|---|---|
| Qwen3-0.6B | Minimal dense baseline |
| Qwen3.5-0.8B | Current small-model target |
| Qwen3.5-2B | Scaling behavior |
| LFM2.5-8B-A1B | Later hybrid/MoE/recurrent exploration |
| Qwen3.5-35B-A3B | Later MoE and memory-bound exploration |

Only run a model after confirming exact architecture and quantization support. Keep model-specific features out of the first dense MVP.

## 4. Metrics

### Inference

- prompt processing tokens/s;
- decode tokens/s;
- time to first token;
- inter-token latency (median, p95);
- total request latency;
- output correctness/logit agreement.

### Kernel

- operation latency;
- effective throughput;
- packing/preparation latency;
- packed-memory overhead;
- thread scaling;
- cache misses and memory bandwidth where available.

### System

- peak RSS;
- CPU utilization and frequency;
- temperature and power where available;
- context/KV bytes;
- page faults;
- context switches;
- allocation count in decode.

## 5. Thread scaling

Run each workload at 1, 2, 4, 8 and 16 threads. Pin workers where practical and record the exact CPU list. Compare physical-core scaling separately from SMT. Do not assume 16 threads will outperform 8.

For decode, prioritize latency and stable inter-token time. For prefill, prioritize aggregate throughput. Report both; do not combine into one score.

## 6. Measurement protocol

1. Build release binaries with pinned source revisions.
2. Validate numerical output before timing.
3. Run a warm-up phase.
4. Execute multiple repetitions; report median and dispersion.
5. Run cold-start/packing tests separately from steady-state tests.
6. Keep background load controlled and document unavoidable load.
7. Re-run surprising results.
8. Preserve raw output and JSONL manifests.
9. Compare only identical model, quantization, context and prompt conditions.
10. Include library initialization, conversion and repacking in end-to-end measurements where users incur those costs.

## 7. Required comparisons

### Decode
- batch one;
- context 512, 2K, 4K and 8K;
- 1/2/4/8/16 threads;
- native quantized GEMV versus external provider;
- warm and cold weight state.

### Prefill
- prompt lengths 128, 512, 2K and 4K;
- compare native multi-row GEMV/GEMM with AOCL/ZenDNN paths;
- include packing and thread scaling.

### Full model
- identical GGUF and template;
- identical context and generation length;
- greedy sampling for deterministic comparison;
- compare logits where feasible, not only decoded text.

## 8. Acceptance gates

| Gate | Acceptance |
|---|---|
| B0: Environment | CPU features and build provenance captured |
| B1: Correctness | Scalar and optimized kernels pass tests |
| B2: Baseline | Repeatable prefill/decode measurements exist |
| B3: Kernel win | Improvement exceeds observed run-to-run noise |
| B4: End-to-end win | Model-level latency/throughput improves, including overhead |
| B5: Stability | Repeated runs show bounded memory and no correctness drift |

Do not set a universal minimum speedup before collecting the baseline. A backend with a microbenchmark win but no model-level benefit should not become the default.

## 9. Initial local commands

Capture hardware:

```bash
lscpu
grep -m1 '^flags' /proc/cpuinfo
uname -a
rustc --version
cargo --version
```

For each benchmark, save the command line, stdout/stderr, git SHAs, effective environment variables and run manifest alongside results. Use the same affinity and thread settings for all contenders.

## 10. Results table template

| Model / op | Backend | Type | Shape / context | Threads | Median | Dispersion | Memory | Correct |
|---|---|---|---|---:|---:|---:|---:|---|
| TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

No benchmark values should be filled from vendor marketing or another CPU's results.

## Batched prefill comparison

Compare `--prefill-batch 1, 2, 4, 8, 16` on identical prompts, including the recorded 10,784-token document. The CLI manifest reports effective chunk size. See [PREFILL_OPTIMIZATION.md](PREFILL_OPTIMIZATION.md) for commands and acceptance criteria.
