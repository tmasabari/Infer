# CPUInfer workload benchmark — 2026-12-02

One measured request per workload, Qwen3.5-0.8B Q6_K (SHA-256 `13e5e071a8ac5c9baee5942780a440b428993ddff41bb174d23d6730948eb3a5`), Ryzen 7 9700X, eight threads pinned to CPUs 0–7, automatic fused AVX-512, raw prompts and greedy sampling. Release build: Rust 1.100.1, revision `3938a3009c46aa1a017722804a5b8732e8e16219-dirty`. Model page cache was reported warm. Each case started a new process with no explicit warmup and a maximum of 128 generated tokens. The improper-integral case was added and run separately after the first four cases. These are single observations, not statistically stable comparisons.

| Workload | Prompt tokens | Prefill tokens/s | Decode tokens/s | TTFT | Process wall time | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| SVG | 51 | 93.08 | 68.48 | 0.56 s | 2.76 s | 709 MiB |
| Interval-merging code | 47 | 110.36 | 65.60 | 0.44 s | 2.74 s | 709 MiB |
| Minimization | 48 | 103.50 | 66.58 | 0.47 s | 2.75 s | 709 MiB |
| Improper integral | 47 | 104.15 | 70.95 | 0.46 s | 2.63 s | 709 MiB |
| 50 KiB summary | 10,784 | 31.56 | 13.85 | 341.81 s | 351.36 s | 1,430 MiB |

The generated document is 51,200 bytes, SHA-256 `00d5552fa2bd540942a75886da5e993af26e3a37b782b1143b12e4b965b38197`. The complete summary prompt is 51,388 bytes. It is synthetic, deliberately repetitive, and should not be treated as a representative corpus. All five outputs reached the 128-token limit, so output quality and completion are limited by that cap.

Manual inspection found that the SVG output is incomplete and an XML parser also rejects a duplicate attribute. The code output is a list rather than the requested function. The minimization response repeats the expression without solving it. The improper-integral response uses an incorrect exponential identity; its correct answer is 18/2197. The summary's first four bullets captured the report's principal facts, but its last bullet asserted an unsupported completion/count claim and was cut off. These observations assess this small model under these raw prompts, not the numerical correctness of the inference engine.

The exact prompts, responses, engine JSONL records and complete metrics are in `target/cpuinfer/workloads-20261202/` and `target/cpuinfer/workloads-20261202-integral/`. Those generated directories are ignored by Git. See the [suite instructions](../../benchmarks/README.md) for repeatable runs and output interpretation.
