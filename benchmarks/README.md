# CPUInfer workload suite

This suite runs real raw-prompt requests through the CPUInfer CLI. It includes SVG generation, interval-merging code, two calculus problems, and summarization of a deterministic synthetic 50 KiB operations report. The improper integral's correct answer is 18/2197; the positive-domain minimization has minimum 3 × 2^(2/3) at x = 2^(1/3). The report is exactly 51,200 UTF-8 bytes; the complete summary prompt is larger because it includes instructions. It is synthetic and repetitive, not a representative sample of every long document.

From the repository root, build the engine and choose a new output directory:

```sh
cargo build --release --locked
taskset -c 0-7 python3 benchmarks/cpuinfer_workloads.py \
  --model /path/to/model.gguf --output target/cpuinfer/workloads-example \
  --threads 8 --isa auto --max-tokens 128 --repeats 1
```

Choose CPU IDs appropriate to the host; `taskset` is optional. Use `--bin` for another binary, `--only svg` (repeatable) to select workloads, or `--document /path/to/report.txt` to supply UTF-8 text. The complete prompt must fit CPUInfer's 64 KiB byte limit and its context, including reserved output tokens. The built-in summary uses a 32,768-token context; use `--summary-context` to adjust it up to the engine's 40,960-token limit. Other cases use 2,048. A large document may take minutes. Compare `--prefill-batch 1` with experimental `--prefill-batch 16` on Qwen3.5. The suite passes the option explicitly to the engine. Do not place confidential data in a run directory that others can read: the exact document, prompts and responses are saved there.

The output directory must not already exist. Each workload contains its prompt and, for each repetition, the generated text, stderr and engine JSONL manifest. `summary.json` includes the prompt/document hashes, every engine record, process wall time, medians and checksum consistency. On failure the runner exits nonzero and leaves completed or partial artifacts for diagnosis. Inputs and outputs are not silently truncated. `--repeats` starts a fresh engine process per sample; there is no explicit warmup. Page-cache state is reported by the engine, but an initial run can warm subsequent ones. Use at least five repetitions and controlled affinity/background load for performance comparisons; this suite's streaming `run` timings include output writes and should not be compared directly with non-streaming `benchmark` timings.

The suite measures runtime and preserves responses for review. A completed request or stable checksum does **not** establish that SVG is valid, code works, mathematics is correct, or a summary is faithful. A response can stop early at an end token or be cut off at `--max-tokens`; inspect `termination` and the saved text. CPUInfer currently sends raw text, not a chat template, so instruction following is a property of the model and prompt as well as the engine.

Run the lightweight fixture checks with `python3 -m unittest discover -s benchmarks -p 'test_*.py'`.

The first recorded Ryzen run and its quality limitations are in [workload benchmark results](../docs/cpu-infer/WORKLOAD_BENCHMARK_RESULTS.md).
