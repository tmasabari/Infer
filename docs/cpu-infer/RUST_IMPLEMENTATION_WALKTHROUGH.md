# CPUInfer Rust implementation walkthrough

This file records how the Rust runtime was implemented, the commands used to verify it, and the steps to build and test it on another host.

| Item | Pinned value |
|---|---|
| Rust implementation | [`28f23d0`](https://github.com/tmasabari/Infer/commit/28f23d04e9c8eea317fafaec3df20941de8b29dd) on `CPUInfer` |
| C++ comparison baseline | [`127e610`](https://github.com/tmasabari/Infer/commit/127e61088cefe1fc95a35e7143e3ea4c0e966d0a) |
| Toolchain used | Rust 1.100.1, edition 2024, Cargo lockfile |
| Model | Qwen3-0.6B Q8_0 GGUF, Hugging Face revision `23749fefcc72300e3a2ad315e1317431b06b590a` |
| Validation host | Linux x86-64, AMD EPYC 9V74 with nine logical CPUs visible |
| Target acceptance host | AMD Ryzen 7 9700X, 64 GB DDR5-5600. Target-host performance measurement is pending. |

## 1. Implementation sequence

1. **Establish the reference.** Read the C++ GGUF loader, tokenizer, executor, kernels, CLI, and tests. Build a release binary before changing the implementation. Use the same model file, prefill/decode boundaries, greedy sampling, and output limits for both engines.
2. **Create the Cargo package.** Write `Cargo.toml`, `rust-toolchain.toml`, `build.rs`, and the library and CLI entry points directly. Track the lockfile in Git. The build script records the Git revision and compiler in the run manifest. [Cargo manifest](../../Cargo.toml) · [Toolchain pin](../../rust-toolchain.toml) · [Build metadata](../../build.rs)
3. **Port the model loader and tokenizer.** Map the GGUF, validate the directory and pinned hash, and select the Qwen3 adapter by the architecture metadata. Port Unicode pre-splitting, byte-level BPE, and detokenization to Rust. Check token IDs on English, Tamil, whitespace, and mixed-character prompts. [GGUF loader](../../src/model/gguf.rs) · [Model adapter selection](../../src/model/mod.rs) · [Tokenizer](../../src/tokenizer.rs)
4. **Port scalar inference, then SIMD and threading.** Implement Qwen3 attention, RoPE, normalization, feed-forward layers, and the tied output head. Allocate KV and scratch space on session creation. Add runtime feature checks for AVX2 and AVX-512, preserve the scalar fallback, and split projection rows and attention heads across a persistent worker pool. [Qwen3 executor](../../src/model/qwen.rs) · [Native kernels](../../src/kernels.rs) · [Worker pool](../../src/workers.rs)
5. **Port the CLI and benchmarks.** Retain model inspection, tokenization, greedy output, limits, cancellation, logit capture, and JSONL timing. Implement the 1/2/4/8/16-thread sweep in the Rust CLI. The sweep checks token checksums before comparing results. [CLI](../../src/main.rs) · [Generation](../../src/cli/generate.rs) · [Thread sweep](../../src/cli/sweep.rs)
6. **Measure and verify the optimization.** The first EPYC comparison showed a single-thread slowdown. Inspect the generated machine code, move matrix dispatch to a range of rows, and split the AVX-512 accumulation across two independent sums. Run the model parity suite again because the latter change alters floating-point accumulation order. [Parity suite](../../tests/rust_model.rs)

## 2. Commands executed during implementation

These commands document the implementation session. The `/tmp` locations and the GGUF path one directory above the checkout were specific to the validation workspace. Section 3 provides fresh-checkout instructions.

### Bootstrap the toolchain and build the C++ reference

The workspace started without Rust. I installed the pinned toolchain in a temporary directory, then built the C++ reference with the existing CMake project. The C++ source in that checkout matched the pinned baseline.

```bash
mkdir -p /tmp/cpuinfer-toolchain
curl -fsSL --retry 3 --max-time 90 \
  https://static.rust-lang.org/rustup/dist/x86_64-unknown-linux-gnu/rustup-init \
  -o /tmp/cpuinfer-toolchain/rustup-init
chmod +x /tmp/cpuinfer-toolchain/rustup-init
export RUSTUP_HOME=/tmp/cpuinfer-toolchain/rustup
export CARGO_HOME=/tmp/cpuinfer-toolchain/cargo
/tmp/cpuinfer-toolchain/rustup-init -y --no-modify-path --profile minimal \
  --default-toolchain 1.100.1 --component rustfmt --component clippy
export PATH=/tmp/cpuinfer-toolchain/cargo/bin:$PATH

uv pip install --target /tmp/cpuinfer-build-tools cmake ninja
/tmp/cpuinfer-build-tools/cmake/data/bin/cmake -S . -B /tmp/cpuinfer-cpp-oracle \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
/tmp/cpuinfer-build-tools/cmake/data/bin/cmake --build /tmp/cpuinfer-cpp-oracle -j 4
```

The initial Cargo registry transfer stalled after dependency resolution. I fetched the missing crate archives from crates.io, verified their SHA-256 checksums against `Cargo.lock`, then ran Cargo against the populated cache. On a regular development machine, Cargo can fetch the locked crates itself.

### Compile, lint, and validate

```bash
cargo check --offline --lib
cargo fmt --all
cargo clippy --locked --offline --all-targets -- -D warnings
cargo test --locked --offline --release
cargo build --offline --locked --release

CPUINFER_TEST_MODEL="$PWD/../Qwen3-0.6B-Q8_0.gguf" \
CPUINFER_BASELINE_BIN=/tmp/cpuinfer-cpp-oracle/cpuinfer \
  cargo test --locked --offline --release --test rust_model -- --ignored --nocapture
```

The first Clippy run reported fixed-width slice iterator suggestions and a lifetime annotation. I applied the changes and reran Clippy and the tests. The final test run passed six routine tests and the separately enabled real-model suite.

### Measure performance and check the committed binary

I used `nm` and `objdump -d -Mintel` on both binaries to inspect the matrix-vector path, and used `ldd target/release/cpuinfer` to inspect the Rust executable's dynamic dependencies. For the short comparison, I alternated C++ and Rust on the same CPU masks using `taskset`. Each binary ran the same prompt with context 128, up to 12 generated tokens, and one warmup. Thread counts and repetitions varied by trial. The program emitted JSONL that was used to check token checksums and summarize timings. This is the four-thread command shape from the pinned comparison, with a single timed request per invocation.

```bash
for engine in target/release/cpuinfer /tmp/cpuinfer-cpp-oracle/cpuinfer; do
  taskset -c 0,1,2,3 "$engine" benchmark \
    --model "$PWD/../Qwen3-0.6B-Q8_0.gguf" --prompt 'The capital of France is' \
    --context 128 --max-tokens 12 --threads 4 --warmup 1 --repeats 1
done
```

After fetching the published implementation, I verified that the remote commit matched the staged tree, aligned the local checkout with that commit, and rebuilt before running the final checksum sweep.

```bash
RUST_REV=28f23d04e9c8eea317fafaec3df20941de8b29dd
git fetch origin CPUInfer
test "$(git rev-parse origin/CPUInfer)" = "$RUST_REV" &&
  test "$(git write-tree)" = "$(git rev-parse 'origin/CPUInfer^{tree}')" &&
  git reset --soft origin/CPUInfer
git status --short --branch
cargo fmt --all --check
cargo build --offline --locked --release

target/release/cpuinfer sweep --model "$PWD/../Qwen3-0.6B-Q8_0.gguf" \
  --output /tmp/cpuinfer-rust-final-sweep.jsonl --context 128 \
  --max-tokens 12 --warmup 0 --repeats 1 --unbound
```

| Check | Observed on the EPYC host |
|---|---|
| Tokenization | Exact C++ token IDs for the five fixture prompts |
| Greedy output and logits | Matching greedy bytes and token checksums across three prompts in scalar, AVX2, and AVX-512 |
| Largest absolute logit difference | `2.38418579e-5` for AVX-512. Scalar and AVX2 matched exactly in the tested fixtures. |
| Decode allocations | Zero Rust heap allocations in the measured session step and sampler |
| Final unbound thread sweep | Same generated-token checksum and Rust commit provenance at 1, 2, 4, 8, and 16 threads. The 16-thread run was oversubscribed. |

## 3. Create a working checkout and build it

Start on Linux x86-64 with Git, curl, rustup, and a system linker. Cargo will select the pinned toolchain from `rust-toolchain.toml`. Run the following from a directory where you want a new checkout.

```bash
git clone --branch CPUInfer https://github.com/tmasabari/Infer.git
cd Infer

rustc --version
cargo build --release --locked
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked

BIN="$PWD/target/release/cpuinfer"
"$BIN" features
```

The Rust source tree already contains the package manifest, library, and CLI. To reproduce the exact implementation build in an existing clone, use a separate checkout at the Rust commit listed above. The first Cargo build fetches dependencies and the pinned toolchain as needed. Once Cargo has cached the dependencies, you can add `--offline`.

## 4. Download, verify, and run the model

Run from the repository root. Keep the model file immutable while the process is using it.

```bash
MODEL="$PWD/Qwen3-0.6B-Q8_0.gguf"
BIN="$PWD/target/release/cpuinfer"
MODEL_REV=23749fefcc72300e3a2ad315e1317431b06b590a

curl -fL -o "$MODEL" \
  "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/$MODEL_REV/Qwen3-0.6B-Q8_0.gguf"
printf '%s  %s\n' \
  9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031 "$MODEL" \
  | sha256sum -c

"$BIN" inspect --model "$MODEL"
"$BIN" tokenize --model "$MODEL" --prompt 'The capital of France is'
"$BIN" run --model "$MODEL" --prompt 'The capital of France is' \
  --context 512 --max-tokens 4 --threads 8 --manifest runs.jsonl
```

Expected token IDs are `[785,6722,315,9625,374]`. The generated text is ` Paris. The capital`, including the initial space. The manifest appends a separate JSON record with model, hardware, kernel, build, and timing details.

## 5. Test the real model and compare to C++

The routine suite covers kernels, the worker pool, and CLI validation without a model file. The following release test enables the pinned-model checks, including invalid GGUF data, context and memory limits, cancellation, and the measured decode allocation count.

```bash
CPUINFER_TEST_MODEL="$MODEL" cargo test --release --locked --test rust_model -- --ignored
```

For a side-by-side comparison, build the historical C++ source in a separate worktree. That optional build needs a C++20 compiler, CMake, pkg-config, and the OpenSSL Crypto and PCRE2 development packages.

```bash
BASELINE=127e61088cefe1fc95a35e7143e3ea4c0e966d0a
LEGACY="$PWD/../cpuinfer-cpp"
git worktree add --detach "$LEGACY" "$BASELINE"
cmake -S "$LEGACY" -B "$LEGACY/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
cmake --build "$LEGACY/build" --parallel

CPUINFER_TEST_MODEL="$MODEL" CPUINFER_BASELINE_BIN="$LEGACY/build/cpuinfer" \
  cargo test --release --locked --test rust_model -- --ignored --nocapture
```

The comparison tests scalar, AVX2, and AVX-512 when the host supports them. It checks exact token IDs and greedy output, maximum absolute logit error of 0.002, and worst per-row RMSE of 0.0002.

## 6. Benchmark the Ryzen 7 9700X

Use a new output filename. This command measures 1, 2, 4, and 8 pinned physical cores and then 16 threads across eight cores with SMT.

```bash
"$BIN" sweep --model "$MODEL" --output ryzen-9700x.jsonl \
  --context 512 --max-tokens 24 --repeats 5
```

Compare the Rust and C++ binaries with the same artifact, prompt, ISA policy, context, token budget, and CPU mask. For example, set `CPUS` to eight logical CPU IDs on distinct physical cores as reported by Linux topology, and use the same mask for both binaries.

```bash
lscpu -e=CPU,CORE,SOCKET,ONLINE
# Set CPUS to the comma-separated IDs for eight distinct physical cores.
: "${CPUS:?Set CPUS to eight distinct physical-core CPU IDs}"
for engine in "$BIN" "$LEGACY/build/cpuinfer"; do
  taskset -c "$CPUS" "$engine" benchmark --model "$MODEL" \
    --prompt 'The capital of France is' --context 512 --max-tokens 24 \
    --threads 8 --warmup 1 --repeats 5
done
```

Record prefill throughput, decode throughput, p95 inter-token latency, and peak RSS. The sweep checks token equivalence and captures raw JSONL so a later comparison can account for run-to-run variation. [Benchmark protocol](BENCHMARK_PLAN.md) · [Migration design and acceptance gates](LANGUAGE_AND_FRAMEWORK_CONTEXT.md)
