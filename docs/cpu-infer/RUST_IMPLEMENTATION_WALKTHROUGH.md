# CPUInfer Rust implementation walkthrough

This guide sets up CPUInfer on a fresh **Ubuntu Linux x86-64** machine with VS Code. It covers the developer toolchain, model download, build, tests, and benchmarks. Run the project commands from the root of the cloned `Infer` repository. Model weights go under `models/`, and build and benchmark outputs go under `target/`.

## Setup performed on this machine

On 2026-12-02, the checkout at `/home/tmasabari/code/Infer` had the system linker and development packages, VS Code, and CodeLLDB already installed. System Rust 1.93.1 was present, but rustup was not. The following commands installed rustup and the project toolchain; rustup also added `. "$HOME/.cargo/env"` to `.bashrc` and `.profile`. Setting the default affects other Rust projects that do not select their own toolchain; this checkout selects 1.100.1 independently via `rust-toolchain.toml`.

```bash
cd /home/tmasabari/code/Infer
mkdir -p target/setup
curl --proto '=https' --tlsv1.2 -fLsS https://sh.rustup.rs -o target/setup/rustup-init.sh
sh target/setup/rustup-init.sh -y --profile minimal --default-toolchain none
. "$HOME/.cargo/env"
rustup toolchain install 1.100.1 --profile minimal --component rustfmt --component clippy --component rust-src
rustup default 1.100.1
rustup component add rustfmt clippy rust-src --toolchain 1.100.1
rustup show active-toolchain
rustc --version
cargo --version
code --install-extension rust-lang.rust-analyzer --force
code --list-extensions --show-versions
cargo fetch --locked
cargo check --locked --lib
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked
```

The check, format, Clippy, and ordinary tests passed. The model-backed test was ignored because the pinned model was not supplied. Restart VS Code or open a new terminal if it does not see `rustup`; `. "$HOME/.cargo/env"` updates the current shell.

The file already present at `/mnt/8462F59B62F591E2/models/Qwen3.5-0.8B/Qwen3.5-0.8B.Q6_K.gguf` is a different model and quantization. Its SHA-256 was checked with:

```bash
sha256sum /mnt/8462F59B62F591E2/models/Qwen3.5-0.8B/Qwen3.5-0.8B.Q6_K.gguf
```

It returned `13e5e071a8ac5c9baee5942780a440b428993ddff41bb174d23d6730948eb3a5`. CPUInfer now includes experimental Qwen3.5 Q6_K support; see [Qwen3.5 support](QWEN35_SUPPORT.md) and [acceptance results](PHASE2_ACCEPTANCE_RESULTS.md). The pinned Qwen3-0.6B Q8_0 artifact below remains a separate supported model.

The `Rust CPUInfer` VS Code profile was created and opened, then the extensions were installed and verified in that profile:

```bash
code --profile 'Rust CPUInfer' --install-extension rust-lang.rust-analyzer --install-extension vadimcn.vscode-lldb
code --profile 'Rust CPUInfer' --list-extensions --show-versions
```

Open the checkout with `code --profile "Rust CPUInfer" /home/tmasabari/code/Infer`. The repository's `.vscode/settings.json` selects rust-analyzer formatting on save and Clippy diagnostics; `.vscode/extensions.json` recommends rust-analyzer and CodeLLDB. The tasks provide build, test, Clippy, and format checks. The CodeLLDB launch configurations cover the `features` CLI command, library tests, and integration tests. Use rust-analyzer's inline **Run Test** and **Debug** actions to target individual tests.

The workspace configuration and debug build targets were checked with:

```bash
jq empty .vscode/*.json
git diff --check
. "$HOME/.cargo/env"
cargo build --locked --bin cpuinfer
cargo test --locked --lib --no-run
cargo test --locked --test rust_model --no-run
./target/debug/cpuinfer features
```

These commands passed; the CodeLLDB launches were not exercised in the VS Code UI. The integration test requiring model weights still needs the pinned artifact described below.

## 1. Install the system dependencies and clone

Open a Bash terminal. The packages below provide Git, HTTPS downloads, the Linux linker and C library development files, and the CPU tools used for benchmarking.

```bash
uname -m
sudo apt update
sudo apt install -y ca-certificates curl git gcc libc6-dev binutils util-linux

git clone --branch CPUInfer https://github.com/tmasabari/Infer.git
cd Infer
```

If you need VS Code on Ubuntu, install it with Snap. See the official Linux setup for other installation methods. [VS Code on Linux](https://code.visualstudio.com/docs/setup/linux)

```bash
sudo apt install -y snapd
sudo snap install --classic code
```

## 2. Install Rust and open the project in VS Code

Install rustup if it is missing. The installer manages the user toolchain directories. The downloaded installer is placed in the checkout's ignored `target/` directory. [Rustup installer](https://rustup.rs/)

```bash
if ! command -v rustup >/dev/null 2>&1; then
  mkdir -p target/setup
  curl --proto '=https' --tlsv1.2 -fLsS https://sh.rustup.rs \
    -o target/setup/rustup-init.sh
  sh target/setup/rustup-init.sh -y --profile minimal --default-toolchain none
  . ~/.cargo/env
fi

rustup toolchain install 1.100.1 --profile minimal \
  --component rustfmt --component clippy --component rust-src

rustup show active-toolchain
rustc --version
cargo --version
```

The checkout selects Rust 1.100.1 through [rust-toolchain.toml](../../rust-toolchain.toml). The `rust-src` component lets the editor navigate standard library source.

Install the Rust language extension, then open the cloned folder. The CodeLLDB extension is optional for native debugging. [VS Code CLI](https://code.visualstudio.com/docs/configure/command-line) · [rust-analyzer](https://marketplace.visualstudio.com/items?itemName=rust-lang.rust-analyzer) · [CodeLLDB](https://marketplace.visualstudio.com/items?itemName=vadimcn.vscode-lldb)

```bash
code --install-extension rust-lang.rust-analyzer
code --install-extension vadimcn.vscode-lldb  # Optional debugger
code .
```

In VS Code, open **Terminal → New Terminal** and confirm the terminal is at the checkout root.

```bash
git rev-parse --show-prefix
cargo --version
```

The first command prints an empty line at the repository root.

## 3. Fetch dependencies, build, and test

Cargo resolves the project dependencies from [Cargo.lock](../../Cargo.lock). The checkout already contains the package in [Cargo.toml](../../Cargo.toml).

```bash
cargo fetch --locked
cargo check --locked --lib
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --locked

cargo build --locked
cargo build --release --locked
./target/release/cpuinfer features
```

Use `target/debug/cpuinfer` for debugging and `target/release/cpuinfer` for inference and benchmarks. After `cargo fetch --locked` succeeds, the build and test commands can also run with `--offline`.

## 4. Download and verify the pinned model

The supported artifact is Qwen3-0.6B Q8_0 at revision `23749fefcc72300e3a2ad315e1317431b06b590a`. The ~610 MiB file goes under the cloned repository. Keep the file immutable while CPUInfer has it mapped.

```bash
mkdir -p models target/cpuinfer
MODEL=models/Qwen3-0.6B-Q8_0.gguf
BIN=./target/release/cpuinfer
MODEL_REV=23749fefcc72300e3a2ad315e1317431b06b590a

curl -fL --retry 3 -o "$MODEL" \
  "https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/$MODEL_REV/Qwen3-0.6B-Q8_0.gguf"
printf '%s  %s\n' \
  9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031 "$MODEL" \
  | sha256sum -c
```

## 5. Run model verification and a CLI smoke test

```bash
MODEL=models/Qwen3-0.6B-Q8_0.gguf
BIN=./target/release/cpuinfer
mkdir -p target/cpuinfer

CPUINFER_TEST_MODEL="$MODEL" \
  cargo test --release --locked --test rust_model -- --ignored --nocapture

"$BIN" inspect --model "$MODEL"
"$BIN" tokenize --model "$MODEL" --prompt 'The capital of France is'
"$BIN" run --model "$MODEL" --prompt 'The capital of France is' \
  --context 512 --max-tokens 4 --threads 8 --manifest target/cpuinfer/runs.jsonl
```

The real-model suite checks pinned token IDs and greedy output, compares SIMD logits against the scalar sessions on supported ISAs, and exercises malformed files, context and memory limits, cancellation, and zero heap allocations during the measured decode step. The example prompt tokenizes to `[785,6722,315,9625,374]` and streams ` Paris. The capital`, including the initial space. The run manifest appends one JSON record per request. [Integration tests](../../tests/rust_model.rs)

## 6. Benchmark the Ryzen 7 9700X

The sweep pins 1, 2, 4, and 8 threads to distinct physical cores, then uses both SMT siblings for each of the eight cores at 16 threads. It checks that generated-token checksums agree across the runs. Use `--unbound` as a smoke test on a VM or a host where the full Ryzen topology is unavailable.

```bash
MODEL=models/Qwen3-0.6B-Q8_0.gguf
BIN=./target/release/cpuinfer
mkdir -p target/cpuinfer

"$BIN" sweep --model "$MODEL" --output "target/cpuinfer/ryzen-$(date +%Y%m%d-%H%M%S).jsonl" \
  --context 512 --max-tokens 24 --repeats 5
```

Measure prefill throughput, decode throughput, p95 inter-token latency, and peak RSS. Use the same model hash, context, prompt, token limit, CPU placement, and warmup policy when comparing builds. Target-host performance remains to be measured. [Benchmark protocol](BENCHMARK_PLAN.md)

## 7. How the implementation was built

1. **Create the Cargo package.** Define the library and CLI targets, pin the compiler and dependencies, and capture build provenance in the JSONL manifest. [Cargo manifest](../../Cargo.toml) · [Build metadata](../../build.rs)
2. **Load and tokenize the pinned GGUF.** Validate the artifact hash, metadata, and tensor descriptors, map weights read-only, and build the Qwen3 tokenizer. [GGUF loader](../../src/model/gguf.rs) · [Model registry](../../src/model/mod.rs) · [Tokenizer](../../src/tokenizer.rs)
3. **Implement the native session.** Prefill prompt tokens and decode new tokens with greedy sampling. Preallocate the KV cache and scratch buffers, select scalar or SIMD kernels, and distribute work through a persistent pool. [Qwen3 executor](../../src/model/qwen.rs) · [Kernels](../../src/kernels.rs) · [Workers](../../src/workers.rs)
4. **Add the CLI and regression tests.** Record model, build, ISA, threads, and timings. Check tokenizer fixtures, logits and greedy output, malformed models, resource limits, cancellation, and decode allocations. [CLI](../../src/main.rs) · [Generation](../../src/cli/generate.rs) · [Thread sweep](../../src/cli/sweep.rs) · [Integration tests](../../tests/rust_model.rs)
5. **Inspect and tune the hot path.** Move matrix dispatch to ranges of rows and split the AVX-512 accumulation across two independent sums. Rerun model tests after changing the floating-point reduction order.

After the dependency cache was populated, the implementation checks used the following commands. Paths below use the fresh-checkout layout.

```bash
cargo check --offline --lib
cargo fmt --all
cargo clippy --offline --locked --all-targets -- -D warnings
cargo test --offline --locked --release
cargo build --offline --locked --release

mkdir -p target/cpuinfer
nm -C target/release/cpuinfer | grep -E 'q8_matvec|dot_float'
objdump -d -Mintel target/release/cpuinfer > target/cpuinfer/disassembly.txt
ldd target/release/cpuinfer
```

The implementation passed the model and CLI tests on an AMD EPYC 9V74 Linux host. An unbound 1/2/4/8/16-thread sweep preserved the token checksum. The EPYC benchmark results describe that test host. [Language and framework context](LANGUAGE_AND_FRAMEWORK_CONTEXT.md)
