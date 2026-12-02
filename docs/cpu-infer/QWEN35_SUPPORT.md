# Qwen3.5-0.8B text adapter

Status: experimental implementation; build, real-model execution and numerical parity must be validated before declaring support production-ready. No performance figures are claimed.

The registry dispatches by GGUF general.architecture, not filenames. The original pinned Qwen3-0.6B Q8_0 adapter and hash check remain in place. Qwen3.5 has an independent adapter and attention module, using the existing native worker pool, tokenizer BPE core, and ISA dispatch. Shared mixed-dtype projection handles Q6_K (210-byte blocks), Q8_0, F32, F16 and BF16. Q6_K auto dispatch retains the reference unpack + ISA float-dot path; explicit AVX2 and AVX-512 select fused native kernels without temporary FP32 block expansion. The fused kernels are experimental until parity and host performance are measured.

Scope: 24 text layers, 1024 width, 3584 FFN, 18 Gated DeltaNet layers and six gated GQA layers, partial 64-dimension RoPE, 248320-token vocabulary and Qwen3.5 byte-BPE splitting. Supports standard split GGUF tensors; an optional extra MTP layer is not executed. Fused-export variants, vision, MTP speculation, other model sizes and chat templates are not supported. The runtime retains its 40960-token limit. Full attention KV consumes 24 KiB/context token; recurrent state and convolution history are fixed-size and included in request state accounting.

The local Q6_K file is structurally validated and SHA-256 is recorded, but it is not authenticated against a known upstream digest (unlike the original model). Keep the backing file immutable. The filename alone cannot identify its source or exact quantization mix.

## Build and acceptance

    cargo fmt --check
    cargo build --release --locked
    cargo test --locked

From the cloned repository root, set MODEL to the actual Qwen3.5 GGUF path:

    MODEL=/path/to/Qwen3.5-0.8B.Q6_K.gguf
    BIN=target/release/cpuinfer
    mkdir -p target/cpuinfer
    "$BIN" features
    "$BIN" inspect --model "$MODEL"
    "$BIN" tokenize --model "$MODEL" --prompt 'The capital of France is'
    "$BIN" run --model "$MODEL" --prompt 'The capital of France is' \
      --context 512 --max-tokens 4 --threads 8 --manifest target/cpuinfer/runs.jsonl
    CPUINFER_TEST_QWEN35="$MODEL" cargo test --locked --release --test qwen35 -- --ignored

Then run the existing pinned-model regression tests, with CPUINFER_TEST_MODEL pointing at the official Qwen3 Q8_0 artifact. Compare raw-prompt token IDs, per-step logits (CPUInfer --logits), generated token IDs and multi-position state against llama.cpp using the same exact GGUF, no chat template, greedy sampling, and CPU-only execution. Include Tamil/English mixed prompts. Check scalar vs auto dispatch and repeatability across thread counts. Record the file digest and kernel selection; only benchmark once parity passes. The integration test compares full logit rows, greedy IDs, allocation counts and fresh state across 1/2/4/8/16 threads and available ISA paths. Set CPUINFER_QWEN35_REFERENCE_LOGITS to trusted F32LE per-step logits to additionally test external parity. Tolerances are provisional until verified against the exact artifact.

References: Qwen/Qwen3.5-0.8B config.json on Hugging Face; ggml-org/llama.cpp src/models/qwen35.cpp, GGUF conversion and Qwen35 tokenizer metadata.
