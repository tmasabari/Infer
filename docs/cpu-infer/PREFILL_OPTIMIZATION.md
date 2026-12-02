# CPUInfer — batched prefill

Baseline: dfd2ec5cd1de60eff94d017182a8e7e27bf35463. Recorded long document: 10784 prompt tokens, 31.56 prefill tok/s, 13.85 decode tok/s, 341.81 s TTFT. Short prompt prefill 93–110 tok/s. Single measurements, not statistically stable. Static review: CLI repeats single-token forward through every layer; repeated weight traversal and dispatch are candidates for the short-prompt bottleneck, while six full-attention layers incur quadratic history work on long prompts. No profiler measurements are inferred.

## Implementation

- Model-neutral Session::prefill contract, with tokenwise fallback and adapter-declared chunk capacity. CLI --prefill-batch (1–16) and CPUINFER_PREFILL_BATCH; default 1 pending acceptance. Qwen3 preserves its original execution path.
- Qwen3.5 layer-major bounded chunks, shared weights, one batched projection per group. GDN convolution/state and full-attention KV updates remain causal, and only the last token needs the output head.
- Native Q6_K AVX512 four-token microtile reuses decoded weights within registers. Other types/ISAs decode one row into worker-local stack scratch and reuse it across prompt rows, using selected FP32 SIMD dot. No activation requantization or persistent weight copy.
- Full attention shards independent heads across the existing pool and uses SIMD scaled value accumulation (separate multiply and add); this also applies to ordinary decode. History complexity remains quadratic for prefill, linear for decode. GDN still executes sequentially in time; each token's independent heads use existing sharding.
- Chunk workspace is preallocated and included in state_bytes; no allocations in batch forward. Cancellation is checked between chunks; batch 1 retains token-boundary cancellation. No changes to public SessionOptions.
- The new prefill path is opt-in until real-artifact parity and representative gains are demonstrated. Source changes have not been built or tested in the editing environment.

## Validate

    cargo fmt --all
    cargo test --locked
    cargo clippy --locked --all-targets -- -D warnings
    cargo build --release --locked
    CPUINFER_TEST_QWEN35="$MODEL" cargo test --release --locked --test prefill -- --ignored
    CPUINFER_TEST_QWEN35="$MODEL" cargo test --release --locked --test qwen35 -- --ignored

The added test compares tokenwise/batch 2,4,7,16 logits and next decode token across available ISAs, including uneven tails and mixed language. Also run the existing pinned Qwen3 regression and existing external F32 reference test. Validate long contexts against tokenwise baseline and trusted expanded-weight F32 reference; do not relax tolerance to hide defects. Check cancellation, context rejection, zero allocation and measured RSS.

    mkdir -p target/cpuinfer
    BIN=target/release/cpuinfer
    for batch in 1 2 4 8 16; do
      "$BIN" benchmark --model "$MODEL" --prompt "$PROMPT" \
        --context 16384 --max-tokens 128 --threads 8 --isa auto \
        --prefill-batch "$batch" --warmup 1 --repeats 5 \
        --manifest "target/cpuinfer/prefill-b$batch.jsonl"
    done

Use identical workload suite document prompt and short prompts; verify exact prompt token count and generated checksums. Compare original revision and batch 1 in the new revision to isolate attention change. Record medians, dispersion, prefill/TTFT, decode, RSS and hardware. The workload suite accepts --prefill-batch and forwards it explicitly to each child (it strips CPUINFER_* variables). Inspect manifests for effective size.

## Acceptance and next steps

Promote automatic batch size only after parity, allocation/resource checks, and repeatable end-to-end prefill improvement without decode regression. If the 10K workload remains attention-bound, profile tiled/online softmax, cache blocking across queries, and KV layout; if recurrent operations dominate, evaluate head-major processing across a chunk and SIMD recurrence. Evaluate larger tiles and BF16 or integer activation kernels only behind separate numerical acceptance. No projected throughput is presented as measured.
