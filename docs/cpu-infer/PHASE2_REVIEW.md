# CPUInfer Phase 2 review and acceptance

Review baseline: 1a214fdf016f1020a6fe11452498bb8d480ffc7b. Requirements: PRODUCT_REQUIREMENTS.md, IMPLEMENTATION_ROADMAP.md and KERNEL_DESIGN.md. Status: static review and implementation; no build, execution or target-host benchmark evidence in this change.

## Requirements traceability

| Requirement | Implementation/review | Remaining acceptance |
|---|---|---|
| CPU-PR-001 | Architecture registry, immutable GGUF mmap, strict pinned Qwen3; Qwen3.5 shape/type/geometry and split tensor-count checks | Verify exact local Q6_K GGUF, record digest |
| CPU-PR-002 | Raw incremental greedy decode, token bounds, cancellation; Qwen3.5 EOG set corrected | Real-model generation and cancellation |
| CPU-PR-003 | Q8_0 prior scalar path retained; Q6_K independent unpack oracle, fused SIMD tests; hybrid logit test | Trusted reference tokenization/logits and actual tests |
| CPU-PR-004 | Preallocated KV, recurrence, per-head output tails and scratch; allocation regression test | Run allocation test, verify measured RSS |
| CPU-PR-005 | Runtime-gated AVX2/AVX512, scalar fallback; fused Q6_K requires explicit ISA | Hardware kernel tests and measured win |
| CPU-PR-006 | Existing CLI and model-neutral contracts preserved | Build/CLI regression |
| CPU-PR-007 | Existing manifest plus Q6_K kernel selection; model hash and state bytes | Save representative run records |
| CPU-PR-008 | Persistent workers, grouped FFN projection, disjoint recurrent-head sharding; sweep 1/2/4/8/16 | Ryzen physical-core/SMT sweep |
| CPU-PR-009 | Pure Rust, no new dependencies | Clean build |

## Phase 2 work packages

WP-02.1: Q8_0 already has scalar/AVX2/AVX512 implementations. Q6_K fused kernels unpack signed six-bit values in SIMD registers, apply FP16 superblock and signed group scales and accumulate against FP32 input, without a temporary dequantized block. Unaligned loads are used deliberately because 210-byte blocks do not guarantee alignment; incomplete block lengths are rejected. No VNNI input requantization (would change numerical behavior). Auto retains the previous Q6_K baseline until explicit ISA parity and measured gains justify promotion. Explicit ISA modes select experimental fused Q6_K when required features are present.

WP-02.2: retain immutable mapped weight representation and zero packed bytes until an end-to-end profile identifies a winning packing candidate. Packing is conditional in the roadmap, not an unconditional copy of all weights. Existing hash/validation time, mapped and packed bytes, peak RSS and request-state bytes remain in the manifest. Fixed-size GDN head-output tails are accounted in request state. Test steady-state allocation counts. No packed speedup is claimed.

WP-02.3: reuse existing single persistent pool; group gate/up projections into one dispatch; partition independent GDN heads across workers; each owns disjoint recurrent state and preallocated output. No external library threads. Full attention remains sequential within its six layers; profile before further parallelization.

## Reproducible validation

From repository root:

    cargo fmt --all
    cargo test --locked
    cargo clippy --locked --all-targets -- -D warnings
    cargo build --locked --release

Set Q3 to the original pinned Q8_0 model path, Q35 to the exact Qwen3.5 Q6_K file path. Record sha256sum for both.

    CPUINFER_TEST_MODEL="$Q3" cargo test --locked --release --test rust_model -- --ignored
    CPUINFER_TEST_QWEN35="$Q35" cargo test --locked --release --test qwen35 -- --ignored

Optional trusted F32LE logits file: export CPUINFER_QWEN35_REFERENCE_LOGITS with consecutive full vocabulary logits for the raw prompt and each greedy sampling position, using the same GGUF, prompt token IDs, context and no chat template. The reference must stop at EOG or four tokens. Run the Qwen3.5 test again. Current provisional tolerance is max abs 0.02 and RMSE 0.002; record actual error and do not relax merely to make a test pass. Exact tokenization and external logits acceptance remain required, including Tamil/mixed text and longer contexts.

    mkdir -p target/cpuinfer
    BIN=target/release/cpuinfer
    "$BIN" features
    "$BIN" inspect --model "$Q35"
    for isa in scalar auto avx2 avx512; do
      "$BIN" sweep --model "$Q35" --isa "$isa" --context 512 \
        --max-tokens 24 --repeats 5 --output "target/cpuinfer/qwen35-$isa.jsonl" || exit 1
    done

Run analogous sweeps for Q3, using distinct output paths. Compare medians, min/max, decode/prefill, token checksum, TTFT, state and peak RSS, same hardware and conditions. Compare across ISA modes separately (each sweep checks within-mode checksum). Use fresh output files. Use --unbound only on VMs/test hosts; target evidence requires physical-core/SMT mapping. Record RAM speed, power policy, temperatures, CPU flags and build revision. Phase 2 is complete only when tests, trusted logits and end-to-end improvement over scalar are recorded. Do not promote fused kernels automatically until evidence meets KERNEL_DESIGN.md section 11.

## Review limitations

No accessible target GGUF, Rust compiler, or Ryzen host in the editing environment. Static code inspection is not runtime evidence. No packed representation, optional AMD libraries, multi-token prefill, speculative decoding or new framework introduced. Qwen3.5 work is additive to dense MVP; update product scope only after validation.
