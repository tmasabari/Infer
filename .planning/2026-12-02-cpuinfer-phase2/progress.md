# Progress Log

2026-12-02: cargo check and ordinary debug/release tests passed (model tests ignored). Initial fmt check failed; cargo fmt applied. Clippy fails on existing warnings. Qwen3.5 real model initially rejected missing add_bos_token; artifact has 320 tensors and no such metadata. Updated validation to accept absence or false, matching llama.cpp default. Model-backed test passed after fix, without external logits. Existing user rust-toolchain.toml change preserved. Reference llama.cpp revision f16e79da8921a6ad8e6499a68b27d109c5716a0a.

Continuation: fixed Clippy diagnostics and all requested ordinary build checks pass. Downloaded pinned Qwen3 model, verified SHA-256 and passed ignored release test. Qwen3.5 smoke output matches llama.cpp raw completion. First scalar logits row differs from llama.cpp by max 0.576116 and RMSE 0.096524, same argmax; investigate before acceptance. llama.cpp Q6_K dot uses Q8_K activations, unlike CPUInfer FP32; causal contribution not established. Exploratory auto sweep completed; early runs overlapped other work. Scalar/AVX2/AVX512 sweeps started sequentially. See docs/cpu-infer/PHASE2_ACCEPTANCE_RESULTS.md.

Follow-up: stopped sequential ISA sweep after first scalar configuration to prioritize correctness; partial output is not a completed matrix. Four successive reference rows have matching greedy IDs but exceed provisional error limits. Next: isolate activation quantization against a higher-precision oracle and inspect layer-level differences; then resume complete benchmarks.

Accuracy/performance focus: llama.cpp converted the Q6_K weights to an F32 reference artifact, retaining the represented values. Four reference rows then matched scalar within max 0.00199 and RMSE 0.000354; original Q6_K llama.cpp executes Q8_K activations. Three multilingual prompts also matched token IDs, greedy IDs and F32 logits within limits. Direct reference comparisons pass for scalar, auto, AVX2 and AVX512. Five-repeat 8-core benchmarks showed fused paths above 66 decode tokens/s versus previous auto 29.27 on the short workload; enabled fused Q6_K auto dispatch with feature fallback test. Post-promotion auto measured 76.34 tokens/s. See acceptance results for methodology and limitations. Full original Phase 2 acceptance matrix remains outstanding.

## Session: 2026-12-02

### Current Status
- **Phase:** 1 - Requirements & Discovery
- **Started:** 2026-12-02

### Actions Taken
-

### Test Results
| Test | Expected | Actual | Status |
|------|----------|--------|--------|

### Errors
| Error | Resolution |
|-------|------------|
