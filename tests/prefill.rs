use cpuinfer::{Isa, SessionOptions, greedy, open_model};
use std::{env, path::Path};

#[test]
#[ignore = "requires a local Qwen3.5-0.8B Q6_K GGUF"]
fn qwen35_prefill_matches_tokenwise_across_chunks_and_decode() {
    let path = env::var("CPUINFER_TEST_QWEN35").expect("set CPUINFER_TEST_QWEN35");
    // SAFETY: Test requires immutable backing file.
    let model = unsafe { open_model(Path::new(&path)) }.unwrap();
    let tokenizer = model.adapter.tokenizer().unwrap();
    let prompt = tokenizer.encode(&"The capital of France is. தமிழ் மொழி. ".repeat(3), 508).unwrap();
    for isa in [Isa::Scalar, Isa::Avx2, Isa::Avx512] {
        if model.adapter.select_kernel(isa).is_err() { continue; }
        let options = SessionOptions { context: 512, threads: 8, isa };
        let mut baseline = model.adapter.session(options).unwrap();
        for (i, &token) in prompt.iter().enumerate() {
            baseline.forward(token, i + 1 == prompt.len()).unwrap();
        }
        let first = greedy(baseline.logits()).unwrap();
        let expected = baseline.logits().to_vec();
        baseline.forward(first, true).unwrap();
        for batch in [2, 4, 7, 16] {
            let mut session = model.adapter.session(options).unwrap();
            for (i, chunk) in prompt.chunks(batch).enumerate() {
                session.prefill(chunk, (i + 1) * batch >= prompt.len()).unwrap();
            }
            compare(session.logits(), &expected);
            assert_eq!(greedy(session.logits()).unwrap(), first);
            session.forward(first, true).unwrap();
            compare(session.logits(), baseline.logits());
            assert_eq!(greedy(session.logits()).unwrap(), greedy(baseline.logits()).unwrap());
        }
    }
}

fn compare(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    let mut max = 0.0f32;
    let mut sq = 0.0f64;
    for (&a, &b) in actual.iter().zip(expected) {
        assert!(a.is_finite() && b.is_finite());
        let e = (a - b).abs();
        max = max.max(e);
        sq += f64::from(e) * f64::from(e);
    }
    let rmse = (sq / actual.len() as f64).sqrt();
    assert!(max <= 0.02 && rmse <= 0.002, "max={max}, rmse={rmse}");
}
