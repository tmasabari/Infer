use cpuinfer::{Isa, SessionOptions, greedy, open_model};
use std::{env, path::Path};

#[test]
#[ignore = "requires a local Qwen3.5-0.8B Q6_K GGUF"]
fn qwen35_real_model_smoke_and_reset() {
    let path = env::var("CPUINFER_TEST_QWEN35").expect("set CPUINFER_TEST_QWEN35");
    // SAFETY: Test requires the artifact to remain immutable.
    let model = unsafe { open_model(Path::new(&path)) }.unwrap();
    assert_eq!(model.info.architecture, "qwen35");
    assert_eq!(model.info.vocabulary, 248320);
    assert_eq!(model.info.layers, 24);
    assert_eq!(model.info.sha256.len(), 64);
    let tokenizer = model.adapter.tokenizer().unwrap();
    let prompt = tokenizer.encode("The capital of France is", 508).unwrap();
    assert!(!prompt.is_empty());
    let mut expected = None;
    for threads in [1, 8] {
        let mut session = model.adapter.session(SessionOptions { context: 512, threads, isa: Isa::Auto }).unwrap();
        for (i, &token) in prompt.iter().enumerate() {
            session.forward(token, i + 1 == prompt.len()).unwrap();
        }
        let mut generated = Vec::new();
        for i in 0..4 {
            assert_eq!(session.logits().len(), 248320);
            let token = greedy(session.logits()).unwrap();
            if model.adapter.is_stop(token) { break; }
            generated.push(token);
            if i != 3 { session.forward(token, true).unwrap(); }
        }
        assert!(!generated.is_empty());
        if let Some(previous) = &expected { assert_eq!(previous, &generated); }
        else { expected = Some(generated); }
    }
}
