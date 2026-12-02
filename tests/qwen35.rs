use cpuinfer::{Isa, SessionOptions, greedy, open_model};
use std::{alloc::{GlobalAlloc, Layout, System}, env, path::Path, sync::atomic::{AtomicBool, AtomicUsize, Ordering}};

struct Tracked;
#[global_allocator]
static ALLOCATOR: Tracked = Tracked;
static TRACK: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: delegates allocation and deallocation to the system allocator.
unsafe impl GlobalAlloc for Tracked {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK.load(Ordering::Relaxed) { ALLOCS.fetch_add(1, Ordering::Relaxed); }
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
#[ignore = "requires a local Qwen3.5-0.8B Q6_K GGUF"]
fn qwen35_real_model_parity_reset_and_no_allocations() {
    let path = env::var("CPUINFER_TEST_QWEN35").expect("set CPUINFER_TEST_QWEN35");
    // SAFETY: Test requires the artifact to remain immutable.
    let model = unsafe { open_model(Path::new(&path)) }.unwrap();
    assert_eq!(model.info.architecture, "qwen35");
    assert_eq!(model.info.vocabulary, 248320);
    assert_eq!(model.info.layers, 24);
    assert_eq!(model.info.sha256.len(), 64);
    assert_eq!(model.adapter.kv_bytes(512).unwrap(), 512 * 24 * 1024);
    for token in [248044, 248046, 248063, 248064, 248065] { assert!(model.adapter.is_stop(token)); }
    let tokenizer = model.adapter.tokenizer().unwrap();
    let prompt = tokenizer.encode("The capital of France is", 508).unwrap();
    assert!(!prompt.is_empty());
    let options = |threads, isa| SessionOptions { context: 512, threads, isa };
    let mut reference = model.adapter.session(options(1, Isa::Scalar)).unwrap();
    for (i, &token) in prompt.iter().enumerate() {
        reference.forward(token, i + 1 == prompt.len()).unwrap();
    }
    let mut expected = Vec::new();
    let mut tokens = Vec::new();
    for step in 0..4 {
        expected.push(reference.logits().to_vec());
        let token = greedy(reference.logits()).unwrap();
        tokens.push(token);
        if model.adapter.is_stop(token) || step == 3 { break; }
        reference.forward(token, true).unwrap();
    }
    // Optional trusted reference: consecutive little-endian F32 logit rows from
    // the exact same GGUF, prompt IDs, greedy sampling and context.
    if let Ok(path) = env::var("CPUINFER_QWEN35_REFERENCE_LOGITS") {
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(bytes.len(), expected.len() * 248320 * 4);
        for (row, source) in expected.iter().zip(bytes.chunks_exact(248320 * 4)) {
            let oracle: Vec<_> = source.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            compare(row, &oracle);
            assert_eq!(greedy(row).unwrap(), greedy(&oracle).unwrap());
        }
    }
    for (threads, isa) in [(1, Isa::Scalar), (1, Isa::Auto), (2, Isa::Auto), (4, Isa::Auto),
                          (8, Isa::Auto), (16, Isa::Auto), (8, Isa::Avx2), (8, Isa::Avx512)] {
        if model.adapter.select_kernel(isa).is_err() { continue; }
        let mut session = model.adapter.session(options(threads, isa)).unwrap();
        for (i, &token) in prompt.iter().enumerate() {
            session.forward(token, i + 1 == prompt.len()).unwrap();
        }
        for (i, row) in expected.iter().enumerate() {
            compare(session.logits(), row);
            assert_eq!(greedy(session.logits()).unwrap(), tokens[i]);
            if i + 1 < expected.len() {
                ALLOCS.store(0, Ordering::Relaxed);
                TRACK.store(true, Ordering::Relaxed);
                let forward = session.forward(tokens[i], true);
                let sample = greedy(session.logits());
                TRACK.store(false, Ordering::Relaxed);
                forward.unwrap();
                sample.unwrap();
                assert_eq!(ALLOCS.load(Ordering::Relaxed), 0);
            }
        }
    }
}

// Provisional limits, deliberately not a claim of measured reference parity.
fn compare(actual: &[f32], reference: &[f32]) {
    assert_eq!(actual.len(), reference.len());
    let mut maximum = 0.0f32;
    let mut square = 0.0f64;
    for (&a, &b) in actual.iter().zip(reference) {
        assert!(a.is_finite() && b.is_finite());
        let error = (a - b).abs();
        maximum = maximum.max(error);
        square += f64::from(error) * f64::from(error);
    }
    let rmse = (square / actual.len() as f64).sqrt();
    assert!(maximum <= 0.02 && rmse <= 0.002, "max={maximum}, rmse={rmse}");
}
