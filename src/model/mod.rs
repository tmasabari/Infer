mod gguf;
mod quant;
mod qwen;
mod qwen35;

use std::{path::Path, time::Instant};

use serde::Serialize;

use crate::{Error, Isa, Result, platform};

use gguf::{Artifact, Gguf, Value};

#[derive(Serialize)]
pub struct ModelInfo {
    pub artifact: &'static str,
    pub architecture: &'static str,
    pub artifact_revision: &'static str,
    pub sha256: String,
    pub mapped_pageable_bytes: usize,
    pub pinned_bytes: usize,
    pub packed_bytes: usize,
    pub weights_quantization: &'static str,
    pub norm_dtype: &'static str,
    pub layers: usize,
    pub vocabulary: usize,
    pub model_context: usize,
    pub page_cache_before_load: &'static str,
    pub validation_ms: f64,
    pub hash_ms: f64,
}

#[derive(Clone, Copy)]
pub struct SessionOptions {
    pub context: usize,
    pub threads: usize,
    pub isa: Isa,
}

#[derive(Clone, Copy)]
pub struct SelectedKernel {
    pub name: &'static str,
    pub reason: &'static str,
}

pub trait TextTokenizer {
    fn encode(&self, prompt: &str, limit: usize) -> Result<Vec<u32>>;
    fn piece(&self, token: u32) -> &[u8];
}

pub trait Session {
    /// Execute one position. Request logits only at the last prefill position or during decode.
    fn forward(&mut self, token: u32, need_logits: bool) -> Result<()>;
    fn logits(&self) -> &[f32];
    /// Consume a bounded prompt chunk; request logits only at its final position.
    fn prefill(&mut self, tokens: &[u32], need_logits: bool) -> Result<()> {
        for (i, &token) in tokens.iter().enumerate() {
            self.forward(token, need_logits && i + 1 == tokens.len())?;
        }
        Ok(())
    }
}

/// Semantic model contract. A model owns immutable weights and lends them to each session.
pub trait ModelAdapter {
    fn select_kernel(&self, isa: Isa) -> Result<SelectedKernel>;
    fn tokenizer(&self) -> Result<Box<dyn TextTokenizer + '_>>;
    fn max_prefill_batch(&self) -> usize { 1 }
    fn tokenizer_name(&self) -> &'static str {
        "qwen2-byte-bpe"
    }
    fn kv_layout(&self) -> &'static str;
    fn kv_bytes(&self, context: usize) -> Result<usize>;
    fn state_bytes(&self, context: usize) -> Result<usize>;
    fn session(&self, options: SessionOptions) -> Result<Box<dyn Session + '_>>;
    fn is_stop(&self, token: u32) -> bool;
}

pub struct LoadedModel {
    pub info: ModelInfo,
    pub adapter: Box<dyn ModelAdapter>,
}

pub const MAX_CONTEXT: usize = qwen::MAX_CONTEXT;

/// Open and validate a model using the built-in architecture registry.
///
/// # Safety
/// The opened GGUF file must stay immutable while this model or any derived session is alive.
pub unsafe fn open_model(path: &Path) -> Result<LoadedModel> {
    // SAFETY: The caller supplied the immutable backing-file guarantee.
    let artifact = unsafe { Artifact::open(path)? };
    let start = Instant::now();
    let archive = Gguf::parse(artifact.bytes())?;
    // Register new model adapters here. Each adapter validates its exact tensor and tokenizer layout.
    match archive.metadata.get("general.architecture") {
        Some(Value::Text("qwen3")) => {
            let layout = qwen::Layout::from_gguf(artifact.bytes(), archive)?;
            let validation_ms = platform::ms(start.elapsed());
            qwen::load(artifact, layout, validation_ms)
        }
        Some(Value::Text("qwen35")) => {
            let layout = qwen35::Layout::from_gguf(artifact.bytes(), archive)?;
            let validation_ms = platform::ms(start.elapsed());
            qwen35::load(artifact, layout, validation_ms)
        }
        _ => Err(Error::new(
            "unsupported_model",
            "unsupported GGUF architecture; expected qwen3 or qwen35",
        )),
    }
}
