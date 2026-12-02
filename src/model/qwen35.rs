//! Text-only Qwen3.5-0.8B: hybrid gated attention and recurrent Gated DeltaNet.
mod attention;
mod prefill;

use super::{
    LoadedModel, ModelAdapter, ModelInfo, SelectedKernel, Session, SessionOptions, TextTokenizer,
    gguf::{Artifact, DType, Gguf, Tensor, Value},
    quant::{project, project_many, unpack},
};
use crate::{
    Error, Isa, Result,
    error::{size_overflow, zeroed},
    kernels::{Kernels, rms_normalize},
    tokenizer::Tokenizer,
    workers::Workers,
};
use attention::{Attention, AttentionState, Full, Linear, Scratch};
use prefill::Prefill;
use std::ops::Range;

const WIDTH: usize = 1024;
const FF: usize = 3584;
const LAYERS: usize = 24;
const VOCAB: usize = 248_320;
const MODEL_CONTEXT: usize = 262_144;
const EPS: f32 = 1e-6;
const MATRICES: &[DType] = &[DType::Q6K, DType::Q8, DType::F32, DType::F16, DType::BF16];

struct Layer {
    norm: Tensor,
    post: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    attention: Attention,
}

pub struct Layout {
    embedding: Tensor,
    output: Tensor,
    output_norm: Tensor,
    layers: Vec<Layer>,
    tokens: Vec<Range<usize>>,
    merges: Vec<Range<usize>>,
    types: Vec<i32>,
    eos: u32,
}

impl Layout {
    pub fn from_gguf(bytes: &[u8], mut gguf: Gguf<'_>) -> Result<Self> {
        for (key, value) in [
            ("general.type", Value::Text("model")),
            ("general.file_type", Value::U32(18)),
            ("general.quantization_version", Value::U32(2)),
            ("qwen35.embedding_length", Value::U32(WIDTH as u32)),
            ("qwen35.feed_forward_length", Value::U32(FF as u32)),
            ("qwen35.context_length", Value::U32(MODEL_CONTEXT as u32)),
            ("qwen35.attention.head_count", Value::U32(8)),
            ("qwen35.attention.head_count_kv", Value::U32(2)),
            ("qwen35.attention.key_length", Value::U32(256)),
            ("qwen35.attention.value_length", Value::U32(256)),
            ("qwen35.attention.layer_norm_rms_epsilon", Value::F32(EPS)),
            ("qwen35.rope.freq_base", Value::F32(10_000_000.0)),
            ("qwen35.rope.dimension_count", Value::U32(64)),
            (
                "qwen35.rope.dimension_sections",
                Value::Integers(vec![11, 11, 10, 0]),
            ),
            ("qwen35.ssm.conv_kernel", Value::U32(4)),
            ("qwen35.ssm.state_size", Value::U32(128)),
            ("qwen35.ssm.group_count", Value::U32(16)),
            ("qwen35.ssm.time_step_rank", Value::U32(16)),
            ("qwen35.ssm.inner_size", Value::U32(2048)),
            ("qwen35.full_attention_interval", Value::U32(4)),
            ("tokenizer.ggml.model", Value::Text("gpt2")),
            ("tokenizer.ggml.pre", Value::Text("qwen35")),
        ] {
            gguf.require(key, value)?;
        }
        if !matches!(
            gguf.metadata.get("tokenizer.ggml.add_bos_token"),
            None | Some(Value::Bool(false))
        ) {
            return Err(Error::new(
                "unsupported_model",
                "Qwen3.5 tokenizer must not add a BOS token",
            ));
        }
        let mtp = match (
            gguf.metadata.get("qwen35.block_count"),
            gguf.metadata.get("qwen35.nextn_predict_layers"),
        ) {
            (Some(Value::U32(24)), None | Some(Value::U32(0))) => false,
            (Some(Value::U32(25)), Some(Value::U32(1))) => true,
            _ => {
                return Err(Error::new(
                    "unsupported_model",
                    "expected 24 text layers and at most one unused MTP layer",
                ));
            }
        };
        let expected_tensors = if mtp { 335 } else { 320 };
        if gguf.tensor_count()
            != expected_tensors + usize::from(gguf.contains_tensor("output.weight"))
        {
            return Err(Error::new(
                "unsupported_model",
                "unexpected Qwen3.5 tensor count for split text export",
            ));
        }
        let eos = match gguf.metadata.get("tokenizer.ggml.eos_token_id") {
            Some(Value::U32(n @ (248044 | 248046))) => *n,
            _ => {
                return Err(Error::new(
                    "unsupported_model",
                    "unexpected Qwen3.5 EOS token",
                ));
            }
        };
        let matrix =
            |name: &str, columns, rows| gguf.checked_tensor(name, columns, rows, 2, MATRICES);
        let embedding = matrix("token_embd.weight", WIDTH, VOCAB)?;
        let output = if gguf.contains_tensor("output.weight") {
            matrix("output.weight", WIDTH, VOCAB)?
        } else {
            embedding
        };
        let output_norm = gguf.tensor("output_norm.weight", WIDTH, 1, DType::F32)?;
        let mut layers = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let name = |suffix: &str| format!("blk.{i}.{suffix}");
            let matrix = |suffix, columns, rows| matrix(&name(suffix), columns, rows);
            let norm = |suffix, columns| gguf.tensor(&name(suffix), columns, 1, DType::F32);
            let attention = if (i + 1) % 4 == 0 {
                Attention::Full(Full {
                    q: matrix("attn_q.weight", WIDTH, 4096)?,
                    k: matrix("attn_k.weight", WIDTH, 512)?,
                    v: matrix("attn_v.weight", WIDTH, 512)?,
                    q_norm: norm("attn_q_norm.weight", 256)?,
                    k_norm: norm("attn_k_norm.weight", 256)?,
                    out: matrix("attn_output.weight", 2048, WIDTH)?,
                })
            } else {
                Attention::Linear(Linear {
                    qkv: matrix("attn_qkv.weight", WIDTH, 6144)?,
                    z: matrix("attn_gate.weight", WIDTH, 2048)?,
                    beta: matrix("ssm_beta.weight", WIDTH, 16)?,
                    alpha: matrix("ssm_alpha.weight", WIDTH, 16)?,
                    conv: gguf.checked_tensor(
                        &name("ssm_conv1d.weight"),
                        4,
                        6144,
                        2,
                        &[DType::F32],
                    )?,
                    a: norm("ssm_a", 16)?,
                    dt: norm("ssm_dt.bias", 16)?,
                    norm: norm("ssm_norm.weight", 128)?,
                    out: matrix("ssm_out.weight", 2048, WIDTH)?,
                })
            };
            layers.push(Layer {
                norm: norm("attn_norm.weight", WIDTH)?,
                post: norm("post_attention_norm.weight", WIDTH)?,
                gate: matrix("ffn_gate.weight", WIDTH, FF)?,
                up: matrix("ffn_up.weight", WIDTH, FF)?,
                down: matrix("ffn_down.weight", FF, WIDTH)?,
                attention,
            });
        }
        let mut strings = |key, count| match gguf.metadata.remove(key) {
            Some(Value::Strings(v)) if v.len() == count => Ok(v
                .into_iter()
                .map(|s| {
                    let start = s.as_ptr() as usize - bytes.as_ptr() as usize;
                    start..start + s.len()
                })
                .collect()),
            _ => Err(Error::new(
                "unsupported_model",
                format!("invalid tokenizer metadata: {key}"),
            )),
        };
        let tokens = strings("tokenizer.ggml.tokens", VOCAB)?;
        let merges = strings("tokenizer.ggml.merges", 247_587)?;
        let types = match gguf.metadata.remove("tokenizer.ggml.token_type") {
            Some(Value::Integers(v)) if v.len() == VOCAB => v,
            _ => {
                return Err(Error::new(
                    "unsupported_model",
                    "invalid Qwen3.5 token types",
                ));
            }
        };
        Ok(Self {
            embedding,
            output,
            output_norm,
            layers,
            tokens,
            merges,
            types,
            eos,
        })
    }
}

pub fn load(artifact: Artifact, layout: Layout, validation_ms: f64) -> Result<LoadedModel> {
    let (sha256, hash_ms) = artifact.fingerprint();
    let info = ModelInfo {
        artifact: "Qwen3.5-0.8B-Q6_K.gguf",
        architecture: "qwen35",
        artifact_revision: "local-unpinned",
        sha256,
        mapped_pageable_bytes: artifact.bytes().len(),
        pinned_bytes: 0,
        packed_bytes: 0,
        weights_quantization: "Q6_K",
        norm_dtype: "F32",
        layers: LAYERS,
        vocabulary: VOCAB,
        model_context: MODEL_CONTEXT,
        page_cache_before_load: artifact.cache_state,
        validation_ms,
        hash_ms,
    };
    Ok(LoadedModel {
        info,
        adapter: Box::new(Qwen35 { artifact, layout }),
    })
}

struct Qwen35 {
    artifact: Artifact,
    layout: Layout,
}

fn context_check(context: usize) -> Result<()> {
    if !(1..=super::MAX_CONTEXT).contains(&context) {
        return Err(Error::new(
            "invalid_config",
            "context exceeds CPUInfer runtime limit",
        ));
    }
    Ok(())
}

impl ModelAdapter for Qwen35 {
    fn select_kernel(&self, isa: Isa) -> Result<SelectedKernel> {
        let k = Kernels::select(isa)?;
        Ok(SelectedKernel {
            name: k.q6_name(),
            reason: k.reason,
        })
    }
    fn tokenizer(&self) -> Result<Box<dyn TextTokenizer + '_>> {
        let strings = |ranges: &[Range<usize>]| {
            ranges
                .iter()
                .map(|r| {
                    std::str::from_utf8(&self.artifact.bytes()[r.clone()])
                        .expect("validated metadata")
                })
                .collect()
        };
        Ok(Box::new(Tokenizer::qwen35(
            strings(&self.layout.tokens),
            self.layout.types.clone(),
            strings(&self.layout.merges),
        )?))
    }
    fn max_prefill_batch(&self) -> usize { prefill::MAX_BATCH }
    fn tokenizer_name(&self) -> &'static str {
        "qwen35-byte-bpe"
    }
    fn kv_layout(&self) -> &'static str {
        "hybrid-full-kv-f32-gdn-state-v1"
    }
    fn kv_bytes(&self, context: usize) -> Result<usize> {
        context_check(context)?;
        context
            .checked_mul(6 * 2 * 512 * 4)
            .ok_or_else(size_overflow)
    }
    fn state_bytes(&self, context: usize) -> Result<usize> {
        let kv = self.kv_bytes(context)?;
        // Recurrent state and convolution history, plus preallocated shared scratch.
        let floats = 18 * attention::LINEAR_STATE + Scratch::elements(context) + 3 * WIDTH + 2 * FF + VOCAB + Prefill::elements();
        kv.checked_add(floats * 4 + size_of::<Executor>() + LAYERS * size_of::<AttentionState>())
            .ok_or_else(size_overflow)
    }
    fn session(&self, options: SessionOptions) -> Result<Box<dyn Session + '_>> {
        context_check(options.context)?;
        let mut states = Vec::with_capacity(LAYERS);
        for layer in &self.layout.layers {
            states.push(AttentionState::new(&layer.attention, options.context)?);
        }
        Ok(Box::new(Executor {
            model: self,
            position: 0,
            capacity: options.context,
            kernels: Kernels::select(options.isa)?,
            workers: Workers::new(options.threads)?,
            states,
            scratch: Scratch::new(options.context)?,
            prefill: Prefill::new()?,
            hidden: zeroed(WIDTH)?,
            normalized: zeroed(WIDTH)?,
            residual: zeroed(WIDTH)?,
            feed_forward: zeroed(2 * FF)?,
            logits: zeroed(VOCAB)?,
            valid: false,
        }))
    }
    fn is_stop(&self, token: u32) -> bool {
        token == self.layout.eos || matches!(token, 248044 | 248046 | 248063 | 248064 | 248065)
    }
}

struct Executor<'a> {
    model: &'a Qwen35,
    position: usize,
    capacity: usize,
    kernels: Kernels,
    workers: Workers,
    states: Vec<AttentionState>,
    scratch: Scratch,
    prefill: Prefill,
    hidden: Vec<f32>,
    normalized: Vec<f32>,
    residual: Vec<f32>,
    feed_forward: Vec<f32>,
    logits: Vec<f32>,
    valid: bool,
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

impl Session for Executor<'_> {
    fn forward(&mut self, token: u32, need_logits: bool) -> Result<()> {
        if token as usize >= VOCAB {
            return Err(Error::new(
                "invalid_token",
                "token outside Qwen3.5 vocabulary",
            ));
        }
        if self.position >= self.capacity {
            return Err(Error::new(
                "context_exhausted",
                "hybrid state capacity exhausted",
            ));
        }
        self.valid = false;
        let a = &self.model.artifact;
        let layout = &self.model.layout;
        unpack(
            layout.embedding.dtype,
            layout.embedding.row(a, token as usize),
            &mut self.hidden,
        );
        for (layer, state) in layout.layers.iter().zip(&mut self.states) {
            self.normalized.copy_from_slice(&self.hidden);
            rms_normalize(&mut self.normalized, layer.norm.bytes(a), EPS);
            self.scratch.forward(
                &layer.attention,
                state,
                self.position,
                &mut self.workers,
                self.kernels,
                a,
                &self.normalized,
                &mut self.residual,
            )?;
            for (x, r) in self.hidden.iter_mut().zip(&self.residual) {
                *x += r;
            }
            self.normalized.copy_from_slice(&self.hidden);
            rms_normalize(&mut self.normalized, layer.post.bytes(a), EPS);
            project_many(
                &mut self.workers,
                self.kernels,
                a,
                [layer.gate, layer.up],
                &self.normalized,
                &mut self.feed_forward,
            )?;
            let (gate, up) = self.feed_forward.split_at_mut(FF);
            for (g, u) in gate.iter_mut().zip(up) {
                *g = silu(*g) * *u;
            }
            project(
                &mut self.workers,
                self.kernels,
                a,
                layer.down,
                gate,
                &mut self.residual,
            )?;
            for (x, r) in self.hidden.iter_mut().zip(&self.residual) {
                *x += r;
            }
        }
        if need_logits {
            rms_normalize(&mut self.hidden, layout.output_norm.bytes(a), EPS);
            project(
                &mut self.workers,
                self.kernels,
                a,
                layout.output,
                &self.hidden,
                &mut self.logits,
            )?;
            self.valid = true;
        }
        self.position += 1;
        Ok(())
    }
    fn prefill(&mut self, tokens: &[u32], need_logits: bool) -> Result<()> {
        if tokens.is_empty() { return Ok(()); }
        if tokens.len() == 1 { return self.forward(tokens[0], need_logits); }
        if tokens.len() > prefill::MAX_BATCH || tokens.len() > self.capacity - self.position {
            return Err(Error::new("context_exhausted", "prefill chunk exceeds workspace or context"));
        }
        if tokens.iter().any(|&t| t as usize >= VOCAB) {
            return Err(Error::new("invalid_token", "token outside Qwen3.5 vocabulary"));
        }
        self.valid = false;
        self.prefill.execute(self.model, tokens, self.position, &mut self.states,
            &mut self.scratch, &mut self.workers, self.kernels, &mut self.hidden)?;
        if need_logits {
            rms_normalize(&mut self.hidden, self.model.layout.output_norm.bytes(&self.model.artifact), EPS);
            project(&mut self.workers, self.kernels, &self.model.artifact, self.model.layout.output,
                &self.hidden, &mut self.logits)?;
            self.valid = true;
        }
        self.position += tokens.len();
        Ok(())
    }

    fn logits(&self) -> &[f32] {
        if self.valid { &self.logits } else { &[] }
    }
}
