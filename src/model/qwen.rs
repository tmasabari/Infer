use std::ops::Range;

use crate::{
    Error, Isa, Result,
    error::{size_overflow, zeroed},
    kernels::{Kernels, rms_normalize, rope_neox, unpack_q8},
    tokenizer::Tokenizer,
    workers::Workers,
};

use super::{
    LoadedModel, ModelAdapter, ModelInfo, SelectedKernel, Session, SessionOptions, TextTokenizer,
    gguf::{Artifact, DType, Gguf, Tensor, Value},
};

const LAYERS: usize = 28;
const WIDTH: usize = 1024;
const FF: usize = 3072;
const HEADS: usize = 16;
const KV_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const Q_WIDTH: usize = HEADS * HEAD_DIM;
const KV_WIDTH: usize = KV_HEADS * HEAD_DIM;
const QKV_WIDTH: usize = Q_WIDTH + 2 * KV_WIDTH;
const VOCABULARY: usize = 151_936;
pub const MAX_CONTEXT: usize = 40_960;
const EPSILON: f32 = 1.0e-6;
const ROPE_BASE: f32 = 1.0e6;
const STOP: [u32; 6] = [128247, 151643, 151645, 151662, 151663, 151664];
const SHA: &str = "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031";
const ARTIFACT_BYTES: usize = 639_446_688;

struct Layer {
    attention_norm: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    attention_output: Tensor,
    feed_forward_norm: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
}

pub struct Layout {
    embedding: Tensor,
    output_norm: Tensor,
    layers: Vec<Layer>,
    tokens: Vec<Range<usize>>,
    merges: Vec<Range<usize>>,
    types: Vec<i32>,
}

impl Layout {
    pub fn from_gguf(bytes: &[u8], mut gguf: Gguf<'_>) -> Result<Self> {
        for (key, value) in [
            ("general.type", Value::Text("model")),
            ("general.file_type", Value::U32(7)),
            ("general.quantization_version", Value::U32(2)),
            ("qwen3.block_count", Value::U32(LAYERS as u32)),
            ("qwen3.embedding_length", Value::U32(WIDTH as u32)),
            ("qwen3.feed_forward_length", Value::U32(FF as u32)),
            ("qwen3.context_length", Value::U32(MAX_CONTEXT as u32)),
            ("qwen3.attention.head_count", Value::U32(HEADS as u32)),
            ("qwen3.attention.head_count_kv", Value::U32(KV_HEADS as u32)),
            ("qwen3.attention.key_length", Value::U32(HEAD_DIM as u32)),
            ("qwen3.attention.value_length", Value::U32(HEAD_DIM as u32)),
            (
                "qwen3.attention.layer_norm_rms_epsilon",
                Value::F32(EPSILON),
            ),
            ("qwen3.rope.freq_base", Value::F32(ROPE_BASE)),
            ("tokenizer.ggml.model", Value::Text("gpt2")),
            ("tokenizer.ggml.pre", Value::Text("qwen2")),
            ("tokenizer.ggml.add_bos_token", Value::Bool(false)),
            ("tokenizer.ggml.eos_token_id", Value::U32(151645)),
            ("tokenizer.ggml.bos_token_id", Value::U32(151643)),
        ] {
            gguf.require(key, value)?;
        }
        if gguf.tensor_count() != 2 + LAYERS * 11 {
            return Err(Error::new(
                "unsupported_model",
                "expected exactly 310 tensors with a tied embedding/output head",
            ));
        }
        let mut layers = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let tensor = |suffix, cols, rows, dtype| {
                gguf.tensor(&format!("blk.{i}.{suffix}.weight"), cols, rows, dtype)
            };
            let matrix = |suffix, cols, rows| tensor(suffix, cols, rows, DType::Q8);
            let norm = |suffix, cols| tensor(suffix, cols, 1, DType::F32);
            layers.push(Layer {
                attention_norm: norm("attn_norm", WIDTH)?,
                q: matrix("attn_q", WIDTH, Q_WIDTH)?,
                k: matrix("attn_k", WIDTH, KV_WIDTH)?,
                v: matrix("attn_v", WIDTH, KV_WIDTH)?,
                q_norm: norm("attn_q_norm", HEAD_DIM)?,
                k_norm: norm("attn_k_norm", HEAD_DIM)?,
                attention_output: matrix("attn_output", Q_WIDTH, WIDTH)?,
                feed_forward_norm: norm("ffn_norm", WIDTH)?,
                gate: matrix("ffn_gate", WIDTH, FF)?,
                up: matrix("ffn_up", WIDTH, FF)?,
                down: matrix("ffn_down", FF, WIDTH)?,
            });
        }
        let embedding = gguf.tensor("token_embd.weight", WIDTH, VOCABULARY, DType::Q8)?;
        let output_norm = gguf.tensor("output_norm.weight", WIDTH, 1, DType::F32)?;
        let mut strings = |key, expected| match gguf.metadata.remove(key) {
            Some(Value::Strings(values)) if values.len() == expected => Ok(values
                .into_iter()
                .map(|s| {
                    let start = s.as_ptr() as usize - bytes.as_ptr() as usize;
                    start..start + s.len()
                })
                .collect()),
            _ => Err(Error::new(
                "unsupported_model",
                format!("missing or invalid GGUF metadata: {key}"),
            )),
        };
        let tokens = strings("tokenizer.ggml.tokens", VOCABULARY)?;
        let merges = strings("tokenizer.ggml.merges", 151_387)?;
        let Some(Value::Integers(types)) = gguf
            .metadata
            .remove("tokenizer.ggml.token_type")
            .filter(|v| matches!(v, Value::Integers(n) if n.len() == VOCABULARY))
        else {
            return Err(Error::new(
                "unsupported_model",
                "invalid tokenizer token-type metadata",
            ));
        };
        Ok(Self {
            embedding,
            output_norm,
            layers,
            tokens,
            merges,
            types,
        })
    }
}

pub fn load(artifact: Artifact, layout: Layout, validation_ms: f64) -> Result<LoadedModel> {
    let hash_ms = artifact.verify(ARTIFACT_BYTES, SHA)?;
    let info = ModelInfo {
        artifact: "Qwen3-0.6B-Q8_0.gguf",
        architecture: "qwen3",
        artifact_revision: "23749fefcc72300e3a2ad315e1317431b06b590a",
        sha256: SHA.into(),
        mapped_pageable_bytes: artifact.bytes().len(),
        pinned_bytes: 0,
        packed_bytes: 0,
        weights_quantization: "Q8_0",
        norm_dtype: "F32",
        layers: LAYERS,
        vocabulary: VOCABULARY,
        model_context: MAX_CONTEXT,
        page_cache_before_load: artifact.cache_state,
        validation_ms,
        hash_ms,
    };
    Ok(LoadedModel {
        info,
        adapter: Box::new(Qwen { artifact, layout }),
    })
}

struct Qwen {
    artifact: Artifact,
    layout: Layout,
}

impl TextTokenizer for Tokenizer {
    fn encode(&self, prompt: &str, limit: usize) -> Result<Vec<u32>> {
        self.encode(prompt, limit)
    }
    fn piece(&self, token: u32) -> &[u8] {
        self.piece(token)
    }
}

impl ModelAdapter for Qwen {
    fn select_kernel(&self, isa: Isa) -> Result<SelectedKernel> {
        let kernels = Kernels::select(isa)?;
        Ok(SelectedKernel {
            name: kernels.name,
            reason: kernels.reason,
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
        Ok(Box::new(Tokenizer::new(
            strings(&self.layout.tokens),
            self.layout.types.clone(),
            strings(&self.layout.merges),
        )?))
    }

    fn kv_layout(&self) -> &'static str {
        "layer-kv-position-head-f32-v1"
    }
    fn kv_bytes(&self, context: usize) -> Result<usize> {
        kv_elements(context)?
            .checked_mul(size_of::<f32>())
            .ok_or_else(size_overflow)
    }
    fn state_bytes(&self, context: usize) -> Result<usize> {
        let scratch = VOCABULARY + 3 * WIDTH + QKV_WIDTH + Q_WIDTH + 2 * FF;
        let attention = context
            .checked_add(HEAD_DIM)
            .and_then(|n| n.checked_mul(HEADS))
            .ok_or_else(size_overflow)?;
        let kv = kv_elements(context)?;
        let elements = scratch
            .checked_add(attention)
            .and_then(|n| n.checked_add(kv))
            .ok_or_else(size_overflow)?;
        elements
            .checked_mul(size_of::<f32>())
            .and_then(|n| n.checked_add(size_of::<Executor>()))
            .ok_or_else(size_overflow)
    }

    fn session(&self, options: SessionOptions) -> Result<Box<dyn Session + '_>> {
        Ok(Box::new(Executor::new(self, options)?))
    }

    fn is_stop(&self, token: u32) -> bool {
        STOP.contains(&token)
    }
}

fn kv_elements(context: usize) -> Result<usize> {
    context
        .checked_mul(LAYERS * 2 * KV_WIDTH)
        .ok_or_else(size_overflow)
}

struct Executor<'a> {
    model: &'a Qwen,
    capacity: usize,
    position: usize,
    kernels: Kernels,
    workers: Workers,
    kv: Vec<f32>,
    attention: Vec<f32>,
    hidden: Vec<f32>,
    normalized: Vec<f32>,
    residual: Vec<f32>,
    qkv: Vec<f32>,
    attended: Vec<f32>,
    feed_forward: Vec<f32>,
    logits: Vec<f32>,
    logits_valid: bool,
    frequency: [f32; HEAD_DIM / 2],
}

impl<'a> Executor<'a> {
    fn new(model: &'a Qwen, options: SessionOptions) -> Result<Self> {
        let capacity = options.context;
        if !(1..=MAX_CONTEXT).contains(&capacity) {
            return Err(Error::new(
                "invalid_config",
                "context is outside supported capacity",
            ));
        }
        Ok(Self {
            model,
            capacity,
            position: 0,
            kernels: Kernels::select(options.isa)?,
            workers: Workers::new(options.threads)?,
            kv: zeroed(kv_elements(capacity)?)?,
            attention: zeroed(HEADS * (capacity + HEAD_DIM))?,
            hidden: zeroed(WIDTH)?,
            normalized: zeroed(WIDTH)?,
            residual: zeroed(WIDTH)?,
            qkv: zeroed(QKV_WIDTH)?,
            attended: zeroed(Q_WIDTH)?,
            feed_forward: zeroed(2 * FF)?,
            logits: zeroed(VOCABULARY)?,
            logits_valid: false,
            frequency: std::array::from_fn(|i| ROPE_BASE.powf(-2.0 * i as f32 / HEAD_DIM as f32)),
        })
    }
}

fn project<const N: usize>(
    workers: &mut Workers,
    kernels: Kernels,
    artifact: &Artifact,
    tensors: [Tensor; N],
    input: &[f32],
    output: &mut [f32],
) -> Result<()> {
    let matrices = tensors.map(|t| {
        debug_assert_eq!(t.columns, input.len());
        let bytes = t.bytes(artifact);
        (bytes, t.rows, bytes.len() / t.rows)
    });
    workers.partitions(output, 1, |mut row, mut result| {
        for (bytes, rows, stride) in matrices {
            if row < rows {
                let n = result.len().min(rows - row);
                let (out, remaining) = result.split_at_mut(n);
                kernels.q8_matvec(&bytes[row * stride..(row + n) * stride], input, out);
                if remaining.is_empty() {
                    return;
                }
                result = remaining;
                row = 0;
            } else {
                row -= rows;
            }
        }
        debug_assert!(result.is_empty());
    })
}

fn attention_head(
    kernels: Kernels,
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    scores: &mut [f32],
    output: &mut [f32],
) {
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let mut maximum = f32::NEG_INFINITY;
    for (score, k) in scores.iter_mut().zip(keys.chunks(KV_WIDTH)) {
        *score = scale * kernels.float_dot(query, &k[..HEAD_DIM]);
        maximum = maximum.max(*score);
    }
    let mut sum = 0.0_f64;
    for score in scores.iter_mut() {
        *score = (*score - maximum).exp();
        sum += f64::from(*score);
    }
    let inv = 1.0 / sum as f32;
    output.fill(0.0);
    for (&score, v) in scores.iter().zip(values.chunks(KV_WIDTH)) {
        let probability = score * inv;
        for (out, &value) in output.iter_mut().zip(&v[..HEAD_DIM]) {
            *out += probability * value;
        }
    }
}

impl Session for Executor<'_> {
    fn forward(&mut self, token: u32, need_logits: bool) -> Result<()> {
        if token as usize >= VOCABULARY {
            return Err(Error::new(
                "invalid_token",
                "token is outside the model vocabulary",
            ));
        }
        if self.position >= self.capacity {
            return Err(Error::new(
                "context_exhausted",
                "KV cache capacity exhausted",
            ));
        }
        self.logits_valid = false;
        let position = self.position;
        let (mut cosines, mut sines) = ([0.0; HEAD_DIM / 2], [0.0; HEAD_DIM / 2]);
        for (i, &f) in self.frequency.iter().enumerate() {
            let (sin, cos) = (position as f32 * f).sin_cos();
            cosines[i] = cos;
            sines[i] = sin;
        }
        let artifact = &self.model.artifact;
        let layout = &self.model.layout;
        unpack_q8(
            layout.embedding.row(artifact, token as usize),
            &mut self.hidden,
        );
        let kv_len = self.capacity * KV_WIDTH;
        let attention_stride = self.capacity + HEAD_DIM;

        for (layer, kv) in layout
            .layers
            .iter()
            .zip(self.kv.chunks_exact_mut(2 * kv_len))
        {
            self.normalized.copy_from_slice(&self.hidden);
            rms_normalize(
                &mut self.normalized,
                layer.attention_norm.bytes(artifact),
                EPSILON,
            );
            project(
                &mut self.workers,
                self.kernels,
                artifact,
                [layer.q, layer.k, layer.v],
                &self.normalized,
                &mut self.qkv,
            )?;
            let (queries, rest) = self.qkv.split_at_mut(Q_WIDTH);
            let (key, value) = rest.split_at_mut(KV_WIDTH);
            for (heads, weights) in [
                (queries as &mut [f32], layer.q_norm),
                (key as &mut [f32], layer.k_norm),
            ] {
                for head in heads.as_chunks_mut::<HEAD_DIM>().0 {
                    rms_normalize(head, weights.bytes(artifact), EPSILON);
                    rope_neox(head, &cosines, &sines);
                }
            }
            let (keys, values) = kv.split_at_mut(kv_len);
            let written = (position + 1) * KV_WIDTH;
            keys[position * KV_WIDTH..written].copy_from_slice(key);
            values[position * KV_WIDTH..written].copy_from_slice(value);
            let kernels = self.kernels;
            self.workers
                .chunks(&mut self.attention, attention_stride, |head, scratch| {
                    let offset = (head / (HEADS / KV_HEADS)) * HEAD_DIM;
                    let (scores, out) = scratch.split_at_mut(self.capacity);
                    attention_head(
                        kernels,
                        &queries[head * HEAD_DIM..(head + 1) * HEAD_DIM],
                        &keys[offset..written],
                        &values[offset..written],
                        &mut scores[..=position],
                        out,
                    );
                })?;
            for (out, row) in self
                .attended
                .as_chunks_mut::<HEAD_DIM>()
                .0
                .iter_mut()
                .zip(self.attention.chunks_exact(attention_stride))
            {
                out.copy_from_slice(&row[self.capacity..]);
            }
            project(
                &mut self.workers,
                kernels,
                artifact,
                [layer.attention_output],
                &self.attended,
                &mut self.residual,
            )?;
            for (v, res) in self.hidden.iter_mut().zip(&self.residual) {
                *v += res;
            }
            self.normalized.copy_from_slice(&self.hidden);
            rms_normalize(
                &mut self.normalized,
                layer.feed_forward_norm.bytes(artifact),
                EPSILON,
            );
            project(
                &mut self.workers,
                kernels,
                artifact,
                [layer.gate, layer.up],
                &self.normalized,
                &mut self.feed_forward,
            )?;
            let (gate, up) = self.feed_forward.split_at_mut(FF);
            for (g, u) in gate.iter_mut().zip(up) {
                *g = (*g / (1.0 + (-*g).exp())) * *u;
            }
            project(
                &mut self.workers,
                kernels,
                artifact,
                [layer.down],
                gate,
                &mut self.residual,
            )?;
            for (v, res) in self.hidden.iter_mut().zip(&self.residual) {
                *v += res;
            }
        }
        if need_logits {
            rms_normalize(
                &mut self.hidden,
                layout.output_norm.bytes(artifact),
                EPSILON,
            );
            project(
                &mut self.workers,
                self.kernels,
                artifact,
                [layout.embedding],
                &self.hidden,
                &mut self.logits,
            )?;
            self.logits_valid = true;
        }
        self.position += 1;
        Ok(())
    }

    fn logits(&self) -> &[f32] {
        if self.logits_valid { &self.logits } else { &[] }
    }
}
