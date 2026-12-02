//! Separate state and operator semantics for full attention and Gated DeltaNet.
use super::{EPS, silu};
use crate::model::{
    gguf::{Artifact, Tensor},
    quant::{f32_at, project, project_batch},
};
use crate::{
    Result,
    error::zeroed,
    kernels::{Kernels, rms_normalize, rope_neox},
    workers::Workers,
};

const D: usize = 128;
const HEADS: usize = 16;
const INNER: usize = HEADS * D;
const CONV: usize = 3 * INNER;
const HISTORY: usize = 3;
const FD: usize = 256;
const FHEADS: usize = 8;
const KV: usize = 2 * FD;
const ROTARY: usize = 64;
pub(super) const MAX_PROJECTED: usize = CONV + INNER + 2 * HEADS;
pub(super) const ATTENTION_WIDTH: usize = INNER;
const DELTA_STRIDE: usize = D * D + D;
pub(super) const LINEAR_STATE: usize = CONV * HISTORY + HEADS * DELTA_STRIDE;

pub(super) struct Full {
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub out: Tensor,
}
pub(super) struct Linear {
    pub qkv: Tensor,
    pub z: Tensor,
    pub beta: Tensor,
    pub alpha: Tensor,
    pub conv: Tensor,
    pub a: Tensor,
    pub dt: Tensor,
    pub norm: Tensor,
    pub out: Tensor,
}
pub(super) enum Attention {
    Full(Full),
    Linear(Linear),
}
pub(super) enum AttentionState {
    Full { k: Vec<f32>, v: Vec<f32> },
    Linear { conv: Vec<f32>, delta: Vec<f32> },
}
impl AttentionState {
    pub fn new(attn: &Attention, context: usize) -> Result<Self> {
        Ok(match attn {
            Attention::Full(_) => Self::Full {
                k: zeroed(context * KV)?,
                v: zeroed(context * KV)?,
            },
            Attention::Linear(_) => Self::Linear {
                conv: zeroed(CONV * HISTORY)?,
                delta: zeroed(HEADS * DELTA_STRIDE)?,
            },
        })
    }
}

pub(super) struct Scratch {
    qkv: Vec<f32>,
    z: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    beta: [f32; HEADS],
    alpha: [f32; HEADS],
    output: Vec<f32>,
    scores: Vec<f32>,
    frequency: [f32; ROTARY / 2],
}
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}
fn l2(x: &mut [f32]) {
    let n = (x.iter().map(|v| v * v).sum::<f32>() + EPS).sqrt();
    for v in x {
        *v /= n;
    }
}

// State rows are value channels; each contains one key-space vector.
#[allow(clippy::too_many_arguments)]
fn delta_step(
    kernels: Kernels,
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    decay: f32,
    beta: f32,
    out: &mut [f32],
) {
    let scale = 1.0 / (q.len() as f32).sqrt();
    for ((row, &value), result) in state.chunks_exact_mut(q.len()).zip(v).zip(out) {
        for x in row.iter_mut() {
            *x *= decay;
        }
        let correction = beta * (value - kernels.float_dot(row, k));
        for (s, key) in row.iter_mut().zip(k) {
            *s += correction * key;
        }
        *result = kernels.float_dot(row, q) * scale;
    }
}

impl Scratch {
    pub fn elements(context: usize) -> usize {
        CONV + INNER + 2 * KV + INNER + FHEADS * (context + FD) + 2 * HEADS + ROTARY / 2
    }
    pub fn new(context: usize) -> Result<Self> {
        Ok(Self {
            qkv: zeroed(CONV)?,
            z: zeroed(INNER)?,
            k: zeroed(KV)?,
            v: zeroed(KV)?,
            beta: [0.0; HEADS],
            alpha: [0.0; HEADS],
            output: zeroed(INNER)?,
            scores: zeroed(FHEADS * (context + FD))?,
            frequency: std::array::from_fn(|i| {
                10_000_000.0_f32.powf(-2.0 * i as f32 / ROTARY as f32)
            }),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn full_core(&mut self, w: &Full, k: &mut [f32], v: &mut [f32], pos: usize,
        workers: &mut Workers, kernels: Kernels, a: &Artifact) -> Result<()> {
        let (mut cos, mut sin) = ([0.0; ROTARY / 2], [0.0; ROTARY / 2]);
        for (i, f) in self.frequency.iter().enumerate() {
            (sin[i], cos[i]) = (pos as f32 * f).sin_cos();
        }
        for key in self.k.as_chunks_mut::<FD>().0 {
            rms_normalize(key, w.k_norm.bytes(a), EPS);
            rope_neox(&mut key[..ROTARY], &cos, &sin);
        }
        k[pos * KV..(pos + 1) * KV].copy_from_slice(&self.k);
        v[pos * KV..(pos + 1) * KV].copy_from_slice(&self.v);
        for qg in self.qkv[..2 * INNER].chunks_exact_mut(2 * FD) {
            rms_normalize(&mut qg[..FD], w.q_norm.bytes(a), EPS);
            rope_neox(&mut qg[..ROTARY], &cos, &sin);
        }
        let queries = &self.qkv;
        let keys = &*k;
        let values = &*v;
        let stride = self.scores.len() / FHEADS;
        workers.chunks(&mut self.scores, stride, |head, scratch| {
            let qg = &queries[head * 2 * FD..(head + 1) * 2 * FD];
            let (q, gate) = qg.split_at(FD);
            let offset = head / (FHEADS / 2) * FD;
            let (scores, out) = scratch.split_at_mut(stride - FD);
            let scores = &mut scores[..=pos];
            let mut max = f32::NEG_INFINITY;
            for (i, score) in scores.iter_mut().enumerate() {
                *score = kernels.float_dot(q, &keys[i * KV + offset..i * KV + offset + FD])
                    / (FD as f32).sqrt();
                max = max.max(*score);
            }
            let mut sum = 0.0;
            for score in scores.iter_mut() {
                *score = (*score - max).exp();
                sum += *score;
            }
            out.fill(0.0);
            for (i, &s) in scores.iter().enumerate() {
                kernels.accumulate_scaled(out, &values[i * KV + offset..i * KV + offset + FD], s / sum);
            }
            for (o, g) in out.iter_mut().zip(gate) { *o *= sigmoid(*g); }
        })?;
        for (out, scratch) in self.output.chunks_exact_mut(FD).zip(self.scores.chunks_exact(stride)) {
            out.copy_from_slice(&scratch[stride - FD..]);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn linear_core(&mut self, w: &Linear, conv: &mut [f32], delta: &mut [f32],
        workers: &mut Workers, kernels: Kernels, a: &Artifact) -> Result<()> {
        for (i, x) in self.qkv.iter_mut().enumerate() {
            let history = &mut conv[i * HISTORY..(i + 1) * HISTORY];
            let weights = w.conv.row(a, i);
            let raw = *x;
            *x = silu(
                history[0] * f32_at(weights, 0)
                    + history[1] * f32_at(weights, 1)
                    + history[2] * f32_at(weights, 2)
                    + raw * f32_at(weights, 3),
            );
            history.copy_within(1..HISTORY, 0);
            history[HISTORY - 1] = raw;
        }
        let (q, rest) = self.qkv.split_at_mut(INNER);
        let (k, v) = rest.split_at_mut(INNER);
        for x in q
            .as_chunks_mut::<D>()
            .0
            .iter_mut()
            .chain(k.as_chunks_mut::<D>().0.iter_mut())
        {
            l2(x);
        }
        let alpha = &self.alpha;
        let beta = &self.beta;
        let z = &self.z;
        let q = &*q;
        let k = &*k;
        let v = &*v;
        // Shards own disjoint recurrent heads and their preallocated output tails.
        workers.chunks(delta, DELTA_STRIDE, |head, shard| {
            let range = head * D..(head + 1) * D;
            let (state, out) = shard.split_at_mut(D * D);
            let decay = (f32_at(w.a.bytes(a), head)
                * softplus(alpha[head] + f32_at(w.dt.bytes(a), head)))
            .exp();
            delta_step(
                kernels,
                state,
                &q[range.clone()],
                &k[range.clone()],
                &v[range.clone()],
                decay,
                sigmoid(beta[head]),
                out,
            );
            rms_normalize(out, w.norm.bytes(a), EPS);
            for (o, z) in out.iter_mut().zip(&z[range]) {
                *o *= silu(*z);
            }
        })?;
        for (out, shard) in self
            .output
            .as_chunks_mut::<D>()
            .0
            .iter_mut()
            .zip(delta.as_chunks::<DELTA_STRIDE>().0)
        {
            out.copy_from_slice(&shard[D * D..]);
        }
        Ok(())
    }

    /// Batch independent projections, while advancing causal state in token order.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill(&mut self, attention: &Attention, state: &mut AttentionState, pos: usize,
        workers: &mut Workers, kernels: Kernels, a: &Artifact, input: &[f32],
        tokens: usize, projected: &mut [f32], attended: &mut [f32],
        residual: &mut [f32], tile: &mut [f32]) -> Result<()> {
        let width = input.len() / tokens;
        let out = match (attention, state) {
            (Attention::Full(w), AttentionState::Full { k, v }) => {
                let rows = 2 * INNER + 2 * KV;
                let projected = &mut projected[..tokens * rows];
                project_batch(workers, kernels, a, [w.q, w.k, w.v], input, width, tokens, projected, tile)?;
                for (i, row) in projected.chunks_exact(rows).enumerate() {
                    self.qkv[..2 * INNER].copy_from_slice(&row[..2 * INNER]);
                    self.k.copy_from_slice(&row[2 * INNER..2 * INNER + KV]);
                    self.v.copy_from_slice(&row[2 * INNER + KV..]);
                    self.full_core(w, k, v, pos + i, workers, kernels, a)?;
                    attended[i * INNER..(i + 1) * INNER].copy_from_slice(&self.output);
                }
                w.out
            }
            (Attention::Linear(w), AttentionState::Linear { conv, delta }) => {
                let projected = &mut projected[..tokens * MAX_PROJECTED];
                project_batch(workers, kernels, a, [w.qkv, w.z, w.beta, w.alpha], input, width, tokens, projected, tile)?;
                for (i, row) in projected.chunks_exact(MAX_PROJECTED).enumerate() {
                    self.qkv.copy_from_slice(&row[..CONV]);
                    self.z.copy_from_slice(&row[CONV..CONV + INNER]);
                    self.beta.copy_from_slice(&row[CONV + INNER..CONV + INNER + HEADS]);
                    self.alpha.copy_from_slice(&row[CONV + INNER + HEADS..]);
                    self.linear_core(w, conv, delta, workers, kernels, a)?;
                    attended[i * INNER..(i + 1) * INNER].copy_from_slice(&self.output);
                }
                w.out
            }
            _ => unreachable!("state constructed from validated attention layout"),
        };
        project_batch(workers, kernels, a, [out], attended, INNER, tokens, residual, tile)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        attention: &Attention,
        state: &mut AttentionState,
        pos: usize,
        workers: &mut Workers,
        kernels: Kernels,
        a: &Artifact,
        input: &[f32],
        residual: &mut [f32],
    ) -> Result<()> {
        match (attention, state) {
            (Attention::Full(w), AttentionState::Full { k, v }) => {
                project(workers, kernels, a, w.q, input, &mut self.qkv[..2 * INNER])?;
                project(workers, kernels, a, w.k, input, &mut self.k)?;
                project(workers, kernels, a, w.v, input, &mut self.v)?;
                self.full_core(w, k, v, pos, workers, kernels, a)?;
                project(workers, kernels, a, w.out, &self.output, residual)
            }
            (Attention::Linear(w), AttentionState::Linear { conv, delta }) => {
                project(workers, kernels, a, w.qkv, input, &mut self.qkv)?;
                project(workers, kernels, a, w.z, input, &mut self.z)?;
                project(workers, kernels, a, w.beta, input, &mut self.beta)?;
                project(workers, kernels, a, w.alpha, input, &mut self.alpha)?;
                self.linear_core(w, conv, delta, workers, kernels, a)?;
                project(workers, kernels, a, w.out, &self.output, residual)
            }
            _ => unreachable!("state constructed from validated attention layout"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn delta_state_updates_across_positions() {
        let kernels = Kernels::select(crate::Isa::Scalar).unwrap();
        let mut state = [0.0; 4];
        let mut out = [0.0; 2];
        delta_step(
            kernels,
            &mut state,
            &[1.0, 0.0],
            &[1.0, 0.0],
            &[2.0, 4.0],
            0.5,
            0.5,
            &mut out,
        );
        assert_eq!(state, [1.0, 0.0, 2.0, 0.0]);
        delta_step(
            kernels,
            &mut state,
            &[1.0, 0.0],
            &[0.0, 1.0],
            &[4.0, 6.0],
            0.5,
            0.5,
            &mut out,
        );
        assert_eq!(state, [0.5, 2.0, 1.0, 3.0]);
        assert!((out[0] - 0.5 / 2.0_f32.sqrt()).abs() < 1e-6);
    }
}
