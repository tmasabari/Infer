//! Bounded layer-major prompt execution. No weight copies survive a projection.
use super::{attention::{AttentionState, Scratch, MAX_PROJECTED, ATTENTION_WIDTH},
    Qwen35, WIDTH, FF, EPS, silu};
use crate::{Result, error::zeroed, kernels::{Kernels, rms_normalize},
    model::quant::{project_batch, unpack}, workers::Workers};

pub(super) const MAX_BATCH: usize = 16;
const ROWS: usize = MAX_PROJECTED;

pub(super) struct Prefill {
    hidden: Vec<f32>, norm: Vec<f32>, residual: Vec<f32>,
    projected: Vec<f32>, attended: Vec<f32>, ffn: Vec<f32>,
    gate: Vec<f32>, tile: Vec<f32>,
}
impl Prefill {
    pub fn elements() -> usize {
        MAX_BATCH * (3 * WIDTH + 2 * ROWS + ATTENTION_WIDTH + 3 * FF)
    }
    pub fn new() -> Result<Self> {
        Ok(Self {
            hidden: zeroed(MAX_BATCH * WIDTH)?, norm: zeroed(MAX_BATCH * WIDTH)?,
            residual: zeroed(MAX_BATCH * WIDTH)?, projected: zeroed(MAX_BATCH * ROWS)?,
            attended: zeroed(MAX_BATCH * ATTENTION_WIDTH)?, ffn: zeroed(MAX_BATCH * 2 * FF)?,
            gate: zeroed(MAX_BATCH * FF)?, tile: zeroed(MAX_BATCH * ROWS)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute(&mut self, model: &Qwen35, tokens: &[u32], position: usize,
        states: &mut [AttentionState], scratch: &mut Scratch,
        workers: &mut Workers, kernels: Kernels, last_hidden: &mut [f32]) -> Result<()> {
        let n = tokens.len();
        let a = &model.artifact;
        let layout = &model.layout;
        let hidden = &mut self.hidden[..n * WIDTH];
        let norm = &mut self.norm[..n * WIDTH];
        let residual = &mut self.residual[..n * WIDTH];
        let ffn = &mut self.ffn[..n * 2 * FF];
        let gate = &mut self.gate[..n * FF];
        for (&token, row) in tokens.iter().zip(hidden.chunks_exact_mut(WIDTH)) {
            unpack(layout.embedding.dtype, layout.embedding.row(a, token as usize), row);
        }
        for (layer, state) in layout.layers.iter().zip(states) {
            norm.copy_from_slice(hidden);
            for row in norm.chunks_exact_mut(WIDTH) {
                rms_normalize(row, layer.norm.bytes(a), EPS);
            }
            scratch.prefill(&layer.attention, state, position, workers, kernels, a,
                norm, n, &mut self.projected, &mut self.attended[..n * ATTENTION_WIDTH],
                residual, &mut self.tile)?;
            for (x, r) in hidden.iter_mut().zip(residual.iter()) { *x += r; }
            norm.copy_from_slice(hidden);
            for row in norm.chunks_exact_mut(WIDTH) {
                rms_normalize(row, layer.post.bytes(a), EPS);
            }
            project_batch(workers, kernels, a, [layer.gate, layer.up], norm, WIDTH, n, ffn, &mut self.tile)?;
            for (out, row) in gate.chunks_exact_mut(FF).zip(ffn.chunks_exact(2 * FF)) {
                let (g, u) = row.split_at(FF);
                for ((out, g), u) in out.iter_mut().zip(g).zip(u) { *out = silu(*g) * *u; }
            }
            project_batch(workers, kernels, a, [layer.down], gate, FF, n, residual, &mut self.tile)?;
            for (x, r) in hidden.iter_mut().zip(residual.iter()) { *x += r; }
        }
        last_hidden.copy_from_slice(&hidden[(n - 1) * WIDTH..]);
        Ok(())
    }
}
