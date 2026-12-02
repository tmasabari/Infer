//! Shared GGUF row decoding and mixed-dtype projection for native adapters.
use super::gguf::{Artifact, DType, Tensor};
use crate::{
    Result,
    kernels::{Kernels, half_scale, unpack_q6_block, unpack_q8},
    workers::Workers,
};

pub(super) fn f32_at(bytes: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
}

fn half_at(bytes: &[u8], i: usize, dtype: DType) -> f32 {
    let n = u16::from_le_bytes(bytes[i * 2..i * 2 + 2].try_into().unwrap());
    if dtype == DType::BF16 {
        f32::from_bits(u32::from(n) << 16)
    } else {
        half_scale(n)
    }
}

pub(super) fn unpack(dtype: DType, bytes: &[u8], output: &mut [f32]) {
    match dtype {
        DType::Q8 => unpack_q8(bytes, output),
        DType::Q6K => {
            for (w, out) in bytes
                .as_chunks::<210>()
                .0
                .iter()
                .zip(output.as_chunks_mut::<256>().0)
            {
                unpack_q6_block(w, out);
            }
        }
        DType::F32 => {
            for (i, out) in output.iter_mut().enumerate() {
                *out = f32_at(bytes, i);
            }
        }
        DType::F16 | DType::BF16 => {
            for (i, out) in output.iter_mut().enumerate() {
                *out = half_at(bytes, i, dtype);
            }
        }
    }
}

fn dot(kernels: Kernels, dtype: DType, row: &[u8], input: &[f32]) -> f32 {
    match dtype {
        DType::Q6K => kernels.q6_dot(row, input),
        DType::Q8 => {
            let mut result = [0.0];
            kernels.q8_matvec(row, input, &mut result);
            result[0]
        }
        DType::F32 => input
            .iter()
            .enumerate()
            .map(|(i, x)| x * f32_at(row, i))
            .sum(),
        DType::F16 | DType::BF16 => input
            .iter()
            .enumerate()
            .map(|(i, x)| x * half_at(row, i, dtype))
            .sum(),
    }
}

pub(super) fn project(
    workers: &mut Workers,
    kernels: Kernels,
    artifact: &Artifact,
    tensor: Tensor,
    input: &[f32],
    output: &mut [f32],
) -> Result<()> {
    project_many(workers, kernels, artifact, [tensor], input, output)
}

/// One static partition for independent projections consuming the same input.
pub(super) fn project_many<const N: usize>(
    workers: &mut Workers,
    kernels: Kernels,
    artifact: &Artifact,
    tensors: [Tensor; N],
    input: &[f32],
    output: &mut [f32],
) -> Result<()> {
    debug_assert!(tensors.iter().all(|t| t.columns == input.len()));
    debug_assert_eq!(tensors.iter().map(|t| t.rows).sum::<usize>(), output.len());
    workers.partitions(output, 1, |mut start, mut part| {
        for tensor in tensors {
            if start >= tensor.rows {
                start -= tensor.rows;
                continue;
            }
            let count = part.len().min(tensor.rows - start);
            let (out, remaining) = part.split_at_mut(count);
            if tensor.dtype == DType::Q8 {
                let bytes = tensor.bytes(artifact);
                let stride = bytes.len() / tensor.rows;
                kernels.q8_matvec(&bytes[start * stride..(start + count) * stride], input, out);
            } else {
                for (i, value) in out.iter_mut().enumerate() {
                    *value = dot(
                        kernels,
                        tensor.dtype,
                        tensor.row(artifact, start + i),
                        input,
                    );
                }
            }
            if remaining.is_empty() {
                return;
            }
            part = remaining;
            start = 0;
        }
    })
}

/// Input/output are token-major. Workers own disjoint weight rows in the
/// row-major tile. The fallback decodes each weight row once per chunk.
#[allow(clippy::too_many_arguments)]
pub(super) fn project_batch<const N: usize>(
    workers: &mut Workers, kernels: Kernels, artifact: &Artifact,
    tensors: [Tensor; N], input: &[f32], columns: usize, tokens: usize,
    output: &mut [f32], tile: &mut [f32],
) -> Result<()> {
    let rows = tensors.iter().map(|t| t.rows).sum::<usize>();
    assert!(tokens > 0 && columns <= 3584);
    assert_eq!(input.len(), tokens * columns);
    assert_eq!(output.len(), tokens * rows);
    assert!(tensors.iter().all(|t| t.columns == columns));
    let tile = &mut tile[..rows * tokens];
    workers.partitions(tile, tokens, |mut start, mut part| {
        let mut decoded = [0.0; 3584];
        for tensor in tensors {
            if start >= tensor.rows {
                start -= tensor.rows;
                continue;
            }
            let count = (part.len() / tokens).min(tensor.rows - start);
            let (out, remaining) = part.split_at_mut(count * tokens);
            for (i, results) in out.chunks_exact_mut(tokens).enumerate() {
                let weights = tensor.row(artifact, start + i);
                if tensor.dtype == DType::Q6K && kernels.q6_prefill(weights, input, columns, results) {
                    continue;
                }
                let decoded = &mut decoded[..columns];
                unpack(tensor.dtype, weights, decoded);
                for (value, x) in results.iter_mut().zip(input.chunks_exact(columns)) {
                    *value = kernels.float_dot(decoded, x);
                }
            }
            if remaining.is_empty() { return; }
            part = remaining;
            start = 0;
        }
    })?;
    for (row, values) in tile.chunks_exact(tokens).enumerate() {
        for (token, value) in values.iter().enumerate() {
            output[token * rows + row] = *value;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn q6_k_layout_signed_scales_and_high_bits() {
        let mut w = [0u8; 210];
        w[..128].fill(0x21);
        w[128..192].fill(0b11_10_01_00);
        w[192..208].fill(2);
        w[193] = 255;
        w[208..210].copy_from_slice(&0x3c00u16.to_le_bytes());
        let mut out = [0.0; 256];
        unpack_q6_block(&w, &mut out);
        assert_eq!(out[0], -62.0);
        assert_eq!(out[16], 31.0);
        assert_eq!(out[32], -30.0);
        assert_eq!(out[64], 4.0);
        assert_eq!(out[96], 36.0);
        assert_eq!(out[128], -62.0);
        let input = [1.0; 256];
        let expected: f32 = out.iter().sum();
        for isa in [crate::Isa::Scalar, crate::Isa::Avx2, crate::Isa::Avx512] {
            if let Ok(k) = Kernels::select(isa) {
                assert_eq!(dot(k, DType::Q6K, &w, &input), expected);
            }
        }
    }
}
