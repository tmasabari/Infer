//! Shared GGUF row decoding and mixed-dtype projection for native adapters.
use crate::{Result, kernels::{Kernels, half_scale, unpack_q8}, workers::Workers};
use super::gguf::{Artifact, DType, Tensor};

pub(super) fn f32_at(bytes: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
}

fn half_at(bytes: &[u8], i: usize, dtype: DType) -> f32 {
    let n = u16::from_le_bytes(bytes[i * 2..i * 2 + 2].try_into().unwrap());
    if dtype == DType::BF16 { f32::from_bits(u32::from(n) << 16) } else { half_scale(n) }
}

// GGUF Q6_K: 128 low-nibble bytes, 64 high-bit bytes, 16 signed
// group scales and one FP16 superblock scale; 256 values in 210 bytes.
fn q6_block(w: &[u8], out: &mut [f32]) {
    let d = half_scale(u16::from_le_bytes([w[208], w[209]]));
    for h in 0..2 {
        for j in 0..32 {
            let lo0 = w[h * 64 + j];
            let lo1 = w[h * 64 + j + 32];
            let hi = w[128 + h * 32 + j];
            let q = [
                (lo0 & 15) | ((hi & 3) << 4),
                (lo1 & 15) | (((hi >> 2) & 3) << 4),
                (lo0 >> 4) | (((hi >> 4) & 3) << 4),
                (lo1 >> 4) | (((hi >> 6) & 3) << 4),
            ];
            for (g, &v) in q.iter().enumerate() {
                let s = w[192 + h * 8 + g * 2 + j / 16] as i8;
                out[h * 128 + g * 32 + j] = d * f32::from(s) * (f32::from(v) - 32.0);
            }
        }
    }
}

pub(super) fn unpack(dtype: DType, bytes: &[u8], output: &mut [f32]) {
    match dtype {
        DType::Q8 => unpack_q8(bytes, output),
        DType::Q6K => {
            for (w, out) in bytes.chunks_exact(210).zip(output.chunks_exact_mut(256)) {
                q6_block(w, out);
            }
        }
        DType::F32 => {
            for (i, out) in output.iter_mut().enumerate() { *out = f32_at(bytes, i); }
        }
        DType::F16 | DType::BF16 => {
            for (i, out) in output.iter_mut().enumerate() { *out = half_at(bytes, i, dtype); }
        }
    }
}

fn dot(kernels: Kernels, dtype: DType, row: &[u8], input: &[f32]) -> f32 {
    match dtype {
        DType::Q6K => {
            let mut block = [0.0; 256];
            let mut sum = 0.0;
            for (w, x) in row.chunks_exact(210).zip(input.chunks_exact(256)) {
                q6_block(w, &mut block);
                sum += kernels.float_dot(&block, x);
            }
            sum
        }
        DType::Q8 => {
            let mut result = [0.0];
            kernels.q8_matvec(row, input, &mut result);
            result[0]
        }
        DType::F32 => input.iter().enumerate().map(|(i, x)| x * f32_at(row, i)).sum(),
        DType::F16 | DType::BF16 => input.iter().enumerate().map(|(i, x)| x * half_at(row, i, dtype)).sum(),
    }
}

pub(super) fn project(
    workers: &mut Workers, kernels: Kernels, artifact: &Artifact,
    tensor: Tensor, input: &[f32], output: &mut [f32],
) -> Result<()> {
    debug_assert_eq!(tensor.columns, input.len());
    debug_assert_eq!(tensor.rows, output.len());
    workers.partitions(output, 1, |start, part| {
        if tensor.dtype == DType::Q8 {
            let bytes = tensor.bytes(artifact);
            let stride = bytes.len() / tensor.rows;
            kernels.q8_matvec(&bytes[start * stride..(start + part.len()) * stride], input, part);
        } else {
            for (i, out) in part.iter_mut().enumerate() {
                *out = dot(kernels, tensor.dtype, tensor.row(artifact, start + i), input);
            }
        }
    })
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
        q6_block(&w, &mut out);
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
