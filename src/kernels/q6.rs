//! Native Q6_K block kernels. The reference decoder uses 16 signed scales
//! for 16-value groups, six-bit values biased by 32, and one FP16 block scale.
//! All loads permit unaligned GGUF rows; no incomplete blocks are accepted.
use super::half_scale;
use std::arch::x86_64::*;

pub(crate) fn unpack_block(w: &[u8], out: &mut [f32]) {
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

// Each 16-byte group fits in one SSE register. Mask after word shifts
// to discard cross-byte bits before combining the six-bit values.
#[target_feature(enable = "avx2")]
unsafe fn values(lo: __m128i, hi: __m128i, group: usize) -> __m128i {
    let low = if group < 2 {
        lo
    } else {
        _mm_srli_epi16::<4>(lo)
    };
    let high = match group {
        0 => hi,
        1 => _mm_srli_epi16::<2>(hi),
        2 => _mm_srli_epi16::<4>(hi),
        _ => _mm_srli_epi16::<6>(hi),
    };
    let q = _mm_or_si128(
        _mm_and_si128(low, _mm_set1_epi8(15)),
        _mm_slli_epi16::<4>(_mm_and_si128(high, _mm_set1_epi8(3))),
    );
    _mm_sub_epi8(q, _mm_set1_epi8(32))
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn dot_avx2(weights: &[u8], input: &[f32]) -> f32 {
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = acc0;
    for (w, x) in weights
        .as_chunks::<210>()
        .0
        .iter()
        .zip(input.as_chunks::<256>().0)
    {
        let d = half_scale(u16::from_le_bytes([w[208], w[209]]));
        for h in 0..2 {
            for g in 0..4 {
                for j in [0, 16] {
                    let li = h * 64 + (g % 2) * 32 + j;
                    let hi = 128 + h * 32 + j;
                    let xi = h * 128 + g * 32 + j;
                    let scale =
                        _mm256_set1_ps(d * f32::from(w[192 + h * 8 + g * 2 + j / 16] as i8));
                    // SAFETY: indices address 16 quant bytes and 16 floats inside complete blocks.
                    unsafe {
                        let q = values(
                            _mm_loadu_si128(w.as_ptr().add(li).cast()),
                            _mm_loadu_si128(w.as_ptr().add(hi).cast()),
                            g,
                        );
                        let a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q));
                        let b = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(q)));
                        acc0 = _mm256_fmadd_ps(
                            _mm256_mul_ps(a, scale),
                            _mm256_loadu_ps(x.as_ptr().add(xi)),
                            acc0,
                        );
                        acc1 = _mm256_fmadd_ps(
                            _mm256_mul_ps(b, scale),
                            _mm256_loadu_ps(x.as_ptr().add(xi + 8)),
                            acc1,
                        );
                    }
                }
            }
        }
    }
    let mut lanes = [0.0; 8];
    // SAFETY: destination holds a complete vector.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), _mm256_add_ps(acc0, acc1)) };
    lanes.into_iter().sum()
}

#[target_feature(enable = "avx2,avx512f,avx512bw,fma,f16c")]
pub(super) unsafe fn dot_avx512(weights: &[u8], input: &[f32]) -> f32 {
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = acc0;
    for (w, x) in weights
        .as_chunks::<210>()
        .0
        .iter()
        .zip(input.as_chunks::<256>().0)
    {
        let d = half_scale(u16::from_le_bytes([w[208], w[209]]));
        for h in 0..2 {
            for g in 0..4 {
                for j in [0, 16] {
                    let li = h * 64 + (g % 2) * 32 + j;
                    let hi = 128 + h * 32 + j;
                    let xi = h * 128 + g * 32 + j;
                    let scale =
                        _mm512_set1_ps(d * f32::from(w[192 + h * 8 + g * 2 + j / 16] as i8));
                    // SAFETY: complete blocks supply all unaligned 16-element loads.
                    unsafe {
                        let q = values(
                            _mm_loadu_si128(w.as_ptr().add(li).cast()),
                            _mm_loadu_si128(w.as_ptr().add(hi).cast()),
                            g,
                        );
                        let floats = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q));
                        let acc = if j == 0 { &mut acc0 } else { &mut acc1 };
                        *acc = _mm512_fmadd_ps(
                            _mm512_mul_ps(floats, scale),
                            _mm512_loadu_ps(x.as_ptr().add(xi)),
                            *acc,
                        );
                    }
                }
            }
        }
    }
    _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1))
}

/// Four-token register microtile; partial tiles use the active rows only.
#[target_feature(enable = "avx2,avx512f,avx512bw,fma,f16c")]
pub(super) unsafe fn prefill_avx512(weights: &[u8], input: &[f32], columns: usize, out: &mut [f32]) {
    for (tile, results) in out.chunks_mut(4).enumerate() {
        let rows = &input[tile * 4 * columns..(tile * 4 + results.len()) * columns];
        let mut acc = [_mm512_setzero_ps(); 4];
        for (block, w) in weights.as_chunks::<210>().0.iter().enumerate() {
            let d = half_scale(u16::from_le_bytes([w[208], w[209]]));
            for h in 0..2 {
                for g in 0..4 {
                    for j in [0, 16] {
                        let li = h * 64 + (g % 2) * 32 + j;
                        let hi = 128 + h * 32 + j;
                        let xi = block * 256 + h * 128 + g * 32 + j;
                        let scale = _mm512_set1_ps(d * f32::from(w[192 + h * 8 + g * 2 + j / 16] as i8));
                        // SAFETY: complete quant and input blocks contain every 16-element load.
                        unsafe {
                            let q = values(_mm_loadu_si128(w.as_ptr().add(li).cast()),
                                _mm_loadu_si128(w.as_ptr().add(hi).cast()), g);
                            let w = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)), scale);
                            for (a, row) in acc.iter_mut().zip(rows.chunks_exact(columns)) {
                                *a = _mm512_fmadd_ps(w, _mm512_loadu_ps(row.as_ptr().add(xi)), *a);
                            }
                        }
                    }
                }
            }
        }
        for (result, a) in results.iter_mut().zip(acc) {
            *result = _mm512_reduce_add_ps(a);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Isa, kernels::Kernels};
    #[test]
    fn fused_matches_independent_reference_on_unaligned_rows() {
        for blocks in [1, 3, 4, 14] {
            let mut weights = vec![0; blocks * 210 + 1];
            let mut seed = 1234567u32;
            for w in &mut weights[1..] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *w = (seed >> 24) as u8;
            }
            for w in weights[1..].as_chunks_mut::<210>().0 {
                w[208..210].copy_from_slice(&0x2400u16.to_le_bytes());
            }
            let input: Vec<f32> = (0..blocks * 256 + 1)
                .map(|i| ((i * 19 % 37) as f32 - 18.0) / 32.0)
                .collect();
            let mut expected = 0.0f64;
            let mut magnitude = 0.0f64;
            for (w, x) in weights[1..]
                .as_chunks::<210>()
                .0
                .iter()
                .zip(input[1..].as_chunks::<256>().0)
            {
                let mut block = [0.0; 256];
                unpack_block(w, &mut block);
                for (v, x) in block.iter().zip(x) {
                    let term = f64::from(*v) * f64::from(*x);
                    expected += term;
                    magnitude += term.abs();
                }
            }
            for isa in [Isa::Scalar, Isa::Auto, Isa::Avx2, Isa::Avx512] {
                if let Ok(k) = Kernels::select(isa) {
                    let actual = k.q6_dot(&weights[1..], &input[1..]);
                    assert!((f64::from(actual) - expected).abs() <= 1e-5 * magnitude.max(1.0));
                }
            }
        }
    }
    #[test]
    fn prefill_microtile_matches_single_rows_including_tail() {
        let k = match Kernels::select(Isa::Avx512) { Ok(k) => k, Err(_) => return };
        let mut weights = [0u8; 421];
        let mut seed = 12345u32;
        for w in &mut weights[1..] {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *w = (seed >> 24) as u8;
        }
        for w in weights[1..].chunks_exact_mut(210) {
            w[208..210].copy_from_slice(&0x2400u16.to_le_bytes());
        }
        for count in [1, 3, 4, 5, 16] {
            let x: Vec<f32> = (0..512 * count).map(|i| ((i * 19 % 53) as f32 - 26.0) / 32.0).collect();
            let mut out = vec![0.0; count];
            if !k.q6_prefill(&weights[1..], &x, 512, &mut out) { return; }
            for (row, actual) in x.chunks_exact(512).zip(out) {
                let expected = k.q6_dot(&weights[1..], row);
                assert!((actual - expected).abs() < 0.01, "{actual} vs {expected}");
            }
        }
    }

    #[test]
    #[should_panic]
    fn incomplete_block_is_rejected() {
        Kernels::select(Isa::Scalar)
            .unwrap()
            .q6_dot(&[0; 209], &[0.0; 256]);
    }
}
