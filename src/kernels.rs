mod q6;

pub(crate) use q6::unpack_block as unpack_q6_block;
use std::{arch::x86_64::*, str::FromStr};

use serde::Serialize;

use crate::{Error, Result};

#[derive(Clone, Copy, Debug, Default)]
pub enum Isa {
    #[default]
    Auto,
    Scalar,
    Avx2,
    Avx512,
}

impl FromStr for Isa {
    type Err = Error;
    fn from_str(value: &str) -> Result<Self> {
        match value {
            "auto" => Ok(Self::Auto),
            "scalar" => Ok(Self::Scalar),
            "avx2" => Ok(Self::Avx2),
            "avx512" => Ok(Self::Avx512),
            _ => Err(Error::new(
                "invalid_config",
                "isa must be auto, scalar, avx2 or avx512",
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct CpuFeatures {
    pub avx2: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub fma: bool,
    pub f16c: bool,
    pub avx512_vnni: bool,
    pub avx512_bf16: bool,
    pub avx512_fp16: bool,
}

impl CpuFeatures {
    pub fn detect() -> Self {
        Self {
            avx2: is_x86_feature_detected!("avx2"),
            avx512f: is_x86_feature_detected!("avx512f"),
            avx512bw: is_x86_feature_detected!("avx512bw"),
            fma: is_x86_feature_detected!("fma"),
            f16c: is_x86_feature_detected!("f16c"),
            avx512_vnni: is_x86_feature_detected!("avx512vnni"),
            avx512_bf16: is_x86_feature_detected!("avx512bf16"),
            avx512_fp16: is_x86_feature_detected!("avx512fp16"),
        }
    }
}

#[derive(Clone, Copy)]
pub struct Kernels {
    q8: unsafe fn(&[u8], &[f32], &mut [f32]),
    float: unsafe fn(&[f32], &[f32]) -> f32,
    q6: Option<Q6Dot>,
    pub name: &'static str,
    pub reason: &'static str,
}
type Q6Dot = unsafe fn(&[u8], &[f32]) -> f32;

impl Kernels {
    pub fn select(isa: Isa) -> Result<Self> {
        Self::for_features(isa, CpuFeatures::detect())
    }

    fn for_features(isa: Isa, f: CpuFeatures) -> Result<Self> {
        if matches!(isa, Isa::Auto | Isa::Avx512) && f.avx512f && f.avx512bw && f.fma && f.f16c {
            return Ok(Self {
                q8: q8_matvec_avx512,
                float: dot_float_avx512,
                q6: if f.avx2 { Some(q6::dot_avx512) } else { None },
                name: "native-avx512",
                reason: "AVX-512F/BW, FMA and F16C available",
            });
        }
        if matches!(isa, Isa::Auto | Isa::Avx2) && f.avx2 && f.fma && f.f16c {
            return Ok(Self {
                q8: q8_matvec_avx2,
                float: dot_float_avx2,
                q6: Some(q6::dot_avx2),
                name: "native-avx2",
                reason: "AVX2, FMA and F16C available",
            });
        }
        if matches!(isa, Isa::Avx2 | Isa::Avx512) {
            return Err(Error::new(
                "unsupported_isa",
                "requested SIMD kernel is unavailable on this CPU/OS; use auto or scalar",
            ));
        }
        let reason = if matches!(isa, Isa::Scalar) {
            "explicitly requested"
        } else {
            "SIMD prerequisites unavailable"
        };
        Ok(Self {
            q8: q8_matvec_scalar,
            float: dot_float_scalar,
            q6: None,
            name: "native-scalar",
            reason,
        })
    }

    #[inline]
    pub fn q8_matvec(self, weights: &[u8], input: &[f32], output: &mut [f32]) {
        assert!(!input.is_empty() && input.len().is_multiple_of(32));
        let stride = input.len() / 32 * 34;
        assert!(weights.len().is_multiple_of(stride) && weights.len() / stride == output.len());
        // SAFETY: The selected ISA is available and each matrix row contains complete Q8 blocks.
        unsafe { (self.q8)(weights, input, output) }
    }

    pub fn q6_name(self) -> &'static str {
        match (self.q6.is_some(), self.name) {
            (true, "native-avx512") => "native-avx512-q6k-fused",
            (true, _) => "native-avx2-q6k-fused",
            (false, "native-scalar") => "native-scalar-q6k",
            _ => "native-q6k-unpack-float-dot",
        }
    }

    #[inline]
    pub fn q6_dot(self, weights: &[u8], input: &[f32]) -> f32 {
        assert!(!input.is_empty() && input.len().is_multiple_of(256));
        assert_eq!(weights.len(), input.len() / 256 * 210);
        if let Some(dot) = self.q6 {
            // SAFETY: feature selection and complete block lengths checked above.
            return unsafe { dot(weights, input) };
        }
        let mut block = [0.0; 256];
        let mut sum = 0.0;
        for (w, x) in weights
            .as_chunks::<210>()
            .0
            .iter()
            .zip(input.as_chunks::<256>().0)
        {
            q6::unpack_block(w, &mut block);
            sum += self.float_dot(&block, x);
        }
        sum
    }

    /// Reuse Q6_K weight groups across a four-token register microtile.
    pub fn q6_prefill(self, weights: &[u8], input: &[f32], columns: usize, out: &mut [f32]) -> bool {
        assert!(columns != 0 && columns.is_multiple_of(256));
        assert_eq!(weights.len(), columns / 256 * 210);
        assert_eq!(input.len(), columns * out.len());
        if self.q6.is_none() || self.name != "native-avx512" {
            return false;
        }
        // SAFETY: dispatch checked AVX2, AVX512F/BW, FMA and F16C; lengths checked above.
        unsafe { q6::prefill_avx512(weights, input, columns, out) };
        true
    }

    #[inline]
    pub fn accumulate_scaled(self, out: &mut [f32], values: &[f32], scale: f32) {
        assert_eq!(out.len(), values.len());
        match self.name {
            "native-avx512" => {
                // SAFETY: dispatch checked AVX512F.
                unsafe { accumulate_avx512(out, values, scale) }
            }
            "native-avx2" => {
                // SAFETY: dispatch checked AVX2.
                unsafe { accumulate_avx2(out, values, scale) }
            }
            _ => accumulate_scalar(out, values, scale),
        }
    }

    #[inline]
    pub fn float_dot(self, left: &[f32], right: &[f32]) -> f32 {
        assert_eq!(left.len(), right.len());
        // SAFETY: Selection checked ISA support, and both slices have the same length.
        unsafe { (self.float)(left, right) }
    }
}

fn accumulate_scalar(out: &mut [f32], values: &[f32], scale: f32) {
    for (o, v) in out.iter_mut().zip(values) { *o += scale * v; }
}

#[target_feature(enable = "avx2")]
unsafe fn accumulate_avx2(out: &mut [f32], values: &[f32], scale: f32) {
    let s = _mm256_set1_ps(scale);
    let (out, tail) = out.as_chunks_mut::<8>();
    let (values, vtail) = values.as_chunks::<8>();
    for (o, v) in out.iter_mut().zip(values) {
        // SAFETY: each array holds a complete vector.
        unsafe { _mm256_storeu_ps(o.as_mut_ptr(), _mm256_add_ps(_mm256_loadu_ps(o.as_ptr()), _mm256_mul_ps(s, _mm256_loadu_ps(v.as_ptr())))) };
    }
    accumulate_scalar(tail, vtail, scale);
}

#[target_feature(enable = "avx512f")]
unsafe fn accumulate_avx512(out: &mut [f32], values: &[f32], scale: f32) {
    let s = _mm512_set1_ps(scale);
    let (out, tail) = out.as_chunks_mut::<16>();
    let (values, vtail) = values.as_chunks::<16>();
    for (o, v) in out.iter_mut().zip(values) {
        // SAFETY: each array holds a complete vector.
        unsafe { _mm512_storeu_ps(o.as_mut_ptr(), _mm512_add_ps(_mm512_loadu_ps(o.as_ptr()), _mm512_mul_ps(s, _mm512_loadu_ps(v.as_ptr())))) };
    }
    accumulate_scalar(tail, vtail, scale);
}

#[inline(always)]
fn q8_rows(weights: &[u8], input: &[f32], output: &mut [f32], dot: impl Fn(&[u8], &[f32]) -> f32) {
    for (out, row) in output
        .iter_mut()
        .zip(weights.chunks_exact(input.len() / 32 * 34))
    {
        *out = dot(row, input);
    }
}

fn q8_matvec_scalar(weights: &[u8], input: &[f32], output: &mut [f32]) {
    q8_rows(weights, input, output, dot_q8_scalar);
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn q8_matvec_avx2(weights: &[u8], input: &[f32], output: &mut [f32]) {
    // SAFETY: All rows are checked by Kernels::q8_matvec and this function has the same feature gate.
    q8_rows(weights, input, output, |w, x| unsafe { dot_q8_avx2(w, x) });
}

#[target_feature(enable = "avx512f,avx512bw,fma,f16c")]
unsafe fn q8_matvec_avx512(weights: &[u8], input: &[f32], output: &mut [f32]) {
    // SAFETY: All rows are checked by Kernels::q8_matvec and this function has the same feature gate.
    q8_rows(weights, input, output, |w, x| unsafe {
        dot_q8_avx512(w, x)
    });
}

fn half_bits(block: &[u8]) -> u16 {
    u16::from_le_bytes([block[0], block[1]])
}

pub(crate) fn half_scale(bits: u16) -> f32 {
    let bits = u32::from(bits);
    let sign = (bits & 0x8000) << 16;
    let exponent = (bits >> 10) & 31;
    let mantissa = bits & 1023;
    if exponent == 0 {
        let subnormal = mantissa as f32 * (1.0 / 16_777_216.0);
        return f32::from_bits(subnormal.to_bits() | sign);
    }
    let widened = if exponent == 31 { 255 } else { exponent + 112 };
    f32::from_bits(sign | (widened << 23) | (mantissa << 13))
}

fn dot_q8_scalar(weights: &[u8], input: &[f32]) -> f32 {
    let mut total = 0.0;
    for (w, x) in weights
        .as_chunks::<34>()
        .0
        .iter()
        .zip(input.as_chunks::<32>().0)
    {
        let mut sum = 0.0;
        for (&byte, &v) in w[2..].iter().zip(x) {
            sum += byte as i8 as f32 * v;
        }
        total += half_scale(half_bits(w)) * sum;
    }
    total
}

fn dot_float_scalar(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).fold(0.0, |sum, (l, r)| sum + l * r)
}

#[target_feature(enable = "avx2,fma,f16c")]
#[inline]
unsafe fn dot_q8_avx2(weights: &[u8], input: &[f32]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let mut acc2 = acc;
    for (w, x) in weights
        .as_chunks::<34>()
        .0
        .iter()
        .zip(input.as_chunks::<32>().0)
    {
        let scale = _mm256_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
            half_bits(w) as i32
        ))));
        let q = w[2..].as_ptr();
        let x = x.as_ptr();
        // SAFETY: Each 32-element input and 32-byte quant block is present. Loads allow misalignment.
        unsafe {
            let widen =
                |i| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(q.add(i).cast())));
            let first = _mm256_mul_ps(widen(0), _mm256_loadu_ps(x));
            let first = _mm256_fmadd_ps(widen(8), _mm256_loadu_ps(x.add(8)), first);
            let second = _mm256_mul_ps(widen(16), _mm256_loadu_ps(x.add(16)));
            let second = _mm256_fmadd_ps(widen(24), _mm256_loadu_ps(x.add(24)), second);
            acc = _mm256_fmadd_ps(scale, first, acc);
            acc2 = _mm256_fmadd_ps(scale, second, acc2);
        }
    }
    let mut lanes = [0.0; 8];
    // SAFETY: The output array contains one full vector.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), _mm256_add_ps(acc, acc2)) };
    lanes.into_iter().sum()
}

#[target_feature(enable = "avx512f,avx512bw,fma,f16c")]
#[inline]
fn q8_block_avx512(block: &[u8; 34], input: &[f32; 32], sum: __m512) -> __m512 {
    let scale = _mm512_set1_ps(_mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(
        half_bits(block) as i32,
    ))));
    let q = block[2..].as_ptr();
    let x = input.as_ptr();
    // SAFETY: The fixed-size buffers contain two full vectors of quant bytes and input values.
    unsafe {
        let widen = |i| _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(q.add(i).cast())));
        let first = _mm512_mul_ps(widen(0), _mm512_loadu_ps(x));
        let product = _mm512_fmadd_ps(widen(16), _mm512_loadu_ps(x.add(16)), first);
        _mm512_fmadd_ps(scale, product, sum)
    }
}

#[target_feature(enable = "avx512f,avx512bw,fma,f16c")]
#[inline]
unsafe fn dot_q8_avx512(weights: &[u8], input: &[f32]) -> f32 {
    let mut even = _mm512_setzero_ps();
    let mut odd = even;
    let (weight_pairs, weight_tail) = weights.as_chunks::<34>().0.as_chunks::<2>();
    let (input_pairs, input_tail) = input.as_chunks::<32>().0.as_chunks::<2>();
    for ([a, b], [x, y]) in weight_pairs.iter().zip(input_pairs) {
        even = q8_block_avx512(a, x, even);
        odd = q8_block_avx512(b, y, odd);
    }
    if let ([w], [x]) = (weight_tail, input_tail) {
        even = q8_block_avx512(w, x, even);
    }
    _mm512_reduce_add_ps(_mm512_add_ps(even, odd))
}

#[target_feature(enable = "avx2,fma")]
unsafe fn dot_float_avx2(left: &[f32], right: &[f32]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    let (lhs, left_tail) = left.as_chunks::<8>();
    let (rhs, right_tail) = right.as_chunks::<8>();
    let tail = dot_float_scalar(left_tail, right_tail);
    for (l, r) in lhs.iter().zip(rhs) {
        // SAFETY: Both chunks contain 8 floats.
        unsafe {
            acc = _mm256_fmadd_ps(
                _mm256_loadu_ps(l.as_ptr()),
                _mm256_loadu_ps(r.as_ptr()),
                acc,
            );
        }
    }
    let mut lanes = [0.0; 8];
    // SAFETY: The output array contains one full vector.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    lanes.into_iter().fold(tail, |s, v| s + v)
}

#[target_feature(enable = "avx512f,fma")]
unsafe fn dot_float_avx512(left: &[f32], right: &[f32]) -> f32 {
    let mut acc = _mm512_setzero_ps();
    let (lhs, left_tail) = left.as_chunks::<16>();
    let (rhs, right_tail) = right.as_chunks::<16>();
    let tail = dot_float_scalar(left_tail, right_tail);
    for (l, r) in lhs.iter().zip(rhs) {
        // SAFETY: Both chunks contain 16 floats.
        unsafe {
            acc = _mm512_fmadd_ps(
                _mm512_loadu_ps(l.as_ptr()),
                _mm512_loadu_ps(r.as_ptr()),
                acc,
            );
        }
    }
    let mut lanes = [0.0; 16];
    // SAFETY: The output array contains one full vector.
    unsafe { _mm512_storeu_ps(lanes.as_mut_ptr(), acc) };
    lanes.into_iter().fold(tail, |s, v| s + v)
}

pub fn unpack_q8(weights: &[u8], output: &mut [f32]) {
    for (w, out) in weights
        .as_chunks::<34>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<32>().0)
    {
        let scale = half_scale(half_bits(w));
        for (value, &byte) in out.iter_mut().zip(&w[2..]) {
            *value = byte as i8 as f32 * scale;
        }
    }
}

pub fn rms_normalize(values: &mut [f32], weights: &[u8], epsilon: f32) {
    let sum: f64 = values.iter().map(|&v| f64::from(v * v)).sum();
    let scale = 1.0 / ((sum / values.len() as f64) as f32 + epsilon).sqrt();
    for (value, bytes) in values.iter_mut().zip(weights.as_chunks::<4>().0) {
        let factor = f32::from_le_bytes(*bytes);
        *value = (*value * scale) * factor;
    }
}

pub fn rope_neox(values: &mut [f32], cosines: &[f32], sines: &[f32]) {
    let (low, high) = values.split_at_mut(cosines.len());
    for (((a, b), &cos), &sin) in low.iter_mut().zip(high).zip(cosines).zip(sines) {
        (*a, *b) = (*a * cos - *b * sin, *a * sin + *b * cos);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unavailable_isa_falls_back_or_fails() {
        let none = CpuFeatures::default();
        assert_eq!(
            Kernels::for_features(Isa::Auto, none).unwrap().name,
            "native-scalar"
        );
        assert_eq!(
            Kernels::for_features(Isa::Avx512, none).err().unwrap().code,
            "unsupported_isa"
        );
        assert_eq!(
            Kernels::for_features(Isa::Avx2, none).err().unwrap().code,
            "unsupported_isa"
        );
    }

    #[test]
    fn q6_auto_dispatch_checks_all_required_features() {
        let avx2 = CpuFeatures {
            avx2: true,
            fma: true,
            f16c: true,
            ..CpuFeatures::default()
        };
        assert_eq!(
            Kernels::for_features(Isa::Auto, avx2).unwrap().q6_name(),
            "native-avx2-q6k-fused"
        );
        let avx512 = CpuFeatures {
            avx512f: true,
            avx512bw: true,
            ..avx2
        };
        assert_eq!(
            Kernels::for_features(Isa::Auto, avx512).unwrap().q6_name(),
            "native-avx512-q6k-fused"
        );
        let no_avx2 = CpuFeatures {
            avx2: false,
            ..avx512
        };
        assert_eq!(
            Kernels::for_features(Isa::Auto, no_avx2).unwrap().q6_name(),
            "native-q6k-unpack-float-dot"
        );
    }

    #[test]
    fn native_kernels_match_the_scalar_oracle() {
        let input: Vec<_> = (0..97).map(|i| (i * 31 % 37) as f32 / 8.0 - 2.0).collect();
        let mut storage = [0; 1 + 34 * 3];
        let weights = &mut storage[1..];
        for (block, scale) in weights
            .as_chunks_mut::<34>()
            .0
            .iter_mut()
            .zip([0xbc00u16, 0x3155, 0x0311])
        {
            block[..2].copy_from_slice(&scale.to_le_bytes());
            for (i, byte) in block[2..].iter_mut().enumerate() {
                *byte = (i * 31 + 127) as u8;
            }
        }
        for mode in [Isa::Scalar, Isa::Avx2, Isa::Avx512] {
            if let Ok(kernel) = Kernels::select(mode) {
                let mut output = [0.0];
                kernel.q8_matvec(weights, &input[1..], &mut output);
                assert!((output[0] - dot_q8_scalar(weights, &input[1..])).abs() < 0.001);
                for size in [0, 1, 7, 8, 9, 15, 16, 17, 47] {
                    let (left, right) = (&input[1..1 + size], &input[2..2 + size]);
                    assert!(
                        (kernel.float_dot(left, right) - dot_float_scalar(left, right)).abs()
                            < 0.0001
                    );
                }
            }
        }
    }
}
