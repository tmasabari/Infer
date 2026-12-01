//! Native, single-session CPU inference for the validated CPUInfer model registry.

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("CPUInfer currently targets Linux on x86-64");

mod error;
mod kernels;
mod model;
mod tokenizer;
mod workers;

pub mod platform;

pub use error::{Error, Result};
pub use kernels::{CpuFeatures, Isa};
pub use model::{
    LoadedModel, MAX_CONTEXT, ModelAdapter, ModelInfo, SelectedKernel, Session, SessionOptions,
    TextTokenizer, open_model,
};

pub const MIB: usize = 1024 * 1024;

pub fn greedy(logits: &[f32]) -> Result<u32> {
    let mut best = None;
    for (token, &score) in logits.iter().enumerate() {
        if !score.is_finite() {
            return Err(Error::new(
                "invalid_logits",
                "model produced a nonfinite logit",
            ));
        }
        if best.is_none_or(|(_, previous)| score > previous) {
            best = Some((token as u32, score));
        }
    }
    best.map(|(token, _)| token)
        .ok_or_else(|| Error::new("invalid_logits", "cannot sample an empty logit vector"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_keeps_first_tie_and_rejects_nonfinite() {
        assert_eq!(greedy(&[-1.0, 2.0, 2.0]).unwrap(), 1);
        assert_eq!(greedy(&[]).unwrap_err().code, "invalid_logits");
        assert_eq!(greedy(&[f32::NAN]).unwrap_err().code, "invalid_logits");
    }
}
