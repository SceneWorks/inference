//! Sinusoidal timestep embeddings and [`TimestepEmbedder`] MLP for Candle (`SW-6987` / `BACK-4`).
//!
//! Matching API to `mlx_layers::timestep`, driven by [`gen_core::layer_kit::SinusoidSpec`] so
//! every family variant executes bit-exactly.

use candle_core::{DType, Device, Result, Tensor, D};
pub use gen_core::layer_kit::{
    sinusoid_embed_host_f32, sinusoid_inv_freq_f32, SinusoidComputeDtype, SinusoidFreqEval,
    SinusoidSpec,
};

use crate::adapt::AdaptLinear;
use crate::mlp::silu;

/// Sinusoidal timestep embedding `[1, dim]`, `[cos(args) | sin(args)]` (diffusers
/// `flip_sin_to_cos = True`, `downscale_freq_shift = 0`, base `10_000`), computed in `f32` in
/// exact order `t * scale * freq` (moved verbatim from `candle_gen::rope`).
pub fn sinusoidal_timestep_embedding(
    t: f32,
    dim: usize,
    scale: f32,
    device: &Device,
) -> Result<Tensor> {
    let half = dim / 2;
    let ln = 10000f32.ln();
    let mut cos = vec![0f32; half];
    let mut sin = vec![0f32; half];
    for k in 0..half {
        let freq = (-ln * k as f32 / half as f32).exp();
        let arg = t * scale * freq;
        cos[k] = arg.cos();
        sin[k] = arg.sin();
    }
    let cos = Tensor::from_vec(cos, (1, half), device)?;
    let sin = Tensor::from_vec(sin, (1, half), device)?;
    Tensor::cat(&[&cos, &sin], D::Minus1)
}

/// Host-evaluated sinusoidal timestep embedding `[timesteps.len(), dim]` governed by
/// [`SinusoidSpec`].
pub fn sinusoidal_timestep_embedding_with_spec(
    timesteps: &[f32],
    dim: usize,
    spec: &SinusoidSpec,
    device: &Device,
) -> Result<Tensor> {
    let data = sinusoid_embed_host_f32(timesteps, dim, spec)
        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
    Tensor::from_vec(data, (timesteps.len(), dim), device)
}

/// Diffusers `get_timestep_embedding(timesteps, dim, flip_sin_to_cos=True, downscale_freq_shift,
/// max_period)` in `f32` for a `[N]` timestep tensor, returning `[N, dim]`.
pub fn timestep_sincos(
    timesteps: &Tensor,
    dim: usize,
    max_period: f64,
    downscale_freq_shift: f64,
) -> Result<Tensor> {
    let spec = SinusoidSpec::host_f64_freqs()
        .with_max_period(max_period)
        .with_downscale_freq_shift(downscale_freq_shift);
    timestep_sincos_with_spec(timesteps, dim, &spec)
}

/// Sinusoidal timestep embedding `[N, dim]` governed by [`SinusoidSpec`] over a `[N]` tensor.
pub fn timestep_sincos_with_spec(
    timesteps: &Tensor,
    dim: usize,
    spec: &SinusoidSpec,
) -> Result<Tensor> {
    if spec.compute_dtype == SinusoidComputeDtype::F64 {
        candle_core::bail!(
            "timestep_sincos_with_spec does not support SinusoidComputeDtype::F64 on device; \
             use sinusoidal_timestep_embedding_with_spec for f64 host evaluation"
        );
    }
    if timesteps.rank() != 1 {
        candle_core::bail!(
            "timestep_sincos_with_spec expects a 1-D [N] tensor, got shape {:?}",
            timesteps.dims()
        );
    }
    let half = spec
        .validate(dim)
        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
    let inv =
        sinusoid_inv_freq_f32(dim, spec).map_err(|e| candle_core::Error::Msg(e.to_string()))?;
    let device = timesteps.device();
    let f = Tensor::from_vec(inv, (1, half), device)?;
    let n = timesteps.dim(0)?;
    let mut t = timesteps.to_dtype(DType::F32)?.reshape((n, 1))?;
    if spec.time_factor != 1.0 {
        t = t.affine(f64::from(spec.time_factor), 0.0)?;
    }
    if spec.scale != 1.0 {
        t = t.affine(f64::from(spec.scale), 0.0)?;
    }
    let emb = t.broadcast_mul(&f)?;
    let cos_part = emb.cos()?;
    let sin_part = emb.sin()?;
    if spec.effective_cos_first() {
        Tensor::cat(&[&cos_part, &sin_part], 1)
    } else {
        Tensor::cat(&[&sin_part, &cos_part], 1)
    }
}

/// Standard DiT timestep embedder: sinusoidal embedding → `linear1 → silu → linear2`.
#[derive(Clone, Debug)]
pub struct TimestepEmbedder {
    linear1: AdaptLinear,
    linear2: AdaptLinear,
    freq_dim: usize,
    spec: SinusoidSpec,
}

impl TimestepEmbedder {
    pub fn new(linear1: AdaptLinear, linear2: AdaptLinear, freq_dim: usize) -> Self {
        Self {
            linear1,
            linear2,
            freq_dim,
            spec: SinusoidSpec::diffusers_cos_first(),
        }
    }

    pub fn with_spec(mut self, spec: SinusoidSpec) -> Self {
        self.spec = spec;
        self
    }

    pub fn freq_dim(&self) -> usize {
        self.freq_dim
    }

    pub fn spec(&self) -> &SinusoidSpec {
        &self.spec
    }

    pub fn linear1(&self) -> &AdaptLinear {
        &self.linear1
    }

    pub fn linear2(&self) -> &AdaptLinear {
        &self.linear2
    }

    pub fn linear1_mut(&mut self) -> &mut AdaptLinear {
        &mut self.linear1
    }

    pub fn linear2_mut(&mut self) -> &mut AdaptLinear {
        &mut self.linear2
    }

    /// Embed a `[B]` timestep tensor → `[B, out_dim]`.
    pub fn forward(&self, t: &Tensor) -> Result<Tensor> {
        let emb = timestep_sincos_with_spec(t, self.freq_dim, &self.spec)?;
        self.forward_embedded(&emb)
    }

    /// Embed a host scalar slice `&[f32]` on `device` → `[N, out_dim]`.
    pub fn forward_scalars(&self, timesteps: &[f32], device: &Device) -> Result<Tensor> {
        let emb =
            sinusoidal_timestep_embedding_with_spec(timesteps, self.freq_dim, &self.spec, device)?;
        self.forward_embedded(&emb)
    }

    /// Run `linear1 → silu → linear2` on an already-computed sinusoidal embedding, matching
    /// `linear1`'s dense weight dtype when present.
    pub fn forward_embedded(&self, t_freq: &Tensor) -> Result<Tensor> {
        let aligned = match self.linear1.dense_base() {
            Some(base) if t_freq.dtype() != base.weight().dtype() => {
                t_freq.to_dtype(base.weight().dtype())?
            }
            _ => t_freq.clone(),
        };
        let h = silu(&self.linear1.forward(&aligned)?)?;
        self.linear2.forward(&h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestep_sincos_with_spec_rejects_f64_and_non_1d_while_host_f64_succeeds() {
        let dev = Device::Cpu;
        let f64_spec =
            SinusoidSpec::diffusers_cos_first().with_compute_dtype(SinusoidComputeDtype::F64);
        let t1 = Tensor::new(&[1.0f32], &dev).unwrap();
        assert!(timestep_sincos_with_spec(&t1, 8, &f64_spec).is_err());

        let host = sinusoidal_timestep_embedding_with_spec(&[1.0f32], 8, &f64_spec, &dev).unwrap();
        assert_eq!(host.dims(), &[1, 8]);

        let scalar = Tensor::new(1.0f32, &dev).unwrap();
        assert!(
            timestep_sincos_with_spec(&scalar, 8, &SinusoidSpec::diffusers_cos_first()).is_err()
        );
    }
}
