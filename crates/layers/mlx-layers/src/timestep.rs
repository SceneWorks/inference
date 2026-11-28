//! Sinusoidal timestep embeddings and [`TimestepEmbedder`] MLP for MLX (`SW-6987` / `BACK-4`).
//!
//! Matching API to `candle_layers::timestep`, driven by [`gen_core::layer_kit::SinusoidSpec`] so
//! every family variant (diffusers `flip_sin_to_cos`, `downscale_freq_shift`, `scale`,
//! `time_factor`, host vs device frequency evaluation) executes bit-exactly.

pub use gen_core::layer_kit::{
    sinusoid_embed_host_f32, sinusoid_inv_freq_f32, SinusoidComputeDtype, SinusoidFreqEval,
    SinusoidSpec,
};
use mlx_rs::ops::{concatenate_axis, divide, multiply};
use mlx_rs::{Array, Dtype};

use crate::adapters::AdaptableLinear;
use crate::mlp::silu;
use crate::{scalar_1d, Result};

/// Diffusers `get_timestep_embedding(timesteps, dim, flip_sin_to_cos=True, downscale_freq_shift,
/// max_period)` in `f32`, returning `[N, dim]` ordered `[cos, sin]`.
///
/// Builds the exponent with on-device MLX ops (`exp((arange * -ln(max_period)) / (half - shift))`)
/// for bit-exact FLUX.1 / Chroma parity.
pub fn timestep_sincos(
    timesteps: &Array,
    dim: usize,
    max_period: f64,
    downscale_freq_shift: f64,
) -> Result<Array> {
    let spec = SinusoidSpec::flux_device()
        .with_max_period(max_period)
        .with_downscale_freq_shift(downscale_freq_shift);
    timestep_sincos_with_spec(timesteps, dim, &spec)
}

/// Sinusoidal timestep embedding `[N, dim]` governed by [`SinusoidSpec`].
pub fn timestep_sincos_with_spec(
    timesteps: &Array,
    dim: usize,
    spec: &SinusoidSpec,
) -> Result<Array> {
    if spec.compute_dtype == SinusoidComputeDtype::F64 {
        return Err(crate::Error::Unsupported(
            "timestep_sincos_with_spec does not support SinusoidComputeDtype::F64 on device; \
             use sinusoidal_timestep_embedding_with_spec for f64 host evaluation"
                .into(),
        ));
    }
    if timesteps.ndim() != 1 {
        return Err(crate::Error::Msg(format!(
            "timestep_sincos_with_spec expects a 1-D [N] tensor, got shape {:?}",
            timesteps.shape()
        )));
    }
    let half = spec.validate(dim)? as i32;
    let f = match spec.freq_eval {
        SinusoidFreqEval::DeviceF32 => {
            let neg_log = -(spec.max_period.ln()) as f32;
            let denom = (half as f64 - spec.downscale_freq_shift) as f32;
            let arange: Vec<f32> = (0..half).map(|i| i as f32).collect();
            let exponent = divide(
                multiply(Array::from_slice(&arange, &[1, half]), scalar_1d(neg_log))?,
                scalar_1d(denom),
            )?;
            exponent.exp()?
        }
        SinusoidFreqEval::HostF32 | SinusoidFreqEval::HostF64 => {
            let inv = sinusoid_inv_freq_f32(dim, spec)?;
            Array::from_slice(&inv, &[1, half])
        }
    };
    let n = timesteps.shape()[0];
    let mut t = timesteps.reshape(&[n, 1])?.as_dtype(Dtype::Float32)?;
    if spec.time_factor != 1.0 {
        t = multiply(&t, scalar_1d(spec.time_factor))?;
    }
    if spec.scale != 1.0 {
        t = multiply(&t, scalar_1d(spec.scale))?;
    }
    let emb = multiply(&t, &f)?;
    let cos_part = emb.cos()?;
    let sin_part = emb.sin()?;
    if spec.effective_cos_first() {
        Ok(concatenate_axis(&[&cos_part, &sin_part], 1)?)
    } else {
        Ok(concatenate_axis(&[&sin_part, &cos_part], 1)?)
    }
}

/// Scalar sinusoidal timestep embedding `[1, dim]`, `[cos | sin]` at base `10_000`, matching
/// `candle_layers::timestep::sinusoidal_timestep_embedding`.
pub fn sinusoidal_timestep_embedding(t: f32, dim: usize, scale: f32) -> Result<Array> {
    let spec = SinusoidSpec::diffusers_scaled(scale);
    sinusoidal_timestep_embedding_with_spec(&[t], dim, &spec)
}

/// Host-evaluated sinusoidal timestep embedding `[timesteps.len(), dim]` governed by
/// [`SinusoidSpec`].
pub fn sinusoidal_timestep_embedding_with_spec(
    timesteps: &[f32],
    dim: usize,
    spec: &SinusoidSpec,
) -> Result<Array> {
    let data = sinusoid_embed_host_f32(timesteps, dim, spec)?;
    Ok(Array::from_slice(
        &data,
        &[timesteps.len() as i32, dim as i32],
    ))
}

/// Standard DiT timestep embedder: sinusoidal embedding → `linear1 → silu → linear2`.
///
/// Automatically casts the `f32` sinusoidal embedding to `linear1`'s dense weight dtype (if any)
/// so a bf16/f16 MLP does not promote back to `f32`.
#[derive(Clone)]
pub struct TimestepEmbedder {
    linear1: AdaptableLinear,
    linear2: AdaptableLinear,
    freq_dim: usize,
    spec: SinusoidSpec,
}

impl TimestepEmbedder {
    pub fn new(linear1: AdaptableLinear, linear2: AdaptableLinear, freq_dim: usize) -> Self {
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

    pub fn linear1(&self) -> &AdaptableLinear {
        &self.linear1
    }

    pub fn linear2(&self) -> &AdaptableLinear {
        &self.linear2
    }

    pub fn linear1_mut(&mut self) -> &mut AdaptableLinear {
        &mut self.linear1
    }

    pub fn linear2_mut(&mut self) -> &mut AdaptableLinear {
        &mut self.linear2
    }

    /// Embed a `[B]` timestep tensor → `[B, out_dim]`.
    pub fn forward(&self, t: &Array) -> Result<Array> {
        let emb = timestep_sincos_with_spec(t, self.freq_dim, &self.spec)?;
        self.forward_embedded(&emb)
    }

    /// Embed a host scalar slice `&[f32]` → `[N, out_dim]`.
    pub fn forward_scalars(&self, timesteps: &[f32]) -> Result<Array> {
        let emb = sinusoidal_timestep_embedding_with_spec(timesteps, self.freq_dim, &self.spec)?;
        self.forward_embedded(&emb)
    }

    /// Run `linear1 → silu → linear2` on an already-computed sinusoidal embedding.
    pub fn forward_embedded(&self, t_freq: &Array) -> Result<Array> {
        let aligned = match self.linear1.weight_dtype() {
            Some(dt) if t_freq.dtype() != dt => t_freq.as_dtype(dt)?,
            _ => t_freq.clone(),
        };
        let h = silu(&self.linear1.forward(&aligned)?)?;
        self.linear2.forward(&h)
    }

    pub fn quantize(&mut self, bits: i32, group_size: Option<i32>) -> Result<()> {
        self.linear1.quantize(bits, group_size)?;
        self.linear2.quantize(bits, group_size)
    }

    pub fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        self.linear1.cast_weights(dtype)?;
        self.linear2.cast_weights(dtype)
    }

    pub fn materialize_weights(&self) -> Result<()> {
        self.linear1.materialize_weights()?;
        self.linear2.materialize_weights()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timestep_sincos_with_spec_rejects_f64_and_non_1d_while_host_f64_succeeds() {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let f64_spec =
                SinusoidSpec::diffusers_cos_first().with_compute_dtype(SinusoidComputeDtype::F64);
            let t1 = Array::from_slice(&[1.0f32], &[1]);
            let err = timestep_sincos_with_spec(&t1, 8, &f64_spec).unwrap_err();
            assert!(matches!(err, crate::Error::Unsupported(_)));

            let host = sinusoidal_timestep_embedding_with_spec(&[1.0f32], 8, &f64_spec).unwrap();
            assert_eq!(host.shape(), &[1, 8]);

            let scalar = Array::from_f32(1.0);
            let rank_err =
                timestep_sincos_with_spec(&scalar, 8, &SinusoidSpec::diffusers_cos_first())
                    .unwrap_err();
            assert!(matches!(rank_err, crate::Error::Msg(_)));
        });
    }
}
