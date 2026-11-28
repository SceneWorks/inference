//! SVD time/frame embeddings — the diffusers `Timesteps` sinusoidal encoder + the 2-layer
//! `TimestepEmbedding` MLP, shared by the UNet (timestep + `added_time_ids`) and each
//! `TransformerSpatioTemporalModel` (per-frame `time_pos_embed`). candle port of `mlx-gen-svd`'s
//! `embeddings.rs`.

use candle_gen::candle_core::{Device, Result, Tensor};
use candle_gen::candle_nn::{linear, Linear, Module, VarBuilder};

/// diffusers `get_timestep_embedding(x, dim, flip_sin_to_cos=True, downscale_freq_shift=0,
/// max_period=10000)`: `freq_i = 10000^(−i/half)` (`i∈[0,half)`), `emb = x[:,None]·freq`, output
/// `concat([cos(emb), sin(emb)], -1)` (cos first). `x` is `[N]` → returns `[N, dim]`. The frequencies
/// are computed on the host in the same f32 op order as the MLX/diffusers path so the rounding matches.
pub fn sinusoidal_timestep(x: &Tensor, dim: usize, _device: &Device) -> Result<Tensor> {
    assert!(
        dim.is_multiple_of(2),
        "svd sinusoidal_timestep: dim must be even, got {dim}"
    );
    candle_gen::timestep::timestep_sincos_with_spec(
        x,
        dim,
        &candle_gen::timestep::SinusoidSpec::diffusers_cos_first(),
    )
}

/// The 2-layer time-embedding MLP (`linear_1 → SiLU → linear_2`). `out_dim` differs from the input
/// only for the transformer `time_pos_embed` (C→C·4→C); the UNet's `time_embedding`/`add_embedding`
/// map into the 1280-wide embedding.
pub struct TimestepEmbedding {
    lin1: Linear,
    lin2: Linear,
}

impl TimestepEmbedding {
    pub fn load(in_dim: usize, mid_dim: usize, out_dim: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            lin1: linear(in_dim, mid_dim, vb.pp("linear_1"))?,
            lin2: linear(mid_dim, out_dim, vb.pp("linear_2"))?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = __model_proof_output!(self.lin1.forward(x))?.silu()?;
        __model_proof_output!(self.lin2.forward(&x))
    }
}
