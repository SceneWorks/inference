//! Sinusoidal timestep projection. Port of the fork's `QwenTimesteps` (proj_dim 256, scale 1000,
//! max_period 10000, `flip_sin_to_cos`, downscale_freq_shift 0). Stateless.

use mlx_rs::Array;

use mlx_gen::timestep::{timestep_sincos_with_spec, SinusoidSpec};
use mlx_gen::Result;

/// `timesteps`: `[B]` f32 → `[B, proj_dim]`. `flip_sin_to_cos` means the output is `[cos | sin]`.
pub fn timestep_proj(timesteps: &Array, proj_dim: i32, scale: f32) -> Result<Array> {
    let spec = SinusoidSpec::diffusers_scaled(scale);
    timestep_sincos_with_spec(timesteps, proj_dim as usize, &spec)
}
