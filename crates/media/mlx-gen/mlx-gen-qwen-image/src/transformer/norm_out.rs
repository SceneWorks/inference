//! `AdaLayerNormContinuous` (FLUX-style): affine-less LayerNorm scaled/shifted by a conditioning
//! projection. `linear(silu(c))` → `[scale | shift]`; `x = norm(x)·(1+scale) + shift`. The fork's
//! linear is **bias-less** (`bias=False`); the diffusers checkpoint ships a `linear.bias` but the
//! fork ignores it. The Linear is an [`AdaptableLinear`] (Q8-quantizable).

use mlx_rs::Array;

use mlx_gen::adaln::AdaLayerNormContinuous as SharedAdaLayerNormContinuous;
use mlx_gen::weights::Weights;
use mlx_gen::Result;

use super::{join, linear_from};

const LN_EPS: f32 = 1e-6;

pub struct AdaLayerNormContinuous(SharedAdaLayerNormContinuous);

impl AdaLayerNormContinuous {
    pub fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        let linear = linear_from(w, &join(prefix, "linear"), false)?;
        Ok(Self(
            SharedAdaLayerNormContinuous::new(linear, LN_EPS)
                .with_scale_first(true)
                .with_one_matches_scale(false),
        ))
    }

    /// `x`: `[B, S, H]`, `c` (conditioning): `[B, H]` → `[B, S, H]`.
    pub fn forward(&self, x: &Array, c: &Array) -> Result<Array> {
        self.0.forward(x, c)
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.0.quantize(bits, None)
    }
}
