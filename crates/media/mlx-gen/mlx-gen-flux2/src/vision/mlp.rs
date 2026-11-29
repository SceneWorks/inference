//! Pixtral SwiGLU FFN: `down(silu(gate(x)) · up(x))`. Bias-less. Port of `PixtralMLP`.

use mlx_rs::Array;

use mlx_gen::adapters::AdaptableLinear;
use mlx_gen::mlp::SwiGluMlp;
use mlx_gen::weights::Weights;
use mlx_gen::Result;

use crate::text_encoder::join;

pub struct PixtralMlp(SwiGluMlp);

impl PixtralMlp {
    pub fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self(SwiGluMlp::new(
            AdaptableLinear::dense(w.require(&join(prefix, "gate_proj.weight"))?.clone(), None),
            AdaptableLinear::dense(w.require(&join(prefix, "up_proj.weight"))?.clone(), None),
            AdaptableLinear::dense(w.require(&join(prefix, "down_proj.weight"))?.clone(), None),
        )))
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        self.0.forward(x)
    }
}
