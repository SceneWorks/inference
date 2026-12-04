//! MLX backend binding and weight loader for the shared [`gen_model_supra2::SupraDit`] graph
//! (`SGA Pilot A`, `SW-7023`).

use gen_core_checkpoint::supra2::Supra2Config;
use gen_model_supra2::SupraDit as GenericSupraDit;
use mlx_gen::adapters::AdaptableLinear;
use mlx_gen::backend::MlxLayerBackend;
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};
use mlx_rs::Array;

fn lin(w: &Weights, prefix: &str, shape: [usize; 2]) -> Result<AdaptableLinear> {
    let weight = w.require(&format!("{prefix}.weight"))?;
    let bias = w.require(&format!("{prefix}.bias"))?;
    let want = [shape[0] as i32, shape[1] as i32];
    if weight.shape() != want || bias.shape() != [want[0]] {
        return Err(Error::Msg(format!(
            "supra2: `{prefix}` has shape {:?}/{:?}, expected {want:?}",
            weight.shape(),
            bias.shape()
        )));
    }
    mlx_gen::quant::lin(w, prefix, true, mlx_gen::quant::DEFAULT_GROUP_SIZE)
}

/// The Supra2 denoiser backed by [`MlxLayerBackend`].
pub struct SupraDit(GenericSupraDit<MlxLayerBackend>);

impl SupraDit {
    /// Build from upstream-keyed f32 weights; every key and shape of
    /// [`Supra2Config::expected_tensors`] is required and no other key may be present.
    pub fn from_weights(w: &Weights, config: &Supra2Config) -> Result<Self> {
        let expected = config.expected_tensors();
        let unexpected: Vec<&str> = w
            .keys()
            .filter(|k| !expected.iter().any(|(n, _)| n == k))
            .collect();
        if !unexpected.is_empty() {
            return Err(Error::Msg(format!(
                "supra2: unexpected denoiser tensors {unexpected:?}"
            )));
        }
        let pos_embed = w.require("pos_embed")?.clone();
        GenericSupraDit::from_linear_loader(
            MlxLayerBackend,
            *config,
            (),
            pos_embed,
            |prefix, shape| lin(w, prefix, shape),
        )
        .map(Self)
    }

    pub fn config(&self) -> &Supra2Config {
        self.0.config()
    }

    /// Host sinusoidal features for a batch of timesteps → `[B, freq_dim]`.
    pub fn timestep_features(&self, t: &[f32]) -> Array {
        self.0
            .timestep_features(t)
            .expect("supra2: valid host timestep feature slice")
    }

    /// Additive cross-attention mask `[B, 1, 1, M]` from a `0/1` text mask (`True` = attend).
    pub fn additive_mask(mask01: &[f32], batch: usize, len: usize) -> Result<Array> {
        GenericSupraDit::additive_mask(&MlxLayerBackend, mask01, batch, len, &())
    }

    /// Velocity `v(z, t | ctx)`: `z` NCHW `[B, C, S, S]` f32, `t_features` `[B, freq_dim]`,
    /// `ctx` `[B, M, ctx_dim]`, `mask` additive `[B, 1, 1, M]` → `[B, C, S, S]`.
    pub fn forward(
        &self,
        z: &Array,
        t_features: &Array,
        ctx: &Array,
        mask: &Array,
    ) -> Result<Array> {
        self.0.forward(z, t_features, ctx, mask)
    }

    pub(crate) fn inner(&self) -> &GenericSupraDit<MlxLayerBackend> {
        &self.0
    }
}
