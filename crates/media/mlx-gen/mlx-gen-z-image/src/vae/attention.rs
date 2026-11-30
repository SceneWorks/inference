//! VAE mid-block spatial self-attention — thin NCHW adapter over [`mlx_gen::codecs::Kl2dAttention`].

use mlx_rs::Array;

use mlx_gen::attention::AttentionPlan;
use mlx_gen::codecs::kl2d::{
    bounded_vae_attention_plan, nchw_to_nhwc_tensor, nhwc_to_nchw_tensor, Kl2dConfig,
    Kl2dKeyDialect,
};
use mlx_gen::codecs::Kl2dAttention;
#[cfg(test)]
use mlx_gen::codecs::Kl2dHooks;
use mlx_gen::weights::Weights;
use mlx_gen::Result;

use super::hooks::ZImageKl2dHooks;

pub(crate) const QUANTIZATION_LINEAR_PATHS: [&str; 4] = ["to_q", "to_k", "to_v", "to_out.0"];

/// Borrowed view over a `Kl2dAttention` stored inside `AutoencoderKl2d`.
#[derive(Clone, Copy)]
pub struct VaeAttentionRef<'a> {
    inner: &'a Kl2dAttention,
}

impl<'a> VaeAttentionRef<'a> {
    pub(crate) fn new(inner: &'a Kl2dAttention) -> Self {
        Self { inner }
    }

    pub fn forward(&self, x_nchw: &Array) -> Result<Array> {
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let out = self.inner.forward(
            &x,
            AttentionPlan::UNBOUNDED,
            false,
            &ZImageKl2dHooks::default(),
        )?;
        nhwc_to_nchw_tensor(&out)
    }
}

pub struct VaeAttention {
    pub(crate) inner: Kl2dAttention,
    #[cfg(test)]
    is_encoder: bool,
}

impl VaeAttention {
    /// A decoder-side attention (the decoder's quantum label).
    pub fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Self::from_weights_labeled(w, prefix, &crate::quantum::DECODE_LABELS)
    }

    /// An attention whose iOS quantum carries `labels.attention`.
    pub(crate) fn from_weights_labeled(
        w: &Weights,
        prefix: &str,
        _labels: &'static crate::quantum::VaeLabels,
    ) -> Result<Self> {
        let cfg = Kl2dConfig::z_image().with_key_dialect(Kl2dKeyDialect::DiffusersPreTransposed {
            decoder_prefix: String::new(),
            encoder_prefix: String::new(),
        });
        Ok(Self {
            inner: Kl2dAttention::from_weights(w, prefix, &cfg)?,
            #[cfg(test)]
            is_encoder: _labels.attention == crate::quantum::VAE_ENCODE_ATTENTION,
        })
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.inner.quantize(bits)
    }

    pub fn forward(&self, x_nchw: &Array) -> Result<Array> {
        self.forward_planned(x_nchw, AttentionPlan::UNBOUNDED)
    }

    #[cfg(test)]
    pub(crate) fn plan() -> AttentionPlan<'static> {
        if mlx_gen::ios_quantum::enabled() {
            Self::bounded_plan()
        } else {
            AttentionPlan::UNBOUNDED
        }
    }

    pub(crate) fn bounded_plan() -> AttentionPlan<'static> {
        bounded_vae_attention_plan()
    }

    #[cfg(test)]
    pub(crate) fn forward_quantum(&self, x_nchw: &Array) -> Result<Array> {
        let plan = Self::plan();
        let hooks = ZImageKl2dHooks::default();
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let out = hooks.run_attention(self.is_encoder, &self.inner, &x, plan, &mut || {
            self.inner.forward(&x, plan, false, &hooks)
        })?;
        nhwc_to_nchw_tensor(&out)
    }

    pub(crate) fn forward_planned(&self, x_nchw: &Array, plan: AttentionPlan<'_>) -> Result<Array> {
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let out = self
            .inner
            .forward(&x, plan, false, &ZImageKl2dHooks::default())?;
        nhwc_to_nchw_tensor(&out)
    }
}
