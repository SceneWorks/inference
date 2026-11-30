//! VAE `UNetMidBlock` — thin NCHW adapter over shared [`mlx_gen::codecs::Kl2dMid`].

use mlx_rs::Array;

use mlx_gen::codecs::kl2d::{
    nchw_to_nhwc_tensor, nhwc_to_nchw_tensor, Kl2dConfig, Kl2dKeyDialect, Kl2dMid,
};
use mlx_gen::weights::Weights;
use mlx_gen::Result;

use super::attention::{VaeAttention, VaeAttentionRef};
use super::hooks::ZImageKl2dHooks;
use super::resnet_block::ResnetBlockRef;

/// Borrowed view over a `Kl2dMid` stored inside `AutoencoderKl2d`.
#[derive(Clone, Copy)]
pub struct UNetMidBlockRef<'a> {
    inner: &'a Kl2dMid,
}

impl<'a> UNetMidBlockRef<'a> {
    pub(crate) fn new(inner: &'a Kl2dMid) -> Self {
        Self { inner }
    }

    pub(crate) fn parts(&self) -> (ResnetBlockRef<'a>, VaeAttentionRef<'a>, ResnetBlockRef<'a>) {
        (
            ResnetBlockRef::new(&self.inner.resnet0),
            VaeAttentionRef::new(&self.inner.attn),
            ResnetBlockRef::new(&self.inner.resnet1),
        )
    }
}

pub struct UNetMidBlock {
    inner: Kl2dMid,
    is_encoder: bool,
}

impl UNetMidBlock {
    /// A decoder-side mid block (the decoder's quantum labels).
    pub fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Self::from_weights_labeled(w, prefix, &crate::quantum::DECODE_LABELS)
    }

    /// A mid block whose iOS quanta carry `labels` (the encoder's or the decoder's).
    pub(crate) fn from_weights_labeled(
        w: &Weights,
        prefix: &str,
        labels: &'static crate::quantum::VaeLabels,
    ) -> Result<Self> {
        let cfg = Kl2dConfig::z_image().with_key_dialect(Kl2dKeyDialect::DiffusersPreTransposed {
            decoder_prefix: String::new(),
            encoder_prefix: String::new(),
        });
        Ok(Self {
            inner: Kl2dMid::from_weights(w, prefix, &cfg)?,
            is_encoder: labels.resnet == crate::quantum::VAE_ENCODE_RESNET,
        })
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.inner.quantize(bits)
    }

    pub fn forward(&self, x_nchw: &Array) -> Result<Array> {
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let out = self.inner.forward(
            &x,
            self.is_encoder,
            VaeAttention::plan(),
            false,
            &ZImageKl2dHooks::default(),
        )?;
        nhwc_to_nchw_tensor(&out)
    }
}
