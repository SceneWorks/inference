//! VAE `DownEncoderBlock` — thin NCHW adapter over shared [`mlx_gen::codecs::Kl2dStage`].

use mlx_rs::Array;

use mlx_gen::codecs::kl2d::{
    nchw_to_nhwc_tensor, nhwc_to_nchw_tensor, Kl2dConfig, Kl2dKeyDialect, Kl2dStage,
};
use mlx_gen::weights::Weights;
use mlx_gen::Result;

use super::down_sampler::DownSamplerRef;
use super::hooks::ZImageKl2dHooks;
use super::resnet_block::ResnetBlockRef;

/// Borrowed view over an encoder `Kl2dStage` stored inside `AutoencoderKl2d`.
#[derive(Clone, Copy)]
pub struct DownEncoderBlockRef<'a> {
    inner: &'a Kl2dStage,
}

impl<'a> DownEncoderBlockRef<'a> {
    pub(crate) fn new(inner: &'a Kl2dStage) -> Self {
        Self { inner }
    }

    pub(crate) fn parts(&self) -> (Vec<ResnetBlockRef<'a>>, Option<DownSamplerRef<'a>>) {
        (
            self.inner.resnets.iter().map(ResnetBlockRef::new).collect(),
            self.inner.downsample.as_ref().map(DownSamplerRef),
        )
    }
}

pub struct DownEncoderBlock {
    inner: Kl2dStage,
}

impl DownEncoderBlock {
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        num_layers: usize,
        add_downsample: bool,
    ) -> Result<Self> {
        let cfg = Kl2dConfig::z_image().with_key_dialect(Kl2dKeyDialect::DiffusersPreTransposed {
            decoder_prefix: String::new(),
            encoder_prefix: String::new(),
        });
        Ok(Self {
            inner: Kl2dStage::from_weights(w, prefix, num_layers, add_downsample, false, &cfg)?,
        })
    }

    pub fn forward(&self, x_nchw: &Array) -> Result<Array> {
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let h = self.inner.forward_down(&x, &ZImageKl2dHooks::default())?;
        nhwc_to_nchw_tensor(&h)
    }
}
