//! VAE `DownEncoderBlock` — thin borrowed NCHW view over shared [`mlx_gen::codecs::Kl2dStage`].

use mlx_gen::codecs::kl2d::Kl2dStage;

use super::down_sampler::DownSamplerRef;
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
