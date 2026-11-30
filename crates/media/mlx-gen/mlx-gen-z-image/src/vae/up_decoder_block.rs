//! VAE `UpDecoderBlock` — thin borrowed NCHW view over shared [`mlx_gen::codecs::Kl2dStage`].

use mlx_gen::codecs::kl2d::Kl2dStage;

use super::resnet_block::ResnetBlockRef;
use super::up_sampler::UpSamplerRef;

/// Borrowed view over a decoder `Kl2dStage` stored inside `AutoencoderKl2d`.
#[derive(Clone, Copy)]
pub struct UpDecoderBlockRef<'a> {
    inner: &'a Kl2dStage,
}

impl<'a> UpDecoderBlockRef<'a> {
    pub(crate) fn new(inner: &'a Kl2dStage) -> Self {
        Self { inner }
    }

    pub(crate) fn parts(&self) -> (Vec<ResnetBlockRef<'a>>, Option<UpSamplerRef<'a>>) {
        (
            self.inner.resnets.iter().map(ResnetBlockRef::new).collect(),
            self.inner.upsample.as_ref().map(UpSamplerRef),
        )
    }

    pub fn upsamples(&self) -> bool {
        self.inner.upsamples()
    }
}
