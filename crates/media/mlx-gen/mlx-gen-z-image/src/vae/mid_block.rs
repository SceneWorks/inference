//! VAE `UNetMidBlock` — thin borrowed NCHW view over shared [`mlx_gen::codecs::Kl2dMid`].

use mlx_gen::codecs::kl2d::Kl2dMid;

use super::attention::VaeAttentionRef;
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
