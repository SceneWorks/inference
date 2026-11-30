//! VAE ResnetBlock2D — thin NCHW adapter over shared [`mlx_gen::codecs::Kl2dResnet`].

use mlx_rs::Array;

use mlx_gen::codecs::kl2d::{
    nchw_to_nhwc_tensor, nhwc_to_nchw_tensor, Kl2dConfig, Kl2dKeyDialect, Kl2dResnet,
};
#[cfg(test)]
use mlx_gen::codecs::Kl2dHooks;
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Error, Result};

use super::hooks::{resnet_quantum_scratch, ZImageKl2dHooks};

/// Borrowed view over a `Kl2dResnet` owned by `AutoencoderKl2d`.
#[derive(Clone, Copy)]
pub struct ResnetBlockRef<'a> {
    inner: &'a Kl2dResnet,
}

impl<'a> ResnetBlockRef<'a> {
    pub(crate) fn new(inner: &'a Kl2dResnet) -> Self {
        Self { inner }
    }

    pub(crate) fn conv_weights(&self) -> (&'a Array, &'a Array) {
        (self.inner.conv1().0, self.inner.conv2().0)
    }

    pub(crate) fn quantum_scratch(
        &self,
        x_nchw: &Array,
        backend: mlx_gen::ios_quantum::Backend,
    ) -> u64 {
        resnet_quantum_scratch(
            self.inner,
            &crate::quantum::nhwc(x_nchw),
            x_nchw.item_size() as u64,
            backend,
        )
    }
}

pub struct ResnetBlock2D {
    pub(crate) inner: Kl2dResnet,
    is_encoder: bool,
}

impl ResnetBlock2D {
    /// A decoder-side resnet (the decoder's quantum labels).
    pub fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Self::from_weights_labeled(w, prefix, &crate::quantum::DECODE_LABELS)
    }

    /// A resnet whose iOS quanta carry `labels` (the encoder's or the decoder's).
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
            inner: Kl2dResnet::from_weights(w, prefix, &cfg, false)?,
            is_encoder: labels.resnet == crate::quantum::VAE_ENCODE_RESNET,
        })
    }

    #[cfg(test)]
    pub(crate) fn forward_quantum(&self, x_nchw: &Array) -> Result<Array> {
        let hooks = ZImageKl2dHooks::default();
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let out = hooks.run_resnet(self.is_encoder, &self.inner, &x, false, &mut || {
            self.inner.forward(&x, &hooks, false)
        })?;
        nhwc_to_nchw_tensor(&out)
    }

    #[cfg(test)]
    pub(crate) fn quantum_scratch(
        &self,
        x_nchw: &Array,
        backend: mlx_gen::ios_quantum::Backend,
    ) -> u64 {
        ResnetBlockRef::new(&self.inner).quantum_scratch(x_nchw, backend)
    }

    pub fn forward(&self, x_nchw: &Array) -> Result<Array> {
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let out = self.inner.forward(&x, &ZImageKl2dHooks::default(), false)?;
        nhwc_to_nchw_tensor(&out)
    }

    pub fn forward_tiled(
        &self,
        x_nchw: &Array,
        tile_edge: i32,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let out = self.inner.forward_tiled(
            &x,
            tile_edge,
            cancel,
            self.is_encoder,
            &ZImageKl2dHooks::default(),
        )?;
        nhwc_to_nchw_tensor(&out)
    }
}
