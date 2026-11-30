//! VAE `UpDecoderBlock` — thin NCHW adapter over shared [`mlx_gen::codecs::Kl2dStage`].

use mlx_rs::Array;

use mlx_gen::codecs::kl2d::{
    nchw_to_nhwc_tensor, nhwc_to_nchw_tensor, Kl2dConfig, Kl2dKeyDialect, Kl2dStage,
};
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Result};

use super::hooks::ZImageKl2dHooks;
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

pub struct UpDecoderBlock {
    inner: Kl2dStage,
}

impl UpDecoderBlock {
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        num_layers: usize,
        add_upsample: bool,
    ) -> Result<Self> {
        let cfg = Kl2dConfig::z_image().with_key_dialect(Kl2dKeyDialect::DiffusersPreTransposed {
            decoder_prefix: String::new(),
            encoder_prefix: String::new(),
        });
        Ok(Self {
            inner: Kl2dStage::from_weights(w, prefix, num_layers, false, add_upsample, &cfg)?,
        })
    }

    pub fn forward(&self, x_nchw: &Array) -> Result<Array> {
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let h = self
            .inner
            .forward_up(&x, false, &ZImageKl2dHooks::default())?;
        nhwc_to_nchw_tensor(&h)
    }

    pub fn forward_tiled(
        &self,
        x_nchw: &Array,
        tile_edge: i32,
        upsampled_tile_edge: i32,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let h = self.inner.forward_up_tiled(
            &x,
            tile_edge,
            upsampled_tile_edge,
            false,
            cancel,
            &ZImageKl2dHooks::default(),
        )?;
        nhwc_to_nchw_tensor(&h)
    }

    pub fn upsamples(&self) -> bool {
        self.inner.upsamples()
    }
}
