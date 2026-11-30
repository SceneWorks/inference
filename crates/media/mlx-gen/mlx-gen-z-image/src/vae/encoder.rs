//! VAE encoder assembly — thin NCHW adapter over shared [`mlx_gen::codecs::Kl2dEncoder`].

use mlx_rs::Array;

use mlx_gen::codecs::kl2d::{
    nchw_to_nhwc_tensor, nhwc_to_nchw_tensor, AutoencoderKl2d, Kl2dConfig, Kl2dEncoder,
    Kl2dKeyDialect,
};
use mlx_gen::codecs::Kl2dHooks;
#[cfg(test)]
use mlx_gen::nn::conv2d;
use mlx_gen::weights::Weights;
use mlx_gen::Result;

use super::conv_layers::ConvLayerRef;
use super::down_encoder_block::DownEncoderBlockRef;
use super::hooks::ZImageKl2dHooks;
use super::mid_block::UNetMidBlockRef;

/// Per-down-block `(num_resnet_layers, add_downsample)`.
#[derive(Debug, Clone)]
pub struct VaeEncoderConfig {
    pub down_blocks: Vec<(usize, bool)>,
}

impl VaeEncoderConfig {
    /// The production Z-Image VAE encoder: 4 down-blocks of 2 resnets, downsampling on the first 3.
    pub fn default_z_image() -> Self {
        Self {
            down_blocks: vec![(2, true), (2, true), (2, true), (2, false)],
        }
    }
}

/// Borrowed view over the encoder inside `Vae`'s shared `AutoencoderKl2d`.
#[derive(Clone, Copy)]
pub struct EncoderRef<'a>(pub(crate) &'a Kl2dEncoder);

impl<'a> EncoderRef<'a> {
    #[cfg(test)]
    pub(crate) fn conv_weight(&self, first: bool) -> &'a Array {
        if first {
            &self.0.conv_in.0
        } else {
            &self.0.conv_out.0
        }
    }

    pub(crate) fn parts(
        &self,
    ) -> (
        ConvLayerRef<'a>,
        Vec<DownEncoderBlockRef<'a>>,
        UNetMidBlockRef<'a>,
        ConvLayerRef<'a>,
    ) {
        (
            ConvLayerRef(&self.0.conv_in),
            self.0
                .down_blocks
                .iter()
                .map(DownEncoderBlockRef::new)
                .collect(),
            UNetMidBlockRef::new(&self.0.mid),
            ConvLayerRef(&self.0.conv_out),
        )
    }

    #[cfg(test)]
    pub(crate) fn conv_in_quantum(&self, image_nchw: &Array) -> Result<Array> {
        let hooks = ZImageKl2dHooks::default();
        let x = nchw_to_nhwc_tensor(image_nchw)?;
        let out = hooks.run_encode_in(&x, &self.0.conv_in.0, &mut || {
            conv2d(&x, &self.0.conv_in.0, Some(&self.0.conv_in.1), 1, 1)
        })?;
        nhwc_to_nchw_tensor(&out)
    }

    #[cfg(test)]
    pub(crate) fn head(
        &self,
        h_nchw: &Array,
        then_bytes: u64,
        then: impl FnOnce(Array) -> Result<Array>,
    ) -> Result<Array> {
        let hooks = ZImageKl2dHooks {
            encode_latent_mean_bytes: then_bytes,
        };
        let body = nchw_to_nhwc_tensor(h_nchw)?;
        let mut then_opt = Some(then);
        hooks.run_encode_out(&body, &self.0.conv_out.0, &mut || {
            let out = self.0.forward_out(&body, &hooks)?;
            let out_nchw = nhwc_to_nchw_tensor(&out)?;
            let f = then_opt
                .take()
                .expect("run_encode_out closure invoked more than once");
            f(out_nchw)
        })
    }

    pub fn forward(&self, image: &Array) -> Result<Array> {
        self.forward_then(image, 0, Ok)
    }

    pub(crate) fn forward_then(
        &self,
        image_nchw: &Array,
        then_bytes: u64,
        then: impl FnOnce(Array) -> Result<Array>,
    ) -> Result<Array> {
        let hooks = ZImageKl2dHooks {
            encode_latent_mean_bytes: then_bytes,
        };
        let x = nchw_to_nhwc_tensor(image_nchw)?;
        let body = self.0.forward_body(&x, false, &hooks)?;
        let mut then_opt = Some(then);
        hooks.run_encode_out(&body, &self.0.conv_out.0, &mut || {
            let out = self.0.forward_out(&body, &hooks)?;
            let f = then_opt
                .take()
                .expect("run_encode_out closure invoked more than once");
            f(nhwc_to_nchw_tensor(&out)?)
        })
    }
}

pub struct Encoder {
    inner: Kl2dEncoder,
}

impl Encoder {
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &VaeEncoderConfig) -> Result<Self> {
        let kl_cfg = Kl2dConfig::z_image()
            .with_key_dialect(Kl2dKeyDialect::DiffusersPreTransposed {
                decoder_prefix: String::new(),
                encoder_prefix: prefix.to_string(),
            })
            .with_down_blocks(cfg.down_blocks.clone())
            .with_load_decoder(false)
            .with_load_encoder(true);
        Ok(Self {
            inner: AutoencoderKl2d::load_encoder_only(w, &kl_cfg)?,
        })
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.inner.quantize(bits)
    }

    pub fn forward(&self, image: &Array) -> Result<Array> {
        EncoderRef(&self.inner).forward(image)
    }
}
