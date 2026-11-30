//! VAE UpSampler — thin NCHW adapter over shared [`mlx_gen::codecs::upsample_tiled_nhwc`].

use mlx_rs::Array;

use mlx_gen::codecs::kl2d::{nchw_to_nhwc_tensor, nhwc_to_nchw_tensor};
use mlx_gen::codecs::upsample_tiled_nhwc;
#[cfg(test)]
use mlx_gen::codecs::Kl2dHooks;
use mlx_gen::nn::{conv2d, upsample_nearest};
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Result};

use super::hooks::ZImageKl2dHooks;

/// Borrowed view over an `(weight, bias)` upsampler pair owned by `AutoencoderKl2d`.
#[derive(Clone, Copy)]
pub struct UpSamplerRef<'a>(pub(crate) &'a (Array, Array));

impl<'a> UpSamplerRef<'a> {
    pub(crate) fn weight(&self) -> &'a Array {
        &self.0 .0
    }
}

pub struct UpSampler {
    conv_w: Array,
    conv_b: Array,
}

impl UpSampler {
    pub fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            conv_w: w.require(&format!("{prefix}.conv.weight"))?.clone(),
            conv_b: w.require(&format!("{prefix}.conv.bias"))?.clone(),
        })
    }

    #[cfg(test)]
    pub(crate) fn forward_quantum(&self, x_nchw: &Array) -> Result<Array> {
        let hooks = ZImageKl2dHooks::default();
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let out = hooks.run_upsample(&x, &self.conv_w, &mut || {
            conv2d(
                &upsample_nearest(&x, 2)?,
                &self.conv_w,
                Some(&self.conv_b),
                1,
                1,
            )
        })?;
        nhwc_to_nchw_tensor(&out)
    }

    #[cfg(test)]
    pub(crate) fn weight(&self) -> &Array {
        &self.conv_w
    }

    pub fn forward(&self, x_nchw: &Array) -> Result<Array> {
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let up = upsample_nearest(&x, 2)?;
        let h = conv2d(&up, &self.conv_w, Some(&self.conv_b), 1, 1)?;
        nhwc_to_nchw_tensor(&h)
    }

    pub fn forward_tiled(
        &self,
        x_nchw: &Array,
        tile_edge: i32,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let h = upsample_tiled_nhwc(
            &x,
            &self.conv_w,
            &self.conv_b,
            tile_edge,
            false,
            cancel,
            &ZImageKl2dHooks::default(),
        )?;
        nhwc_to_nchw_tensor(&h)
    }
}
