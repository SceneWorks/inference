//! VAE encoder `DownSampler` — thin NCHW adapter over shared [`mlx_gen::vae_tiling::downsample_tiled_nhwc`].

use mlx_rs::ops::pad;
use mlx_rs::Array;

use mlx_gen::codecs::kl2d::{nchw_to_nhwc_tensor, nhwc_to_nchw_tensor};
#[cfg(test)]
use mlx_gen::codecs::Kl2dHooks;
use mlx_gen::nn::conv2d;
use mlx_gen::weights::Weights;
use mlx_gen::Result;

#[cfg(test)]
use super::hooks::ZImageKl2dHooks;

/// Borrowed view over an encoder `(weight, bias)` downsampler pair owned by `AutoencoderKl2d`.
#[derive(Clone, Copy)]
pub struct DownSamplerRef<'a>(pub(crate) &'a (Array, Array));

impl<'a> DownSamplerRef<'a> {
    pub(crate) fn weight(&self) -> &'a Array {
        &self.0 .0
    }
}

pub struct DownSampler {
    w: Array,
    b: Array,
}

impl DownSampler {
    pub fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            w: w.require(&format!("{prefix}.conv.weight"))?.clone(),
            b: w.require(&format!("{prefix}.conv.bias"))?.clone(),
        })
    }

    #[cfg(test)]
    pub(crate) fn forward_quantum(&self, x_nchw: &Array) -> Result<Array> {
        let hooks = ZImageKl2dHooks::default();
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let out = hooks.run_downsample(&x, &self.w, &mut || {
            let padded = pad(&x, &[(0, 0), (0, 1), (0, 1), (0, 0)], None, None)?;
            conv2d(&padded, &self.w, Some(&self.b), 2, 0)
        })?;
        nhwc_to_nchw_tensor(&out)
    }

    #[cfg(test)]
    pub(crate) fn forward_tiled(
        &self,
        x_nchw: &Array,
        tile: i32,
        cancel: Option<&mlx_gen::CancelFlag>,
    ) -> Result<Array> {
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let h = ZImageKl2dHooks::default().downsample_tiled(&x, &self.w, &self.b, tile, cancel)?;
        nhwc_to_nchw_tensor(&h)
    }

    #[cfg(test)]
    pub(crate) fn weight(&self) -> &Array {
        &self.w
    }

    pub fn forward(&self, x_nchw: &Array) -> Result<Array> {
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let x = pad(&x, &[(0, 0), (0, 1), (0, 1), (0, 0)], None, None)?;
        let h = conv2d(&x, &self.w, Some(&self.b), 2, 0)?;
        nhwc_to_nchw_tensor(&h)
    }
}
