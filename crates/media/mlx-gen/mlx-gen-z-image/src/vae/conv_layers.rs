//! Thin VAE conv wrappers delegating tiled stages to shared [`mlx_gen::codecs::kl2d`].

use mlx_rs::Array;

#[cfg(test)]
use mlx_gen::codecs::kl2d::conv_3x3_tiled_nhwc;
use mlx_gen::codecs::kl2d::{
    nchw_to_nhwc_tensor, nhwc_to_nchw_tensor, norm_silu_conv_3x3_tiled_nhwc,
};
use mlx_gen::nn::{conv2d, group_norm};
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Error, Result};

use super::hooks::ZImageKl2dHooks;

const GN_GROUPS: i32 = 32;
const GN_EPS: f32 = 1e-6;

/// Borrowed view over an encoder/decoder `(weight, bias)` pair stored inside `AutoencoderKl2d`.
#[derive(Clone, Copy)]
pub struct ConvLayerRef<'a>(pub(crate) &'a (Array, Array));

impl<'a> ConvLayerRef<'a> {
    pub(crate) fn weight(&self) -> &'a Array {
        &self.0 .0
    }
}

/// A 3×3 stride-1 pad-1 conv (`conv_in` / `conv_out`). NCHW I/O.
pub struct ConvLayer {
    w: Array,
    b: Array,
}

impl ConvLayer {
    pub fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            w: w.require(&format!("{prefix}.conv.weight"))?.clone(),
            b: w.require(&format!("{prefix}.conv.bias"))?.clone(),
        })
    }

    #[cfg(test)]
    pub(crate) fn weight(&self) -> &Array {
        &self.w
    }

    pub fn forward(&self, x_nchw: &Array) -> Result<Array> {
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let h = conv2d(&x, &self.w, Some(&self.b), 1, 1)?;
        nhwc_to_nchw_tensor(&h)
    }

    #[cfg(test)]
    pub(crate) fn forward_tiled(
        &self,
        x_nchw: &Array,
        tile_edge: i32,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let h = conv_3x3_tiled_nhwc(
            &x,
            &self.w,
            &self.b,
            tile_edge,
            true,
            cancel,
            &ZImageKl2dHooks::default(),
        )?;
        nhwc_to_nchw_tensor(&h)
    }

    pub fn forward_tiled_after_norm(
        &self,
        x_nchw: &Array,
        norm: &ConvNormOut,
        tile_edge: i32,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let h = norm_silu_conv_3x3_tiled_nhwc(
            &x,
            &norm.weight,
            &norm.bias,
            &self.w,
            &self.b,
            GN_GROUPS,
            GN_EPS,
            tile_edge,
            false,
            cancel,
            &ZImageKl2dHooks::default(),
        )?;
        nhwc_to_nchw_tensor(&h)
    }
}

/// Final GroupNorm before the output conv. NCHW I/O.
pub struct ConvNormOut {
    weight: Array,
    bias: Array,
}

impl ConvNormOut {
    pub fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            weight: w.require(&format!("{prefix}.norm.weight"))?.clone(),
            bias: w.require(&format!("{prefix}.norm.bias"))?.clone(),
        })
    }

    pub fn forward(&self, x_nchw: &Array) -> Result<Array> {
        let x = nchw_to_nhwc_tensor(x_nchw)?;
        let h = group_norm(&x, &self.weight, &self.bias, GN_GROUPS, GN_EPS)?;
        nhwc_to_nchw_tensor(&h)
    }
}
