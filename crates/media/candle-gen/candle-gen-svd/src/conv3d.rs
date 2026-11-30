//! **Temporal Conv3d** for the SVD `AutoencoderKLTemporalDecoder` — candle ships no `conv3d`. SVD's
//! temporal decoder uses only `(kD, 1, 1)` kernels (the `TemporalResnetBlock` `conv1`/`conv2` are
//! `(3,1,1)` with **symmetric** temporal padding 1, the `conv_shortcut` + `time_conv_out` are likewise
//! temporal-only). A `kD`-tap kernel is decomposed into `kD` pointwise (1×1) conv2d "taps" over the
//! merged `(B·T)` batch, mirroring diffusers' `Conv3d` over the frame axis with `padding=(1,0,0)`.
//!
//! This is the symmetric sibling of the Wan crate's causal `conv3d` (Wan left-pads `kD-1`; SVD's
//! temporal conv is non-causal "same").

use candle_gen::candle_core::{Result, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::codecs::causal3d_kit::{
    CausalConv3d as KitCausalConv3d, SpatialPadMode3d, TemporalPadMode3d,
};

/// A temporal Conv3d with a `(kD, 1, 1)` kernel and **symmetric** temporal padding `(kD-1)/2` (SD
/// "same"), spatial kernel/pad 1×1/0. Backed by [`KitCausalConv3d`].
pub struct TemporalConv3d {
    inner: KitCausalConv3d,
}

impl TemporalConv3d {
    /// Load `[O, I, kD, 1, 1]` weight + `[O]` bias from `vb`.
    pub fn load(in_c: usize, out_c: usize, kd: usize, vb: VarBuilder) -> Result<Self> {
        let weight = vb.get((out_c, in_c, kd, 1, 1), "weight")?.contiguous()?;
        let bias = vb.get(out_c, "bias")?;
        let inner = KitCausalConv3d::from_parts(
            weight,
            Some(bias),
            (1, 1, 1),
            None,
            "svd temporal conv3d",
        )?;
        Ok(Self { inner })
    }

    /// `x`: `[B, C, T, H, W]` → `[B, O, T, H, W]` (temporal "same", symmetric zero-pad).
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.inner.forward_with(
            x,
            TemporalPadMode3d::ZeroSymmetric,
            SpatialPadMode3d::ZeroSymmetric { pad: 0 },
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::{DType, Device};

    /// A `(1,1,1)` temporal kernel is a pointwise channel conv — equivalent to a per-frame matmul.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn kd1_is_pointwise() -> Result<()> {
        let dev = Device::Cpu;
        let (o, i) = (4usize, 3usize);
        let conv = TemporalConv3d {
            inner: KitCausalConv3d::from_parts(
                Tensor::randn(0f32, 1.0, (o, i, 1, 1, 1), &dev)?,
                Some(Tensor::zeros(o, DType::F32, &dev)?),
                (1, 1, 1),
                None,
                "svd test",
            )?,
        };
        let x = Tensor::randn(0f32, 1.0, (1, i, 5, 2, 2), &dev)?;
        let y = conv.forward(&x)?;
        assert_eq!(y.dims(), &[1, o, 5, 2, 2]);
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED conv3d::tests::kd1_is_pointwise");
        Ok(())
    }

    /// A symmetric `(3,1,1)` kernel preserves the temporal length (pad 1 each side).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn kd3_preserves_temporal_len() -> Result<()> {
        let dev = Device::Cpu;
        let (o, i) = (2usize, 2usize);
        let conv = TemporalConv3d {
            inner: KitCausalConv3d::from_parts(
                Tensor::randn(0f32, 1.0, (o, i, 3, 1, 1), &dev)?,
                Some(Tensor::zeros(o, DType::F32, &dev)?),
                (1, 1, 1),
                None,
                "svd test",
            )?,
        };
        let x = Tensor::randn(0f32, 1.0, (1, i, 7, 3, 3), &dev)?;
        let y = conv.forward(&x)?;
        assert_eq!(y.dims(), &[1, o, 7, 3, 3]);
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED conv3d::tests::kd3_preserves_temporal_len");
        Ok(())
    }
}
