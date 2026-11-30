//! **Causal / non-causal 3-D convolution** for the LTX-2.3 temporal VAE — candle ships no `conv3d`,
//! and because video has `T > 1` a `kt×kh×kw` kernel does not reduce to one conv2d. It is decomposed
//! into `kt` conv2d "taps": the temporal axis is padded (see below), then the output is
//! `Σ_{kd} conv2d(x_pad[:, :, kd : kd+T], W[:, :, kd])`.
//!
//! LTX padding differs from Wan's causal-zero pad: time is padded by **frame replication** (the
//! reference `CausalConv3d`), spatial by symmetric **zeros** `(k-1)/2`. `causal=true` replicates the
//! first frame `kt-1` times at the front (encoder); `causal=false` replicates the first frame
//! `(kt-1)/2` at the front *and* the last frame `(kt-1)/2` at the back (the decoder path, which is
//! all T2V needs). Weight is the checkpoint-native PyTorch layout `[O, I, kt, kh, kw]`.

use candle_gen::candle_core::{Result, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::codecs::causal3d_kit::{
    self, CausalConv3d as KitCausalConv3d, SpatialPadMode3d, TemporalPadMode3d,
    ZeroPaddedConv3d as KitZeroPaddedConv3d, DEFAULT_IM2COL_BUDGET,
};
use candle_gen::fused_path::Attempt;
use candle_gen::vae_norm_silu_pad::VaeNorm;

use crate::quant::guard_no_scales;

const IM2COL_BUDGET: usize = DEFAULT_IM2COL_BUDGET;

/// `x.conv2d`, split across batch and then output rows so no im2col buffer can enter candle's u32
/// overflow band. The row path explicitly pads first, preserving ordinary symmetric-padding math.
pub(crate) fn chunked_conv2d(x: &Tensor, w: &Tensor, padding: usize) -> Result<Tensor> {
    causal3d_kit::chunked_conv2d(x, w, padding)
}

/// Ordinary same-padded 3-D convolution. Unlike the VAE's `CausalConv3d`, the
/// latent upscaler was trained with zero padding on both temporal edges.
pub(crate) struct ZeroPaddedConv3d(KitZeroPaddedConv3d);

impl ZeroPaddedConv3d {
    pub(crate) fn load(vb: VarBuilder, prefix: &str) -> Result<Self> {
        let weight = guard_no_scales(&vb, prefix, vb.dtype())?.contiguous()?;
        let bias = vb.get_unchecked(&format!("{prefix}.bias"))?;
        Self::from_parts(weight, bias)
    }

    /// Build from tensors already pulled out of a checkpoint, for callers that had to inspect the
    /// weight's shape before deciding which module to construct (the latent upsampler's resampler
    /// branch) and must not pay a second materialization to do it.
    pub(crate) fn from_parts(weight: Tensor, bias: Tensor) -> Result<Self> {
        Ok(Self(KitZeroPaddedConv3d::from_parts(weight, bias)?))
    }

    /// The checkpoint-native `[O, I, kt, kh, kw]` weight shape, for callers that must cross-check a
    /// declared channel count against the tensor that actually loaded.
    pub(crate) fn weight_dims(&self) -> &[usize] {
        self.0.weight_dims()
    }

    /// `[B,C,T,H,W]` -> `[B,O,T,H,W]`, using symmetric zero padding in every
    /// dimension (the upscaler checkpoint's native convention).
    pub(crate) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.0.forward(x)
    }
}

/// A 3-D conv loaded from a `[O, I, kt, kh, kw]` weight. Temporal stride is always 1 in the LTX VAE;
/// spatial padding is "same" (`(kh-1)/2`); temporal padding is frame-replication (causal toggle).
pub struct CausalConv3d {
    inner: KitCausalConv3d,
    spatial_pad: usize,
}

impl CausalConv3d {
    /// Load `{prefix}.weight` + `{prefix}.bias`, inferring channels + kernel dims from the weight
    /// shape `[O, I, kt, kh, kw]` (channels ride on the weights, not the config).
    pub fn load(vb: VarBuilder, prefix: &str) -> Result<Self> {
        // The 3-D conv weight is NEVER MLX-affine-packed (no `.scales`); guard so a tier that ever packs
        // it errors loudly instead of loading u32 codes as garbage (sc-9417). `dtype()` preserves the
        // vb's load dtype (VAE runs f32).
        let w = guard_no_scales(&vb, prefix, vb.dtype())?.contiguous()?;
        let b = vb.get_unchecked(&format!("{prefix}.bias"))?;
        Self::from_parts(w, b)
    }

    fn from_parts(weight: Tensor, bias: Tensor) -> Result<Self> {
        let (_, _, _, kh, _) = weight.dims5()?;
        let inner = KitCausalConv3d::from_parts(
            weight,
            Some(bias),
            (1, 1, 1),
            Some(IM2COL_BUDGET),
            "ltx conv3d",
        )?;
        Ok(Self {
            inner,
            spatial_pad: (kh - 1) / 2,
        })
    }

    pub(crate) fn channels(&self) -> Result<(usize, usize)> {
        self.inner.channels()
    }

    /// `x`: `[B, C, T, H, W]` → `[B, O, T, H, W]` (spatial "same", temporal frame-replicate).
    pub fn forward(&self, x: &Tensor, causal: bool) -> Result<Tensor> {
        self.inner.forward_with(
            x,
            TemporalPadMode3d::ReplicateCausalToggle { causal },
            SpatialPadMode3d::ZeroSymmetric {
                pad: self.spatial_pad,
            },
            None,
        )
    }

    /// `forward(&silu(pixel_norm(x)), causal)` with the norm, SiLU and frame-replication pad fused
    /// into one kernel (SW-6133).
    pub(crate) fn forward_norm_silu(
        &self,
        x: &Tensor,
        norm: &VaeNorm<'_>,
        causal: bool,
    ) -> Result<Attempt<Tensor>> {
        self.inner.forward_norm_silu_ltx(x, norm, causal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::Device;

    #[test]
    fn im2col_chunking_matches_plain_conv2d() -> Result<()> {
        let dev = Device::Cpu;
        let x = Tensor::randn(0f32, 1f32, (3, 4, 17, 13), &dev)?;
        let w = Tensor::randn(0f32, 1f32, (5, 4, 3, 3), &dev)?;
        let want = x.conv2d(&w, 1, 1, 1, 1)?;
        // Forces both the single-frame row fallback and several output-row bands.
        let got = causal3d_kit::chunked_conv2d_budgeted(&x, &w, 1, 1, 512, "ltx conv3d")?;
        assert_eq!(got.dims(), want.dims());
        let got = got.flatten_all()?.to_vec1::<f32>()?;
        let want = want.flatten_all()?.to_vec1::<f32>()?;
        let max_error = got
            .iter()
            .zip(want.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(max_error < 1e-4, "chunked conv diverged: {max_error}");
        Ok(())
    }

    #[test]
    fn im2col_size_overflow_is_catchable() {
        let error =
            causal3d_kit::checked_product(&[usize::MAX, 2], "ltx conv3d", "im2col").unwrap_err();
        assert!(error.to_string().contains("overflows usize"));
    }

    #[test]
    fn training_resolution_first_conv_stays_below_u32() {
        // A 1024px training frame is patchified to 256px with 48 channels before conv_in.
        let elements = causal3d_kit::checked_product(
            &[256, 256, 48, 3, 3],
            "ltx conv3d",
            "1024px encoder conv",
        )
        .unwrap();
        assert!(elements < u32::MAX as usize);
        assert!(IM2COL_BUDGET < u32::MAX as usize);
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn upsampler_zero_temporal_padding_is_not_vae_edge_replication() -> Result<()> {
        let d = Device::Cpu;
        let weight = Tensor::ones((1, 1, 3, 1, 1), candle_gen::candle_core::DType::F32, &d)?;
        let bias = Tensor::zeros(1, candle_gen::candle_core::DType::F32, &d)?;
        let causal = CausalConv3d::from_parts(weight.clone(), bias.clone())?;
        let zero = ZeroPaddedConv3d::from_parts(weight, bias)?;
        let x = Tensor::from_vec(vec![1f32, 2.], (1, 1, 2, 1, 1), &d)?;
        assert_eq!(
            zero.forward(&x)?.flatten_all()?.to_vec1::<f32>()?,
            vec![3., 3.]
        );
        assert_eq!(
            causal.forward(&x, false)?.flatten_all()?.to_vec1::<f32>()?,
            vec![4., 5.]
        );
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED conv3d::tests::upsampler_zero_temporal_padding_is_not_vae_edge_replication");
        Ok(())
    }
}
