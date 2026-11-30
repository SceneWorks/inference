//! Mochi AsymmVAE **3-D causal conv** (`MochiCausalConv3d`, diffusers `pad_mode="replicate"`).
//!
//! Delegates temporal history caching (`FrameCache`), causal front-replicate padding, spatial
//! edge-replicate padding, and tap-decomposed 3-D convolution to [`candle_gen::codecs::causal3d_kit`]
//! (`SW-6999`, `COMP-2`).

use candle_gen::candle_core::{Result, Tensor};
use candle_gen::candle_nn::VarBuilder;
pub use candle_gen::codecs::causal3d_kit::FrameCache3d as FrameCache;
use candle_gen::codecs::causal3d_kit::{
    CausalConv3d as KitCausalConv3d, SpatialPadMode3d, TemporalPadMode3d,
};

/// A 3-D causal conv loaded from a `[O, I, kt, kh, kw]` weight (channels + kernel dims ride on the
/// weight, not a config). Temporal stride is always 1; spatial padding is "same" replicate
/// (`(kh−1)/2`); temporal padding is front-only replicate (`kt−1`).
pub struct CausalConv3d {
    inner: KitCausalConv3d,
    h_pad: usize,
    w_pad: usize,
}

impl CausalConv3d {
    /// Load `{name}.weight` (torch `[O, I, kt, kh, kw]`) + `{name}.bias` from `vb`. `name` is the conv
    /// leaf relative to `vb` — `"conv"` for a `CogVideoXCausalConv3d`-wrapped resnet conv
    /// (`…conv1.conv.weight`), `"conv_in"` for the plain decoder input conv.
    pub fn load(vb: &VarBuilder, name: &str) -> Result<Self> {
        let inner = KitCausalConv3d::load_with(vb.clone(), name, (1, 1, 1), None, "mochi conv3d")?;
        let (_out_c, _in_c, _kt, kh, kw) = inner.weight().dims5()?;
        Ok(Self {
            inner,
            h_pad: (kh - 1) / 2,
            w_pad: (kw - 1) / 2,
        })
    }

    /// `x`: `[B, C, T, H, W]` → `[B, O, T, H, W]` (spatial "same" replicate, temporal front-replicate).
    ///
    /// `cache` threads the chunked decode: when its slot for this conv is populated (every chunk after
    /// the first) the previous chunk's real trailing frames stand in for the causal front-pad, which is
    /// what makes chunked == single-shot. `None` (or an empty slot) falls back to the replicate pad.
    pub fn forward(&self, x: &Tensor, cache: Option<&mut FrameCache>) -> Result<Tensor> {
        self.inner.forward_with(
            x,
            TemporalPadMode3d::ReplicateFrontCausal,
            SpatialPadMode3d::EdgeReplicate {
                h_pad: self.h_pad,
                w_pad: self.w_pad,
            },
            cache,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::{DType, Device};
    use candle_gen::codecs::causal3d_kit::edge_pad2d;

    /// Edge padding replicates the border rows/cols (not zeros): a 1×1×2×2 field padded by 1 on H/W
    /// has its corner value repeated into the new corners.
    #[test]
    fn edge_pad_replicates_borders() {
        let dev = Device::Cpu;
        // [B=1, C=1, H=2, W=2] with values [[1,2],[3,4]].
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 1, 2, 2), &dev).unwrap();
        let p = edge_pad2d(&x, 1, 1).unwrap();
        assert_eq!(p.dims(), &[1, 1, 4, 4]);
        let v = p.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // Top-left 3×3 corner replicates value 1; row 0 = [1,1,2,2], last row = [3,3,4,4].
        assert_eq!(&v[0..4], &[1.0, 1.0, 2.0, 2.0]);
        assert_eq!(&v[12..16], &[3.0, 3.0, 4.0, 4.0]);
    }

    /// A `1×1×1` conv (the decoder `conv_in`) is a plain 1×1 conv over each frame with no padding: the
    /// tap loop runs once and shapes pass through (T,H,W unchanged).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn conv_1x1x1_is_shape_preserving() {
        let dev = Device::Cpu;
        // weight [O=2, I=3, 1,1,1], bias [2].
        let w = Tensor::ones((2, 3, 1, 1, 1), DType::F32, &dev).unwrap();
        let b = Tensor::zeros(2, DType::F32, &dev).unwrap();
        let mut map = std::collections::HashMap::new();
        map.insert("c.weight".to_string(), w);
        map.insert("c.bias".to_string(), b);
        let vb = VarBuilder::from_tensors(map, DType::F32, &dev);
        let conv = CausalConv3d::load(&vb, "c").unwrap();
        let x = Tensor::ones((1, 3, 4, 5, 6), DType::F32, &dev).unwrap();
        let y = conv.forward(&x, None).unwrap();
        // [B, O=2, T=4, H=5, W=6]; each output = sum over 3 input channels of 1·1 = 3.
        assert_eq!(y.dims(), &[1, 2, 4, 5, 6]);
        let v = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(v.iter().all(|&x| (x - 3.0).abs() < 1e-5));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED conv3d::tests::conv_1x1x1_is_shape_preserving");
    }
}
