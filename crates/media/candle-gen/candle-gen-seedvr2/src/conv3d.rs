//! Generalized **CausalConv3d** for the SeedVR2 3D causal video VAE.
//!
//! Delegates im2col-budgeted batch/row chunking and tap-decomposed 3-D convolution to
//! [`candle_gen::codecs::causal3d_kit`] (`SW-6999`, `COMP-2`), preserving SeedVR2's exact
//! first-frame-repeat / symmetric zero temporal padding and symmetric spatial padding.

use candle_gen::candle_core::{Result, Tensor};
use candle_gen::codecs::causal3d_kit::{
    CausalConv3d as KitCausalConv3d, SpatialPadMode3d, TemporalPadMode3d, DEFAULT_IM2COL_BUDGET,
};

use crate::weights::ModelWeights;

#[cfg(test)]
fn chunked_conv2d_budgeted(
    x: &Tensor,
    w: &Tensor,
    padding: usize,
    stride: usize,
    budget: usize,
) -> Result<Tensor> {
    candle_gen::codecs::causal3d_kit::chunked_conv2d_budgeted(
        x,
        w,
        padding,
        stride,
        budget,
        "seedvr2 conv3d",
    )
}

pub struct CausalConv3d {
    inner: KitCausalConv3d,
    pt: usize,
    ph: usize,
    use_padding_causal: bool,
}

impl CausalConv3d {
    /// Load `{prefix}.weight` (`[O,I,kT,kH,kW]`) + `{prefix}.bias` (`[O]`). `stride`/`padding` are
    /// `(t,h,w)`; `use_padding_causal` selects the `2·pt` causal-pad rule (else `kt-1`).
    pub fn load(
        w: &impl ModelWeights,
        prefix: &str,
        stride: (usize, usize, usize),
        padding: (usize, usize, usize),
        use_padding_causal: bool,
    ) -> candle_gen::Result<Self> {
        let weight = w.tensor(&format!("{prefix}.weight"))?.clone();
        let bias = w.tensor(&format!("{prefix}.bias"))?;
        debug_assert_eq!(padding.1, padding.2, "seedvr2 conv: ph == pw");
        debug_assert_eq!(stride.1, stride.2, "seedvr2 conv: sh == sw");
        let inner = KitCausalConv3d::from_parts(
            weight,
            Some(bias),
            stride,
            Some(DEFAULT_IM2COL_BUDGET),
            "seedvr2 conv3d",
        )?;
        Ok(Self {
            inner,
            pt: padding.0,
            ph: padding.1,
            use_padding_causal,
        })
    }

    /// `x`: `[B, C, T, H, W]` → `[B, O, T_out, H_out, W_out]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.inner.forward_with(
            x,
            TemporalPadMode3d::SeedVr2 {
                pt: self.pt,
                use_padding_causal: self.use_padding_causal,
            },
            SpatialPadMode3d::ZeroSymmetric { pad: self.ph },
            None,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::{DType, Device};

    fn conv(
        weight: Tensor,
        bias: Tensor,
        st: usize,
        ph: usize,
        pt: usize,
        upc: bool,
    ) -> CausalConv3d {
        let inner = KitCausalConv3d::from_parts(
            weight,
            Some(bias),
            (st, 1, 1),
            Some(DEFAULT_IM2COL_BUDGET),
            "seedvr2 conv3d",
        )
        .unwrap();
        CausalConv3d {
            inner,
            pt,
            ph,
            use_padding_causal: upc,
        }
    }

    /// A 3×3×3 causal conv (stride 1, spatial pad 1) preserves T,H,W (causal repeat = 2 frames).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn k333_preserves_dims() -> Result<()> {
        let dev = Device::Cpu;
        let (o, i) = (4usize, 3usize);
        let c = conv(
            Tensor::randn(0f32, 1.0, (o, i, 3, 3, 3), &dev)?,
            Tensor::zeros(o, DType::F32, &dev)?,
            1,
            1,
            1,
            false,
        );
        let x = Tensor::randn(0f32, 1.0, (1, i, 5, 8, 8), &dev)?;
        let y = c.forward(&x)?;
        assert_eq!(y.dims(), &[1, o, 5, 8, 8]);
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED conv3d::tests::k333_preserves_dims");
        Ok(())
    }

    /// A temporal-stride-2 downsample conv (3×3×3, causal pad 2) halves T (ceil) — the encoder
    /// temporal down block.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn temporal_stride2_halves_t() -> Result<()> {
        let dev = Device::Cpu;
        let (o, i) = (2usize, 2usize);
        // stride (2,1,1), spatial pad 1 here for shape simplicity.
        let c = conv(
            Tensor::randn(0f32, 1.0, (o, i, 3, 3, 3), &dev)?,
            Tensor::zeros(o, DType::F32, &dev)?,
            2,
            1,
            1,
            false,
        );
        let x = Tensor::randn(0f32, 1.0, (1, i, 9, 4, 4), &dev)?;
        let y = c.forward(&x)?; // T_out = (9+2-3)/2 + 1 = 5
        assert_eq!(y.dims(), &[1, o, 5, 4, 4]);
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED conv3d::tests::temporal_stride2_halves_t");
        Ok(())
    }

    /// Brute-force causal conv3d reference (NCTHW, cross-correlation, first-frame causal pad, symmetric
    /// spatial zero-pad, stride). Compares the conv2d-temporal-sum decomposition against it for a
    /// **T>1, distinct-frame** input — the case the image (T=1) path never exercised. Covers temporal
    /// stride 1 (resnet/conv_in convs) AND stride 2 (the encoder temporal downsamplers).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn matches_bruteforce_conv3d_t_gt_1() -> Result<()> {
        for st in [1usize, 2usize] {
            bruteforce_conv3d_case(st)?;
        }
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED conv3d::tests::matches_bruteforce_conv3d_t_gt_1"
        );
        Ok(())
    }

    fn bruteforce_conv3d_case(st: usize) -> Result<()> {
        let dev = Device::Cpu;
        let (o, i, kt, kh, kw) = (3usize, 2usize, 3usize, 3usize, 3usize);
        let (t, h, w) = (18usize, 5usize, 5usize); // T large enough to exercise t_out=16+
        let ph = 1usize;
        let wt = Tensor::randn(0f32, 1.0, (o, i, kt, kh, kw), &dev)?;
        let bias = Tensor::randn(0f32, 1.0, o, &dev)?;
        let x = Tensor::randn(0f32, 1.0, (1, i, t, h, w), &dev)?;
        let c = conv(wt.clone(), bias.clone(), st, ph, 1, false);
        let got = c.forward(&x)?;

        // brute force
        let causal_pad = kt - 1;
        let wv = wt.flatten_all()?.to_vec1::<f32>()?; // [o,i,kt,kh,kw] row-major
        let bv = bias.to_vec1::<f32>()?;
        let xv = x.flatten_all()?.to_vec1::<f32>()?; // [1,i,t,h,w]
        let xat = |ci: usize, ti: usize, hi: i64, wi: i64| -> f32 {
            if hi < 0 || wi < 0 || hi as usize >= h || wi as usize >= w {
                return 0.0;
            }
            // causal pad: padded indices [0..causal_pad) clamp to real frame 0.
            let real_t = ti.saturating_sub(causal_pad);
            xv[((ci * t + real_t) * h + hi as usize) * w + wi as usize]
        };
        let t_out = (t + causal_pad - kt) / st + 1;
        let wat = |oi: usize, ci: usize, a: usize, b2: usize, c2: usize| -> f32 {
            wv[(((oi * i + ci) * kt + a) * kh + b2) * kw + c2]
        };
        let mut exp = vec![0f32; o * t_out * h * w];
        for oi in 0..o {
            for to in 0..t_out {
                for ho in 0..h {
                    for wo in 0..w {
                        let mut acc = bv[oi];
                        for ci in 0..i {
                            for a in 0..kt {
                                for b2 in 0..kh {
                                    for c2 in 0..kw {
                                        let ti = to * st + a;
                                        let hi = (ho + b2) as i64 - ph as i64;
                                        let wi = (wo + c2) as i64 - ph as i64;
                                        acc += xat(ci, ti, hi, wi) * wat(oi, ci, a, b2, c2);
                                    }
                                }
                            }
                        }
                        exp[((oi * t_out + to) * h + ho) * w + wo] = acc;
                    }
                }
            }
        }
        let gv = got.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(gv.len(), exp.len());
        let max_err = gv
            .iter()
            .zip(exp.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max_err < 1e-3,
            "conv3d decomposition wrong at T>1 (st={st}): max_err={max_err}"
        );
        Ok(())
    }

    /// [`row_chunked_conv2d`] (and the budget-driven split in [`chunked_conv2d_budgeted`]) matches a
    /// single `conv2d` to `1e-4` max-abs, for stride 1 and 2, padded and unpadded, across a budget
    /// small enough to force multi-row bands (sc-10083: this is the still-image high-res path where
    /// batch splitting can't help and the unbudgeted conv silently corrupted its output).
    ///
    /// A tolerance, **not** bit-identity (SC-15943): banding the output rows changes the im2col GEMM's
    /// `M`, which lets the BLAS pick a different accumulation order. `candle-gen-wan/src/conv3d.rs`
    /// carries the same correction for the chunker it modelled on this one.
    #[test]
    fn row_chunk_matches_plain_conv2d() -> Result<()> {
        let dev = Device::Cpu;
        let (o, i) = (5usize, 3usize);
        for (kh, kw, padding, stride) in
            [(3usize, 3usize, 1usize, 1usize), (3, 3, 1, 2), (1, 1, 0, 1)]
        {
            let w = Tensor::randn(0f32, 1.0, (o, i, kh, kw), &dev)?;
            // (N,C,H,W) — a couple of batch items + a tall-enough H to split into several row bands.
            let x = Tensor::randn(0f32, 1.0, (2usize, i, 17, 13), &dev)?;
            let reference = x.conv2d(&w, padding, stride, 1, 1)?;
            // A tiny budget forces both the `cols_per_frame > budget` row fallback and multi-row bands.
            let got = chunked_conv2d_budgeted(&x, &w, padding, stride, 64)?;
            assert_eq!(got.dims(), reference.dims());
            let gv = got.flatten_all()?.to_vec1::<f32>()?;
            let rv = reference.flatten_all()?.to_vec1::<f32>()?;
            let max_err = gv
                .iter()
                .zip(rv.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(
                max_err < 1e-4,
                "row-chunked conv2d diverged (kh={kh},kw={kw},pad={padding},stride={stride}): {max_err}"
            );
        }
        Ok(())
    }

    /// A 1×1×1 conv is pointwise and preserves all dims (the resnet shortcut / upscale conv).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn k111_pointwise() -> Result<()> {
        let dev = Device::Cpu;
        let (o, i) = (5usize, 3usize);
        let c = conv(
            Tensor::randn(0f32, 1.0, (o, i, 1, 1, 1), &dev)?,
            Tensor::zeros(o, DType::F32, &dev)?,
            1,
            0,
            0,
            false,
        );
        let x = Tensor::randn(0f32, 1.0, (1, i, 6, 3, 3), &dev)?;
        let y = c.forward(&x)?;
        assert_eq!(y.dims(), &[1, o, 6, 3, 3]);
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED conv3d::tests::k111_pointwise");
        Ok(())
    }
}
