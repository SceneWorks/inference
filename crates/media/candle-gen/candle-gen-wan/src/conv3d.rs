//! **Causal 3-D convolution** for the Wan temporal VAE — delegated to the shared Candle codec
//! [`candle_gen::codecs::wan_causal3d::blocks`].

pub use candle_gen::codecs::wan_causal3d::blocks::{
    chunked_conv2d, chunked_conv2d_budgeted, set_mutate_pad_side_for_test, CausalConv3d,
    CausalCtx as Ctx, WAN_IM2COL_BUDGET as IM2COL_BUDGET,
};

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use candle_gen::candle_core::{DType, Device, Result, Tensor};

    /// The streaming `feat_cache` path (one frame at a time) must be bit-equivalent to the single
    /// pass over the whole clip — the causal-conv identity sc-5176 relies on for VAE-decode parity.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn streaming_matches_single_pass() -> Result<()> {
        let dev = Device::Cpu;
        let (o, i, kd) = (5usize, 3usize, 3usize);
        let conv = CausalConv3d::from_tensors(
            Tensor::randn(0f32, 1.0, (o, i, kd, 3, 3), &dev)?,
            Tensor::randn(0f32, 1.0, o, &dev)?.reshape((1, o, 1, 1, 1))?,
            kd,
            1,
        );
        let t = 7usize;
        let x = Tensor::randn(0f32, 1.0, (1, i, t, 4, 4), &dev)?;

        let full = conv.forward(&x, &Ctx::single_pass())?;

        conv.reset_cache();
        let mut chunks = Vec::with_capacity(t);
        for f in 0..t {
            let xf = x.narrow(2, f, 1)?.contiguous()?;
            chunks.push(conv.forward(&xf, &Ctx::streaming(f == 0))?);
        }
        let streamed = Tensor::cat(&chunks.iter().collect::<Vec<_>>(), 2)?;

        assert_eq!(full.dims(), streamed.dims());
        let max_diff = (full - streamed)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_dtype(DType::F32)?
            .to_scalar::<f32>()?;
        assert!(
            max_diff < 1e-5,
            "streaming vs single-pass max abs diff = {max_diff}"
        );
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED conv3d::tests::streaming_matches_single_pass");
        Ok(())
    }

    /// The im2col chunker ([`chunked_conv2d_budgeted`]) matches a plain `conv2d` to `1e-4` max-abs.
    #[test]
    fn chunked_conv2d_matches_plain_conv2d() -> Result<()> {
        let dev = Device::Cpu;
        let (o, i) = (5usize, 3usize);
        for (kh, kw, padding, stride) in
            [(3usize, 3usize, 1usize, 1usize), (3, 3, 0, 2), (1, 1, 0, 1)]
        {
            let w = Tensor::randn(0f32, 1.0, (o, i, kh, kw), &dev)?;
            let x = Tensor::randn(0f32, 1.0, (4usize, i, 17, 13), &dev)?;
            let reference = x.conv2d(&w, padding, stride, 1, 1)?;
            for budget in [64usize, 1000, usize::MAX] {
                let got = chunked_conv2d_budgeted(&x, &w, padding, stride, budget)?;
                assert_eq!(
                    got.dims(),
                    reference.dims(),
                    "shape (kh={kh},stride={stride},budget={budget})"
                );
                let gv = got.flatten_all()?.to_vec1::<f32>()?;
                let rv = reference.flatten_all()?.to_vec1::<f32>()?;
                let max_err = gv
                    .iter()
                    .zip(&rv)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max);
                assert!(
                    max_err < 1e-4,
                    "chunked conv2d diverged (kh={kh},kw={kw},pad={padding},stride={stride},budget={budget}): {max_err}"
                );
            }
        }
        Ok(())
    }

    /// sc-12818: the A14B loads its z16 VAE at **bf16** (the decode-floor win).
    #[test]
    fn causal_conv3d_loads_weights_at_varbuilder_dtype() -> Result<()> {
        let dev = Device::Cpu;
        for dt in [DType::F32, DType::BF16] {
            let tensors = HashMap::from([
                (
                    "conv.weight".to_owned(),
                    Tensor::zeros((5, 3, 3, 3, 3), dt, &dev)?,
                ),
                ("conv.bias".to_owned(), Tensor::zeros(5, dt, &dev)?),
            ]);
            let vb = candle_gen::candle_nn::VarBuilder::from_tensors(tensors, dt, &dev);
            let conv = CausalConv3d::load(3, 5, (3, 3, 3), true, vb.pp("conv"))?;
            assert_eq!(
                conv.weight().dtype(),
                dt,
                "CausalConv3d weight must load at the VarBuilder dtype ({dt:?})"
            );
            assert_eq!(
                conv.bias().dtype(),
                dt,
                "bias must load at the VarBuilder dtype"
            );
        }
        Ok(())
    }

    /// At or below [`IM2COL_BUDGET`] `chunked_conv2d` must run a *single un-chunked* `conv2d`.
    #[test]
    fn chunked_conv2d_below_budget_is_single_pass() -> Result<()> {
        let dev = Device::Cpu;
        let w = Tensor::randn(0f32, 1.0, (4usize, 3usize, 3, 3), &dev)?;
        let x = Tensor::randn(0f32, 1.0, (2usize, 3usize, 8, 8), &dev)?;
        let reference = x.conv2d(&w, 1, 1, 1, 1)?;
        let got = chunked_conv2d(&x, &w, 1, 1)?;
        assert_eq!(got.dims(), reference.dims());
        let gv = got.flatten_all()?.to_vec1::<f32>()?;
        let rv = reference.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(
            gv, rv,
            "at/below budget the chunker must equal a plain conv2d exactly"
        );
        Ok(())
    }
}
