//! Glimmer text RMS: normalize and weight in FP32, narrow the result once.
//! A unit weight makes the same operation scale-free for embedding and Q/K.
use super::{DType, Device, Result, Tensor};
#[cfg(feature = "model-inference-proof")]
use core_llm::math_record::{note, NORM};

#[cfg(all(test, feature = "model-inference-proof", feature = "cuda"))]
pub(super) mod diagnostic;

/// A local shard shares the embedding unit. A remote shard needs only a
/// head-sized unit, without copying the backing storage of a narrow view.
pub(super) fn head_unit(unit: &Tensor, head_dim: usize, device: &Device) -> Result<Tensor> {
    if unit.device().same_device(device) {
        Ok(unit.narrow(0, 0, head_dim)?)
    } else {
        Ok(Tensor::ones(head_dim, DType::F32, device)?)
    }
}

pub(super) fn apply(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    if x.device().is_cuda() && !candle_layers::op_mode::any_composable(&[x, weight]) {
        let width = x.dims().last().copied().unwrap_or(0);
        if candle_quant_kernels::glimmer_rms::supports(width, x.dtype()) {
            #[cfg(feature = "model-inference-proof")]
            note(NORM, Some("candle_quant_kernels::glimmer_rms"), DType::F32);
            return Ok(candle_quant_kernels::glimmer_rms::normalize(
                x,
                &weight.to_dtype(DType::F32)?,
                eps,
            )?);
        }
        // Tiny/nonvector fixtures retain the generic FP32 normalization.
        #[cfg(feature = "model-inference-proof")]
        note(NORM, Some("candle_nn::ops::rms_norm"), DType::F32);
        return Ok(candle_layers::norm::rms_norm_f32(x, weight, eps)?);
    }

    // Training needs a differentiable reciprocal square root. Powf has a
    // backward rule. Its reduction and rounding can differ from CUDA rsqrtf.
    let xf = x.to_dtype(DType::F32)?;
    let mean = xf.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let denom = (mean + eps)?;
    #[cfg(feature = "model-inference-proof")]
    note(NORM, None, denom.dtype());
    #[cfg(all(test, feature = "model-inference-proof", feature = "cuda"))]
    if let Some(out) = diagnostic::apply(x, weight, &xf, &denom, eps)? {
        return Ok(out);
    }
    let normalized = xf.broadcast_mul(&denom.powf(-0.5)?)?;
    Ok(normalized
        .broadcast_mul(&weight.to_dtype(DType::F32)?)?
        .to_dtype(x.dtype())?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Var;

    #[test]
    fn glimmer_rms_head_unit_matches_execution_device() -> Result<()> {
        let unit = Tensor::ones(6656, DType::F32, &Device::Cpu)?;
        let head = head_unit(&unit, 128, &Device::Cpu)?;
        assert!(head.device().same_device(unit.device()));
        assert_eq!(head.dtype(), DType::F32);
        assert_eq!(head.to_vec1::<f32>()?, vec![1.; 128]);
        assert_eq!(unit.dims(), &[6656]);
        Ok(())
    }

    #[test]
    fn glimmer_rms_multiplies_before_narrowing() -> Result<()> {
        let x = Tensor::new(&[[21f32, 3.]], &Device::Cpu)?.to_dtype(DType::BF16)?;
        let weight = Tensor::new(&[1.5234375f32, 1.], &Device::Cpu)?;
        // Mean square 225: 21 * round_f32(1/15) exceeds round_f32(21/15)
        // by one ULP. The latter hits a BF16 tie after weighting (2.125).
        let y = apply(&x, &weight, 1e-6)?;
        assert_eq!(y.dtype(), DType::BF16);
        assert_eq!(y.to_dtype(DType::F32)?.to_vec2::<f32>()?[0][0], 2.140625);
        Ok(())
    }

    #[test]
    fn glimmer_rms_gradient_includes_reciprocal_scale() -> Result<()> {
        let x = Var::from_tensor(&Tensor::new(&[[3f32, 4.]], &Device::Cpu)?)?;
        let weight = Tensor::new(&[1f32, 2.], &Device::Cpu)?;
        let grads = apply(&x, &weight, 0.5)?.sum_all()?.backward()?;
        let dx = grads.get(&x).unwrap().to_vec2::<f32>()?;
        // d(sum(w*x/r))/dx_i = (w_i - x_i*(w.x)/(n*r²))/r.
        for (actual, expected) in dx[0].iter().zip([1. - 33. / 26., 2. - 44. / 26.]) {
            assert!((actual - expected / 13f32.sqrt()).abs() < 1e-6);
        }
        Ok(())
    }
}
