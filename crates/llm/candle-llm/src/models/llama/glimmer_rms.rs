//! Glimmer text RMS: normalize and weight in FP32, narrow the result once.
//! A unit weight makes the same operation scale-free for embedding and Q/K.
use super::{DType, Result, Tensor};

pub(super) fn apply(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    if x.device().is_cuda() && !candle_layers::op_mode::any_composable(&[x, weight]) {
        // CUDA's FP32 reduction uses rsqrtf and multiplies by the scale.
        return Ok(candle_layers::norm::rms_norm_f32(x, weight, eps)?);
    }

    // Training needs a differentiable reciprocal square root. Powf has a
    // backward rule. Its reduction and rounding can differ from CUDA rsqrtf.
    let xf = x.to_dtype(DType::F32)?;
    let mean = xf.sqr()?.mean_keepdim(candle_core::D::Minus1)?;
    let normalized = xf.broadcast_mul(&(mean + eps)?.powf(-0.5)?)?;
    Ok(normalized
        .broadcast_mul(&weight.to_dtype(DType::F32)?)?
        .to_dtype(x.dtype())?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, Var};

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
