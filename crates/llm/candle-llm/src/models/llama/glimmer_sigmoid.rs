//! The independent BF16 gate saves its rounded sigmoid output for backward.
//! Keep the exact serving forward while matching that BF16 VJP in training.
use super::Result;
#[cfg(feature = "cuda")]
use candle_core::CudaStorage;
#[cfg(feature = "metal")]
use candle_core::MetalStorage;
use candle_core::{backend::BackendStorage, CpuStorage, CustomOp2, DType, Layout, Shape, Tensor};

/// Ordinary training saves BF16. Only the FP32 activation proof widens it, and
/// it keeps the same saved-output VJP instead of falling back to autodiff.
fn saves(dtype: DType) -> bool {
    dtype == DType::BF16
        || (cfg!(all(
            test,
            feature = "model-inference-proof",
            feature = "cuda"
        )) && dtype == DType::F32)
}

pub(super) fn apply(x: &Tensor) -> Result<Tensor> {
    let rounded = crate::primitives::nn::sigmoid_round_once(x)?;
    if !saves(x.dtype()) || !x.track_op() {
        return Ok(rounded);
    }
    // The rounded value is the saved result, not a second gradient path.
    Ok(x.apply_op2(&rounded.detach(), RoundedSigmoidVjp)?)
}

struct RoundedSigmoidVjp;

impl RoundedSigmoidVjp {
    fn forward<S: BackendStorage>(
        original: &S,
        input_layout: &Layout,
        saved: &S,
        saved_layout: &Layout,
    ) -> candle_core::Result<(S, Shape)> {
        if !saves(original.dtype())
            || saved.dtype() != original.dtype()
            || input_layout.shape() != saved_layout.shape()
            || !saved_layout.is_contiguous()
            || saved_layout.start_offset() != 0
        {
            return Err(candle_core::Error::Msg(
                "Glimmer sigmoid VJP requires the rounded BF16 output".into(),
            ));
        }
        Ok((saved.try_clone(saved_layout)?, saved_layout.shape().clone()))
    }
}

impl CustomOp2 for RoundedSigmoidVjp {
    fn name(&self) -> &'static str {
        "glimmer-bf16-sigmoid-vjp"
    }

    fn cpu_fwd(
        &self,
        original: &CpuStorage,
        input_layout: &Layout,
        saved: &CpuStorage,
        saved_layout: &Layout,
    ) -> candle_core::Result<(CpuStorage, Shape)> {
        Self::forward(original, input_layout, saved, saved_layout)
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        original: &CudaStorage,
        input_layout: &Layout,
        saved: &CudaStorage,
        saved_layout: &Layout,
    ) -> candle_core::Result<(CudaStorage, Shape)> {
        Self::forward(original, input_layout, saved, saved_layout)
    }

    #[cfg(feature = "metal")]
    fn metal_fwd(
        &self,
        original: &MetalStorage,
        input_layout: &Layout,
        saved: &MetalStorage,
        saved_layout: &Layout,
    ) -> candle_core::Result<(MetalStorage, Shape)> {
        Self::forward(original, input_layout, saved, saved_layout)
    }

    fn bwd(
        &self,
        _original: &Tensor,
        saved: &Tensor,
        _result: &Tensor,
        grad: &Tensor,
    ) -> candle_core::Result<(Option<Tensor>, Option<Tensor>)> {
        if !saves(saved.dtype()) || grad.dtype() != saved.dtype() {
            return Err(candle_core::Error::Msg(
                "Glimmer sigmoid VJP requires BF16 activation and cotangent".into(),
            ));
        }
        // PyTorch 2.11 CUDA sigmoid_backward uses the saved BF16 result and
        // evaluates (grad * (1 - saved)) * saved, rounding each operation.
        // Multiplying grad after forming the derivative changes BF16 bins.
        let gradient = grad.mul(&saved.ones_like()?.sub(saved)?)?.mul(saved)?;
        Ok((Some(gradient), None))
    }
}

#[cfg(test)]
fn values(x: &Tensor) -> Result<Vec<f32>> {
    Ok(x.to_dtype(DType::F32)?.to_vec1()?)
}

/// Called only by the existing dedicated, ignored numerical training proof.
#[cfg(test)]
pub(super) fn verify_vjp(device: &candle_core::Device) -> Result<()> {
    use candle_core::Var;
    let input = Tensor::new(&[4f32, 7., 0.625], device)?.to_dtype(DType::BF16)?;
    let x = Var::from_tensor(&input)?;
    let dy = Tensor::new(&[1f32, 1., 3. / 128.], device)?.to_dtype(DType::BF16)?;
    let y = apply(x.as_tensor())?;
    let ordinary = crate::primitives::nn::sigmoid_round_once(x.as_tensor())?;
    assert_eq!(y.dtype(), DType::BF16);
    assert_eq!(values(&y)?, values(&ordinary)?);
    assert_eq!(values(&y)?, vec![251. / 256., 1., 167. / 256.]);
    let grads = y.mul(&dy)?.sum_all()?.backward()?;
    let dx = grads.get(x.as_tensor()).unwrap();
    assert_eq!(dx.dtype(), DType::BF16);
    assert_eq!(values(dx)?, vec![157. / 8192., 0., 175. / 32768.]);
    let old = ordinary.mul(&dy)?.sum_all()?.backward()?;
    assert!(values(old.get(x.as_tensor()).unwrap())?[1] > 0.);
    Ok(())
}

/// Called only by the existing dedicated, ignored numerical training proof.
#[cfg(test)]
pub(super) fn verify_unchanged(device: &candle_core::Device) -> Result<()> {
    use candle_core::Var;
    let input = Tensor::new(&[0.625f32, 7.], device)?;
    let bf16 = input.to_dtype(DType::BF16)?;
    let inference = apply(&bf16)?;
    assert!(!inference.track_op());
    assert_eq!(
        values(&inference)?,
        values(&crate::primitives::nn::sigmoid_round_once(&bf16)?)?
    );
    let x = Var::from_tensor(&input)?;
    let actual = apply(x.as_tensor())?;
    let reference = crate::primitives::nn::sigmoid_round_once(x.as_tensor())?;
    assert_eq!(values(&actual)?, values(&reference)?);
    let dx = actual.sum_all()?.backward()?;
    let expected = reference.sum_all()?.backward()?;
    assert_eq!(
        values(dx.get(x.as_tensor()).unwrap())?,
        values(expected.get(x.as_tensor()).unwrap())?
    );
    Ok(())
}
