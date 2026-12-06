//! Backend-generic FLUX.3 LoRA flow-matching training contracts and objective (`SW-7025`, `WGT-4`).
//!
//! Unifies rectified-flow pair construction (`x_t`, `target = noise - clean`), `OpMode::Composable`
//! [`Flux3Dit::forward_training`], F32 velocity MSE loss, and gradient evaluation over
//! [`Flux3Backend`] + [`gen_backend::AutodiffBackend`] so `mlx-gen-flux3` and `candle-gen-flux3`
//! share a single training graph with zero duplicate trainer loops.

use gen_backend::{AutodiffBackend, DType, OpMode, ParameterSet, TensorBackend};
use gen_core::error::Error as CoreError;

use crate::{Flux3Backend, Flux3Dit, SampleTokens};

/// FLUX.3 training backend extension over [`Flux3Backend`] and [`AutodiffBackend`].
///
/// Supplies the scalar MSE primitives (`sqr`, `mean_all`) required to formulate the backend-generic
/// flow-matching objective over `B::Tensor`.
pub trait Flux3TrainBackend: Flux3Backend + AutodiffBackend {
    /// Elementwise square `x * x`, preserving shape and differentiability.
    fn sqr(&self, x: &Self::Tensor) -> Result<Self::Tensor, Self::Error>;

    /// Reduce all elements of `x` to their scalar arithmetic mean.
    fn mean_all(&self, x: &Self::Tensor) -> Result<Self::Tensor, Self::Error>;
}

/// A FLUX.3 trainable model bundle exposing its shared [`Flux3Dit`] forward graph alongside its
/// trainable adapter [`ParameterSet`] (LoRA factors).
pub trait Flux3TrainModel<B: Flux3TrainBackend>: ParameterSet<B> {
    /// Borrow the underlying backend-generic [`Flux3Dit`].
    fn dit(&self) -> &Flux3Dit<B>;
}

/// Construct the rectified-flow noisy latent `x_t = (1 - sigma) * clean + sigma * noise` and
/// target velocity `v* = noise - clean` using backend tensor operations.
pub fn flow_match_pair<B: TensorBackend>(
    backend: &B,
    clean: &B::Tensor,
    noise: &B::Tensor,
    sigma: f32,
) -> Result<(B::Tensor, B::Tensor), B::Error> {
    if !sigma.is_finite() {
        return Err(CoreError::Unsupported(
            "flux3 training: flow-matching sigma must be finite".into(),
        )
        .into());
    }
    if backend.dims(clean)? != backend.dims(noise)? {
        return Err(CoreError::Unsupported(
            "flux3 training: clean latent and noise shape mismatch".into(),
        )
        .into());
    }
    let clean_term = backend.mul_f32(clean, 1.0 - sigma)?;
    let noise_term = backend.mul_f32(noise, sigma)?;
    let x_t = backend.add(&clean_term, &noise_term)?;
    let target = backend.sub(noise, clean)?;
    Ok((x_t, target))
}

/// Compute weighted F32 velocity MSE loss from an already-computed `prediction` tensor.
pub fn flow_matching_loss_from_prediction<B: Flux3TrainBackend>(
    b: &B,
    prediction: B::Tensor,
    target: &B::Tensor,
    weight: f32,
) -> Result<B::Tensor, B::Error> {
    if !weight.is_finite() || weight < 0.0 {
        return Err(CoreError::Unsupported(
            "flux3 training: loss weight must be nonnegative and finite".into(),
        )
        .into());
    }
    let pred_f32 = if b.dtype(&prediction)? == DType::F32 {
        prediction
    } else {
        b.to_dtype(&prediction, DType::F32)?
    };
    if b.dims(&pred_f32)? != b.dims(target)? {
        return Err(CoreError::Unsupported(
            "flux3 training: packed velocity target shape mismatch".into(),
        )
        .into());
    }
    let target_f32 = if b.dtype(target)? == DType::F32 {
        None
    } else {
        Some(b.to_dtype(target, DType::F32)?)
    };
    let diff = b.sub(&pred_f32, target_f32.as_ref().unwrap_or(target))?;
    let mse = b.mean_all(&b.sqr(&diff)?)?;
    b.mul_f32(&mse, weight)
}

/// Compute differentiable weighted F32 flow-matching velocity MSE loss under
/// [`gen_backend::OpMode::Composable`].
///
/// Enforces:
/// - finite non-negative `weight`
/// - undistilled base DiT (`dit.forward_training`, refusing `is_flow_map()`)
/// - exact prediction vs `target` shape match
pub fn flow_matching_loss<B: Flux3TrainBackend>(
    dit: &Flux3Dit<B>,
    samples: &[SampleTokens<'_, B::Tensor>],
    target: &B::Tensor,
    weight: f32,
) -> Result<B::Tensor, B::Error> {
    if !weight.is_finite() || weight < 0.0 {
        return Err(CoreError::Unsupported(
            "flux3 training: loss weight must be nonnegative and finite".into(),
        )
        .into());
    }
    let prediction = dit.forward_training(samples)?;
    flow_matching_loss_from_prediction(dit.backend(), prediction, target, weight)
}

/// Compute differentiable weighted F32 flow-matching velocity MSE loss with per-block activation
/// checkpointing ([`Flux3Dit::forward_training_checkpointed`]) under
/// [`gen_backend::OpMode::Composable`].
pub fn flow_matching_loss_checkpointed<B: Flux3TrainBackend>(
    dit: &Flux3Dit<B>,
    samples: &[SampleTokens<'_, B::Tensor>],
    target: &B::Tensor,
    weight: f32,
) -> Result<B::Tensor, B::Error> {
    if !weight.is_finite() || weight < 0.0 {
        return Err(CoreError::Unsupported(
            "flux3 training: loss weight must be nonnegative and finite".into(),
        )
        .into());
    }
    let prediction = dit.forward_training_checkpointed(samples)?;
    flow_matching_loss_from_prediction(dit.backend(), prediction, target, weight)
}

/// Evaluate scalar F32 velocity loss and differentiate trainable adapter parameters through
/// [`AutodiffBackend::compute_loss_and_grads`] on the shared [`Flux3Dit`] graph under
/// [`gen_backend::OpMode::Composable`].
pub fn flow_matching_loss_and_grads<B: Flux3TrainBackend, M: Flux3TrainModel<B>>(
    backend: &B,
    model: &mut M,
    samples: &[SampleTokens<'_, B::Tensor>],
    target: &B::Tensor,
    weight: f32,
) -> Result<(f32, B::GradStore), B::Error> {
    if !weight.is_finite() || weight < 0.0 {
        return Err(CoreError::Unsupported(
            "flux3 training: loss weight must be nonnegative and finite".into(),
        )
        .into());
    }
    backend.compute_loss_and_grads(model, |_b, m| {
        flow_matching_loss(m.dit(), samples, target, weight)
    })
}

/// Evaluate scalar F32 velocity loss and differentiate trainable adapter parameters with per-block
/// activation checkpointing ([`Flux3Dit::forward_training_checkpointed`]) under
/// [`gen_backend::OpMode::Composable`].
pub fn flow_matching_loss_and_grads_checkpointed<B: Flux3TrainBackend, M: Flux3TrainModel<B>>(
    backend: &B,
    model: &mut M,
    samples: &[SampleTokens<'_, B::Tensor>],
    target: &B::Tensor,
    weight: f32,
) -> Result<(f32, B::GradStore), B::Error> {
    if !weight.is_finite() || weight < 0.0 {
        return Err(CoreError::Unsupported(
            "flux3 training: loss weight must be nonnegative and finite".into(),
        )
        .into());
    }
    backend.with_op_mode(OpMode::Composable, || {
        backend.compute_loss_and_grads(model, |_b, m| {
            flow_matching_loss_checkpointed(m.dit(), samples, target, weight)
        })
    })
}
