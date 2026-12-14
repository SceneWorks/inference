//! Shared [`gen_backend::TensorBackend`] and [`gen_backend::LayerBackend`] implementation for
//! Candle (`CandleLayerBackend`, SGA DEC-1c / `SW-7023`).
//!
//! Preserves exact CUDA BF16/F32 fused AdaLN routing (`AdaLnChain::layer(eps).native()`),
//! `AttentionOp::attend_bhsd_budgeted`, and bit-identical F32 LayerNorm / patchify semantics.

use gen_backend::{
    promote_dtype, ActivationKind, AttentionPlan, AttnNag, AutodiffBackend, ConvLayout, DType,
    LayerBackend, NormDtype, OpMode, ParameterSet, PatchOrder, RopeDtype, RopeStyle, RotationAxes,
    TensorBackend,
};

use crate::candle_core::backprop::GradStore;
use crate::candle_core::{DType as CandleDType, Device, Tensor, D};
use crate::candle_layers::adapt::AdaptLinear;
use crate::candle_layers::attention::{AttentionOp, AttnInputs, AttnMask, AttnPolicy, AttnScale};
use crate::candle_nn::ops::{softmax, softmax_last_dim};
use crate::exec_policy::CandleExecPolicy;
use crate::{CandleError as Error, Result};

/// Stateless Candle Layer Kit II backend handle executing native CUDA/Metal/CPU Candle ops.
#[derive(Clone, Copy, Debug, Default)]
pub struct CandleLayerBackend;

pub fn to_candle_dtype(dtype: DType) -> Result<CandleDType> {
    Ok(match dtype {
        DType::F32 => CandleDType::F32,
        DType::F16 => CandleDType::F16,
        DType::BF16 => CandleDType::BF16,
        DType::I64 => CandleDType::I64,
        DType::U32 => CandleDType::U32,
        DType::U8 => CandleDType::U8,
        DType::I32 => {
            return Err(Error::Msg(
                "candle-backend: candle has no native I32 tensor dtype".into(),
            ))
        }
    })
}

pub fn from_candle_dtype(dtype: CandleDType) -> Result<DType> {
    Ok(match dtype {
        CandleDType::F32 => DType::F32,
        CandleDType::F16 => DType::F16,
        CandleDType::BF16 => DType::BF16,
        CandleDType::I64 => DType::I64,
        CandleDType::U32 => DType::U32,
        CandleDType::U8 => DType::U8,
        other => {
            return Err(Error::Msg(format!(
                "candle-backend: unsupported Candle dtype {other:?}"
            )))
        }
    })
}

impl TensorBackend for CandleLayerBackend {
    type Tensor = Tensor;
    type Device = Device;
    type Error = Error;
    type Exec = CandleExecPolicy;

    fn tensor_from_f32(&self, data: &[f32], shape: &[usize], device: &Device) -> Result<Tensor> {
        Ok(Tensor::from_vec(data.to_vec(), shape, device)?)
    }

    fn zeros(&self, shape: &[usize], dtype: DType, device: &Device) -> Result<Tensor> {
        Ok(Tensor::zeros(shape, to_candle_dtype(dtype)?, device)?)
    }

    fn ones(&self, shape: &[usize], dtype: DType, device: &Device) -> Result<Tensor> {
        Ok(Tensor::ones(shape, to_candle_dtype(dtype)?, device)?)
    }

    fn dims(&self, t: &Tensor) -> Result<Vec<usize>> {
        Ok(t.dims().to_vec())
    }

    fn dtype(&self, t: &Tensor) -> Result<DType> {
        from_candle_dtype(t.dtype())
    }

    fn device(&self, t: &Tensor) -> Result<Device> {
        Ok(t.device().clone())
    }

    fn to_dtype(&self, t: &Tensor, dtype: DType) -> Result<Tensor> {
        let target = to_candle_dtype(dtype)?;
        if t.dtype() == target {
            Ok(t.clone())
        } else {
            Ok(t.to_dtype(target)?)
        }
    }

    fn reshape(&self, t: &Tensor, shape: &[usize]) -> Result<Tensor> {
        Ok(t.reshape(shape)?)
    }

    fn transpose(&self, t: &Tensor, dim0: usize, dim1: usize) -> Result<Tensor> {
        Ok(t.transpose(dim0, dim1)?)
    }

    fn permute(&self, t: &Tensor, dims: &[usize]) -> Result<Tensor> {
        Ok(t.permute(dims)?)
    }

    fn unsqueeze(&self, t: &Tensor, dim: usize) -> Result<Tensor> {
        Ok(t.unsqueeze(dim)?)
    }

    fn squeeze(&self, t: &Tensor, dim: usize) -> Result<Tensor> {
        Ok(t.squeeze(dim)?)
    }

    fn contiguous(&self, t: &Tensor) -> Result<Tensor> {
        Ok(t.contiguous()?)
    }

    fn broadcast_to(&self, t: &Tensor, shape: &[usize]) -> Result<Tensor> {
        Ok(t.broadcast_as(shape)?)
    }

    fn repeat(&self, t: &Tensor, repeats: &[usize]) -> Result<Tensor> {
        Ok(t.repeat(repeats)?)
    }

    fn narrow(&self, t: &Tensor, dim: usize, start: usize, len: usize) -> Result<Tensor> {
        Ok(t.narrow(dim, start, len)?)
    }

    fn cat(&self, tensors: &[&Tensor], dim: usize) -> Result<Tensor> {
        Ok(Tensor::cat(tensors, dim)?)
    }

    fn chunk(&self, t: &Tensor, chunks: usize, dim: usize) -> Result<Vec<Tensor>> {
        Ok(t.chunk(chunks, dim)?)
    }

    fn split_two(&self, t: &Tensor, dim: usize) -> Result<[Tensor; 2]> {
        let total = t.dim(dim)?;
        if !total.is_multiple_of(2) {
            return Err(Error::Msg(format!(
                "candle-backend: cannot split dim {dim} of size {total} evenly in two"
            )));
        }
        let half = total / 2;
        Ok([t.narrow(dim, 0, half)?, t.narrow(dim, half, half)?])
    }

    fn add(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        Ok(lhs.broadcast_add(rhs)?)
    }

    fn sub(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        Ok(lhs.broadcast_sub(rhs)?)
    }

    fn mul(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        Ok(lhs.broadcast_mul(rhs)?)
    }

    fn div(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        Ok(lhs.broadcast_div(rhs)?)
    }

    fn add_f32(&self, lhs: &Tensor, rhs: f32) -> Result<Tensor> {
        Ok(lhs.affine(1.0, rhs as f64)?)
    }

    fn mul_f32(&self, lhs: &Tensor, rhs: f32) -> Result<Tensor> {
        Ok((lhs * (rhs as f64))?)
    }

    fn matmul(&self, lhs: &Tensor, rhs: &Tensor) -> Result<Tensor> {
        Ok(lhs.matmul(rhs)?)
    }

    fn silu(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.silu()?)
    }

    fn activate(&self, x: &Tensor, kind: ActivationKind) -> Result<Tensor> {
        Ok(crate::mlp::apply_activation(x, kind)?)
    }

    fn cfg_combine(&self, cond: &Tensor, uncond: &Tensor, guidance: f32) -> Result<Tensor> {
        let effective_guidance = crate::sampler::resolve_active_chained_pass_guidance(guidance);
        crate::sampler::combine_pass_guidance(
            crate::sampler::active_pass_guidance_operator(),
            crate::gen_core::guidance::GuidanceOperator::PlainCfg,
            cond,
            Some(uncond),
            crate::gen_core::guidance::GuidanceCombineParams::new(effective_guidance, cond.dims()),
        )
    }

    fn exec(&self, device: &Device) -> CandleExecPolicy {
        CandleExecPolicy::new(device.clone())
    }

    fn current_op_mode(&self) -> OpMode {
        crate::op_mode::current_op_mode()
    }

    fn with_op_mode<R>(&self, mode: OpMode, f: impl FnOnce() -> R) -> R {
        crate::op_mode::with_op_mode(mode, f)
    }
}

impl LayerBackend for CandleLayerBackend {
    type Linear = AdaptLinear;

    fn apply_linear(&self, layer: &AdaptLinear, x: &Tensor) -> Result<Tensor> {
        Ok(layer.forward(x)?)
    }

    fn layer_norm(
        &self,
        x: &Tensor,
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        eps: f64,
        norm_dtype: NormDtype,
    ) -> Result<Tensor> {
        match norm_dtype {
            NormDtype::Native => {
                let last = x.rank() - 1;
                let mean = x.mean_keepdim(last)?;
                let centered = x.broadcast_sub(&mean)?;
                let var = centered.sqr()?.mean_keepdim(last)?;
                let mut normed = centered.broadcast_div(&(var + eps)?.sqrt()?)?;
                if let Some(w) = weight {
                    normed = normed.broadcast_mul(&w.to_dtype(x.dtype())?)?;
                }
                if let Some(b) = bias {
                    normed = normed.broadcast_add(&b.to_dtype(x.dtype())?)?;
                }
                Ok(normed)
            }
            NormDtype::F32RoundTrip => Ok(crate::norm::layer_norm(x, weight, bias, eps)?),
            NormDtype::PromoteToF32 | NormDtype::EagerF32 => {
                let xf = x.to_dtype(CandleDType::F32)?;
                let wf = weight.map(|w| w.to_dtype(CandleDType::F32)).transpose()?;
                let bf = bias.map(|b| b.to_dtype(CandleDType::F32)).transpose()?;
                Ok(crate::norm::layer_norm(&xf, wf.as_ref(), bf.as_ref(), eps)?)
            }
        }
    }

    fn rms_norm(
        &self,
        x: &Tensor,
        weight: Option<&Tensor>,
        eps: f64,
        norm_dtype: NormDtype,
    ) -> Result<Tensor> {
        match weight {
            Some(w) => Ok(crate::norm::rms_norm_with_dtype(x, w, eps, norm_dtype)?),
            None => match norm_dtype {
                NormDtype::F32RoundTrip => Ok(crate::norm::rms_norm_unscaled(x, eps)?),
                NormDtype::EagerF32 => {
                    let xf = x.to_dtype(CandleDType::F32)?;
                    let last = xf.rank() - 1;
                    let mean = xf.sqr()?.mean_keepdim(last)?;
                    let denom = (mean + eps)?.sqrt()?;
                    Ok(xf.broadcast_div(&denom)?)
                }
                NormDtype::Native | NormDtype::PromoteToF32 => {
                    let width = *x.dims().last().unwrap_or(&1);
                    let w_dt = if matches!(norm_dtype, NormDtype::Native) {
                        x.dtype()
                    } else {
                        CandleDType::F32
                    };
                    let ones = Tensor::ones(&[width][..], w_dt, x.device())?;
                    Ok(crate::norm::rms_norm_with_dtype(x, &ones, eps, norm_dtype)?)
                }
            },
        }
    }

    fn adaln_layer_no_affine(
        &self,
        x: &Tensor,
        shift: &Tensor,
        scale: &Tensor,
        eps: f64,
        norm_dtype: NormDtype,
    ) -> Result<Tensor> {
        let (spec, scale_u, shift_u) = match norm_dtype {
            NormDtype::Native => (
                crate::modulate::AdaLnChain::layer(eps).native(),
                scale.unsqueeze(1)?,
                shift.unsqueeze(1)?,
            ),
            NormDtype::F32RoundTrip => (
                crate::modulate::AdaLnChain::layer(eps),
                scale.unsqueeze(1)?,
                shift.unsqueeze(1)?,
            ),
            NormDtype::PromoteToF32 | NormDtype::EagerF32 => (
                crate::modulate::AdaLnChain::layer(eps).modulate_in(CandleDType::F32),
                scale.to_dtype(CandleDType::F32)?.unsqueeze(1)?,
                shift.to_dtype(CandleDType::F32)?.unsqueeze(1)?,
            ),
        };
        Ok(crate::modulate::adaln_chain(x, &spec, &scale_u, &shift_u)?)
    }

    fn adaln_rms_no_affine(
        &self,
        x: &Tensor,
        shift: &Tensor,
        scale: &Tensor,
        eps: f64,
        norm_dtype: NormDtype,
    ) -> Result<Tensor> {
        match norm_dtype {
            NormDtype::Native | NormDtype::F32RoundTrip => {
                let mut spec = crate::adaln::AdaLn::rms(eps);
                spec.norm_in_f32 = matches!(norm_dtype, NormDtype::F32RoundTrip);
                Ok(crate::adaln::adaln(
                    x,
                    &spec,
                    &scale.unsqueeze(1)?,
                    &shift.unsqueeze(1)?,
                )?)
            }
            NormDtype::PromoteToF32 | NormDtype::EagerF32 => {
                let spec = crate::modulate::AdaLnChain::rms(eps).modulate_in(CandleDType::F32);
                Ok(crate::modulate::adaln_chain(
                    x,
                    &spec,
                    &scale.to_dtype(CandleDType::F32)?.unsqueeze(1)?,
                    &shift.to_dtype(CandleDType::F32)?.unsqueeze(1)?,
                )?)
            }
        }
    }

    fn modulate_affine(
        &self,
        x: &Tensor,
        shift: &Tensor,
        scale: &Tensor,
        one_matches_scale: bool,
    ) -> Result<Tensor> {
        let one_plus = if one_matches_scale {
            (scale + 1.0)?
        } else {
            (scale.to_dtype(CandleDType::F32)? + 1.0)?
        };
        let target = to_candle_dtype(promote_dtype(
            promote_dtype(
                from_candle_dtype(x.dtype())?,
                from_candle_dtype(one_plus.dtype())?,
            ),
            from_candle_dtype(shift.dtype())?,
        ))?;
        let x = if x.dtype() == target {
            x.clone()
        } else {
            x.to_dtype(target)?
        };
        let one_plus = if one_plus.dtype() == target {
            one_plus
        } else {
            one_plus.to_dtype(target)?
        };
        let shift = if shift.dtype() == target {
            shift.clone()
        } else {
            shift.to_dtype(target)?
        };
        Ok(x.broadcast_mul(&one_plus)?.broadcast_add(&shift)?)
    }

    fn gated_residual(&self, residual: &Tensor, gate: &Tensor, y: &Tensor) -> Result<Tensor> {
        Ok((residual + gate.unsqueeze(1)?.broadcast_mul(y)?)?)
    }

    fn split_heads(&self, x: &Tensor, heads: usize) -> Result<Tensor> {
        let (b, n, c) = x.dims3()?;
        Ok(x.reshape((b, n, heads, c / heads))?
            .transpose(1, 2)?
            .contiguous()?)
    }

    fn merge_heads(&self, x: &Tensor) -> Result<Tensor> {
        let (b, h, n, d) = x.dims4()?;
        Ok(x.transpose(1, 2)?.reshape((b, n, h * d))?)
    }

    fn split_qkv(&self, qkv: &Tensor, heads: usize) -> Result<[Tensor; 3]> {
        let (b, n, c3) = qkv.dims3()?;
        let qkv = qkv
            .reshape((b, n, 3, heads, c3 / (3 * heads)))?
            .permute((2, 0, 3, 1, 4))?
            .contiguous()?;
        Ok([qkv.get(0)?, qkv.get(1)?, qkv.get(2)?])
    }

    fn split_kv(&self, kv: &Tensor, heads: usize) -> Result<[Tensor; 2]> {
        let (kb, km, c2) = kv.dims3()?;
        let kv = kv
            .reshape((kb, km, 2, heads, c2 / (2 * heads)))?
            .permute((2, 0, 3, 1, 4))?
            .contiguous()?;
        Ok([kv.get(0)?, kv.get(1)?])
    }

    fn sdpa_bhsd(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: Option<f64>,
        additive_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let d = q.dim(D::Minus1)?;
        let s = scale.unwrap_or_else(|| 1.0 / (d as f64).sqrt());
        let composable = crate::op_mode::any_composable(&[q, k, v]);
        Ok(AttentionOp::attend_bhsd_budgeted(
            q,
            k,
            v,
            s,
            additive_mask,
            |scores| {
                if composable {
                    let orig = scores.dtype();
                    if orig == CandleDType::F32 {
                        softmax(scores, D::Minus1)
                    } else {
                        softmax(&scores.to_dtype(CandleDType::F32)?, D::Minus1)?.to_dtype(orig)
                    }
                } else {
                    softmax_last_dim(scores)
                }
            },
            crate::ATTN_SCORES_BUDGET,
        )?)
    }

    fn sdpa_bhsd_nag(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: Option<f64>,
        additive_mask: Option<&Tensor>,
        nag: AttnNag<'_>,
        plan: AttentionPlan<'_>,
    ) -> Result<Tensor> {
        let inputs = AttnInputs::new(q, k, v).with_nag(nag);
        crate::attention::attend_nag(
            "layer-backend",
            match additive_mask {
                Some(mask) => inputs.with_mask(AttnMask::Additive(mask)),
                None => inputs,
            },
            AttnPolicy::dense()
                .with_plan(plan)
                .with_scale(scale.map_or(AttnScale::Default, |s| AttnScale::Explicit(s as f32))),
        )
    }

    fn patchify_2d(&self, x: &Tensor, patch_size: usize, order: PatchOrder) -> Result<Tensor> {
        Ok(crate::patchify::patchify_2d(x, patch_size, order)?)
    }

    fn unpatchify_2d(
        &self,
        tokens: &Tensor,
        h_patches: usize,
        w_patches: usize,
        patch_size: usize,
        channels: usize,
        order: PatchOrder,
    ) -> Result<Tensor> {
        Ok(crate::patchify::unpatchify_2d(
            tokens, h_patches, w_patches, patch_size, channels, order,
        )?)
    }

    fn conv2d(
        &self,
        x: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        padding: usize,
        layout: ConvLayout,
    ) -> Result<Tensor> {
        Ok(crate::patchify::conv2d(
            x, weight, bias, stride, padding, layout,
        )?)
    }

    fn apply_rope(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        style: RopeStyle,
        axes: RotationAxes,
        rot_dims: Option<usize>,
        dtype: RopeDtype,
    ) -> Result<Tensor> {
        Ok(crate::qkv::apply_rope(
            x,
            crate::qkv::RopeTables::new(cos, sin),
            style,
            axes,
            rot_dims,
            dtype,
        )?)
    }
}

impl AutodiffBackend for CandleLayerBackend {
    type GradStore = GradStore;

    fn compute_loss_and_grads<M: ParameterSet<Self>, F>(
        &self,
        model: &mut M,
        mut loss_fn: F,
    ) -> Result<(f32, Self::GradStore)>
    where
        F: FnMut(&Self, &M) -> Result<Tensor>,
    {
        let loss = self.with_op_mode(OpMode::Composable, || loss_fn(self, model))?;
        let grads = loss.backward()?;
        let loss_f32 = if loss.dtype() == CandleDType::F32 {
            loss
        } else {
            loss.to_dtype(CandleDType::F32)?
        };
        Ok((loss_f32.to_scalar::<f32>()?, grads))
    }

    #[inline]
    fn grad_of(
        &self,
        grads: &Self::GradStore,
        _name: &str,
        tensor: &Tensor,
    ) -> Result<Option<Tensor>> {
        Ok(grads.get(tensor).cloned())
    }

    #[inline]
    fn checkpointed<F>(&self, body: F) -> Result<Tensor>
    where
        F: FnOnce() -> Result<Tensor>,
    {
        self.with_op_mode(OpMode::Composable, body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::candle_core::Var;
    use crate::candle_nn::{Linear as CandleNnLinear, Module};

    #[test]
    fn layer_backend_nag_matches_shared_op() {
        use gen_core::nag::{NagLayout, NagSpan};

        let dev = Device::Cpu;
        let operand = |seed: usize| {
            let values: Vec<f32> = (0..2 * 9 * 4)
                .map(|i| ((i * seed + seed) % 31) as f32 / 16.0 - 0.9)
                .collect();
            Tensor::from_vec(values, (1, 2, 9, 4), &dev).unwrap()
        };
        let (q, k, v) = (operand(7), operand(11), operand(13));
        let mask = Tensor::new(
            &[[[[0f32, -1e9, 0.0, 0.0, 0.0, 0.0, 0.0, -1e9, 0.0]]]],
            &dev,
        )
        .unwrap();
        let layout = NagLayout::joint([
            NagSpan::positive(3),
            NagSpan::target(4),
            NagSpan::negative(2),
        ])
        .unwrap();
        let config = gen_core::NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        let nag = AttnNag {
            layout: &layout,
            config: &config,
        };
        let plan = AttentionPlan::budgeted(crate::attention::attention_budget_from_usize(2 * 9));
        let bits = |t: Tensor| -> Vec<u32> {
            let values = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            values.into_iter().map(f32::to_bits).collect()
        };
        let run = |scale: Option<f64>, mask: Option<&Tensor>| {
            let out = CandleLayerBackend.sdpa_bhsd_nag(&q, &k, &v, scale, mask, nag, plan);
            bits(out.unwrap())
        };
        let shared = |scale: AttnScale, mask: Option<&Tensor>| {
            let inputs = AttnInputs::new(&q, &k, &v).with_nag(nag);
            let inputs = match mask {
                Some(mask) => inputs.with_mask(AttnMask::Additive(mask)),
                None => inputs,
            };
            let policy = AttnPolicy::dense().with_plan(plan).with_scale(scale);
            bits(AttentionOp::attend(inputs, policy).unwrap())
        };
        let attempt = crate::execution::Attempt::begin();
        let masked = run(None, Some(&mask));
        let recorded = attempt.finish_probe_policies();
        let value = |key: &str| recorded[key][0]["value"].clone();
        assert_eq!(value("layer-backend/nag/shared_image_target_rows"), 4);
        assert_eq!(value("attention_budget"), format!("{:?}", plan.budget));
        assert_eq!(masked, shared(AttnScale::Default, Some(&mask)));
        assert_ne!(masked, run(None, None), "the mask must reach the op");
        let scaled = run(Some(0.25), Some(&mask));
        assert_eq!(scaled, shared(AttnScale::Explicit(0.25), Some(&mask)));
        assert_ne!(scaled, masked, "the scale must reach the op");

        let cancel = gen_core::CancelFlag::new();
        cancel.cancel();
        let canceled = CandleLayerBackend.sdpa_bhsd_nag(
            &q,
            &k,
            &v,
            None,
            None,
            nag,
            plan.with_cancel(&cancel),
        );
        assert!(matches!(canceled, Err(Error::Canceled)));
        let undeclared = crate::attention::attend_nag(
            "layer-backend",
            AttnInputs::new(&q, &k, &v),
            AttnPolicy::dense(),
        );
        assert!(matches!(undeclared, Err(Error::Unsupported(_))));
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow; dispatched layer-backend kernel proof"]
    fn sdpa_bhsd_is_differentiable_under_composable_mode() {
        let dev = Device::Cpu;
        let qv = Var::from_slice(
            &[0.1f32, -0.2, 0.3, 0.4, 0.2, 0.1, -0.3, 0.5],
            (1, 1, 2, 4),
            &dev,
        )
        .unwrap();
        let kv = Var::from_slice(
            &[0.3f32, 0.1, -0.1, 0.2, -0.2, 0.4, 0.2, -0.3],
            (1, 1, 2, 4),
            &dev,
        )
        .unwrap();
        let vv = Var::from_slice(
            &[0.2f32, -0.1, 0.5, 0.0, 0.1, 0.3, -0.4, 0.2],
            (1, 1, 2, 4),
            &dev,
        )
        .unwrap();
        let out =
            __model_proof_output!(CandleLayerBackend.with_op_mode(OpMode::Composable, || {
                CandleLayerBackend.sdpa_bhsd(
                    qv.as_tensor(),
                    kv.as_tensor(),
                    vv.as_tensor(),
                    None,
                    None,
                )
            }))
            .unwrap();
        let grads = out.sum_all().unwrap().backward().unwrap();
        assert!(grads.get(qv.as_tensor()).is_some());
        assert!(grads.get(kv.as_tensor()).is_some());
        assert!(grads.get(vv.as_tensor()).is_some());

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED backend::tests::sdpa_bhsd_is_differentiable_under_composable_mode"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow; dispatched layer-backend kernel proof"]
    fn adapt_linear_dense_forward_matches_candle_linear() {
        let dev = Device::Cpu;
        let w = Tensor::from_slice(&[1.0f32, -2.0, 0.5, 0.25, -1.5, 3.0], (2, 3), &dev).unwrap();
        let b = Tensor::from_slice(&[0.1f32, -0.4], (2,), &dev).unwrap();
        let x = Tensor::from_slice(&[0.5f32, 1.0, -0.5], (1, 3), &dev).unwrap();
        let dense = CandleNnLinear::new(w, Some(b));
        let expected = __model_proof_output!(dense.forward(&x))
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        let adapted = AdaptLinear::from_dense(dense, 3, 2);
        let got = CandleLayerBackend
            .apply_linear(&adapted, &x)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        assert_eq!(got, expected);

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED backend::tests::adapt_linear_dense_forward_matches_candle_linear"
        );
    }

    #[test]
    #[ignore = "dispatched layer-backend kernel proof"]
    fn modulate_affine_and_norm_dtypes_follow_contract() {
        let dev = Device::Cpu;
        let b = CandleLayerBackend;
        let x_f32 = Tensor::from_slice(&[1.0f32, -2.0, 0.5, 4.0], (1, 1, 4), &dev).unwrap();
        let scale_bf16 = Tensor::from_slice(&[0.25f32, -0.5, 0.125, 0.75], (1, 1, 4), &dev)
            .unwrap()
            .to_dtype(CandleDType::BF16)
            .unwrap();
        let shift_bf16 = Tensor::from_slice(&[0.5f32, 0.25, -0.125, 0.0], (1, 1, 4), &dev)
            .unwrap()
            .to_dtype(CandleDType::BF16)
            .unwrap();

        let out_match = b
            .modulate_affine(&x_f32, &shift_bf16, &scale_bf16, true)
            .unwrap();
        assert_eq!(out_match.dtype(), CandleDType::F32);
        let out_f32_one = b
            .modulate_affine(&x_f32, &shift_bf16, &scale_bf16, false)
            .unwrap();
        assert_eq!(out_f32_one.dtype(), CandleDType::F32);

        let x_bf16 = x_f32.to_dtype(CandleDType::BF16).unwrap();
        let row_bf16 = Tensor::from_slice(&[0.25f32, -0.5, 0.125, 0.75], (1, 4), &dev)
            .unwrap()
            .to_dtype(CandleDType::BF16)
            .unwrap();
        for (mode, want_dt) in [
            (NormDtype::Native, CandleDType::BF16),
            (NormDtype::F32RoundTrip, CandleDType::BF16),
            (NormDtype::PromoteToF32, CandleDType::F32),
            (NormDtype::EagerF32, CandleDType::F32),
        ] {
            assert_eq!(
                b.rms_norm(&x_bf16, None, 1e-6, mode).unwrap().dtype(),
                want_dt
            );
            assert_eq!(
                b.adaln_rms_no_affine(&x_bf16, &row_bf16, &row_bf16, 1e-6, mode)
                    .unwrap()
                    .dtype(),
                want_dt
            );
            assert_eq!(
                b.adaln_layer_no_affine(&x_bf16, &row_bf16, &row_bf16, 1e-6, mode)
                    .unwrap()
                    .dtype(),
                want_dt
            );
        }
    }
}
