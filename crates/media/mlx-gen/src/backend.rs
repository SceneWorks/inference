//! Shared [`gen_backend::TensorBackend`] and [`gen_backend::LayerBackend`] implementation for MLX
//! (`MlxLayerBackend`, SGA DEC-1c / `SW-7023`).

use std::rc::Rc;

use gen_backend::{
    ActivationKind, AttentionPlan, AttnNag, AutodiffBackend, ConvLayout, DType, LayerBackend,
    NormDtype, OpMode, ParameterSet, PatchOrder, RopeDtype, RopeStyle, RotationAxes, TensorBackend,
};
use gen_core::exec_policy::ExecPolicy;
use mlx_rs::error::Exception;
use mlx_rs::ops::{
    add, broadcast_to, concatenate_axis, divide, matmul, multiply, split, subtract, zeros,
};
use mlx_rs::transforms::keyed_value_and_grad;
use mlx_rs::{Array, Dtype as MlxDtype};

use crate::adapters::AdaptableLinear;
use crate::attention::{AttentionOp, AttnInputs, AttnMask, AttnPolicy, AttnScale};
use crate::exec_policy::MlxExecPolicy;
use crate::patchify::{patchify_2d, unpatchify_2d};
use crate::qkv::{merge_heads, split_heads, transpose_heads};
use crate::train::lora::LoraParams;
use crate::{Error, Result};

/// Stateless MLX Layer Kit II backend handle executing native Metal/CPU MLX operations.
#[derive(Clone, Copy, Debug, Default)]
pub struct MlxLayerBackend;

fn shape_i32(shape: &[usize]) -> Result<Vec<i32>> {
    shape
        .iter()
        .map(|&d| i32::try_from(d).map_err(|_| Error::Msg(format!("dim {d} exceeds i32::MAX"))))
        .collect()
}

pub fn to_mlx_dtype(dtype: DType) -> MlxDtype {
    match dtype {
        DType::F32 => MlxDtype::Float32,
        DType::F16 => MlxDtype::Float16,
        DType::BF16 => MlxDtype::Bfloat16,
        DType::I32 => MlxDtype::Int32,
        DType::I64 => MlxDtype::Int64,
        DType::U32 => MlxDtype::Uint32,
        DType::U8 => MlxDtype::Uint8,
    }
}

pub fn from_mlx_dtype(dtype: MlxDtype) -> Result<DType> {
    Ok(match dtype {
        MlxDtype::Float32 => DType::F32,
        MlxDtype::Float16 => DType::F16,
        MlxDtype::Bfloat16 => DType::BF16,
        MlxDtype::Int32 => DType::I32,
        MlxDtype::Int64 => DType::I64,
        MlxDtype::Uint32 => DType::U32,
        MlxDtype::Uint8 => DType::U8,
        other => {
            return Err(Error::Msg(format!(
                "mlx-backend: unsupported MLX dtype {other:?}"
            )))
        }
    })
}

impl TensorBackend for MlxLayerBackend {
    type Tensor = Array;
    type Device = ();
    type Error = Error;
    type Exec = MlxExecPolicy;

    fn tensor_from_f32(&self, data: &[f32], shape: &[usize], _device: &()) -> Result<Array> {
        let expected: usize = shape.iter().product();
        if data.len() != expected {
            return Err(Error::Msg(format!(
                "mlx-backend: expected {expected} f32 values for {shape:?}, got {}",
                data.len()
            )));
        }
        Ok(Array::from_slice(data, &shape_i32(shape)?))
    }

    fn zeros(&self, shape: &[usize], dtype: DType, _device: &()) -> Result<Array> {
        let sh = shape_i32(shape)?;
        let z = zeros::<f32>(&sh)?;
        Ok(if dtype == DType::F32 {
            z
        } else {
            z.as_dtype(to_mlx_dtype(dtype))?
        })
    }

    fn ones(&self, shape: &[usize], dtype: DType, _device: &()) -> Result<Array> {
        let sh = shape_i32(shape)?;
        let o = mlx_rs::ops::ones::<f32>(&sh)?;
        Ok(if dtype == DType::F32 {
            o
        } else {
            o.as_dtype(to_mlx_dtype(dtype))?
        })
    }

    fn dims(&self, t: &Array) -> Result<Vec<usize>> {
        Ok(t.shape().iter().map(|&d| d as usize).collect())
    }

    fn dtype(&self, t: &Array) -> Result<DType> {
        from_mlx_dtype(t.dtype())
    }

    fn device(&self, _t: &Array) -> Result<()> {
        Ok(())
    }

    fn to_dtype(&self, t: &Array, dtype: DType) -> Result<Array> {
        let target = to_mlx_dtype(dtype);
        if t.dtype() == target {
            Ok(t.clone())
        } else {
            Ok(t.as_dtype(target)?)
        }
    }

    fn reshape(&self, t: &Array, shape: &[usize]) -> Result<Array> {
        Ok(t.reshape(&shape_i32(shape)?)?)
    }

    fn transpose(&self, t: &Array, dim0: usize, dim1: usize) -> Result<Array> {
        let mut axes: Vec<i32> = (0..t.ndim() as i32).collect();
        axes.swap(dim0, dim1);
        Ok(t.transpose_axes(&axes)?)
    }

    fn permute(&self, t: &Array, dims: &[usize]) -> Result<Array> {
        Ok(t.transpose_axes(&shape_i32(dims)?)?)
    }

    fn unsqueeze(&self, t: &Array, dim: usize) -> Result<Array> {
        Ok(t.expand_dims(dim as i32)?)
    }

    fn squeeze(&self, t: &Array, dim: usize) -> Result<Array> {
        Ok(t.squeeze_axes(&[dim as i32])?)
    }

    fn contiguous(&self, t: &Array) -> Result<Array> {
        crate::array::contiguous(t)
    }

    fn broadcast_to(&self, t: &Array, shape: &[usize]) -> Result<Array> {
        Ok(broadcast_to(t, &shape_i32(shape)?)?)
    }

    fn repeat(&self, t: &Array, repeats: &[usize]) -> Result<Array> {
        let mut out = if repeats.len() > t.ndim() {
            let mut padded = vec![1i32; repeats.len() - t.ndim()];
            padded.extend_from_slice(t.shape());
            t.reshape(&padded)?
        } else {
            t.clone()
        };
        for (axis, &count) in repeats.iter().enumerate() {
            if count == 0 {
                out = mlx_layers::slice_axis(&out, axis as i32, 0, 0)?;
            } else if count > 1 {
                let copies = vec![out.clone(); count];
                out = concatenate_axis(&copies, axis as i32)?;
            }
        }
        Ok(out)
    }

    fn narrow(&self, t: &Array, dim: usize, start: usize, len: usize) -> Result<Array> {
        mlx_layers::slice_axis(t, dim as i32, start as i32, len as i32)
    }

    fn cat(&self, tensors: &[&Array], dim: usize) -> Result<Array> {
        Ok(concatenate_axis(tensors, dim as i32)?)
    }

    fn chunk(&self, t: &Array, chunks: usize, dim: usize) -> Result<Vec<Array>> {
        Ok(split(t, chunks as i32, dim as i32)?)
    }

    fn add(&self, lhs: &Array, rhs: &Array) -> Result<Array> {
        Ok(add(lhs, rhs)?)
    }

    fn sub(&self, lhs: &Array, rhs: &Array) -> Result<Array> {
        Ok(subtract(lhs, rhs)?)
    }

    fn mul(&self, lhs: &Array, rhs: &Array) -> Result<Array> {
        Ok(multiply(lhs, rhs)?)
    }

    fn div(&self, lhs: &Array, rhs: &Array) -> Result<Array> {
        Ok(divide(lhs, rhs)?)
    }

    fn add_f32(&self, lhs: &Array, rhs: f32) -> Result<Array> {
        Ok(add(lhs, Array::from_f32(rhs))?)
    }

    fn mul_f32(&self, lhs: &Array, rhs: f32) -> Result<Array> {
        Ok(multiply(Array::from_f32(rhs), lhs)?)
    }

    fn matmul(&self, lhs: &Array, rhs: &Array) -> Result<Array> {
        Ok(matmul(lhs, rhs)?)
    }

    fn silu(&self, x: &Array) -> Result<Array> {
        crate::nn::silu(x)
    }

    fn activate(&self, x: &Array, kind: ActivationKind) -> Result<Array> {
        match kind {
            ActivationKind::Silu => crate::nn::silu(x),
            ActivationKind::GeluTanh => crate::nn::gelu_tanh(x),
            ActivationKind::GeluExact => crate::nn::gelu_exact(x),
            ActivationKind::GeluQuick => crate::nn::gelu_quick(x),
        }
    }

    fn cfg_combine(&self, cond: &Array, uncond: &Array, guidance: f32) -> Result<Array> {
        let effective_guidance = crate::sampler::resolve_active_chained_pass_guidance(guidance);
        let shape: Vec<usize> = cond.shape().iter().map(|&d| d as usize).collect();
        crate::sampler::combine_pass_guidance(
            crate::sampler::active_pass_guidance_operator(),
            crate::gen_core::guidance::GuidanceOperator::PlainCfg,
            cond,
            Some(uncond),
            crate::gen_core::guidance::GuidanceCombineParams::new(effective_guidance, &shape),
        )
    }

    fn exec(&self, _device: &()) -> MlxExecPolicy {
        MlxExecPolicy::new()
    }

    fn current_op_mode(&self) -> OpMode {
        crate::op_mode::current_op_mode()
    }

    fn with_op_mode<R>(&self, mode: OpMode, f: impl FnOnce() -> R) -> R {
        crate::op_mode::with_op_mode(mode, f)
    }
}

impl LayerBackend for MlxLayerBackend {
    type Linear = AdaptableLinear;

    fn apply_linear(&self, layer: &AdaptableLinear, x: &Array) -> Result<Array> {
        layer.forward(x)
    }

    fn layer_norm(
        &self,
        x: &Array,
        weight: Option<&Array>,
        bias: Option<&Array>,
        eps: f64,
        norm_dtype: NormDtype,
    ) -> Result<Array> {
        match norm_dtype {
            NormDtype::Native => crate::norm::layer_norm(x, weight, bias, eps as f32),
            NormDtype::PromoteToF32 | NormDtype::EagerF32 => {
                let xf = x.as_dtype(MlxDtype::Float32)?;
                let wf = weight.map(|w| w.as_dtype(MlxDtype::Float32)).transpose()?;
                let bf = bias.map(|b| b.as_dtype(MlxDtype::Float32)).transpose()?;
                crate::norm::layer_norm(&xf, wf.as_ref(), bf.as_ref(), eps as f32)
            }
            NormDtype::F32RoundTrip => {
                let orig = x.dtype();
                let xf = x.as_dtype(MlxDtype::Float32)?;
                let wf = weight.map(|w| w.as_dtype(MlxDtype::Float32)).transpose()?;
                let bf = bias.map(|b| b.as_dtype(MlxDtype::Float32)).transpose()?;
                let out = crate::norm::layer_norm(&xf, wf.as_ref(), bf.as_ref(), eps as f32)?;
                Ok(if out.dtype() == orig {
                    out
                } else {
                    out.as_dtype(orig)?
                })
            }
        }
    }

    fn rms_norm(
        &self,
        x: &Array,
        weight: Option<&Array>,
        eps: f64,
        norm_dtype: NormDtype,
    ) -> Result<Array> {
        match weight {
            Some(w) => crate::norm::rms_norm_with_dtype(x, w, eps as f32, norm_dtype),
            None => {
                let width = *x.shape().last().unwrap_or(&1);
                let w_dt = if matches!(norm_dtype, NormDtype::Native) {
                    x.dtype()
                } else {
                    MlxDtype::Float32
                };
                let ones = Array::ones::<f32>(&[width])?.as_dtype(w_dt)?;
                crate::norm::rms_norm_with_dtype(x, &ones, eps as f32, norm_dtype)
            }
        }
    }

    fn adaln_layer_no_affine(
        &self,
        x: &Array,
        shift: &Array,
        scale: &Array,
        eps: f64,
        norm_dtype: NormDtype,
    ) -> Result<Array> {
        let normed = self.layer_norm_no_affine(x, eps, norm_dtype)?;
        let one_matches_scale = matches!(norm_dtype, NormDtype::Native | NormDtype::F32RoundTrip);
        crate::nn::modulate(
            &normed,
            &scale.expand_dims(1)?,
            &shift.expand_dims(1)?,
            one_matches_scale,
        )
    }

    fn adaln_rms_no_affine(
        &self,
        x: &Array,
        shift: &Array,
        scale: &Array,
        eps: f64,
        norm_dtype: NormDtype,
    ) -> Result<Array> {
        let normed = self.rms_norm(x, None, eps, norm_dtype)?;
        let one_matches_scale = matches!(norm_dtype, NormDtype::Native | NormDtype::F32RoundTrip);
        crate::nn::modulate(
            &normed,
            &scale.expand_dims(1)?,
            &shift.expand_dims(1)?,
            one_matches_scale,
        )
    }

    fn modulate_affine(
        &self,
        x: &Array,
        shift: &Array,
        scale: &Array,
        one_matches_scale: bool,
    ) -> Result<Array> {
        crate::nn::modulate(x, scale, shift, one_matches_scale)
    }

    fn gated_residual(&self, residual: &Array, gate: &Array, y: &Array) -> Result<Array> {
        crate::nn::gated(residual, &gate.expand_dims(1)?, y)
    }

    fn split_heads(&self, x: &Array, heads: usize) -> Result<Array> {
        let sh = x.shape();
        let h = heads as i32;
        transpose_heads(&split_heads(x, h, sh[2] / h)?)
    }

    fn merge_heads(&self, x: &Array) -> Result<Array> {
        merge_heads(x)
    }

    fn split_qkv(&self, qkv: &Array, heads: usize) -> Result<[Array; 3]> {
        let sh = qkv.shape();
        let h = heads as i32;
        let qkv = qkv.reshape(&[sh[0], sh[1], 3, h, sh[2] / (3 * h)])?;
        let take = |i: i32| -> Result<Array> {
            Ok(qkv
                .take_axis(Array::from_int(i), 2)?
                .transpose_axes(&[0, 2, 1, 3])?)
        };
        Ok([take(0)?, take(1)?, take(2)?])
    }

    fn split_kv(&self, kv: &Array, heads: usize) -> Result<[Array; 2]> {
        let ks = kv.shape();
        let h = heads as i32;
        let kv = kv.reshape(&[ks[0], ks[1], 2, h, ks[2] / (2 * h)])?;
        let take = |i: i32| -> Result<Array> {
            Ok(kv
                .take_axis(Array::from_int(i), 2)?
                .transpose_axes(&[0, 2, 1, 3])?)
        };
        Ok([take(0)?, take(1)?])
    }

    fn sdpa_bhsd(
        &self,
        q: &Array,
        k: &Array,
        v: &Array,
        scale: Option<f64>,
        additive_mask: Option<&Array>,
    ) -> Result<Array> {
        let d = q.shape()[3];
        let s = scale
            .map(|v| v as f32)
            .unwrap_or_else(|| 1.0 / (d as f32).sqrt());
        AttentionOp::attend_bhsd(
            q,
            k,
            v,
            s,
            additive_mask.map_or(AttnMask::None, AttnMask::Additive),
            AttnPolicy::dense(),
        )
    }

    fn sdpa_bhsd_nag(
        &self,
        q: &Array,
        k: &Array,
        v: &Array,
        scale: Option<f64>,
        additive_mask: Option<&Array>,
        nag: AttnNag<'_>,
        plan: AttentionPlan<'_>,
    ) -> Result<Array> {
        crate::nag::attend(
            AttnInputs::new(q, k, v)
                .with_mask(additive_mask.map_or(AttnMask::None, AttnMask::Additive))
                .with_nag(nag),
            AttnPolicy::dense()
                .with_plan(plan)
                .with_scale(scale.map_or(AttnScale::Default, |s| AttnScale::Explicit(s as f32))),
        )
    }

    fn patchify_2d(&self, x: &Array, patch_size: usize, order: PatchOrder) -> Result<Array> {
        patchify_2d(x, patch_size, order)
    }

    fn unpatchify_2d(
        &self,
        tokens: &Array,
        h_patches: usize,
        w_patches: usize,
        patch_size: usize,
        channels: usize,
        order: PatchOrder,
    ) -> Result<Array> {
        unpatchify_2d(tokens, h_patches, w_patches, patch_size, channels, order)
    }

    fn conv2d(
        &self,
        x: &Array,
        weight: &Array,
        bias: Option<&Array>,
        stride: usize,
        padding: usize,
        layout: ConvLayout,
    ) -> Result<Array> {
        crate::patchify::conv2d(x, weight, bias, stride as i32, padding as i32, layout)
    }

    fn apply_rope(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        style: RopeStyle,
        axes: RotationAxes,
        rot_dims: Option<usize>,
        dtype: RopeDtype,
    ) -> Result<Array> {
        crate::rope::apply_rope(
            x,
            crate::rope::RopeTables::new(cos, sin),
            style,
            axes,
            rot_dims.map(|r| r as i32),
            dtype,
        )
    }
}

impl AutodiffBackend for MlxLayerBackend {
    type GradStore = LoraParams;

    fn compute_loss_and_grads<M: ParameterSet<Self>, F>(
        &self,
        model: &mut M,
        mut loss_fn: F,
    ) -> Result<(f32, Self::GradStore)>
    where
        F: FnMut(&Self, &M) -> Result<Array>,
    {
        let orig = model.named_params();
        if orig.is_empty() {
            return Err(Error::Unsupported(
                "mlx autodiff: ParameterSet returned no trainable parameters".into(),
            ));
        }
        let params_map: LoraParams = orig
            .iter()
            .map(|p| (Rc::<str>::from(p.name.as_str()), p.tensor.clone()))
            .collect();
        let res = self.with_op_mode(OpMode::Composable, || {
            let mut grad_fn = keyed_value_and_grad(|p: LoraParams, _: i32| {
                let updates: Vec<(&str, Array)> =
                    p.iter().map(|(k, v)| (k.as_ref(), v.clone())).collect();
                model
                    .update_params(&updates)
                    .map_err(|e| Exception::custom(e.to_string()))?;
                let loss = loss_fn(self, model).map_err(|e| Exception::custom(e.to_string()))?;
                Ok(vec![loss])
            });
            grad_fn(params_map, 0).map_err(Error::from)
        });
        let orig_refs: Vec<(&str, Array)> = orig
            .iter()
            .map(|p| (p.name.as_str(), p.tensor.clone()))
            .collect();
        let restore = model.update_params(&orig_refs);
        let (values, grads) = res?;
        restore?;
        let loss = values
            .into_iter()
            .next()
            .ok_or_else(|| Error::Msg("mlx autodiff: loss_fn returned no loss scalar".into()))?;
        let loss_f32 = if loss.dtype() == MlxDtype::Float32 {
            loss
        } else {
            loss.as_dtype(MlxDtype::Float32)?
        };
        let policy = MlxExecPolicy::new();
        policy.materialize_all(std::iter::once(&loss_f32).chain(grads.values()))?;
        Ok((loss_f32.item::<f32>(), grads))
    }

    #[inline]
    fn grad_of(
        &self,
        grads: &Self::GradStore,
        name: &str,
        _tensor: &Array,
    ) -> Result<Option<Array>> {
        Ok(grads.get(name).cloned())
    }

    #[inline]
    fn checkpointed<F>(&self, body: F) -> Result<Array>
    where
        F: FnOnce() -> Result<Array>,
    {
        self.with_op_mode(OpMode::Composable, body)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeat_handles_zero_count_and_rank_padding_on_cpu_stream() {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let b = MlxLayerBackend;
            let x = Array::from_slice(&[1.0f32, 2.0, 3.0], &[3]);
            let padded = b.repeat(&x, &[2, 2]).unwrap();
            assert_eq!(padded.shape(), &[2, 6]);
            let zeroed = b.repeat(&x, &[0]).unwrap();
            assert_eq!(zeroed.shape(), &[0]);
        });
    }

    #[test]
    fn layer_backend_nag_matches_shared_op() {
        let ramp = |shape: [i32; 4], step: f32| {
            let values: Vec<f32> = (0..shape.iter().product::<i32>())
                .map(|i| (i as f32 * step).sin())
                .collect();
            Array::from_slice(&values, &shape)
        };
        let bits = |a: &Array| -> Vec<u32> {
            let flat = a.reshape(&[-1]).unwrap();
            flat.as_slice::<f32>().iter().map(|x| x.to_bits()).collect()
        };
        let layout = gen_core::nag::NagLayout::cached_prefix(3, 7, 2).unwrap();
        let config = gen_core::NagConfig {
            negative_prompt: "blur".into(),
            ..Default::default()
        };
        let nag = AttnNag {
            layout: &layout,
            config: &config,
        };
        let q = ramp([1, 2, 7, 64], 0.37);
        let k = ramp([1, 2, 12, 64], 0.53);
        let v = ramp([1, 2, 12, 64], 0.71);
        let mask = ramp([1, 1, 7, 12], 1.3);
        let cancel = crate::CancelFlag::new();
        let plan = AttentionPlan::UNBOUNDED.with_cancel(&cancel);
        let backend = |scale: Option<f64>, mask: Option<&Array>| {
            MlxLayerBackend.sdpa_bhsd_nag(&q, &k, &v, scale, mask, nag, plan)
        };

        let shared = |scale: AttnScale, mask: AttnMask<'_>| {
            crate::nag::attend(
                AttnInputs::new(&q, &k, &v).with_mask(mask).with_nag(nag),
                AttnPolicy::dense().with_scale(scale),
            )
            .unwrap()
        };
        let masked = shared(AttnScale::Default, AttnMask::Additive(&mask));
        let unmasked = shared(AttnScale::Explicit(0.25), AttnMask::None);
        assert_eq!(
            bits(&backend(None, Some(&mask)).unwrap()),
            bits(&masked),
            "default scale with a packed mask"
        );
        assert_eq!(bits(&backend(Some(0.25), None).unwrap()), bits(&unmasked));
        assert_ne!(bits(&masked), bits(&unmasked));

        cancel.cancel();
        assert!(matches!(backend(None, None), Err(Error::Canceled)));
        let undeclared = crate::nag::attend(AttnInputs::new(&q, &k, &v), AttnPolicy::dense());
        assert!(matches!(undeclared, Err(Error::Unsupported(_))));
    }

    #[test]
    #[ignore = "dispatched layer-backend kernel proof"]
    fn rms_norm_and_adaln_honor_all_norm_dtypes_on_cpu_stream() {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let b = MlxLayerBackend;
            let x = Array::from_slice(&[1.0f32, -2.0, 0.5, 4.0], &[1, 1, 4])
                .as_dtype(MlxDtype::Bfloat16)
                .unwrap();
            let row = Array::from_slice(&[0.25f32, -0.5, 0.125, 0.75], &[1, 4])
                .as_dtype(MlxDtype::Bfloat16)
                .unwrap();
            for (mode, want) in [
                (NormDtype::Native, MlxDtype::Bfloat16),
                (NormDtype::F32RoundTrip, MlxDtype::Bfloat16),
                (NormDtype::PromoteToF32, MlxDtype::Float32),
                (NormDtype::EagerF32, MlxDtype::Float32),
            ] {
                let r = b.rms_norm(&x, None, 1e-6, mode).unwrap();
                let ar = b.adaln_rms_no_affine(&x, &row, &row, 1e-6, mode).unwrap();
                let al = b.adaln_layer_no_affine(&x, &row, &row, 1e-6, mode).unwrap();
                mlx_rs::transforms::eval([&r, &ar, &al]).unwrap();
                assert_eq!(r.dtype(), want);
                assert_eq!(ar.dtype(), want);
                assert_eq!(al.dtype(), want);
            }
        });
    }
}
