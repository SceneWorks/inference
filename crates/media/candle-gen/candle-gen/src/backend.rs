//! Shared [`gen_backend::TensorBackend`] and [`gen_backend::LayerBackend`] implementation for
//! Candle (`CandleLayerBackend`, SGA DEC-1c / `SW-7023`).
//!
//! Preserves exact CUDA BF16/F32 fused AdaLN routing (`AdaLnChain::layer(eps).native()`),
//! `AttentionOp::attend_bhsd_budgeted`, and bit-identical F32 LayerNorm / patchify semantics.

use gen_backend::{
    ActivationKind, ConvLayout, DType, LayerBackend, NormDtype, OpMode, PatchOrder, RopeDtype,
    RopeStyle, RotationAxes, TensorBackend,
};

use crate::candle_core::{DType as CandleDType, Device, Tensor, D};
use crate::candle_layers::attention::AttentionOp;
use crate::candle_nn::{ops::softmax_last_dim, Linear, Module};
use crate::exec_policy::CandleExecPolicy;
use crate::{CandleError as Error, CandleLatentOps, Result};

/// Stateless Candle Layer Kit II backend handle executing native CUDA/Metal/CPU Candle ops.
#[derive(Clone, Copy, Debug, Default)]
pub struct CandleLayerBackend;

fn to_candle_dtype(dtype: DType) -> Result<CandleDType> {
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

fn from_candle_dtype(dtype: CandleDType) -> Result<DType> {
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
        Ok(crate::gen_core::guidance::cfg(
            &CandleLatentOps,
            cond,
            uncond,
            guidance,
        )?)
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
    type Linear = Linear;

    fn apply_linear(&self, layer: &Linear, x: &Tensor) -> Result<Tensor> {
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
            None => Ok(crate::norm::rms_norm_unscaled(x, eps)?),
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
        let spec = match norm_dtype {
            NormDtype::Native => crate::modulate::AdaLnChain::layer(eps).native(),
            NormDtype::F32RoundTrip => crate::modulate::AdaLnChain::layer(eps),
            NormDtype::PromoteToF32 | NormDtype::EagerF32 => {
                crate::modulate::AdaLnChain::layer(eps).modulate_in(CandleDType::F32)
            }
        };
        Ok(crate::modulate::adaln_chain(
            x,
            &spec,
            &scale.unsqueeze(1)?,
            &shift.unsqueeze(1)?,
        )?)
    }

    fn adaln_rms_no_affine(
        &self,
        x: &Tensor,
        shift: &Tensor,
        scale: &Tensor,
        eps: f64,
        norm_dtype: NormDtype,
    ) -> Result<Tensor> {
        let mut spec = crate::adaln::AdaLn::rms(eps);
        spec.norm_in_f32 = matches!(
            norm_dtype,
            NormDtype::PromoteToF32 | NormDtype::F32RoundTrip | NormDtype::EagerF32
        );
        Ok(crate::adaln::adaln(
            x,
            &spec,
            &scale.unsqueeze(1)?,
            &shift.unsqueeze(1)?,
        )?)
    }

    fn modulate_affine(
        &self,
        x: &Tensor,
        shift: &Tensor,
        scale: &Tensor,
        _one_matches_scale: bool,
    ) -> Result<Tensor> {
        Ok(crate::adaln::modulate_eager(x, scale, shift)?)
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
        Ok(AttentionOp::attend_bhsd_budgeted(
            q,
            k,
            v,
            s,
            additive_mask,
            softmax_last_dim,
            crate::ATTN_SCORES_BUDGET,
        )?)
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
