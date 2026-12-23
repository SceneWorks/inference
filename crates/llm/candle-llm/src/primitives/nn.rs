//! Neural-net leaves the decoders compose: linear projection, RMSNorm, the SiLU activation, the
//! embedding gather, and the host token-id → `Tensor` lift.
//!
//! Weights follow the HF convention — stored `[out, in]` — so [`linear`] is `x @ wᵀ` via
//! [`candle_nn::Linear`] (which broadcasts the weight over batch dims; no bias on Llama/Qwen).
//! [`rms_norm`] is hand-rolled and upcasts to f32 internally (matching `candle-transformers`'
//! `RmsNorm` and `mlx_rs::fast::rms_norm`) so bf16 decoders stay numerically stable.

use candle_core::{DType, Device, Tensor};
use candle_nn::{Linear, Module};

use crate::error::{Error, Result};
use crate::primitives::fused;

/// `x @ weightᵀ (+ bias)`. `weight` is `[out, in]` (HF layout); `x` is `[..., in]`.
pub fn linear(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let lin = Linear::new(weight.clone(), bias.cloned());
    Ok(__model_proof_output!(lin.forward(x))?)
}

/// RMSNorm: `x / sqrt(mean(x²) + eps) * weight` (delegated to [`candle_layers::norm::rms_norm`]).
pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    Ok(candle_layers::norm::rms_norm(x, weight, eps)?)
}

/// `h = x + residual` followed by `rms_norm(h, weight, eps)` (delegated to
/// [`candle_layers::norm::rms_norm_residual`]).
pub fn rms_norm_residual(
    x: &Tensor,
    residual: &Tensor,
    weight: &Tensor,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    Ok(candle_layers::norm::rms_norm_residual(
        x, residual, weight, eps,
    )?)
}

/// SwiGLU gate: `silu(gate) * up` (delegated to [`candle_layers::mlp::swiglu`]).
pub fn swiglu(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    Ok(candle_layers::mlp::swiglu(gate, up)?)
}

/// [`swiglu`] with [`silu_round_once`], one launch on CUDA.
pub fn swiglu_round_once(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    if let Some(out) = fused::attempt(&[gate, up], || {
        candle_quant_kernels::fused_decode::swiglu_round_once(gate, up)
    }) {
        return out;
    }
    #[cfg(not(feature = "cuda"))]
    fused::note_not_attempted();
    let silu = silu_round_once(gate)?;
    #[cfg(all(test, feature = "model-inference-proof", feature = "cuda"))]
    crate::models::llama::glimmer_training::forward::observe(&[("silu", &silu)]);
    Ok(silu.broadcast_mul(up)?)
}

/// The RMSNorm op chain (delegated to [`candle_layers::norm::rms_norm_reference`]).
pub fn rms_norm_reference(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    Ok(candle_layers::norm::rms_norm_reference(x, weight, eps)?)
}

/// **Scale-free** RMSNorm (delegated to [`candle_layers::norm::rms_norm_unscaled`]).
pub fn rms_norm_unscaled(x: &Tensor, eps: f64) -> Result<Tensor> {
    Ok(candle_layers::norm::rms_norm_unscaled(x, eps)?)
}

/// SiLU / swish activation (delegated to [`candle_layers::mlp::silu`]).
pub fn silu(x: &Tensor) -> Result<Tensor> {
    Ok(candle_layers::mlp::silu(x)?)
}

/// [`silu`] computed in f32 and rounded to `x`'s dtype once, which is how PyTorch computes it of a
/// bf16 or f16 tensor. Candle's own kernels for those round after every step of `x / (1 + exp(-x))`.
pub fn silu_round_once(x: &Tensor) -> Result<Tensor> {
    Ok(silu(&x.to_dtype(DType::F32)?)?.to_dtype(x.dtype())?)
}

/// The sigmoid, computed as in [`silu_round_once`].
pub fn sigmoid_round_once(x: &Tensor) -> Result<Tensor> {
    Ok(candle_nn::ops::sigmoid(&x.to_dtype(DType::F32)?)?.to_dtype(x.dtype())?)
}

/// GeLU, tanh approximation (delegated to [`candle_layers::mlp::gelu_tanh`]).
pub fn gelu(x: &Tensor) -> Result<Tensor> {
    Ok(candle_layers::mlp::gelu_tanh(x)?)
}

/// GeLU, exact erf form (delegated to [`candle_layers::mlp::gelu_exact`]).
pub fn gelu_erf(x: &Tensor) -> Result<Tensor> {
    Ok(candle_layers::mlp::gelu_exact(x)?)
}

/// LayerNorm over the last axis (delegated to [`candle_layers::norm::layer_norm`]).
pub fn layer_norm(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f64) -> Result<Tensor> {
    Ok(candle_layers::norm::layer_norm(
        x,
        Some(weight),
        Some(bias),
        eps,
    )?)
}

/// 2-D convolution of an NCHW input (delegated to [`candle_layers::patchify::conv2d`]).
pub fn conv2d(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: usize,
    padding: usize,
) -> Result<Tensor> {
    Ok(candle_layers::patchify::conv2d(
        x,
        weight,
        bias,
        stride,
        padding,
        candle_layers::patchify::ConvLayout::Nchw,
    )?)
}

/// Logit soft-cap `cap · tanh(x / cap)` (delegated to [`candle_layers::mlp::soft_cap`]).
pub fn soft_cap(x: &Tensor, cap: f32) -> Result<Tensor> {
    Ok(candle_layers::mlp::soft_cap(x, cap)?)
}

/// Embedding gather: rows of `weight` (`[vocab, hidden]`) selected by `ids` (`[batch, seq]`, u32),
/// returning `[batch, seq, hidden]`. The result keeps `weight`'s dtype.
pub fn embed(weight: &Tensor, ids: &Tensor) -> Result<Tensor> {
    let (b, s) = ids.dims2()?;
    let hidden = weight.dim(1)?;
    let flat = ids.flatten_all()?;
    let gathered = weight.index_select(&flat, 0)?;
    Ok(gathered.reshape((b, s, hidden))?)
}

/// Lift a host token-id slice into a batch-1 `[1, len]` u32 `Tensor` on `device`.
pub fn input_ids(ids: &[i32], device: &Device) -> Result<Tensor> {
    let data: Vec<u32> = ids.iter().map(|&i| i as u32).collect();
    Ok(Tensor::from_vec(data, (1, ids.len()), device)?)
}

/// Lift equal-length host token-id rows into a `[batch, len]` u32 `Tensor` on `device`.
pub fn input_ids_batch(rows: &[&[i32]], device: &Device) -> Result<Tensor> {
    let batch = rows.len();
    if batch == 0 {
        return Err(Error::Msg("input_ids_batch: no rows".into()));
    }
    let len = rows[0].len();
    let mut flat: Vec<u32> = Vec::with_capacity(batch * len);
    for (i, r) in rows.iter().enumerate() {
        if r.len() != len {
            return Err(Error::Msg(format!(
                "input_ids_batch: row {i} has length {} != {len}",
                r.len()
            )));
        }
        flat.extend(r.iter().map(|&i| i as u32));
    }
    Ok(Tensor::from_vec(flat, (batch, len), device)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn linear_matches_manual_matmul() {
        // x: [1,2], w: [3,2] (out=3, in=2). y = x @ w.t() -> [1,3].
        let x = Tensor::from_vec(vec![1.0f32, 2.0], (1, 2), &Device::Cpu).unwrap();
        let w =
            Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0], (3, 2), &Device::Cpu).unwrap();
        let y = linear(&x, &w, None).unwrap();
        assert_eq!(y.dims(), &[1, 3]);
        let h = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(h, vec![1.0, 2.0, 3.0]); // [x0, x1, x0+x1]

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED primitives::nn::tests::linear_matches_manual_matmul"
        );
    }

    #[test]
    fn embed_gathers_rows() {
        // vocab 3, hidden 2: row0=[0,1] row1=[2,3] row2=[4,5]
        let w =
            Tensor::from_vec(vec![0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0], (3, 2), &Device::Cpu).unwrap();
        let ids = input_ids(&[2, 0], &Device::Cpu).unwrap();
        let e = embed(&w, &ids).unwrap();
        assert_eq!(e.dims(), &[1, 2, 2]);
        let h = e.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(h, vec![4.0, 5.0, 0.0, 1.0]);
    }

    #[test]
    fn input_ids_batch_shapes() {
        let a = [1, 2, 3];
        let b = [4, 5, 6];
        let arr = input_ids_batch(&[&a, &b], &Device::Cpu).unwrap();
        assert_eq!(arr.dims(), &[2, 3]);
    }

    #[test]
    fn input_ids_batch_rejects_ragged() {
        let a = [1, 2, 3];
        let b = [4, 5];
        assert!(input_ids_batch(&[&a, &b], &Device::Cpu).is_err());
    }

    #[test]
    fn layer_norm_zero_mean_unit_var() {
        // [1,2,3,4]: mean 2.5, var 1.25, eps tiny ⇒ normalized has mean ~0, then *1 + 0.
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 4), &Device::Cpu).unwrap();
        let w = Tensor::ones((4,), DType::F32, &Device::Cpu).unwrap();
        let b = Tensor::zeros((4,), DType::F32, &Device::Cpu).unwrap();
        let y = layer_norm(&x, &w, &b, 1e-6).unwrap();
        let h = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let mean: f32 = h.iter().sum::<f32>() / 4.0;
        assert!(mean.abs() < 1e-4, "mean {mean}");
        // Symmetric about center: first and last are negatives of each other.
        assert!((h[0] + h[3]).abs() < 1e-4);
        assert!(h[0] < 0.0 && h[3] > 0.0);
    }

    #[test]
    fn conv2d_patchifies_with_stride() {
        // 1x1x4x4 input, a 1x1x2x2 averaging kernel at stride 2 ⇒ 1x1x2x2 of 2x2-block sums.
        let x = Tensor::from_vec(
            (0..16).map(|v| v as f32).collect::<Vec<_>>(),
            (1, 1, 4, 4),
            &Device::Cpu,
        )
        .unwrap();
        let k = Tensor::ones((1, 1, 2, 2), DType::F32, &Device::Cpu).unwrap();
        let y = conv2d(&x, &k, None, 2, 0).unwrap();
        assert_eq!(y.dims(), &[1, 1, 2, 2]);
        let h = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // top-left 2x2 block = 0+1+4+5 = 10; top-right = 2+3+6+7 = 18; etc.
        assert_eq!(h, vec![10.0, 18.0, 42.0, 50.0]);
    }

    #[test]
    fn conv2d_adds_bias_per_channel() {
        let x = Tensor::zeros((1, 1, 2, 2), DType::F32, &Device::Cpu).unwrap();
        let k = Tensor::ones((3, 1, 1, 1), DType::F32, &Device::Cpu).unwrap();
        let b = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], (3,), &Device::Cpu).unwrap();
        let y = conv2d(&x, &k, Some(&b), 1, 0).unwrap();
        assert_eq!(y.dims(), &[1, 3, 2, 2]);
        let h = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(
            h,
            vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0]
        );
    }

    #[test]
    fn rms_norm_unit_weight_normalizes() {
        // A constant vector normalizes to ~1 per element (rms == value).
        let x = Tensor::from_vec(vec![2.0f32, 2.0, 2.0, 2.0], (1, 4), &Device::Cpu).unwrap();
        let w = Tensor::ones((4,), DType::F32, &Device::Cpu).unwrap();
        let y = rms_norm(&x, &w, 1e-6).unwrap();
        let h = y.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for v in h {
            assert!((v - 1.0).abs() < 1e-3, "{v}");
        }
    }
}
