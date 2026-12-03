//! Spatial aggregation head — MMAudio's `SpatialTransformerEncoderLayer` (a `BaseEncoderLayer`,
//! itself a pre-norm `nn.TransformerEncoderLayer` with a prepended learnable CLS token whose output
//! is returned). It pools the 14×14 spatial grid of every temporal frame into one 768-d vector.
//!
//! PyTorch stores the MHA projection as fused `in_proj_weight (3D, D)` / `in_proj_bias (3D)` plus an
//! `out_proj` Linear; we slice the fused tensors into per-Q/K/V weights. `norm_first=True` and
//! `activation=nn.GELU()` (erf) are transcribed from MMAudio's `transf_enc_layer_kwargs`.

use candle_audio::candle_core::{Result as CResult, Tensor, D};
use candle_audio::{linear, Linear};
use candle_nn::{layer_norm, LayerNorm, Module, VarBuilder};

use crate::config;
use crate::preprocess::softmax_last;

/// PyTorch multi-head attention stores its fused input projection under a bare weight name.
pub(crate) fn attention_in_projection(vb: &VarBuilder, width: usize) -> CResult<Linear> {
    let dims = (3 * width, width);
    let key = if vb.contains_tensor("in_proj.weight") {
        "in_proj.weight"
    } else {
        "in_proj_weight"
    };
    let native = vb.native_linear_weight_with_shape(key, Some(dims))?;
    let dtype = native
        .as_ref()
        .and_then(|op| op.checkpoint_bias_dtype())
        .unwrap_or(vb.dtype());
    let bias = vb.to_dtype(dtype).get(
        3 * width,
        if vb.contains_tensor("in_proj.bias") {
            "in_proj.bias"
        } else {
            "in_proj_bias"
        },
    )?;
    let in_proj = match native {
        Some(op) if op.dims() == dims => Linear::from_native(op, Some(bias)),
        Some(op) => candle_audio::candle_core::bail!(
            "attention in_proj expected {dims:?}, got {:?}",
            op.dims()
        ),
        None => Linear::new(vb.get(dims, key)?, Some(bias)),
    };
    Ok(in_proj)
}

/// A pre-norm transformer encoder layer with a CLS token, applied per frame to pool spatial tokens.
pub struct SpatialAggLayer {
    cls_token: Tensor, // (1, 1, D)
    in_proj: Linear,
    out_proj: Linear, // D → D
    linear1: Linear,  // D → 4D
    linear2: Linear,  // 4D → D
    norm1: LayerNorm, // pre-attn norm
    norm2: LayerNorm, // pre-ff norm
}

impl SpatialAggLayer {
    pub fn load(vb: VarBuilder) -> CResult<Self> {
        let d = config::EMBED_DIM;
        Ok(Self {
            cls_token: vb.get((1, 1, d), "cls_token")?,
            in_proj: attention_in_projection(&vb.pp("self_attn"), d)?,
            out_proj: linear(d, d, vb.pp("self_attn").pp("out_proj"))?,
            linear1: linear(d, config::MLP_HIDDEN, vb.pp("linear1"))?,
            linear2: linear(config::MLP_HIDDEN, d, vb.pp("linear2"))?,
            norm1: layer_norm(d, config::LN_EPS, vb.pp("norm1"))?,
            norm2: layer_norm(d, config::LN_EPS, vb.pp("norm2"))?,
        })
    }

    /// Multi-head self-attention over `(B, N, D)` using the fused in-projection.
    fn self_attn(&self, x: &Tensor) -> CResult<Tensor> {
        let (b, n, d) = x.dims3()?;
        let h = config::NUM_HEADS;
        let hd = config::HEAD_DIM;
        // Fused projection then split rows into Q/K/V.
        let proj = self.in_proj.forward(x)?; // (B, N, 3D)
        let q = proj.narrow(2, 0, d)?;
        let k = proj.narrow(2, d, d)?;
        let v = proj.narrow(2, 2 * d, d)?;
        let shape = |t: &Tensor| -> CResult<Tensor> {
            t.reshape((b, n, h, hd))?.transpose(1, 2)?.contiguous()
        };
        let q = shape(&q)?;
        let k = shape(&k)?;
        let v = shape(&v)?;
        let scale = (hd as f64).powf(-0.5);
        let sim = (q.matmul(&k.transpose(D::Minus1, D::Minus2)?.contiguous()?)? * scale)?;
        let attn =
            softmax_last(&sim).map_err(|e| candle_audio::candle_core::Error::Msg(e.to_string()))?;
        let ctx = attn.matmul(&v)?; // (B, h, N, hd)
        let ctx = ctx.transpose(1, 2)?.contiguous()?.reshape((b, n, d))?;
        __model_proof_output!(self.out_proj.forward(&ctx))
    }

    fn ff(&self, x: &Tensor) -> CResult<Tensor> {
        let x = __model_proof_output!(self.linear1.forward(x))?.gelu_erf()?;
        __model_proof_output!(self.linear2.forward(&x))
    }

    /// `x`: `(B, seq, D)` spatial tokens. Prepends CLS, runs the pre-norm encoder layer, returns the
    /// CLS output `(B, D)`.
    pub fn forward(&self, x: &Tensor) -> CResult<Tensor> {
        let (b, _seq, d) = x.dims3()?;
        let cls = self.cls_token.broadcast_as((b, 1, d))?;
        let x = Tensor::cat(&[&cls, x], 1)?; // (B, 1+seq, D)
                                             // norm_first: x = x + sa(norm1(x)); x = x + ff(norm2(x))
        let x = (&x + self.self_attn(&__model_proof_output!(self.norm1.forward(&x))?)?)?;
        let x = (&x + self.ff(&__model_proof_output!(self.norm2.forward(&x))?)?)?;
        // Return the CLS token representation.
        x.narrow(1, 0, 1)?.squeeze(1)
    }
}
