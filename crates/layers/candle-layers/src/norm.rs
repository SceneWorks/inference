//! Shared normalization primitives and layer modules for Candle (`SW-6987` / `BACK-4`).
//!
//! Matching API to `mlx_layers::norm`:
//! - Free functions: [`rms_norm`], [`rms_norm_reference`], [`rms_norm_residual`],
//!   [`rms_norm_unscaled`], [`rms_norm_f32`], [`rms_norm_with_dtype`], [`layer_norm`],
//!   [`layer_norm_no_affine`], [`group_norm`].
//! - Parameterized layers: [`RmsNorm`], [`LayerNorm`], [`GroupNorm`], [`QkNorm`].

use candle_core::{DType, Result, Tensor};
pub use gen_core::layer_kit::{NormDtype, QkNormPlacement};

/// RMSNorm: `x / sqrt(mean(x²) + eps) * weight`, computed in `f32` and cast back to `x`'s dtype.
///
/// On CUDA builds with the fused decode path enabled (`crate::fused`), dispatches the single
/// fused NVRTC kernel (`candle_quant_kernels::fused_decode::rms_norm`), falling back transparently
/// to [`rms_norm_reference`] otherwise.
pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    if crate::op_mode::any_composable(&[x, weight]) {
        crate::fused::note_reference(crate::fused::REASON_COMPOSABLE);
        return rms_norm_reference(x, weight, eps);
    }
    #[cfg(feature = "cuda")]
    if crate::fused::try_fused() {
        if let Some(out) =
            crate::fused::outcome(candle_quant_kernels::fused_decode::rms_norm(x, weight, eps))
        {
            return out.map_err(|e| candle_core::Error::Msg(e.to_string()));
        }
    }
    #[cfg(not(feature = "cuda"))]
    crate::fused::note_not_attempted();
    rms_norm_reference(x, weight, eps)
}

/// Reference RMSNorm op chain: `x / sqrt(mean(x²) + eps) * weight` in `f32`, cast back to `x`'s
/// original dtype (bit-identical oracle for [`rms_norm`]).
pub fn rms_norm_reference(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let orig = x.dtype();
    let xf = x.to_dtype(DType::F32)?;
    let last = xf.rank() - 1;
    let mean = xf.sqr()?.mean_keepdim(last)?;
    let denom = (mean + eps)?.sqrt()?;
    let normed = xf.broadcast_div(&denom)?;
    let wf = weight.to_dtype(DType::F32)?;
    normed.broadcast_mul(&wf)?.to_dtype(orig)
}

/// Fused residual add + RMSNorm: `h = x + residual`, `normed = rms_norm(h, weight, eps)`,
/// returning `(h, normed)`.
pub fn rms_norm_residual(
    x: &Tensor,
    residual: &Tensor,
    weight: &Tensor,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    if crate::op_mode::any_composable(&[x, residual, weight]) {
        crate::fused::note_reference(crate::fused::REASON_COMPOSABLE);
        let h = x.broadcast_add(residual)?;
        let normed = rms_norm_reference(&h, weight, eps)?;
        return Ok((h, normed));
    }
    #[cfg(feature = "cuda")]
    if crate::fused::try_fused() {
        if let Some(out) = crate::fused::outcome(
            candle_quant_kernels::fused_decode::rms_norm_residual(x, residual, weight, eps),
        ) {
            return out.map_err(|e| candle_core::Error::Msg(e.to_string()));
        }
    }
    #[cfg(not(feature = "cuda"))]
    crate::fused::note_not_attempted();
    let h = x.broadcast_add(residual)?;
    let normed = rms_norm_reference(&h, weight, eps)?;
    Ok((h, normed))
}

/// Scale-free RMSNorm: `x / sqrt(mean(x²) + eps)` in `f32`, cast back to `x`'s original dtype.
pub fn rms_norm_unscaled(x: &Tensor, eps: f64) -> Result<Tensor> {
    let orig = x.dtype();
    let xf = x.to_dtype(DType::F32)?;
    let last = xf.rank() - 1;
    let mean = xf.sqr()?.mean_keepdim(last)?;
    let denom = (mean + eps)?.sqrt()?;
    xf.broadcast_div(&denom)?.to_dtype(orig)
}

/// Composable RMSNorm that casts the f32-normalized activation back to `x.dtype()` **before**
/// multiplying `weight` (matching `candle_gen::train::norm::rms_norm_cast_before_weight` and
/// `candle_nn::ops::rms_norm_slow` rounding boundaries).
pub fn rms_norm_cast_before_weight(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    rms_norm_unscaled(x, eps)?.broadcast_mul(weight)
}

/// RMSNorm via `candle_nn::ops::rms_norm` (or differentiable composable `rms_norm_slow` when
/// [`crate::op_mode::OpMode::Composable`] is active or operands are gradient-tracked) computed in
/// `f32` and cast back to `x`'s original dtype.
pub fn rms_norm_f32(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let orig = x.dtype();
    let composable = crate::op_mode::any_composable(&[x, weight]);
    let xf = x.to_dtype(DType::F32)?.contiguous()?;
    let wf = weight.to_dtype(DType::F32)?.contiguous()?;
    let normed = if composable {
        candle_nn::ops::rms_norm_slow(&xf, &wf, eps as f32)?
    } else {
        candle_nn::ops::rms_norm(&xf, &wf, eps as f32)?
    };
    if normed.dtype() == orig {
        Ok(normed)
    } else {
        normed.to_dtype(orig)
    }
}

/// RMSNorm over the last axis under an explicit [`NormDtype`] precision policy (shared by
/// [`crate::qkv`] and [`RmsNorm`]).
pub fn rms_norm_with_dtype(
    x: &Tensor,
    weight: &Tensor,
    eps: f64,
    dtype: NormDtype,
) -> Result<Tensor> {
    let composable = crate::op_mode::any_composable(&[x, weight]);
    let run_op = |xv: &Tensor, wv: &Tensor| {
        if composable {
            candle_nn::ops::rms_norm_slow(xv, wv, eps as f32)
        } else {
            candle_nn::ops::rms_norm(xv, wv, eps as f32)
        }
    };
    match dtype {
        NormDtype::Native => {
            let dt = x.dtype();
            run_op(&x.contiguous()?, &weight.to_dtype(dt)?.contiguous()?)
        }
        NormDtype::PromoteToF32 => run_op(
            &x.to_dtype(DType::F32)?.contiguous()?,
            &weight.to_dtype(DType::F32)?.contiguous()?,
        ),
        NormDtype::F32RoundTrip => rms_norm_f32(x, weight, eps),
        NormDtype::EagerF32 => {
            let xf = x.to_dtype(DType::F32)?;
            let last = xf.rank() - 1;
            let mean = xf.sqr()?.mean_keepdim(last)?;
            let denom = (mean + eps)?.sqrt()?;
            let normed = xf.broadcast_div(&denom)?;
            normed.broadcast_mul(&weight.to_dtype(DType::F32)?)
        }
    }
}

/// LayerNorm over the last axis: `(x - mean) / sqrt(var + eps)` with optional affine `weight` and
/// `bias`, computed in `f32` and cast back to `x`'s dtype.
pub fn layer_norm(
    x: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
) -> Result<Tensor> {
    let orig = x.dtype();
    let xf = x.to_dtype(DType::F32)?;
    let last = xf.rank() - 1;
    let mean = xf.mean_keepdim(last)?;
    let centered = xf.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(last)?;
    let denom = (var + eps)?.sqrt()?;
    let mut normed = centered.broadcast_div(&denom)?;
    if let Some(w) = weight {
        normed = normed.broadcast_mul(&w.to_dtype(DType::F32)?)?;
    }
    if let Some(b) = bias {
        normed = normed.broadcast_add(&b.to_dtype(DType::F32)?)?;
    }
    if normed.dtype() == orig {
        Ok(normed)
    } else {
        normed.to_dtype(orig)
    }
}

/// Affine-free LayerNorm (`weight = None, bias = None`) computed in `f32` and cast back to `x`'s
/// original dtype.
pub fn layer_norm_no_affine(x: &Tensor, eps: f64) -> Result<Tensor> {
    layer_norm(x, None, None, eps)
}

/// PyTorch-compatible GroupNorm over channels-first NCHW / NCDHW `x` (`[B, C, ...]`, `weight` and
/// `bias` of shape `[C]`), computed in `f32` and cast back to `x`'s original dtype.
pub fn group_norm(
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    num_groups: usize,
    eps: f64,
) -> Result<Tensor> {
    let dims = x.dims();
    if dims.len() < 2 {
        candle_core::bail!("group_norm: expected rank >= 2 tensor, got shape {dims:?}");
    }
    let b = dims[0];
    let c = dims[1];
    if num_groups == 0 || !c.is_multiple_of(num_groups) {
        candle_core::bail!(
            "group_norm: channel count {c} not divisible by num_groups {num_groups}"
        );
    }
    let orig = x.dtype();
    let rest: usize = dims[2..].iter().product::<usize>().max(1);
    let group_elems = (c / num_groups) * rest;
    let xf = x.to_dtype(DType::F32)?.contiguous()?;
    let g = xf.reshape((b, num_groups, group_elems))?;
    let mean = g.mean_keepdim(2)?;
    let centered = g.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(2)?;
    let denom = (var + eps)?.sqrt()?;
    let normed = centered.broadcast_div(&denom)?.reshape(dims)?;

    let mut affine_shape = vec![1usize; dims.len()];
    affine_shape[1] = c;
    let wf = weight
        .to_dtype(DType::F32)?
        .reshape(affine_shape.as_slice())?;
    let bf = bias
        .to_dtype(DType::F32)?
        .reshape(affine_shape.as_slice())?;
    let out = normed.broadcast_mul(&wf)?.broadcast_add(&bf)?;
    if out.dtype() == orig {
        Ok(out)
    } else {
        out.to_dtype(orig)
    }
}

/// Parameterized RMSNorm layer with optional learned scale and explicit [`NormDtype`] policy.
#[derive(Clone, Debug)]
pub struct RmsNorm {
    weight: Option<Tensor>,
    eps: f64,
    dtype: NormDtype,
}

impl RmsNorm {
    pub fn new(weight: Tensor, eps: f64) -> Self {
        Self {
            weight: Some(weight),
            eps,
            dtype: NormDtype::F32RoundTrip,
        }
    }

    pub fn unscaled(eps: f64) -> Self {
        Self {
            weight: None,
            eps,
            dtype: NormDtype::F32RoundTrip,
        }
    }

    pub fn with_dtype(mut self, dtype: NormDtype) -> Self {
        self.dtype = dtype;
        self
    }

    pub fn weight(&self) -> Option<&Tensor> {
        self.weight.as_ref()
    }

    pub fn eps(&self) -> f64 {
        self.eps
    }

    pub fn dtype_policy(&self) -> NormDtype {
        self.dtype
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match &self.weight {
            Some(w) => rms_norm_with_dtype(x, w, self.eps, self.dtype),
            None => match self.dtype {
                NormDtype::Native | NormDtype::F32RoundTrip => rms_norm_unscaled(x, self.eps),
                NormDtype::PromoteToF32 | NormDtype::EagerF32 => {
                    let xf = x.to_dtype(DType::F32)?;
                    let last = xf.rank() - 1;
                    let mean = xf.sqr()?.mean_keepdim(last)?;
                    let denom = (mean + self.eps)?.sqrt()?;
                    xf.broadcast_div(&denom)
                }
            },
        }
    }
}

/// Parameterized LayerNorm layer with optional affine `weight` and `bias`.
#[derive(Clone, Debug)]
pub struct LayerNorm {
    weight: Option<Tensor>,
    bias: Option<Tensor>,
    eps: f64,
}

impl LayerNorm {
    pub fn new(weight: Option<Tensor>, bias: Option<Tensor>, eps: f64) -> Self {
        Self { weight, bias, eps }
    }

    pub fn no_affine(eps: f64) -> Self {
        Self {
            weight: None,
            bias: None,
            eps,
        }
    }

    pub fn weight(&self) -> Option<&Tensor> {
        self.weight.as_ref()
    }

    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    pub fn eps(&self) -> f64 {
        self.eps
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        layer_norm(x, self.weight.as_ref(), self.bias.as_ref(), self.eps)
    }
}

/// Parameterized channels-first GroupNorm layer.
#[derive(Clone, Debug)]
pub struct GroupNorm {
    weight: Tensor,
    bias: Tensor,
    num_groups: usize,
    eps: f64,
}

impl GroupNorm {
    pub fn new(weight: Tensor, bias: Tensor, num_groups: usize, eps: f64) -> Self {
        Self {
            weight,
            bias,
            num_groups,
            eps,
        }
    }

    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub fn bias(&self) -> &Tensor {
        &self.bias
    }

    pub fn num_groups(&self) -> usize {
        self.num_groups
    }

    pub fn eps(&self) -> f64 {
        self.eps
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        group_norm(x, &self.weight, &self.bias, self.num_groups, self.eps)
    }
}

/// Paired Q/K normalization module with placement and precision policy.
#[derive(Clone, Debug)]
pub struct QkNorm {
    q: Option<RmsNorm>,
    k: Option<RmsNorm>,
    placement: QkNormPlacement,
}

impl QkNorm {
    pub fn new(q: Option<RmsNorm>, k: Option<RmsNorm>, placement: QkNormPlacement) -> Self {
        Self { q, k, placement }
    }

    pub fn per_head(q_weight: Tensor, k_weight: Tensor, eps: f64) -> Self {
        Self {
            q: Some(RmsNorm::new(q_weight, eps)),
            k: Some(RmsNorm::new(k_weight, eps)),
            placement: QkNormPlacement::PerHeadPostSplit,
        }
    }

    pub fn full_dim_pre_split(q_weight: Tensor, k_weight: Tensor, eps: f64) -> Self {
        Self {
            q: Some(RmsNorm::new(q_weight, eps)),
            k: Some(RmsNorm::new(k_weight, eps)),
            placement: QkNormPlacement::FullDimPreSplit,
        }
    }

    pub fn with_dtype(mut self, dtype: NormDtype) -> Self {
        self.q = self.q.map(|n| n.with_dtype(dtype));
        self.k = self.k.map(|n| n.with_dtype(dtype));
        self
    }

    pub fn placement(&self) -> QkNormPlacement {
        self.placement
    }

    pub fn apply_q(&self, q: &Tensor) -> Result<Tensor> {
        match &self.q {
            Some(n) => n.forward(q),
            None => Ok(q.clone()),
        }
    }

    pub fn apply_k(&self, k: &Tensor) -> Result<Tensor> {
        match &self.k {
            Some(n) => n.forward(k),
            None => Ok(k.clone()),
        }
    }

    pub fn apply_qk(&self, q: &Tensor, k: &Tensor) -> Result<(Tensor, Tensor)> {
        Ok((self.apply_q(q)?, self.apply_k(k)?))
    }
}
