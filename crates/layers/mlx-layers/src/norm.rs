//! Shared normalization primitives and layer modules for MLX (`SW-6987` / `BACK-4`).
//!
//! Matching API to `candle_layers::norm`:
//! - Free functions: [`rms_norm`], [`rms_norm_unscaled`], [`rms_norm_f32`], [`rms_norm_with_dtype`],
//!   [`layer_norm`], [`layer_norm_no_affine`], [`group_norm`].
//! - Parameterized layers: [`RmsNorm`], [`LayerNorm`], [`GroupNorm`], [`QkNorm`].

pub use gen_core::layer_kit::{NormDtype, QkNormPlacement};
use mlx_rs::fast::{group_norm_affine, layer_norm as fast_layer_norm, rms_norm as fast_rms_norm};
use mlx_rs::ops::{add, mean_axis, multiply, ones_dtype, rsqrt};
use mlx_rs::{Array, Dtype};

use crate::{
    contiguous_weight, exact_epilogues_enabled, record_exact_epilogue_applied,
    record_exact_epilogue_fallback, Error, Result,
};

const EXACT_GROUP_NORM_AFFINE: &str = "group_norm_affine";

/// RMSNorm via MLX's fused kernel: `x / rms(x) * weight`.
///
/// Validates that `weight` is 1-D with length matching `x`'s last dimension before backend
/// dispatch.
pub fn rms_norm(x: &Array, weight: &Array, eps: f32) -> Result<Array> {
    let x_shape = x.shape();
    let weight_shape = weight.shape();
    let x_width = x_shape.last().copied().unwrap_or_default();
    if weight_shape.len() != 1 || weight_shape[0] != x_width {
        return Err(Error::Msg(format!(
            "rms_norm width mismatch: activation shape {x_shape:?}, weight shape {weight_shape:?}"
        )));
    }
    Ok(fast_rms_norm(x, weight, eps)?)
}

/// Scale-free RMSNorm: `x / rms(x)` with no learned weight (e.g., Gemma 4 value norm).
///
/// Implemented via [`rms_norm`] against an all-ones weight so it shares the identical fused
/// reduction kernel and accumulation order as scaled RMSNorm.
pub fn rms_norm_unscaled(x: &Array, eps: f32) -> Result<Array> {
    record();
    let width = *x.shape().last().unwrap_or(&1);
    let ones = ones_dtype(&[width], x.dtype())?;
    rms_norm(x, &ones, eps)
}

/// The fused Metal kernel accumulates every input dtype in `float`. A native
/// training proof checks that on synthetic rows before it trusts this record.
fn record() {
    #[cfg(feature = "model-inference-proof")]
    core_llm::math_record::note(
        core_llm::math_record::NORM,
        Some("mlx::fast::rms_norm"),
        Dtype::Float32,
    );
}

/// RMSNorm computed in `f32` (casting both `x` and `weight` to `f32`) and cast back to `x`'s
/// original dtype (`NormDtype::F32RoundTrip`).
pub fn rms_norm_f32(x: &Array, weight: &Array, eps: f32) -> Result<Array> {
    record();
    let orig = x.dtype();
    let out = rms_norm(
        &x.as_dtype(Dtype::Float32)?,
        &weight.as_dtype(Dtype::Float32)?,
        eps,
    )?;
    if out.dtype() == orig {
        Ok(out)
    } else {
        Ok(out.as_dtype(orig)?)
    }
}

/// RMSNorm over the last axis under an explicit [`NormDtype`] precision policy (shared by
/// [`crate::qkv`] and [`RmsNorm`]).
pub fn rms_norm_with_dtype(x: &Array, weight: &Array, eps: f32, dtype: NormDtype) -> Result<Array> {
    match dtype {
        NormDtype::Native => rms_norm(x, weight, eps),
        NormDtype::PromoteToF32 => rms_norm(&x.as_dtype(Dtype::Float32)?, weight, eps),
        NormDtype::F32RoundTrip => rms_norm_f32(x, weight, eps),
        NormDtype::EagerF32 => {
            let xf = x.as_dtype(Dtype::Float32)?;
            let ms = mean_axis(&xf.square()?, -1, true)?;
            let normed = multiply(&xf, &rsqrt(&add(&ms, Array::from_f32(eps))?)?)?;
            Ok(multiply(&normed, &weight.as_dtype(Dtype::Float32)?)?)
        }
    }
}

/// LayerNorm via MLX's fused kernel with optional affine `weight` and `bias`.
pub fn layer_norm(
    x: &Array,
    weight: Option<&Array>,
    bias: Option<&Array>,
    eps: f32,
) -> Result<Array> {
    Ok(fast_layer_norm(x, weight, bias, eps)?)
}

/// Affine-free LayerNorm (`weight = None, bias = None`) — used by AdaLayerNorm blocks.
pub fn layer_norm_no_affine(x: &Array, eps: f32) -> Result<Array> {
    layer_norm(x, None, None, eps)
}

/// PyTorch-compatible GroupNorm over channels-last NHWC / NDHWC `x` (`weight`/`bias` per channel).
///
/// Attempts the P3 exact `group_norm_affine` epilogue (on a row-contiguous layout to avoid strided
/// transpose corruption, sc-18316) when exact epilogues are enabled, falling back cleanly to the
/// composed reshape + `layer_norm` + affine path otherwise.
pub fn group_norm(
    x: &Array,
    weight: &Array,
    bias: &Array,
    num_groups: i32,
    eps: f32,
) -> Result<Array> {
    let sh = x.shape();
    if sh.len() < 2 {
        return Err(Error::Msg(format!(
            "group_norm: expected a rank>=2 tensor, got shape {sh:?}"
        )));
    }
    let batch = sh[0];
    let dims = sh[sh.len() - 1];
    let rest = &sh[1..sh.len() - 1];
    if num_groups <= 0 || dims % num_groups != 0 {
        return Err(Error::Msg(format!(
            "group_norm: channel count {dims} not divisible by num_groups {num_groups}"
        )));
    }
    let group_size = dims / num_groups;

    if exact_epilogues_enabled() {
        let contiguous_x = contiguous_weight(x)?;
        match group_norm_affine(&contiguous_x, weight, bias, num_groups, eps) {
            Ok(y) => {
                record_exact_epilogue_applied(EXACT_GROUP_NORM_AFFINE);
                return Ok(y);
            }
            Err(_) => record_exact_epilogue_fallback(EXACT_GROUP_NORM_AFFINE),
        }
    }

    let g = x
        .reshape(&[batch, -1, num_groups, group_size])?
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[batch, num_groups, -1])?;
    let g = fast_layer_norm(&g, None, None, eps)?;
    let g = g
        .reshape(&[batch, num_groups, -1, group_size])?
        .transpose_axes(&[0, 2, 1, 3])?;

    let mut shape = vec![batch];
    shape.extend_from_slice(rest);
    shape.push(dims);
    let normed = g.reshape(&shape)?;
    Ok(add(&multiply(&normed, weight)?, bias)?)
}

/// Parameterized RMSNorm layer with optional learned scale and explicit [`NormDtype`] policy.
#[derive(Clone)]
pub struct RmsNorm {
    weight: Option<Array>,
    eps: f32,
    dtype: NormDtype,
}

impl RmsNorm {
    /// Scaled RMSNorm with learned `weight` and `NormDtype::Native`.
    pub fn new(weight: Array, eps: f32) -> Self {
        Self {
            weight: Some(weight),
            eps,
            dtype: NormDtype::Native,
        }
    }

    /// Scale-free RMSNorm (no learned weight).
    pub fn unscaled(eps: f32) -> Self {
        Self {
            weight: None,
            eps,
            dtype: NormDtype::Native,
        }
    }

    /// Select a precision policy ([`NormDtype`]).
    pub fn with_dtype(mut self, dtype: NormDtype) -> Self {
        self.dtype = dtype;
        self
    }

    pub fn weight(&self) -> Option<&Array> {
        self.weight.as_ref()
    }

    pub fn eps(&self) -> f32 {
        self.eps
    }

    pub fn dtype_policy(&self) -> NormDtype {
        self.dtype
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        match &self.weight {
            Some(w) => rms_norm_with_dtype(x, w, self.eps, self.dtype),
            None => match self.dtype {
                NormDtype::Native => rms_norm_unscaled(x, self.eps),
                NormDtype::PromoteToF32 => {
                    rms_norm_unscaled(&x.as_dtype(Dtype::Float32)?, self.eps)
                }
                NormDtype::F32RoundTrip => {
                    let orig = x.dtype();
                    let out = rms_norm_unscaled(&x.as_dtype(Dtype::Float32)?, self.eps)?;
                    if out.dtype() == orig {
                        Ok(out)
                    } else {
                        Ok(out.as_dtype(orig)?)
                    }
                }
                NormDtype::EagerF32 => {
                    let xf = x.as_dtype(Dtype::Float32)?;
                    let ms = mean_axis(&xf.square()?, -1, true)?;
                    Ok(multiply(
                        &xf,
                        &rsqrt(&add(&ms, Array::from_f32(self.eps))?)?,
                    )?)
                }
            },
        }
    }
}

/// Parameterized LayerNorm layer with optional affine `weight` and `bias`.
#[derive(Clone)]
pub struct LayerNorm {
    weight: Option<Array>,
    bias: Option<Array>,
    eps: f32,
}

impl LayerNorm {
    pub fn new(weight: Option<Array>, bias: Option<Array>, eps: f32) -> Self {
        Self { weight, bias, eps }
    }

    pub fn no_affine(eps: f32) -> Self {
        Self {
            weight: None,
            bias: None,
            eps,
        }
    }

    pub fn weight(&self) -> Option<&Array> {
        self.weight.as_ref()
    }

    pub fn bias(&self) -> Option<&Array> {
        self.bias.as_ref()
    }

    pub fn eps(&self) -> f32 {
        self.eps
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        layer_norm(x, self.weight.as_ref(), self.bias.as_ref(), self.eps)
    }
}

/// Parameterized channels-last GroupNorm layer.
#[derive(Clone)]
pub struct GroupNorm {
    weight: Array,
    bias: Array,
    num_groups: i32,
    eps: f32,
}

impl GroupNorm {
    pub fn new(weight: Array, bias: Array, num_groups: i32, eps: f32) -> Self {
        Self {
            weight,
            bias,
            num_groups,
            eps,
        }
    }

    pub fn weight(&self) -> &Array {
        &self.weight
    }

    pub fn bias(&self) -> &Array {
        &self.bias
    }

    pub fn num_groups(&self) -> i32 {
        self.num_groups
    }

    pub fn eps(&self) -> f32 {
        self.eps
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        group_norm(x, &self.weight, &self.bias, self.num_groups, self.eps)
    }
}

/// Paired Q/K normalization module with placement and precision policy.
#[derive(Clone)]
pub struct QkNorm {
    q: Option<RmsNorm>,
    k: Option<RmsNorm>,
    placement: QkNormPlacement,
}

impl QkNorm {
    pub fn new(q: Option<RmsNorm>, k: Option<RmsNorm>, placement: QkNormPlacement) -> Self {
        Self { q, k, placement }
    }

    pub fn per_head(q_weight: Array, k_weight: Array, eps: f32) -> Self {
        Self {
            q: Some(RmsNorm::new(q_weight, eps)),
            k: Some(RmsNorm::new(k_weight, eps)),
            placement: QkNormPlacement::PerHeadPostSplit,
        }
    }

    pub fn full_dim_pre_split(q_weight: Array, k_weight: Array, eps: f32) -> Self {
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

    pub fn apply_q(&self, q: &Array) -> Result<Array> {
        match &self.q {
            Some(n) => n.forward(q),
            None => Ok(q.clone()),
        }
    }

    pub fn apply_k(&self, k: &Array) -> Result<Array> {
        match &self.k {
            Some(n) => n.forward(k),
            None => Ok(k.clone()),
        }
    }

    pub fn apply_qk(&self, q: &Array, k: &Array) -> Result<(Array, Array)> {
        Ok((self.apply_q(q)?, self.apply_k(k)?))
    }
}
