//! Shared AdaLN modulation primitives and layer blocks for MLX (`SW-6987` / `BACK-4`).
//!
//! Owns the canonical MLX modulation and gated-residual ops (preserving `DitCompileGlue`,
//! `modulate_matching_one_impl`, and `modulate_f32_one_impl` bit-for-bit) alongside the shared
//! AdaLayerNorm block modules: [`Modulation`], [`AdaLayerNormZero`], [`AdaLayerNormContinuous`],
//! and [`AdaLayerNormSingle`].

use mlx_rs::error::Exception;
use mlx_rs::ops::{add, multiply, split, tanh};
use mlx_rs::transforms::compile::compile;
use mlx_rs::{Array, Dtype};

use crate::adapters::AdaptableLinear;
use crate::exec_policy::{
    compile_glue, compiled_gated, compiled_gated_tanh, compiled_modulate_f32_one,
    compiled_modulate_matching_one, compiled_scale_modulate_f32_one,
    compiled_scale_modulate_matching_one, compiled_scale_shift, retained_compilation_requested,
    with_retained_compile_glue, SITE_GATED, SITE_GATED_TANH, SITE_MODULATE, SITE_SCALE_MODULATE,
    SITE_SCALE_SHIFT,
};
use crate::mlp::silu;
use crate::norm::{layer_norm_no_affine, rms_norm, rms_norm_unscaled};
use crate::{
    record_compile_event, record_fallback_event, scalar_1d, CompileDisposition, Error, Result,
};

pub(crate) fn gated_impl(
    (x, gate, y): (&Array, &Array, &Array),
) -> std::result::Result<Array, Exception> {
    add(x, &multiply(gate, y)?)
}

/// Provider compiled-glue body: gated residual `x + y·gate` (argument order `(x, y, gate)`).
pub fn gated_residual_impl(
    (x, y, gate): (&Array, &Array, &Array),
) -> std::result::Result<Array, Exception> {
    add(x, &multiply(y, gate)?)
}

/// Provider compiled-glue body: adaLN affine `norm·(1 + scale) + shift` with the literal `1` cast
/// to `scale`'s dtype (weak Python `1` convention — FLUX.1, LTX).
pub fn modulate_matching_one_impl(
    (norm, scale, shift): (&Array, &Array, &Array),
) -> std::result::Result<Array, Exception> {
    let one = scalar_1d(1.0).as_dtype(scale.dtype())?;
    add(&multiply(norm, &add(scale, &one)?)?, shift)
}

/// Provider compiled-glue body: adaLN affine `norm·(1 + scale) + shift` with a strong `f32` literal
/// `1` (promoting a bf16 `scale` to `f32` — FLUX.2, Wan, Qwen-Image).
pub fn modulate_f32_one_impl(
    (norm, scale, shift): (&Array, &Array, &Array),
) -> std::result::Result<Array, Exception> {
    add(&multiply(norm, &add(scale, scalar_1d(1.0))?)?, shift)
}

/// Provider compiled-glue body: direct affine `x·scale + shift` (no `1 +`).
pub fn scale_shift_impl(
    (x, scale, shift): (&Array, &Array, &Array),
) -> std::result::Result<Array, Exception> {
    add(&multiply(x, scale)?, shift)
}

/// Provider compiled-glue body: scale-only modulation `norm·(1 + scale)` with `1` cast to
/// `scale`'s dtype (`one_matches_scale = true` — Qwen-Image 2.1).
pub fn scale_modulate_matching_one_impl(
    (norm, scale): (&Array, &Array),
) -> std::result::Result<Array, Exception> {
    let one = scalar_1d(1.0).as_dtype(scale.dtype())?;
    multiply(norm, &add(scale, &one)?)
}

/// Provider compiled-glue body: scale-only modulation `norm·(1 + scale)` with a strong `f32`
/// literal `1` (`one_matches_scale = false` — Ideogram, Mochi).
pub fn scale_modulate_f32_one_impl(
    (norm, scale): (&Array, &Array),
) -> std::result::Result<Array, Exception> {
    multiply(norm, &add(scale, scalar_1d(1.0))?)
}

/// Provider compiled-glue body: tanh-gated residual `x + tanh(gate)·y` (Ideogram, Mochi,
/// Qwen-Image 2.1).
pub fn gated_tanh_impl(
    (x, gate, y): (&Array, &Array, &Array),
) -> std::result::Result<Array, Exception> {
    add(x, &multiply(&tanh(gate)?, y)?)
}

/// Gated residual `x + gate·y` (`gate` pre-broadcast). One fused kernel when [`compile_glue`] is
/// on; bit-identical to the eager `add(x, gate·y)`.
pub fn gated(x: &Array, gate: &Array, y: &Array) -> Result<Array> {
    if crate::op_mode::is_composable_mode() {
        return Ok(gated_impl((x, gate, y))?);
    }
    if compile_glue() {
        if retained_compilation_requested() {
            Ok(with_retained_compile_glue(|compiled| {
                compiled.gated.call(SITE_GATED, (x, gate, y))
            })?)
        } else {
            record_compile_event(SITE_GATED, CompileDisposition::OneShot);
            Ok(compile(compiled_gated, true)((x, gate, y))?)
        }
    } else {
        record_fallback_event(SITE_GATED, "compiled_glue_disabled");
        Ok(gated_impl((x, gate, y))?)
    }
}

/// adaLN affine `norm·(1 + scale) + shift` (`scale`/`shift` pre-broadcast). One fused kernel when
/// [`compile_glue`] is on; `one_matches_scale` selects [`modulate_matching_one_impl`] (`true`) vs
/// [`modulate_f32_one_impl`] (`false`).
pub fn modulate(
    norm: &Array,
    scale: &Array,
    shift: &Array,
    one_matches_scale: bool,
) -> Result<Array> {
    if crate::op_mode::is_composable_mode() {
        return modulate_eager(norm, scale, shift, one_matches_scale);
    }
    if compile_glue() {
        if retained_compilation_requested() {
            if one_matches_scale {
                Ok(with_retained_compile_glue(|compiled| {
                    compiled
                        .modulate_matching_one
                        .call(SITE_MODULATE, (norm, scale, shift))
                })?)
            } else {
                Ok(with_retained_compile_glue(|compiled| {
                    compiled
                        .modulate_f32_one
                        .call(SITE_MODULATE, (norm, scale, shift))
                })?)
            }
        } else {
            record_compile_event(SITE_MODULATE, CompileDisposition::OneShot);
            if one_matches_scale {
                Ok(compile(compiled_modulate_matching_one, true)((
                    norm, scale, shift,
                ))?)
            } else {
                Ok(compile(compiled_modulate_f32_one, true)((
                    norm, scale, shift,
                ))?)
            }
        }
    } else {
        record_fallback_event(SITE_MODULATE, "compiled_glue_disabled");
        if one_matches_scale {
            Ok(modulate_matching_one_impl((norm, scale, shift))?)
        } else {
            Ok(modulate_f32_one_impl((norm, scale, shift))?)
        }
    }
}

/// Eager adaLN affine `norm·(1 + scale) + shift`: never routed through `mx.compile` and records no
/// diagnostics, regardless of this thread's [`compile_glue`] setting.
pub fn modulate_eager(
    norm: &Array,
    scale: &Array,
    shift: &Array,
    one_matches_scale: bool,
) -> Result<Array> {
    if one_matches_scale {
        Ok(modulate_matching_one_impl((norm, scale, shift))?)
    } else {
        Ok(modulate_f32_one_impl((norm, scale, shift))?)
    }
}

/// Direct adaLN-single affine `x·scale + shift` (no `1 +`). One fused kernel when [`compile_glue`]
/// is on; falls back cleanly to eager when `is_composable_mode()` is active or compile is disabled.
pub fn scale_shift(x: &Array, scale: &Array, shift: &Array) -> Result<Array> {
    if crate::op_mode::is_composable_mode() {
        return Ok(scale_shift_impl((x, scale, shift))?);
    }
    if compile_glue() {
        if retained_compilation_requested() {
            Ok(with_retained_compile_glue(|compiled| {
                compiled
                    .scale_shift
                    .call(SITE_SCALE_SHIFT, (x, scale, shift))
            })?)
        } else {
            record_compile_event(SITE_SCALE_SHIFT, CompileDisposition::OneShot);
            Ok(compile(compiled_scale_shift, true)((x, scale, shift))?)
        }
    } else {
        record_fallback_event(SITE_SCALE_SHIFT, "compiled_glue_disabled");
        Ok(scale_shift_impl((x, scale, shift))?)
    }
}

/// Eager direct adaLN-single affine `x·scale + shift` (never routed through `mx.compile`).
pub fn scale_shift_eager(x: &Array, scale: &Array, shift: &Array) -> Result<Array> {
    Ok(scale_shift_impl((x, scale, shift))?)
}

/// Scale-only modulation `norm·(1 + scale)` (`scale` pre-broadcast). One fused kernel when
/// [`compile_glue`] is on; `one_matches_scale` selects [`scale_modulate_matching_one_impl`]
/// (`true`) vs [`scale_modulate_f32_one_impl`] (`false`).
pub fn scale_modulate(norm: &Array, scale: &Array, one_matches_scale: bool) -> Result<Array> {
    if crate::op_mode::is_composable_mode() {
        return scale_modulate_eager(norm, scale, one_matches_scale);
    }
    if compile_glue() {
        if retained_compilation_requested() {
            if one_matches_scale {
                Ok(with_retained_compile_glue(|compiled| {
                    compiled
                        .scale_modulate_matching_one
                        .call(SITE_SCALE_MODULATE, (norm, scale))
                })?)
            } else {
                Ok(with_retained_compile_glue(|compiled| {
                    compiled
                        .scale_modulate_f32_one
                        .call(SITE_SCALE_MODULATE, (norm, scale))
                })?)
            }
        } else {
            record_compile_event(SITE_SCALE_MODULATE, CompileDisposition::OneShot);
            if one_matches_scale {
                Ok(compile(compiled_scale_modulate_matching_one, true)((
                    norm, scale,
                ))?)
            } else {
                Ok(compile(compiled_scale_modulate_f32_one, true)((
                    norm, scale,
                ))?)
            }
        }
    } else {
        record_fallback_event(SITE_SCALE_MODULATE, "compiled_glue_disabled");
        scale_modulate_eager(norm, scale, one_matches_scale)
    }
}

/// Eager scale-only modulation `norm·(1 + scale)` (never routed through `mx.compile`).
pub fn scale_modulate_eager(norm: &Array, scale: &Array, one_matches_scale: bool) -> Result<Array> {
    if one_matches_scale {
        Ok(scale_modulate_matching_one_impl((norm, scale))?)
    } else {
        Ok(scale_modulate_f32_one_impl((norm, scale))?)
    }
}

/// Tanh-gated residual `x + tanh(gate)·y` (`gate` pre-broadcast). One fused kernel when
/// [`compile_glue`] is on; bypasses cleanly in composable mode or when compile is disabled.
pub fn gated_tanh(x: &Array, gate: &Array, y: &Array) -> Result<Array> {
    if crate::op_mode::is_composable_mode() {
        return Ok(gated_tanh_impl((x, gate, y))?);
    }
    if compile_glue() {
        if retained_compilation_requested() {
            Ok(with_retained_compile_glue(|compiled| {
                compiled.gated_tanh.call(SITE_GATED_TANH, (x, gate, y))
            })?)
        } else {
            record_compile_event(SITE_GATED_TANH, CompileDisposition::OneShot);
            Ok(compile(compiled_gated_tanh, true)((x, gate, y))?)
        }
    } else {
        record_fallback_event(SITE_GATED_TANH, "compiled_glue_disabled");
        Ok(gated_tanh_impl((x, gate, y))?)
    }
}

/// Eager tanh-gated residual `x + tanh(gate)·y` (never routed through `mx.compile`).
pub fn gated_tanh_eager(x: &Array, gate: &Array, y: &Array) -> Result<Array> {
    Ok(gated_tanh_impl((x, gate, y))?)
}

/// Fused RMSNorm + compiled AdaLN modulate: `rms_norm(x, weight, eps) · (1 + scale) + shift`.
/// When `weight` is `None`, runs scale-free [`rms_norm_unscaled`].
pub fn rms_norm_modulate(
    x: &Array,
    weight: Option<&Array>,
    scale: &Array,
    shift: &Array,
    eps: f32,
    one_matches_scale: bool,
) -> Result<Array> {
    let normed = match weight {
        Some(w) => rms_norm(x, w, eps)?,
        None => rms_norm_unscaled(x, eps)?,
    };
    modulate(&normed, scale, shift, one_matches_scale)
}

/// Fused RMSNorm + compiled scale-only modulation: `rms_norm(x, weight, eps) · (1 + scale)`.
/// When `weight` is `None`, runs scale-free [`rms_norm_unscaled`].
pub fn rms_norm_scale_modulate(
    x: &Array,
    weight: Option<&Array>,
    scale: &Array,
    eps: f32,
    one_matches_scale: bool,
) -> Result<Array> {
    let normed = match weight {
        Some(w) => rms_norm(x, w, eps)?,
        None => rms_norm_unscaled(x, eps)?,
    };
    scale_modulate(&normed, scale, one_matches_scale)
}

/// Conditioning-vector modulation projection: `split(linear(silu(emb)), chunks, -1)`.
#[derive(Clone)]
pub struct Modulation {
    linear: AdaptableLinear,
    chunks: usize,
}

impl Modulation {
    pub fn new(linear: AdaptableLinear, chunks: usize) -> Self {
        Self { linear, chunks }
    }

    pub fn chunks(&self) -> usize {
        self.chunks
    }

    pub fn linear(&self) -> &AdaptableLinear {
        &self.linear
    }

    pub fn linear_mut(&mut self) -> &mut AdaptableLinear {
        &mut self.linear
    }

    /// Project `silu(emb)` and split along the last axis into `self.chunks` parameter tensors.
    pub fn forward(&self, emb: &Array) -> Result<Vec<Array>> {
        if self.chunks == 0 {
            return Err(Error::Msg("Modulation: chunks must be >= 1".into()));
        }
        let proj = self.linear.forward(&silu(emb)?)?;
        let axis = proj.ndim() as i32 - 1;
        Ok(split(&proj, self.chunks as i32, axis)?)
    }

    pub fn quantize(&mut self, bits: i32, group_size: Option<i32>) -> Result<()> {
        self.linear.quantize(bits, group_size)
    }

    pub fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        self.linear.cast_weights(dtype)
    }

    pub fn materialize_weights(&self) -> Result<()> {
        self.linear.materialize_weights()
    }
}

/// AdaLayerNorm-Zero (`FLUX` / `SD3` / `Anima` DiT block conditioning):
/// `emb → silu → linear → split` + `modulate(layer_norm_no_affine(x), scale, shift)`.
#[derive(Clone)]
pub struct AdaLayerNormZero {
    linear: AdaptableLinear,
    eps: f32,
    one_matches_scale: bool,
}

impl AdaLayerNormZero {
    pub fn new(linear: AdaptableLinear, eps: f32) -> Self {
        Self {
            linear,
            eps,
            one_matches_scale: true,
        }
    }

    pub fn with_one_matches_scale(mut self, one_matches_scale: bool) -> Self {
        self.one_matches_scale = one_matches_scale;
        self
    }

    pub fn linear(&self) -> &AdaptableLinear {
        &self.linear
    }

    pub fn linear_mut(&mut self) -> &mut AdaptableLinear {
        &mut self.linear
    }

    /// Double-stream 6-parameter form: returns `(normed_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)`.
    pub fn forward_six(
        &self,
        hidden: &Array,
        emb: &Array,
    ) -> Result<(Array, Array, Array, Array, Array)> {
        let p = split(&self.linear.forward(&silu(emb)?)?, 6, 1)?;
        let normed = layer_norm_no_affine(hidden, self.eps)?;
        let modulated = modulate(
            &normed,
            &p[1].expand_dims(1)?,
            &p[0].expand_dims(1)?,
            self.one_matches_scale,
        )?;
        Ok((
            modulated,
            p[2].clone(),
            p[3].clone(),
            p[4].clone(),
            p[5].clone(),
        ))
    }

    /// Single-stream 3-parameter form: returns `(normed, gate)`.
    pub fn forward_three(&self, hidden: &Array, emb: &Array) -> Result<(Array, Array)> {
        let p = split(&self.linear.forward(&silu(emb)?)?, 3, 1)?;
        let normed = layer_norm_no_affine(hidden, self.eps)?;
        let modulated = modulate(
            &normed,
            &p[1].expand_dims(1)?,
            &p[0].expand_dims(1)?,
            self.one_matches_scale,
        )?;
        Ok((modulated, p[2].clone()))
    }

    pub fn quantize(&mut self, bits: i32, group_size: Option<i32>) -> Result<()> {
        self.linear.quantize(bits, group_size)
    }

    pub fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        self.linear.cast_weights(dtype)
    }

    pub fn materialize_weights(&self) -> Result<()> {
        self.linear.materialize_weights()
    }
}

/// AdaLayerNorm-Continuous (output head norm: `FLUX` / `SD3` / `Qwen-Image` / `Lens`):
/// `emb → silu → linear → split(2)` + `modulate(layer_norm_no_affine(x), scale, shift)`.
#[derive(Clone)]
pub struct AdaLayerNormContinuous {
    linear: AdaptableLinear,
    eps: f32,
    /// `true` ⇒ `[scale, shift]` (FLUX/SD3/Qwen-Image diffusers order); `false` ⇒ `[shift, scale]`.
    scale_first: bool,
    one_matches_scale: bool,
}

impl AdaLayerNormContinuous {
    pub fn new(linear: AdaptableLinear, eps: f32) -> Self {
        Self {
            linear,
            eps,
            scale_first: true,
            one_matches_scale: true,
        }
    }

    pub fn with_scale_first(mut self, scale_first: bool) -> Self {
        self.scale_first = scale_first;
        self
    }

    pub fn with_one_matches_scale(mut self, one_matches_scale: bool) -> Self {
        self.one_matches_scale = one_matches_scale;
        self
    }

    pub fn linear(&self) -> &AdaptableLinear {
        &self.linear
    }

    pub fn linear_mut(&mut self) -> &mut AdaptableLinear {
        &mut self.linear
    }

    pub fn forward(&self, x: &Array, emb: &Array) -> Result<Array> {
        let p = split(&self.linear.forward(&silu(emb)?)?, 2, 1)?;
        let (scale, shift) = if self.scale_first {
            (&p[0], &p[1])
        } else {
            (&p[1], &p[0])
        };
        let normed = layer_norm_no_affine(x, self.eps)?;
        modulate(
            &normed,
            &scale.expand_dims(1)?,
            &shift.expand_dims(1)?,
            self.one_matches_scale,
        )
    }

    pub fn quantize(&mut self, bits: i32, group_size: Option<i32>) -> Result<()> {
        self.linear.quantize(bits, group_size)
    }

    pub fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        self.linear.cast_weights(dtype)
    }

    pub fn materialize_weights(&self) -> Result<()> {
        self.linear.materialize_weights()
    }
}

/// AdaLayerNorm-Single (`PixArt` / `LTX` shared block-table modulation projection):
/// projects a timestep embedding `embedded` through `linear(silu(embedded)) → [N, num_params * dim]`.
#[derive(Clone)]
pub struct AdaLayerNormSingle {
    linear: AdaptableLinear,
    num_params: usize,
}

impl AdaLayerNormSingle {
    pub fn new(linear: AdaptableLinear, num_params: usize) -> Self {
        Self { linear, num_params }
    }

    pub fn num_params(&self) -> usize {
        self.num_params
    }

    pub fn linear(&self) -> &AdaptableLinear {
        &self.linear
    }

    pub fn linear_mut(&mut self) -> &mut AdaptableLinear {
        &mut self.linear
    }

    /// Compute the flat modulation table `[..., num_params * dim]` from `embedded`.
    pub fn forward(&self, embedded: &Array) -> Result<Array> {
        self.linear.forward(&silu(embedded)?)
    }

    /// Compute the modulation table split into `num_params` chunks along the last axis.
    pub fn forward_chunks(&self, embedded: &Array) -> Result<Vec<Array>> {
        if self.num_params == 0 {
            return Err(Error::Msg(
                "AdaLayerNormSingle: num_params must be >= 1".into(),
            ));
        }
        let flat = self.forward(embedded)?;
        let axis = flat.ndim() as i32 - 1;
        Ok(split(&flat, self.num_params as i32, axis)?)
    }

    pub fn quantize(&mut self, bits: i32, group_size: Option<i32>) -> Result<()> {
        self.linear.quantize(bits, group_size)
    }

    pub fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        self.linear.cast_weights(dtype)
    }

    pub fn materialize_weights(&self) -> Result<()> {
        self.linear.materialize_weights()
    }
}
