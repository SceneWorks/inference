//! Shared AdaLN modulation primitives and layer blocks for MLX (`SW-6987` / `BACK-4`).
//!
//! Owns the canonical MLX modulation and gated-residual ops (preserving `DitCompileGlue`,
//! `modulate_matching_one_impl`, and `modulate_f32_one_impl` bit-for-bit) alongside the shared
//! AdaLayerNorm block modules: [`Modulation`], [`AdaLayerNormZero`], [`AdaLayerNormContinuous`],
//! and [`AdaLayerNormSingle`].

use mlx_rs::error::Exception;
use mlx_rs::ops::{add, multiply, split};
use mlx_rs::transforms::compile::compile;
use mlx_rs::{Array, Dtype};

use crate::adapters::AdaptableLinear;
use crate::exec_policy::{
    compile_glue, compiled_gated, compiled_modulate_f32_one, compiled_modulate_matching_one,
    retained_compilation_requested, with_retained_compile_glue, SITE_GATED, SITE_MODULATE,
};
use crate::mlp::silu;
use crate::norm::layer_norm_no_affine;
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

/// Eager adaLN-single affine `x·scale + shift` (direct scale, no `1 +`).
pub fn scale_shift(x: &Array, scale: &Array, shift: &Array) -> Result<Array> {
    Ok(add(&multiply(x, scale)?, shift)?)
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
