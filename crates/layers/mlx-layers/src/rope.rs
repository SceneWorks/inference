//! Shared rotary position embeddings (RoPE / MRoPE / Axial / Text / LLM schedules) for MLX
//! (`SW-6987` / `BACK-4`).
//!
//! Matching API to `candle_layers::rope`, owning the canonical MLX implementations of:
//! - [`rotate_half`], [`rotate_pairwise`], [`rope_rotate`], [`rope_rotate_eager`],
//!   [`rope_sincos_from_ids`], [`apply_text_rope`], [`apply_rope_rotate_half_f32`].
//! - [`apply_rope`], [`apply_rope_eager`], [`apply_rope_1d`], [`plan_fused_rope`],
//!   [`set_fused_rope`], [`fused_rope`], [`FusedRopeGuard`], [`RopeTables`], [`Rope1d`],
//!   [`RopeFrequencies`], [`FusedRopePlan`], [`FusedRopeRefusal`].
//! - [`AxialRope3`] (aliased as [`AxialRope`]), [`TextRope`], [`LlmRope`], [`apply_rope_llm`].
//! - [`GeometryCache`], [`ntk_inv_freq`], [`yarn_inv_freq`], [`standard_inv_freq`],
//!   [`proportional_inv_freq`], [`mrope_positions`], [`mrope_cos_sin`].

use std::cell::Cell;

pub use gen_core::layer_kit::{
    mrope_positions, ntk_inv_freq, proportional_inv_freq, standard_inv_freq, yarn_inv_freq,
    GeometryCache, RopeDtype, RopeStyle, RotationAxes,
};
use mlx_rs::error::Exception;
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::ops::{
    add, concatenate_axis, cos, divide, multiply, power, sin, split, split_sections, stack_axis,
    subtract,
};
use mlx_rs::transforms::compile::compile;
use mlx_rs::{Array, Dtype};

use crate::exec_policy::{
    compile_glue, compiled_rope_rotate, retained_compilation_requested, with_retained_compile_glue,
    SITE_ROPE_ROTATE,
};
use crate::{
    record_compile_event, record_fallback_event, record_toggle_event, scalar_1d,
    CompileDisposition, Error, Result, ToggleDisposition,
};

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Pair rotation kernels & half/pairwise primitives
// ─────────────────────────────────────────────────────────────────────────────────────────────

#[doc(hidden)]
pub fn rope_rotate_impl(inp: &[Array]) -> std::result::Result<Vec<Array>, Exception> {
    let (real, imag, cos, sin) = (&inp[0], &inp[1], &inp[2], &inp[3]);
    let out_real = subtract(&multiply(real, cos)?, &multiply(imag, sin)?)?;
    let out_imag = add(&multiply(imag, cos)?, &multiply(real, sin)?)?;
    Ok(vec![out_real, out_imag])
}

/// Complex RoPE rotation `(real + imag·i)·(cos + sin·i) → (out_real, out_imag)`.
/// One fused kernel when [`compile_glue`] is on (vs 6 eager ops).
pub fn rope_rotate(real: &Array, imag: &Array, cos: &Array, sin: &Array) -> Result<(Array, Array)> {
    if crate::op_mode::is_composable_mode() {
        return rope_rotate_eager(real, imag, cos, sin);
    }
    let args = [real.clone(), imag.clone(), cos.clone(), sin.clone()];
    let mut out = if compile_glue() {
        if retained_compilation_requested() {
            with_retained_compile_glue(|compiled| {
                compiled.rope_rotate.call(SITE_ROPE_ROTATE, &args)
            })?
        } else {
            record_compile_event(SITE_ROPE_ROTATE, CompileDisposition::OneShot);
            compile(compiled_rope_rotate, true)(&args)?
        }
    } else {
        record_fallback_event(SITE_ROPE_ROTATE, "compiled_glue_disabled");
        rope_rotate_impl(&args)?
    };
    let out1 = out.pop().unwrap();
    let out0 = out.pop().unwrap();
    Ok((out0, out1))
}

/// Eager complex RoPE rotation `(real + imag·i)·(cos + sin·i)`: never compiled and records no
/// diagnostics regardless of [`compile_glue`].
pub fn rope_rotate_eager(
    real: &Array,
    imag: &Array,
    cos: &Array,
    sin: &Array,
) -> Result<(Array, Array)> {
    let args = [real.clone(), imag.clone(), cos.clone(), sin.clone()];
    let mut out = rope_rotate_impl(&args)?;
    let out1 = out.pop().unwrap();
    let out0 = out.pop().unwrap();
    Ok((out0, out1))
}

/// HF half-split (NeoX) `rotate_half` on the last axis: `[x1, x2] → [-x2, x1]`. Rank-agnostic.
pub fn rotate_half(x: &Array) -> Result<Array> {
    let ax = x.ndim() as i32 - 1;
    let parts = split(x, 2, ax)?;
    Ok(concatenate_axis(&[&parts[1].negative()?, &parts[0]], ax)?)
}

/// Adjacent-pair (interleaved, GPT-J) `rotate_pairwise` on the last axis:
/// `(x[2i], x[2i+1]) → (−x[2i+1], x[2i])`. Rank-agnostic.
pub fn rotate_pairwise(x: &Array) -> Result<Array> {
    let sh = x.shape().to_vec();
    let last = *sh
        .last()
        .ok_or_else(|| Error::Msg("rope::rotate_pairwise needs a rank >= 1 input".to_string()))?;
    let mut paired: Vec<i32> = sh[..sh.len() - 1].to_vec();
    paired.push(last / 2);
    paired.push(2);
    let xr = x.reshape(&paired)?;
    let axis = (paired.len() - 1) as i32;
    let lanes = split(&xr, 2, axis)?;
    let rotated = concatenate_axis(&[&lanes[1].negative()?, &lanes[0]], axis)?;
    Ok(rotated.reshape(&sh)?)
}

/// Per-axis RoPE sinusoid table from position ids `[N, n_axes]` (diffusers `FluxPosEmbed` /
/// `EmbedND`): for each axis `i` with `dim = axes_dim[i]`, `omega = theta^-(2k/dim)`,
/// `out = ids[:,i]·omega`, returning `([N, Σ dim/2], [N, Σ dim/2])` computed on-device in `f32`.
pub fn rope_sincos_from_ids(ids: &Array, axes_dim: &[i32], theta: f32) -> Result<(Array, Array)> {
    let ids = ids.as_dtype(Dtype::Float32)?;
    let n = ids.shape()[0];
    let mut coss = Vec::with_capacity(axes_dim.len());
    let mut sins = Vec::with_capacity(axes_dim.len());
    for (a, &dim) in axes_dim.iter().enumerate() {
        let half = dim / 2;
        let pos = ids
            .take_axis(Array::from_int(a as i32), 1)?
            .reshape(&[n, 1])?;
        let scale: Vec<f32> = (0..half).map(|k| (2 * k) as f32 / dim as f32).collect();
        let omega = divide(
            scalar_1d(1.0),
            &power(scalar_1d(theta), Array::from_slice(&scale, &[1, half]))?,
        )?;
        let out = multiply(&pos, &omega)?;
        coss.push(out.cos()?);
        sins.push(out.sin()?);
    }
    let cref: Vec<&Array> = coss.iter().collect();
    let sref: Vec<&Array> = sins.iter().collect();
    Ok((concatenate_axis(&cref, 1)?, concatenate_axis(&sref, 1)?))
}

/// HF half-split RoPE apply over `[b, s, heads, head_dim]` with `[1, s, head_dim]` tables
/// (from [`TextRope::forward`]).
pub fn apply_text_rope(x: &Array, cos_t: &Array, sin_t: &Array) -> Result<Array> {
    let cos_t = cos_t.expand_dims(2)?;
    let sin_t = sin_t.expand_dims(2)?;
    let parts = split(x, 2, 3)?;
    let rot = concatenate_axis(&[&parts[1].negative()?, &parts[0]], 3)?;
    Ok(add(&multiply(x, &cos_t)?, &multiply(&rot, &sin_t)?)?)
}

/// Vision-tower half-split RoPE computed in `f32` and cast back to `x`'s dtype:
/// `x` is `[heads, seq, head_dim]`, `cos`/`sin` are `[seq, head_dim]`.
pub fn apply_rope_rotate_half_f32(x: &Array, cos_t: &Array, sin_t: &Array) -> Result<Array> {
    let orig = x.dtype();
    let xf = x.as_dtype(Dtype::Float32)?;
    let cos_t = cos_t.expand_dims(0)?.as_dtype(Dtype::Float32)?;
    let sin_t = sin_t.expand_dims(0)?.as_dtype(Dtype::Float32)?;
    let rotated = rotate_half(&xf)?;
    let out = add(&multiply(&xf, &cos_t)?, &multiply(&rotated, &sin_t)?)?;
    Ok(out.as_dtype(orig)?)
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Parameterized cos/sin RoPE + opt-in fused fast::rope (SW-6140)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// A `(cos, sin)` position table borrowed for [`apply_rope`] / [`crate::qkv::RopeSpec`].
#[derive(Clone, Copy, Debug)]
pub struct RopeTables<'a> {
    pub cos: &'a Array,
    pub sin: &'a Array,
}

impl<'a> RopeTables<'a> {
    pub fn new(cos: &'a Array, sin: &'a Array) -> Self {
        Self { cos, sin }
    }
}

/// Apply rotary embeddings over a rank-4 stream (`[B, S, H, D]` or `[B, H, S, D]`), routing
/// adjacent-pair / halves-paired rotations through compiled-glue [`rope_rotate`].
pub fn apply_rope(
    x: &Array,
    tables: RopeTables<'_>,
    style: RopeStyle,
    axes: RotationAxes,
    rot_dims: Option<i32>,
    dtype: RopeDtype,
) -> Result<Array> {
    let glue = if crate::op_mode::is_composable_mode() {
        PairGlue::Eager
    } else {
        PairGlue::Shared
    };
    rotate(x, tables, style, axes, rot_dims, dtype, glue)
}

/// [`apply_rope`] with pair rotation pinned eager ([`rope_rotate_eager`]), never routed through
/// `mx.compile` and recording no glue diagnostics.
pub fn apply_rope_eager(
    x: &Array,
    tables: RopeTables<'_>,
    style: RopeStyle,
    axes: RotationAxes,
    rot_dims: Option<i32>,
    dtype: RopeDtype,
) -> Result<Array> {
    rotate(x, tables, style, axes, rot_dims, dtype, PairGlue::Eager)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PairGlue {
    Shared,
    Eager,
}

fn pair_rotate(
    glue: PairGlue,
    real: &Array,
    imag: &Array,
    cos_t: &Array,
    sin_t: &Array,
) -> Result<(Array, Array)> {
    match glue {
        PairGlue::Shared => rope_rotate(real, imag, cos_t, sin_t),
        PairGlue::Eager => rope_rotate_eager(real, imag, cos_t, sin_t),
    }
}

fn rotate(
    x: &Array,
    tables: RopeTables<'_>,
    style: RopeStyle,
    axes: RotationAxes,
    rot_dims: Option<i32>,
    dtype: RopeDtype,
    glue: PairGlue,
) -> Result<Array> {
    if style == RopeStyle::None {
        return Ok(x.clone());
    }
    let sh = x.shape();
    if sh.len() != 4 {
        return Err(Error::Msg(format!(
            "qkv::apply_rope expects a rank-4 stream, got {sh:?}"
        )));
    }
    let head_dim = sh[3];
    if let Some(rot) = rot_dims {
        if rot < 0 || rot > head_dim {
            return Err(Error::Msg(format!(
                "qkv::apply_rope: rot_dims {rot} outside [0, {head_dim}]"
            )));
        }
        if rot == 0 {
            return Ok(x.clone());
        }
        if rot != head_dim {
            let mut parts = split_sections(x, &[rot], 3)?;
            let tail = parts.swap_remove(1);
            let head = parts.swap_remove(0);
            let rotated = rotate(&head, tables, style, axes, None, dtype, glue)?;
            let tail = if tail.dtype() == rotated.dtype() {
                tail
            } else {
                tail.as_dtype(rotated.dtype())?
            };
            return Ok(concatenate_axis(&[&rotated, &tail], 3)?);
        }
    }

    let in_dtype = x.dtype();
    let promote = dtype == RopeDtype::RestoreInput;
    let x = if promote && in_dtype != Dtype::Float32 {
        x.as_dtype(Dtype::Float32)?
    } else {
        x.clone()
    };
    let sh = x.shape();
    let (d0, d1, d2) = (sh[0], sh[1], sh[2]);
    let table_dtype = match dtype {
        RopeDtype::Promoted => None,
        RopeDtype::RestoreInput => Some(Dtype::Float32),
        RopeDtype::Stream => Some(in_dtype),
    };
    let widen = |t: &Array| -> Result<Array> {
        Ok(match table_dtype {
            Some(want) if t.dtype() != want => t.as_dtype(want)?,
            _ => t.clone(),
        })
    };
    let tables_for = |width: i32| -> Result<(Array, Array)> {
        let target = expect_table(tables, axes, [d0, d1, d2], width)?;
        Ok(match target {
            None => (widen(tables.cos)?, widen(tables.sin)?),
            Some(shape) => (
                widen(tables.cos)?.reshape(&shape[..])?,
                widen(tables.sin)?.reshape(&shape[..])?,
            ),
        })
    };

    let out = match style {
        RopeStyle::None => unreachable!("handled above"),
        RopeStyle::AdjacentPair => {
            let half = head_dim / 2;
            let (cos_t, sin_t) = tables_for(half)?;
            let x5 = x.reshape(&[d0, d1, d2, half, 2])?;
            let lanes = split(&x5, 2, 4)?;
            let real = lanes[0].reshape(&[d0, d1, d2, half])?;
            let imag = lanes[1].reshape(&[d0, d1, d2, half])?;
            let (out_real, out_imag) = pair_rotate(glue, &real, &imag, &cos_t, &sin_t)?;
            stack_axis(&[out_real, out_imag], 4)?.reshape(&[d0, d1, d2, head_dim])?
        }
        RopeStyle::RotateHalf => {
            let (cos_t, sin_t) = tables_for(head_dim)?;
            let halves = split(&x, 2, 3)?;
            let rotated = concatenate_axis(&[&halves[1].negative()?, &halves[0]], 3)?;
            add(&multiply(&x, &cos_t)?, &multiply(&rotated, &sin_t)?)?
        }
        RopeStyle::HalvesPaired => {
            let (cos_t, sin_t) = tables_for(head_dim / 2)?;
            let halves = split(&x, 2, 3)?;
            let (first, second) = pair_rotate(glue, &halves[0], &halves[1], &cos_t, &sin_t)?;
            concatenate_axis(&[&first, &second], 3)?
        }
        RopeStyle::InterleavedFull => {
            let (cos_t, sin_t) = tables_for(head_dim)?;
            let rotated = rotate_pairwise(&x)?;
            add(&multiply(&x, &cos_t)?, &multiply(&rotated, &sin_t)?)?
        }
    };
    Ok(match dtype {
        RopeDtype::Promoted | RopeDtype::Stream => out,
        RopeDtype::RestoreInput if out.dtype() == in_dtype => out,
        RopeDtype::RestoreInput => out.as_dtype(in_dtype)?,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TableLayout {
    Shared,
    PerBatch,
    PerHead,
    PreBroadcast,
}

fn expect_table(
    tables: RopeTables<'_>,
    axes: RotationAxes,
    dims: [i32; 3],
    width: i32,
) -> Result<Option<[i32; 4]>> {
    let [d0, d1, d2] = dims;
    let (tokens, heads) = match axes {
        RotationAxes::TokenMajor => (d1, d2),
        RotationAxes::HeadMajor => (d2, d1),
    };
    let shared = tokens * width;
    let mut layout: Option<TableLayout> = None;
    for (name, t) in [("cos", tables.cos), ("sin", tables.sin)] {
        let sh = t.shape();
        let n: i32 = sh.iter().product();
        let found = if sh.len() == 4 {
            let target = [d0, d1, d2, width];
            if sh
                .iter()
                .zip(target.iter())
                .all(|(&a, &b)| a == 1 || a == b)
            {
                TableLayout::PreBroadcast
            } else {
                return Err(Error::Msg(format!(
                    "qkv::apply_rope: {name} table {sh:?} is rank-4 but does not broadcast against \
                     the stream's {target:?}"
                )));
            }
        } else if n == shared {
            TableLayout::Shared
        } else if n == d0 * shared {
            TableLayout::PerBatch
        } else if n == heads * shared {
            TableLayout::PerHead
        } else {
            return Err(Error::Msg(format!(
                "qkv::apply_rope: {name} table has {n} elements but the stream needs {tokens} × \
                 {width}, or {d0} × that per batch, or {heads} × that per head; table shape {sh:?}"
            )));
        };
        match layout {
            None => layout = Some(found),
            Some(first) if first == found => {}
            Some(first) => {
                return Err(Error::Msg(format!(
                "qkv::apply_rope: cos and sin tables disagree on layout ({first:?} vs {found:?})"
            )))
            }
        }
    }
    let layout = layout.expect("both tables were classified");
    Ok(match (axes, layout) {
        (_, TableLayout::PreBroadcast) => None,
        (RotationAxes::TokenMajor, TableLayout::Shared) => Some([1, tokens, 1, width]),
        (RotationAxes::HeadMajor, TableLayout::Shared) => Some([1, 1, tokens, width]),
        (RotationAxes::TokenMajor, TableLayout::PerBatch) => Some([d0, tokens, 1, width]),
        (RotationAxes::HeadMajor, TableLayout::PerBatch) => Some([d0, 1, tokens, width]),
        (RotationAxes::TokenMajor, TableLayout::PerHead) => Some([1, tokens, heads, width]),
        (RotationAxes::HeadMajor, TableLayout::PerHead) => {
            return Err(Error::Msg(
                "qkv::apply_rope: a rank-≤3 per-head RoPE table is only supported in token-major \
                 layout (Mochi's `[seq, heads, head_dim/2]` tables); a head-major family must ship \
                 a pre-broadcast `[B, H, T, width]` table (LTX)"
                    .to_string(),
            ));
        }
    })
}

/// Diagnostics toggle recorded each time [`apply_rope_1d`] runs MLX's fused `fast::rope` kernel.
pub const FUSED_ROPE_TOGGLE: &str = "fused_rope";
/// Diagnostics site under which [`apply_rope_1d`] records fallbacks to the shared cos/sin route.
pub const FUSED_ROPE_SITE: &str = "mlx_gen::qkv::apply_rope_1d";

thread_local! {
    static FUSED_ROPE: Cell<bool> = const { Cell::new(false) };
}

/// Enable/disable the fused `fast::rope` route of [`apply_rope_1d`] on this thread.
pub fn set_fused_rope(on: bool) {
    FUSED_ROPE.set(on);
}

/// Whether [`apply_rope_1d`] may take the fused `fast::rope` route on this thread.
pub fn fused_rope() -> bool {
    FUSED_ROPE.get()
}

/// RAII guard setting [`fused_rope`] for its lifetime and restoring the prior value on drop.
#[must_use = "dropping the guard restores the prior fused-RoPE setting"]
pub struct FusedRopeGuard {
    prev: bool,
}

impl FusedRopeGuard {
    pub fn set(on: bool) -> Self {
        Self {
            prev: FUSED_ROPE.replace(on),
        }
    }
}

impl Drop for FusedRopeGuard {
    fn drop(&mut self) {
        FUSED_ROPE.set(self.prev);
    }
}

/// How a 1-D RoPE's per-pair angular frequencies are defined for `fast::rope`.
#[derive(Clone, Copy, Debug)]
pub enum RopeFrequencies<'a> {
    Base(f32),
    Periods(&'a Array),
}

/// Contiguous 1-D position layout expressible by `mlx_rs::fast::rope`.
#[derive(Clone, Copy, Debug)]
pub struct Rope1d<'a> {
    pub frequencies: RopeFrequencies<'a>,
    pub scale: f32,
    pub offset: i32,
}

impl Rope1d<'_> {
    pub fn standard(base: f32, offset: i32) -> Self {
        Self {
            frequencies: RopeFrequencies::Base(base),
            scale: 1.0,
            offset,
        }
    }
}

/// Why [`apply_rope_1d`] fell back to the shared cos/sin route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusedRopeRefusal {
    Disabled,
    NoRotation,
    Rank(usize),
    RotatedDims { rot: i32, head_dim: i32 },
    StreamDtype(Dtype),
    PromotionWouldBeLost { stream: Dtype, table: Dtype },
}

impl FusedRopeRefusal {
    pub fn label(&self) -> &'static str {
        match self {
            FusedRopeRefusal::Disabled => "fused_rope_disabled",
            FusedRopeRefusal::NoRotation => "no_rotation",
            FusedRopeRefusal::Rank(_) => "stream_not_rank4",
            FusedRopeRefusal::RotatedDims { .. } => "rotated_dims_not_whole_pairs",
            FusedRopeRefusal::StreamDtype(_) => "stream_dtype_not_float",
            FusedRopeRefusal::PromotionWouldBeLost { .. } => "promotion_would_be_lost",
        }
    }
}

/// Resolved `fast::rope` call parameters for one stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FusedRopePlan {
    pub dims: i32,
    pub traditional: bool,
    pub transpose: bool,
}

/// Pure admission check for the fused `fast::rope` route.
pub fn plan_fused_rope(
    shape: &[i32],
    stream: Dtype,
    table: Dtype,
    style: RopeStyle,
    axes: RotationAxes,
    rot_dims: Option<i32>,
    dtype: RopeDtype,
) -> std::result::Result<FusedRopePlan, FusedRopeRefusal> {
    let traditional = match style {
        RopeStyle::None => return Err(FusedRopeRefusal::NoRotation),
        RopeStyle::AdjacentPair | RopeStyle::InterleavedFull => true,
        RopeStyle::RotateHalf | RopeStyle::HalvesPaired => false,
    };
    if shape.len() != 4 {
        return Err(FusedRopeRefusal::Rank(shape.len()));
    }
    let head_dim = shape[3];
    let rot = rot_dims.unwrap_or(head_dim);
    if rot == 0 {
        return Err(FusedRopeRefusal::NoRotation);
    }
    if rot < 0 || rot > head_dim || rot % 2 != 0 {
        return Err(FusedRopeRefusal::RotatedDims { rot, head_dim });
    }
    let is_float = |d: Dtype| matches!(d, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16);
    if !is_float(stream) {
        return Err(FusedRopeRefusal::StreamDtype(stream));
    }
    if dtype == RopeDtype::Promoted && table != stream && stream != Dtype::Float32 {
        return Err(FusedRopeRefusal::PromotionWouldBeLost { stream, table });
    }
    Ok(FusedRopePlan {
        dims: rot,
        traditional,
        transpose: axes == RotationAxes::TokenMajor,
    })
}

fn fused_rope_call(x: &Array, plan: FusedRopePlan, layout: Rope1d<'_>) -> Result<Array> {
    let xt = if plan.transpose {
        x.transpose_axes(&[0, 2, 1, 3])?
    } else {
        x.clone()
    };
    let (base, freqs): (Option<f32>, Option<&Array>) = match layout.frequencies {
        RopeFrequencies::Base(base) => (Some(base), None),
        RopeFrequencies::Periods(periods) => (None, Some(periods)),
    };
    let out = mlx_rs::fast::rope(
        &xt,
        plan.dims,
        plan.traditional,
        base,
        layout.scale,
        layout.offset,
        freqs,
    )?;
    if plan.transpose {
        Ok(out.transpose_axes(&[0, 2, 1, 3])?)
    } else {
        Ok(out)
    }
}

/// Shared 1-D RoPE helper with an opt-in fused `fast::rope` route and automatic fallback to
/// [`apply_rope_eager`].
#[allow(clippy::too_many_arguments)]
pub fn apply_rope_1d(
    x: &Array,
    tables: RopeTables<'_>,
    layout: Rope1d<'_>,
    style: RopeStyle,
    axes: RotationAxes,
    rot_dims: Option<i32>,
    dtype: RopeDtype,
) -> Result<Array> {
    if crate::op_mode::is_composable_mode() {
        return apply_rope_eager(x, tables, style, axes, rot_dims, dtype);
    }
    let refusal = if fused_rope() {
        match plan_fused_rope(
            x.shape(),
            x.dtype(),
            tables.cos.dtype(),
            style,
            axes,
            rot_dims,
            dtype,
        ) {
            Ok(plan) => {
                record_toggle_event(FUSED_ROPE_TOGGLE, ToggleDisposition::Applied);
                return fused_rope_call(x, plan, layout);
            }
            Err(refusal) => refusal,
        }
    } else {
        FusedRopeRefusal::Disabled
    };
    record_fallback_event(FUSED_ROPE_SITE, refusal.label());
    apply_rope_eager(x, tables, style, axes, rot_dims, dtype)
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// TextRope, AxialRope3 / AxialRope, mrope_cos_sin, LlmRope
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Rotary position embedding for text encoders — HF half-split convention (`[1, seq_len, dim]`).
#[derive(Clone, Debug)]
pub struct TextRope {
    inv_freq: Vec<f32>,
    dim: i32,
}

impl TextRope {
    /// `dim` = `head_dim`, `theta` = RoPE base.
    pub fn new(dim: i32, theta: f32) -> Self {
        let inv_freq = standard_inv_freq(dim as usize, theta);
        Self { inv_freq, dim }
    }

    pub fn dim(&self) -> i32 {
        self.dim
    }

    pub fn inv_freq(&self) -> &[f32] {
        &self.inv_freq
    }

    /// Returns `(cos, sin)`, each `[1, seq_len, dim]`, for positions `0..seq_len`.
    pub fn forward(&self, seq_len: i32) -> Result<(Array, Array)> {
        self.forward_offset(seq_len, 0)
    }

    /// Returns `(cos, sin)`, each `[1, q_len, dim]`, for absolute positions `offset..offset+q_len`.
    pub fn forward_offset(&self, q_len: i32, offset: i32) -> Result<(Array, Array)> {
        let half = self.inv_freq.len();
        let mut freqs = Vec::with_capacity(q_len as usize * half);
        for s in 0..q_len {
            let pos = (offset + s) as f32;
            for &f in &self.inv_freq {
                freqs.push(pos * f);
            }
        }
        let freqs = Array::from_slice(&freqs, &[q_len, half as i32]);
        let emb = concatenate_axis(&[&freqs, &freqs], 1)?;
        let cos_t = cos(&emb)?.reshape(&[1, q_len, self.dim])?;
        let sin_t = sin(&emb)?.reshape(&[1, q_len, self.dim])?;
        Ok((cos_t, sin_t))
    }
}

/// Three-axis (frame / height / width) RoPE table builder (Qwen-Image / Lens DiT convention),
/// matching `candle_layers::rope::AxialRope3`.
#[derive(Clone, Debug)]
pub struct AxialRope3 {
    theta: f32,
    axes_dim: [usize; 3],
    half: usize,
}

/// Alias matching Layer Kit II naming across both backends.
pub type AxialRope = AxialRope3;

impl AxialRope3 {
    pub fn new(theta: f32, axes_dim: [usize; 3]) -> Self {
        Self {
            theta,
            axes_dim,
            half: axes_dim.iter().sum::<usize>() / 2,
        }
    }

    pub fn theta(&self) -> f32 {
        self.theta
    }

    pub fn axes_dim(&self) -> [usize; 3] {
        self.axes_dim
    }

    /// Concatenated inverse-frequency vector `[ω_frame, ω_h, ω_w]` (`Σ axes_dim / 2` wide).
    pub fn omega(&self) -> Vec<f32> {
        let mut all = Vec::with_capacity(self.half);
        for &dim in &self.axes_dim {
            for k in 0..dim / 2 {
                all.push(1.0f32 / self.theta.powf((2 * k) as f32 / dim as f32));
            }
        }
        all
    }

    /// Image-token `(cos, sin)` `[Σ lat_h_i·lat_w_i, Σ axes_dim / 2]` over `grids` in order.
    pub fn img_cos_sin_multi(&self, grids: &[(usize, usize)]) -> Result<(Array, Array)> {
        let omega = self.omega();
        let (n_f, n_h) = (self.axes_dim[0] / 2, self.axes_dim[1] / 2);
        let total: usize = grids.iter().map(|(h, w)| h * w).sum();
        let mut cos_v = vec![0f32; total * self.half];
        let mut sin_v = vec![0f32; total * self.half];
        let mut off = 0usize;
        for (idx, &(lat_h, lat_w)) in grids.iter().enumerate() {
            let h_center = (lat_h - lat_h / 2) as i64;
            let w_center = (lat_w - lat_w / 2) as i64;
            for h in 0..lat_h {
                for w in 0..lat_w {
                    let row = off + h * lat_w + w;
                    let hp = h as i64 - h_center;
                    let wp = w as i64 - w_center;
                    for (j, &om) in omega.iter().enumerate() {
                        let pos = if j < n_f {
                            idx as i64
                        } else if j < n_f + n_h {
                            hp
                        } else {
                            wp
                        } as f32;
                        let a = pos * om;
                        cos_v[row * self.half + j] = a.cos();
                        sin_v[row * self.half + j] = a.sin();
                    }
                }
            }
            off += lat_h * lat_w;
        }
        Ok((
            Array::from_slice(&cos_v, &[total as i32, self.half as i32]),
            Array::from_slice(&sin_v, &[total as i32, self.half as i32]),
        ))
    }

    /// Text-token `(cos, sin)` `[txt_seq, Σ axes_dim / 2]` for `grids`.
    pub fn txt_cos_sin_multi(
        &self,
        txt_seq: usize,
        grids: &[(usize, usize)],
    ) -> Result<(Array, Array)> {
        let omega = self.omega();
        let txt_base = grids
            .iter()
            .map(|(h, w)| (h / 2).max(w / 2))
            .max()
            .unwrap_or(0) as i64;
        let mut cos_v = vec![0f32; txt_seq * self.half];
        let mut sin_v = vec![0f32; txt_seq * self.half];
        for t in 0..txt_seq {
            let pos = (txt_base + t as i64) as f32;
            for (j, &om) in omega.iter().enumerate() {
                let a = pos * om;
                cos_v[t * self.half + j] = a.cos();
                sin_v[t * self.half + j] = a.sin();
            }
        }
        Ok((
            Array::from_slice(&cos_v, &[txt_seq as i32, self.half as i32]),
            Array::from_slice(&sin_v, &[txt_seq as i32, self.half as i32]),
        ))
    }
}

/// Build Qwen3-VL interleaved-MRoPE `(cos, sin)` `[s, head_dim/2]` (f32) tables matching
/// `candle_layers::rope::mrope_cos_sin`.
pub fn mrope_cos_sin(
    head_dim: usize,
    mrope_section: [usize; 3],
    rope_theta: f32,
    pt: &[i64],
    ph: &[i64],
    pw: &[i64],
) -> Result<(Array, Array)> {
    let s = pt.len();
    let half = head_dim / 2;
    let sec_h = mrope_section[1] * 3;
    let sec_w = mrope_section[2] * 3;
    let inv: Vec<f32> = (0..half)
        .map(|j| (rope_theta as f64).powf(-(2.0 * j as f64) / head_dim as f64) as f32)
        .collect();
    let mut freqs = vec![0f32; s * half];
    for (i, ((&t, &h), &w)) in pt.iter().zip(ph).zip(pw).enumerate() {
        for j in 0..half {
            let pos = if j < sec_h && j % 3 == 1 {
                h
            } else if j < sec_w && j % 3 == 2 {
                w
            } else {
                t
            };
            freqs[i * half + j] = pos as f32 * inv[j];
        }
    }
    let freqs = Array::from_slice(&freqs, &[s as i32, half as i32]);
    Ok((cos(&freqs)?, sin(&freqs)?))
}

/// Device-resident LLM RoPE table builder covering standard, partial, proportional (Gemma 4),
/// YaRN (DeepSeek), Llama-3 NTK-by-parts, chunked M-RoPE, and interleaved M-RoPE schedules.
#[derive(Clone, Debug)]
pub struct LlmRope {
    inv_freq: Vec<f32>,
    freq_row: Array,
    attention_factor: f32,
    dim: i32,
    interleaved: bool,
}

impl LlmRope {
    pub fn with_training_frequency_storage(&self, dtype: Dtype) -> Result<Self> {
        if !matches!(dtype, Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16) {
            return Err(Error::Unsupported(
                "training RoPE frequency storage requires F32/F16/BF16".into(),
            ));
        }
        if dtype == Dtype::Float32 {
            return Ok(self.clone());
        }
        let values = Array::from_slice(&self.inv_freq, &[self.inv_freq.len() as i32])
            .as_dtype_device(dtype, mlx_rs::StreamOrDevice::cpu())?
            .as_dtype_device(Dtype::Float32, mlx_rs::StreamOrDevice::cpu())?;
        mlx_rs::transforms::eval([&values])?;
        Ok(Self::new(
            values.as_slice::<f32>().to_vec(),
            self.dim,
            self.interleaved,
        ))
    }

    fn new(inv_freq: Vec<f32>, dim: i32, interleaved: bool) -> Self {
        let row: Vec<f32> = if interleaved {
            inv_freq.iter().flat_map(|&f| [f, f]).collect()
        } else {
            inv_freq.iter().chain(&inv_freq).copied().collect()
        };
        let freq_row = Array::from_slice(&row, &[row.len() as i32]);
        Self {
            inv_freq,
            freq_row,
            attention_factor: 1.0,
            dim,
            interleaved,
        }
    }

    #[doc(hidden)]
    pub fn scaled_neox(frequencies: Vec<f32>, attention_factor: f32) -> Self {
        let dim = frequencies.len() as i32 * 2;
        Self {
            attention_factor,
            ..Self::new(frequencies, dim, false)
        }
    }

    fn angle_tables(&self, emb: &Array, dtype: Dtype) -> Result<(Array, Array)> {
        let narrow = |value: Array| -> Result<Array> {
            let value = if self.attention_factor == 1.0 {
                value
            } else {
                multiply(value, Array::from_f32(self.attention_factor))?
            };
            Ok(value.as_dtype(dtype)?)
        };
        Ok((narrow(cos(emb)?)?, narrow(sin(emb)?)?))
    }

    pub fn standard(head_dim: i32, theta: f32) -> Self {
        Self::new(standard_inv_freq(head_dim as usize, theta), head_dim, false)
    }

    pub fn partial(rotary_dim: i32, theta: f32, interleaved: bool) -> Self {
        Self::new(
            standard_inv_freq(rotary_dim as usize, theta),
            rotary_dim,
            interleaved,
        )
    }

    pub fn proportional(
        head_dim: i32,
        theta: f32,
        partial_rotary_factor: f32,
        factor: f32,
    ) -> Self {
        let inv_freq = proportional_inv_freq(
            head_dim.max(0) as usize,
            theta,
            partial_rotary_factor,
            factor,
        );
        Self::new(inv_freq, head_dim, false)
    }

    pub fn yarn(
        rope_dim: i32,
        theta: f32,
        factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        original_context: f32,
    ) -> Self {
        let inv_freq = yarn_inv_freq(
            rope_dim as usize,
            theta,
            factor,
            beta_fast,
            beta_slow,
            original_context,
        );
        Self::new(inv_freq, rope_dim, true)
    }

    pub fn llama3(
        head_dim: i32,
        theta: f32,
        factor: f32,
        low_freq_factor: f32,
        high_freq_factor: f32,
        original_context: f32,
    ) -> Self {
        let inv_freq = ntk_inv_freq(
            head_dim as usize,
            theta,
            factor,
            low_freq_factor,
            high_freq_factor,
            original_context,
        );
        Self::new(inv_freq, head_dim, false)
    }

    pub fn dim(&self) -> i32 {
        self.dim
    }

    pub fn interleaved(&self) -> bool {
        self.interleaved
    }

    pub fn inv_freq(&self) -> &[f32] {
        &self.inv_freq
    }

    #[doc(hidden)]
    pub fn freq_row(&self) -> &Array {
        &self.freq_row
    }

    pub fn cos_sin(&self, seq_len: i32, offset: i32, dtype: Dtype) -> Result<(Array, Array)> {
        let positions = Array::arange::<i32, i32>(offset, offset + seq_len, None)?;
        self.tables(&positions, dtype)
    }

    pub fn cos_sin_at(&self, positions: &[i32], dtype: Dtype) -> Result<(Array, Array)> {
        let positions = Array::from_slice(positions, &[positions.len() as i32]);
        self.tables(&positions, dtype)
    }

    fn tables(&self, positions: &Array, dtype: Dtype) -> Result<(Array, Array)> {
        let n = positions.shape()[0];
        let pos = positions.as_dtype(Dtype::Float32)?.reshape(&[1, n, 1])?;
        let emb = multiply(&pos, &self.freq_row.reshape(&[1, 1, self.dim])?)?;
        self.angle_tables(&emb, dtype)
    }

    pub fn mrope_cos_sin(
        &self,
        position_ids: [&[i32]; 3],
        sections: [usize; 3],
        dtype: Dtype,
    ) -> Result<(Array, Array)> {
        if self.interleaved {
            return Err(Error::Unsupported(
                "mrope_cos_sin requires the NeoX (half-split) convention".into(),
            ));
        }
        let half = self.inv_freq.len();
        let sum: usize = sections.iter().sum();
        if sum != half {
            return Err(Error::Msg(format!(
                "mrope sections {sections:?} sum to {sum}, expected dim/2 = {half}"
            )));
        }
        let l = position_ids[0].len();
        if position_ids.iter().any(|row| row.len() != l) {
            return Err(Error::Msg(format!(
                "mrope position_ids rows must share one length, got {:?}",
                position_ids.map(<[i32]>::len)
            )));
        }

        let doubled = [
            sections[0],
            sections[1],
            sections[2],
            sections[0],
            sections[1],
            sections[2],
        ];
        let mut cuts = Vec::with_capacity(5);
        let mut acc = 0i32;
        for &d in doubled.iter().take(5) {
            acc += d as i32;
            cuts.push(acc);
        }

        let mut cos_pieces: Vec<Vec<Array>> = Vec::with_capacity(3);
        let mut sin_pieces: Vec<Vec<Array>> = Vec::with_capacity(3);
        for row in position_ids {
            let (cos_t, sin_t) = self.cos_sin_at(row, Dtype::Float32)?;
            cos_pieces.push(split_sections(&cos_t, &cuts, 2)?);
            sin_pieces.push(split_sections(&sin_t, &cuts, 2)?);
        }

        let cos_sel: Vec<&Array> = (0..6).map(|i| &cos_pieces[i % 3][i]).collect();
        let sin_sel: Vec<&Array> = (0..6).map(|i| &sin_pieces[i % 3][i]).collect();
        let cos_t = concatenate_axis(&cos_sel, 2)?.as_dtype(dtype)?;
        let sin_t = concatenate_axis(&sin_sel, 2)?.as_dtype(dtype)?;
        Ok((cos_t, sin_t))
    }

    pub fn mrope_interleaved_cos_sin(
        &self,
        position_ids: [&[i32]; 3],
        sections: [usize; 3],
        dtype: Dtype,
    ) -> Result<(Array, Array)> {
        if self.interleaved {
            return Err(Error::Unsupported(
                "mrope_interleaved_cos_sin requires the NeoX (half-split) convention".into(),
            ));
        }
        let half = self.inv_freq.len();
        let sum: usize = sections.iter().sum();
        if sum != half {
            return Err(Error::Msg(format!(
                "mrope sections {sections:?} sum to {sum}, expected dim/2 = {half}"
            )));
        }
        let l = position_ids[0].len();
        if position_ids.iter().any(|row| row.len() != l) {
            return Err(Error::Msg(format!(
                "mrope position_ids rows must share one length, got {:?}",
                position_ids.map(<[i32]>::len)
            )));
        }

        let mut axis_of = vec![0i32; half];
        for (axis, offset) in [(1usize, 1usize), (2usize, 2usize)] {
            let length = (sections[axis] * 3).min(half);
            let mut c = offset;
            while c < length {
                axis_of[c] = axis as i32;
                c += 3;
            }
        }

        let l = l as i32;
        let rows: Vec<i32> = position_ids
            .iter()
            .flat_map(|r| r.iter().copied())
            .collect();
        let rows = Array::from_slice(&rows, &[3, l]).as_dtype(Dtype::Float32)?;
        let axis_of = Array::from_slice(&axis_of, &[half as i32]);
        let pos = rows.take_axis(&axis_of, 0)?.transpose_axes(&[1, 0])?;
        let inv = self.freq_row.index(..half as i32);
        let freqs = multiply(&pos, &inv)?;
        let emb = concatenate_axis(&[&freqs, &freqs], 1)?.reshape(&[1, l, self.dim])?;
        self.angle_tables(&emb, dtype)
    }
}

/// Apply rotary embeddings to `[batch, seq, heads, head_dim]` using `[*, seq, rotary_dim]`
/// full-width `(cos, sin)` tables (LLM decoder convention: partial rotary + NeoX or interleaved).
pub fn apply_rope_llm(x: &Array, cos_t: &Array, sin_t: &Array, interleaved: bool) -> Result<Array> {
    let head_dim = x.shape()[3];
    let rd = *cos_t.shape().last().unwrap();
    let cos_t = cos_t.expand_dims(2)?;
    let sin_t = sin_t.expand_dims(2)?;

    let (x_rot, x_pass) = if rd < head_dim {
        let parts = split_sections(x, &[rd], 3)?;
        (parts[0].clone(), Some(parts[1].clone()))
    } else {
        (x.clone(), None)
    };

    let rotated = if interleaved {
        let sh = x_rot.shape();
        let (b, s, h) = (sh[0], sh[1], sh[2]);
        let pairs = x_rot.reshape(&[b, s, h, rd / 2, 2])?;
        let halves = split(&pairs, 2, 4)?;
        let rot =
            concatenate_axis(&[&halves[1].negative()?, &halves[0]], 4)?.reshape(&[b, s, h, rd])?;
        add(&multiply(&x_rot, &cos_t)?, &multiply(&rot, &sin_t)?)?
    } else {
        let halves = split(&x_rot, 2, 3)?;
        let rot = concatenate_axis(&[&halves[1].negative()?, &halves[0]], 3)?;
        add(&multiply(&x_rot, &cos_t)?, &multiply(&rot, &sin_t)?)?
    };

    match x_pass {
        Some(tail) => Ok(concatenate_axis(&[&rotated, &tail], 3)?),
        None => Ok(rotated),
    }
}
