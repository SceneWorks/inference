//! Parameterized QK-norm + RoPE + layout attention prologue and adapter-aware fused QKV
//! projection for Candle (`SW-6987` / `BACK-4`, ported from `mlx_layers::qkv`).
//!
//! Routes rotary embeddings through [`crate::rope::apply_rope`] (`candle_quant_kernels::media_rope`
//! fused CUDA kernels + bit-identical reference fallback) for every `media_rope`-compatible layout.

use std::cell::Cell;

use candle_core::{DType, Result, Tensor};
pub use gen_core::layer_kit::{
    NormDtype, QkNormPlacement, QkvPart, RopeDtype, RopeStyle, RotationAxes,
};

use crate::adapt::AdaptLinear;
use crate::norm::rms_norm_with_dtype;
use crate::rope::{
    apply_rope as kernel_apply_rope, apply_rope_reference as kernel_apply_rope_reference,
    rotate_pairwise, RopeLayout, RopeMath, RopePairing, RopeSpec as KernelRopeSpec,
};

/// Which stream leads a joint attention sequence (`[image, text]` vs `[text, image]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamOrder {
    /// `[image, text]` — Lens, Ideogram.
    ImageFirst,
    /// `[text, image]` — Mage, Chroma, PID.
    TextFirst,
}

impl From<gen_core::layer_kit::StreamOrder> for StreamOrder {
    fn from(value: gen_core::layer_kit::StreamOrder) -> Self {
        match value {
            gen_core::layer_kit::StreamOrder::ImageFirst => Self::ImageFirst,
            gen_core::layer_kit::StreamOrder::TextFirst => Self::TextFirst,
        }
    }
}

impl From<StreamOrder> for gen_core::layer_kit::StreamOrder {
    fn from(value: StreamOrder) -> Self {
        match value {
            StreamOrder::ImageFirst => Self::ImageFirst,
            StreamOrder::TextFirst => Self::TextFirst,
        }
    }
}

/// A `(cos, sin)` position table borrowed for [`apply_rope`] / [`RopeSpec`].
#[derive(Clone, Copy, Debug)]
pub struct RopeTables<'a> {
    pub cos: &'a Tensor,
    pub sin: &'a Tensor,
}

impl<'a> RopeTables<'a> {
    pub fn new(cos: &'a Tensor, sin: &'a Tensor) -> Self {
        Self { cos, sin }
    }
}

/// The QK-norm half of [`AttnPrepSpec`]. Weights are borrowed, never owned or packed.
#[derive(Clone, Copy, Debug)]
pub struct QkNormSpec<'a> {
    pub q: Option<&'a Tensor>,
    pub k: Option<&'a Tensor>,
    pub eps: f64,
    pub placement: QkNormPlacement,
    pub dtype: NormDtype,
}

impl<'a> QkNormSpec<'a> {
    pub fn none() -> Self {
        Self {
            q: None,
            k: None,
            eps: 0.0,
            placement: QkNormPlacement::PerHeadPostSplit,
            dtype: NormDtype::Native,
        }
    }

    pub fn per_head(q: &'a Tensor, k: &'a Tensor, eps: f64) -> Self {
        Self {
            q: Some(q),
            k: Some(k),
            eps,
            placement: QkNormPlacement::PerHeadPostSplit,
            dtype: NormDtype::Native,
        }
    }

    pub fn full_dim_pre_split(q: &'a Tensor, k: &'a Tensor, eps: f64) -> Self {
        Self {
            q: Some(q),
            k: Some(k),
            eps,
            placement: QkNormPlacement::FullDimPreSplit,
            dtype: NormDtype::Native,
        }
    }

    pub fn with_dtype(mut self, dtype: NormDtype) -> Self {
        self.dtype = dtype;
        self
    }
}

/// The RoPE half of [`AttnPrepSpec`].
#[derive(Clone, Copy, Debug)]
pub struct RopeSpec<'a> {
    pub style: RopeStyle,
    pub q: Option<RopeTables<'a>>,
    pub k: Option<RopeTables<'a>>,
    pub rot_dims: Option<usize>,
    pub dtype: RopeDtype,
}

impl Default for RopeSpec<'_> {
    fn default() -> Self {
        Self {
            style: RopeStyle::None,
            q: None,
            k: None,
            rot_dims: None,
            dtype: RopeDtype::Promoted,
        }
    }
}

/// Complete attention prologue specification: geometry plus QK-norm, RoPE, and layout knobs.
#[derive(Clone, Copy, Debug)]
pub struct AttnPrepSpec<'a> {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub qk_norm: QkNormSpec<'a>,
    pub rope: RopeSpec<'a>,
    pub rotation_axes: RotationAxes,
}

impl<'a> AttnPrepSpec<'a> {
    pub fn new(heads: usize, head_dim: usize) -> Self {
        Self {
            heads,
            kv_heads: heads,
            head_dim,
            qk_norm: QkNormSpec::none(),
            rope: RopeSpec::default(),
            rotation_axes: RotationAxes::TokenMajor,
        }
    }

    pub fn with_kv_heads(mut self, kv_heads: usize) -> Self {
        self.kv_heads = kv_heads;
        self
    }

    pub fn with_qk_norm(mut self, spec: QkNormSpec<'a>) -> Self {
        self.qk_norm = spec;
        self
    }

    pub fn with_rope(mut self, spec: RopeSpec<'a>) -> Self {
        self.rope = spec;
        self
    }

    pub fn with_rotation_axes(mut self, axes: RotationAxes) -> Self {
        self.rotation_axes = axes;
        self
    }

    pub fn kv_groups(&self) -> usize {
        self.heads.checked_div(self.kv_heads).unwrap_or(1)
    }
}

/// How the caller's Q/K/V projections arrive.
pub enum QkvSource<'a> {
    Packed(&'a Tensor),
    Separate {
        q: &'a Tensor,
        k: &'a Tensor,
        v: &'a Tensor,
    },
}

/// Prepared Q/K/V triple in BHSD (`[B, H, S, D]`) layout.
#[derive(Clone, Debug)]
pub struct QkvHeads {
    pub q: Tensor,
    pub k: Tensor,
    pub v: Tensor,
}

/// Split a `[B, S, H·D]` projection into `[B, S, H, D]` heads.
pub fn split_heads(x: &Tensor, heads: usize, head_dim: usize) -> Result<Tensor> {
    let dims = x.dims();
    if dims.len() != 3 {
        candle_core::bail!("qkv::split_heads expects [B, S, heads·head_dim], got {dims:?}");
    }
    x.reshape((dims[0], dims[1], heads, head_dim))
}

/// `[B, S, H, D] ↔ [B, H, S, D]` — the SDPA transpose (its own inverse).
pub fn transpose_heads(x: &Tensor) -> Result<Tensor> {
    x.transpose(1, 2)
}

/// `[B, H, S, D] → [B, S, H·D]` — post-SDPA head merge.
pub fn merge_heads(x: &Tensor) -> Result<Tensor> {
    let (b, h, s, d) = x.dims4()?;
    x.transpose(1, 2)?.contiguous()?.reshape((b, s, h * d))
}

/// Repeat each KV head `groups` times along the head axis (`TokenMajor` axis 2, `HeadMajor` axis 1).
pub fn repeat_kv(x: &Tensor, groups: usize, axes: RotationAxes) -> Result<Tensor> {
    if groups <= 1 {
        return Ok(x.clone());
    }
    let dims = x.dims();
    if dims.len() != 4 {
        candle_core::bail!("qkv::repeat_kv expects a rank-4 stream, got {dims:?}");
    }
    let head_axis = match axes {
        RotationAxes::TokenMajor => 2usize,
        RotationAxes::HeadMajor => 1usize,
    };
    let expanded = x.unsqueeze(head_axis + 1)?;
    let mut target = dims.to_vec();
    target.insert(head_axis + 1, groups);
    let broadcast = expanded.broadcast_as(target.as_slice())?;
    let mut merged = dims.to_vec();
    merged[head_axis] = dims[head_axis] * groups;
    broadcast.contiguous()?.reshape(merged.as_slice())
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
    dims: [usize; 3],
    width: usize,
) -> Result<(TableLayout, Option<[usize; 4]>)> {
    let [d0, d1, d2] = dims;
    let (tokens, heads) = match axes {
        RotationAxes::TokenMajor => (d1, d2),
        RotationAxes::HeadMajor => (d2, d1),
    };
    let shared = tokens * width;
    let mut layout: Option<TableLayout> = None;
    for (name, t) in [("cos", tables.cos), ("sin", tables.sin)] {
        let sh = t.dims();
        let n: usize = sh.iter().product();
        let found = if sh.len() == 4 {
            let target = [d0, d1, d2, width];
            if sh
                .iter()
                .zip(target.iter())
                .all(|(&a, &b)| a == 1 || a == b)
            {
                TableLayout::PreBroadcast
            } else {
                candle_core::bail!(
                    "qkv::apply_rope: {name} table {sh:?} is rank-4 but does not broadcast against \
                     the stream's {target:?}"
                );
            }
        } else if n == shared {
            TableLayout::Shared
        } else if n == d0 * shared {
            TableLayout::PerBatch
        } else if n == heads * shared {
            TableLayout::PerHead
        } else {
            candle_core::bail!(
                "qkv::apply_rope: {name} table has {n} elements but the stream needs {tokens} × \
                 {width}, or {d0} × that per batch, or {heads} × that per head; table shape {sh:?}"
            );
        };
        match layout {
            None => layout = Some(found),
            Some(first) if first == found => {}
            Some(first) => {
                candle_core::bail!(
                    "qkv::apply_rope: cos and sin tables disagree on layout ({first:?} vs {found:?})"
                );
            }
        }
    }
    let layout = layout.expect("both tables were classified");
    let shape = match (axes, layout) {
        (_, TableLayout::PreBroadcast) => None,
        (RotationAxes::TokenMajor, TableLayout::Shared) => Some([1, tokens, 1, width]),
        (RotationAxes::HeadMajor, TableLayout::Shared) => Some([1, 1, tokens, width]),
        (RotationAxes::TokenMajor, TableLayout::PerBatch) => Some([d0, tokens, 1, width]),
        (RotationAxes::HeadMajor, TableLayout::PerBatch) => Some([d0, 1, tokens, width]),
        (RotationAxes::TokenMajor, TableLayout::PerHead) => Some([1, tokens, heads, width]),
        (RotationAxes::HeadMajor, TableLayout::PerHead) => {
            candle_core::bail!(
                "qkv::apply_rope: a rank-≤3 per-head RoPE table is only supported in token-major \
                 layout; head-major families must supply a pre-broadcast [B, H, T, width] table"
            );
        }
    };
    Ok((layout, shape))
}

/// Apply rotary embeddings over a rank-4 stream (`[B, S, H, D]` or `[B, H, S, D]`), routing
/// through `candle_quant_kernels::media_rope` (via [`crate::rope::apply_rope`]) whenever the
/// table broadcasts over heads, and falling back to composable ops for per-head tables.
pub fn apply_rope(
    x: &Tensor,
    tables: RopeTables<'_>,
    style: RopeStyle,
    axes: RotationAxes,
    rot_dims: Option<usize>,
    dtype: RopeDtype,
) -> Result<Tensor> {
    rotate(x, tables, style, axes, rot_dims, dtype, true)
}

/// [`apply_rope`] pinned to the composable reference path (never takes the CUDA fused kernel).
pub fn apply_rope_eager(
    x: &Tensor,
    tables: RopeTables<'_>,
    style: RopeStyle,
    axes: RotationAxes,
    rot_dims: Option<usize>,
    dtype: RopeDtype,
) -> Result<Tensor> {
    rotate(x, tables, style, axes, rot_dims, dtype, false)
}

fn rotate(
    x: &Tensor,
    tables: RopeTables<'_>,
    style: RopeStyle,
    axes: RotationAxes,
    rot_dims: Option<usize>,
    dtype: RopeDtype,
    allow_fused: bool,
) -> Result<Tensor> {
    if style == RopeStyle::None {
        return Ok(x.clone());
    }
    let (d0, d1, d2, head_dim) = x.dims4()?;
    let rot = rot_dims.unwrap_or(head_dim);
    if rot > head_dim {
        candle_core::bail!("qkv::apply_rope: rot_dims {rot} outside [0, {head_dim}]");
    }
    if rot == 0 {
        return Ok(x.clone());
    }
    if !rot.is_multiple_of(2) {
        candle_core::bail!("qkv::apply_rope: rot_dims {rot} must be even");
    }

    let expected_width = match style {
        RopeStyle::None => unreachable!(),
        RopeStyle::AdjacentPair | RopeStyle::HalvesPaired => rot / 2,
        RopeStyle::RotateHalf | RopeStyle::InterleavedFull => rot,
    };
    let (table_layout, target_shape) = expect_table(tables, axes, [d0, d1, d2], expected_width)?;

    let head_axis = match axes {
        RotationAxes::TokenMajor => 2usize,
        RotationAxes::HeadMajor => 1usize,
    };
    let kernel_compatible_table = match table_layout {
        TableLayout::Shared | TableLayout::PerBatch => true,
        TableLayout::PreBroadcast => {
            tables.cos.dim(head_axis)? == 1 && tables.sin.dim(head_axis)? == 1
        }
        TableLayout::PerHead => false,
    };

    if kernel_compatible_table {
        let pairing = match style {
            RopeStyle::None => unreachable!(),
            RopeStyle::AdjacentPair | RopeStyle::InterleavedFull => RopePairing::Interleaved,
            RopeStyle::RotateHalf | RopeStyle::HalvesPaired => RopePairing::SplitHalf,
        };
        let layout = match axes {
            RotationAxes::TokenMajor => RopeLayout::Bshd,
            RotationAxes::HeadMajor => RopeLayout::Bhsd,
        };
        let promoted_to_f32 = x.dtype() == DType::F32
            || tables.cos.dtype() == DType::F32
            || tables.sin.dtype() == DType::F32;
        let math = match dtype {
            RopeDtype::Stream => RopeMath::Native,
            RopeDtype::RestoreInput => RopeMath::F32,
            RopeDtype::Promoted => {
                if promoted_to_f32 {
                    RopeMath::F32
                } else {
                    RopeMath::Native
                }
            }
        };
        let mut spec = KernelRopeSpec::new(pairing, layout).with_math(math);
        if rot < head_dim {
            spec = spec.with_rotary_dim(rot);
        }
        let cos_b = match target_shape {
            Some(sh) => tables.cos.contiguous()?.reshape(sh.as_slice())?,
            None => tables.cos.clone(),
        };
        let sin_b = match target_shape {
            Some(sh) => tables.sin.contiguous()?.reshape(sh.as_slice())?,
            None => tables.sin.clone(),
        };
        let input = if dtype == RopeDtype::Promoted && promoted_to_f32 && x.dtype() != DType::F32 {
            x.to_dtype(DType::F32)?
        } else {
            x.clone()
        };
        return if allow_fused && !crate::op_mode::any_composable(&[&input, &cos_b, &sin_b]) {
            kernel_apply_rope(&input, &cos_b, &sin_b, &spec)
        } else {
            kernel_apply_rope_reference(&input, &cos_b, &sin_b, &spec)
        };
    }

    // Per-head / multi-head pre-broadcast tables (Mochi, LTX `[B, H, T, D/2]`): composable path.
    if rot < head_dim {
        let head = x.narrow(3, 0, rot)?;
        let tail = x.narrow(3, rot, head_dim - rot)?;
        let rotated = rotate(&head, tables, style, axes, None, dtype, allow_fused)?;
        let tail = if tail.dtype() == rotated.dtype() {
            tail
        } else {
            tail.to_dtype(rotated.dtype())?
        };
        return Tensor::cat(&[&rotated, &tail], 3);
    }

    let in_dtype = x.dtype();
    let compute_dtype = match dtype {
        RopeDtype::Stream => in_dtype,
        RopeDtype::RestoreInput => DType::F32,
        RopeDtype::Promoted => {
            if tables.cos.dtype() == DType::F32
                || tables.sin.dtype() == DType::F32
                || in_dtype == DType::F32
            {
                DType::F32
            } else {
                in_dtype
            }
        }
    };
    let xm = if x.dtype() == compute_dtype {
        x.clone()
    } else {
        x.to_dtype(compute_dtype)?
    };
    let prep_table = |t: &Tensor| -> Result<Tensor> {
        let t = if t.dtype() == compute_dtype {
            t.clone()
        } else {
            t.to_dtype(compute_dtype)?
        };
        match target_shape {
            Some(sh) => t.contiguous()?.reshape(sh.as_slice()),
            None => Ok(t),
        }
    };
    let (cos_t, sin_t) = (prep_table(tables.cos)?, prep_table(tables.sin)?);

    let out = match style {
        RopeStyle::None => unreachable!(),
        RopeStyle::AdjacentPair => {
            let half = head_dim / 2;
            let pairs = xm.contiguous()?.reshape((d0, d1, d2, half, 2))?;
            let real = pairs.narrow(4, 0, 1)?.squeeze(4)?;
            let imag = pairs.narrow(4, 1, 1)?.squeeze(4)?;
            let out_r = (real.broadcast_mul(&cos_t)? - imag.broadcast_mul(&sin_t)?)?;
            let out_i = (imag.broadcast_mul(&cos_t)? + real.broadcast_mul(&sin_t)?)?;
            Tensor::stack(&[&out_r, &out_i], 4)?.reshape((d0, d1, d2, head_dim))?
        }
        RopeStyle::RotateHalf => {
            let half = head_dim / 2;
            let x1 = xm.narrow(3, 0, half)?;
            let x2 = xm.narrow(3, half, half)?;
            let rot_x = Tensor::cat(&[&x2.neg()?, &x1], 3)?;
            (xm.broadcast_mul(&cos_t)? + rot_x.broadcast_mul(&sin_t)?)?
        }
        RopeStyle::HalvesPaired => {
            let half = head_dim / 2;
            let x1 = xm.narrow(3, 0, half)?;
            let x2 = xm.narrow(3, half, half)?;
            let first = (x1.broadcast_mul(&cos_t)? - x2.broadcast_mul(&sin_t)?)?;
            let second = (x2.broadcast_mul(&cos_t)? + x1.broadcast_mul(&sin_t)?)?;
            Tensor::cat(&[&first, &second], 3)?
        }
        RopeStyle::InterleavedFull => {
            let rot_x = rotate_pairwise(&xm)?;
            (xm.broadcast_mul(&cos_t)? + rot_x.broadcast_mul(&sin_t)?)?
        }
    };

    match dtype {
        RopeDtype::Promoted | RopeDtype::Stream => Ok(out),
        RopeDtype::RestoreInput if out.dtype() == in_dtype => Ok(out),
        RopeDtype::RestoreInput => out.to_dtype(in_dtype),
    }
}

/// Run one stream's full attention prologue and return Q/K/V in BHSD (`[B, H, S, D]`).
pub fn prepare(src: QkvSource<'_>, spec: &AttnPrepSpec<'_>) -> Result<QkvHeads> {
    let (mut q, mut k, v) = match src {
        QkvSource::Packed(packed) => {
            let q_out = spec.heads * spec.head_dim;
            let kv_out = spec.kv_heads * spec.head_dim;
            let dims = packed.dims();
            let Some(&last) = dims.last() else {
                candle_core::bail!("qkv::prepare: packed projection has no axes");
            };
            if last != q_out + 2 * kv_out {
                candle_core::bail!(
                    "qkv::prepare: packed projection is {last} wide, expected {} \
                     (heads {} · head_dim {} + 2 · kv_heads {} · head_dim)",
                    q_out + 2 * kv_out,
                    spec.heads,
                    spec.head_dim,
                    spec.kv_heads
                );
            }
            let axis = dims.len() - 1;
            let q = packed.narrow(axis, 0, q_out)?;
            let k = packed.narrow(axis, q_out, kv_out)?;
            let v = packed.narrow(axis, q_out + kv_out, kv_out)?;
            (q, k, v)
        }
        QkvSource::Separate { q, k, v } => (q.clone(), k.clone(), v.clone()),
    };

    if spec.qk_norm.placement == QkNormPlacement::FullDimPreSplit {
        if let Some(w) = spec.qk_norm.q {
            q = rms_norm_with_dtype(&q, w, spec.qk_norm.eps, spec.qk_norm.dtype)?;
        }
        if let Some(w) = spec.qk_norm.k {
            k = rms_norm_with_dtype(&k, w, spec.qk_norm.eps, spec.qk_norm.dtype)?;
        }
    }

    let mut q = split_heads(&q, spec.heads, spec.head_dim)?;
    let mut k = split_heads(&k, spec.kv_heads, spec.head_dim)?;
    let mut v = split_heads(&v, spec.kv_heads, spec.head_dim)?;

    if spec.qk_norm.placement == QkNormPlacement::PerHeadPostSplit {
        if let Some(w) = spec.qk_norm.q {
            q = rms_norm_with_dtype(&q, w, spec.qk_norm.eps, spec.qk_norm.dtype)?;
        }
        if let Some(w) = spec.qk_norm.k {
            k = rms_norm_with_dtype(&k, w, spec.qk_norm.eps, spec.qk_norm.dtype)?;
        }
    }

    if spec.qk_norm.dtype == NormDtype::PromoteToF32 {
        for s in [&mut q, &mut k, &mut v] {
            if s.dtype() != DType::F32 {
                *s = s.to_dtype(DType::F32)?;
            }
        }
    }

    if spec.rotation_axes == RotationAxes::HeadMajor {
        q = transpose_heads(&q)?;
        k = transpose_heads(&k)?;
        v = transpose_heads(&v)?;
    }

    if spec.rope.style != RopeStyle::None {
        if let Some(t) = spec.rope.q {
            q = apply_rope(
                &q,
                t,
                spec.rope.style,
                spec.rotation_axes,
                spec.rope.rot_dims,
                spec.rope.dtype,
            )?;
        }
        if let Some(t) = spec.rope.k {
            k = apply_rope(
                &k,
                t,
                spec.rope.style,
                spec.rotation_axes,
                spec.rope.rot_dims,
                spec.rope.dtype,
            )?;
        }
    }

    let groups = spec.kv_groups();
    if groups > 1 {
        k = repeat_kv(&k, groups, spec.rotation_axes)?;
        v = repeat_kv(&v, groups, spec.rotation_axes)?;
    }

    if spec.rotation_axes == RotationAxes::TokenMajor {
        q = transpose_heads(&q)?;
        k = transpose_heads(&k)?;
        v = transpose_heads(&v)?;
    }
    Ok(QkvHeads { q, k, v })
}

impl StreamOrder {
    /// Concatenate two prepared BHSD streams along the token axis (axis 2) in this order.
    pub fn join(&self, image: &QkvHeads, text: &QkvHeads) -> Result<QkvHeads> {
        let (a, b) = match self {
            StreamOrder::ImageFirst => (image, text),
            StreamOrder::TextFirst => (text, image),
        };
        Ok(QkvHeads {
            q: Tensor::cat(&[&a.q, &b.q], 2)?,
            k: Tensor::cat(&[&a.k, &b.k], 2)?,
            v: Tensor::cat(&[&a.v, &b.v], 2)?,
        })
    }

    /// Token count leading the joint sequence.
    pub fn lead_tokens(&self, image_tokens: usize, text_tokens: usize) -> usize {
        match self {
            StreamOrder::ImageFirst => image_tokens,
            StreamOrder::TextFirst => text_tokens,
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// Adapter-aware fused QKV projection for Candle
// ─────────────────────────────────────────────────────────────────────────────────────────────

thread_local! {
    static FUSED_QKV: Cell<bool> = const { Cell::new(false) };
}

/// Enable/disable read-side QKV projection fusion on the current thread (opt-in; defaults `false`).
pub fn set_fused_qkv(on: bool) {
    FUSED_QKV.set(on);
}

/// Whether QKV projection fusion is enabled on the current thread.
pub fn fused_qkv() -> bool {
    FUSED_QKV.get()
}

/// RAII guard restoring the prior [`fused_qkv`] value on drop.
#[must_use = "dropping the guard restores the prior fused-QKV setting"]
pub struct FusedQkvGuard {
    prev: bool,
}

impl FusedQkvGuard {
    pub fn set(on: bool) -> Self {
        Self {
            prev: FUSED_QKV.replace(on),
        }
    }
}

impl Drop for FusedQkvGuard {
    fn drop(&mut self) {
        FUSED_QKV.set(self.prev);
    }
}

/// Why a Q/K/V triple could not be packed into one dense matrix on Candle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoFusion {
    Disabled,
    AdaptersInstalled,
    MixedBases,
    UnsupportedBase,
    Unfused,
    InputWidthMismatch,
    BiasMismatch,
    DtypeOrDeviceMismatch,
}

#[derive(Clone)]
struct SplitQkv {
    q: AdaptLinear,
    k: AdaptLinear,
    v: AdaptLinear,
}

#[derive(Clone)]
enum Backing {
    Split(Box<SplitQkv>),
    Packed {
        linear: AdaptLinear,
        splits: [usize; 2],
    },
}

/// Adapter-aware fused QKV projection over three [`AdaptLinear`]s (Candle twin of
/// `mlx_layers::qkv::FusedQkvProjection`).
#[derive(Clone)]
pub struct FusedQkvProjection {
    backing: Backing,
    refusal: Option<NoFusion>,
}

impl std::fmt::Debug for FusedQkvProjection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FusedQkvProjection")
            .field("fused", &self.fusion_engaged())
            .field("packed_shape", &self.packed_shape())
            .field("refusal", &self.refusal)
            .finish()
    }
}

impl FusedQkvProjection {
    pub fn new(q: AdaptLinear, k: AdaptLinear, v: AdaptLinear) -> Self {
        let mut me = Self {
            backing: Backing::Split(Box::new(SplitQkv { q, k, v })),
            refusal: None,
        };
        me.repack();
        me
    }

    pub fn repack(&mut self) {
        if let Backing::Packed { .. } = self.backing {
            self.refusal = None;
            return;
        }
        if !fused_qkv() {
            self.refusal = Some(NoFusion::Disabled);
            return;
        }
        let Backing::Split(parts) = &self.backing else {
            unreachable!("the packed arm returned above");
        };
        match try_pack(&parts.q, &parts.k, &parts.v) {
            Ok((linear, splits)) => {
                self.backing = Backing::Packed { linear, splits };
                self.refusal = None;
            }
            Err(why) => {
                self.refusal = Some(why);
            }
        }
    }

    pub fn unfuse(&mut self) -> Result<()> {
        if let Backing::Packed { linear, splits } = &self.backing {
            let (q, k, v) = split_parts(linear, *splits)?;
            self.backing = Backing::Split(Box::new(SplitQkv { q, k, v }));
            self.refusal = Some(NoFusion::Unfused);
        }
        Ok(())
    }

    pub fn fusion_engaged(&self) -> bool {
        matches!(self.backing, Backing::Packed { .. })
    }

    pub fn refusal(&self) -> Option<&NoFusion> {
        self.refusal.as_ref()
    }

    pub fn packed_shape(&self) -> Option<(usize, usize)> {
        match &self.backing {
            Backing::Packed { linear, .. } => Some(linear.base_shape()),
            Backing::Split(_) => None,
        }
    }

    pub fn parts_mut(&mut self) -> Result<(&mut AdaptLinear, &mut AdaptLinear, &mut AdaptLinear)> {
        self.unfuse()?;
        match &mut self.backing {
            Backing::Split(p) => Ok((&mut p.q, &mut p.k, &mut p.v)),
            Backing::Packed { .. } => unreachable!("unfuse leaves the split backing"),
        }
    }

    pub fn part_mut(&mut self, part: QkvPart) -> Result<&mut AdaptLinear> {
        self.unfuse()?;
        match &mut self.backing {
            Backing::Split(p) => Ok(match part {
                QkvPart::Q => &mut p.q,
                QkvPart::K => &mut p.k,
                QkvPart::V => &mut p.v,
            }),
            Backing::Packed { .. } => unreachable!("unfuse leaves the split backing"),
        }
    }

    pub fn forward_packed(&self, x: &Tensor) -> Result<Tensor> {
        match &self.backing {
            Backing::Packed { linear, .. } => linear.forward(x),
            Backing::Split(p) => {
                let q = p.q.forward(x)?;
                let k = p.k.forward(x)?;
                let v = p.v.forward(x)?;
                let axis = q.rank() - 1;
                Tensor::cat(&[&q, &k, &v], axis)
            }
        }
    }

    pub fn forward(&self, x: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        match &self.backing {
            Backing::Packed { linear, splits } => {
                let out = linear.forward(x)?;
                let axis = out.rank() - 1;
                let total = out.dim(axis)?;
                let q = out.narrow(axis, 0, splits[0])?;
                let k = out.narrow(axis, splits[0], splits[1] - splits[0])?;
                let v = out.narrow(axis, splits[1], total - splits[1])?;
                Ok((q, k, v))
            }
            Backing::Split(p) => Ok((p.q.forward(x)?, p.k.forward(x)?, p.v.forward(x)?)),
        }
    }
}

fn has_live_adapters(l: &AdaptLinear) -> bool {
    l.adapters.iter().any(|a| a.default_scale() != 0.0)
}

fn try_pack(
    q: &AdaptLinear,
    k: &AdaptLinear,
    v: &AdaptLinear,
) -> std::result::Result<(AdaptLinear, [usize; 2]), NoFusion> {
    let parts = [q, k, v];
    if parts.iter().any(|l| has_live_adapters(l)) {
        return Err(NoFusion::AdaptersInstalled);
    }
    let inp = q.in_features;
    if parts.iter().any(|l| l.in_features != inp) {
        return Err(NoFusion::InputWidthMismatch);
    }
    let dense_count = parts.iter().filter(|l| l.dense_base().is_some()).count();
    if dense_count == 0 {
        return Err(NoFusion::UnsupportedBase);
    }
    if dense_count != parts.len() {
        return Err(NoFusion::MixedBases);
    }

    let mut weights = Vec::with_capacity(3);
    let mut biases = Vec::with_capacity(3);
    let mut ref_dtype: Option<DType> = None;
    let mut ref_dev: Option<candle_core::DeviceLocation> = None;
    for l in parts {
        let base = l.dense_base().ok_or(NoFusion::MixedBases)?;
        let w = base.weight();
        match ref_dtype {
            None => {
                ref_dtype = Some(w.dtype());
                ref_dev = Some(w.device().location());
            }
            Some(dt) if dt == w.dtype() && ref_dev == Some(w.device().location()) => {}
            Some(_) => return Err(NoFusion::DtypeOrDeviceMismatch),
        }
        weights.push(w);
        if let Some(b) = base.bias() {
            biases.push(b);
        }
    }
    if !biases.is_empty() && biases.len() != parts.len() {
        return Err(NoFusion::BiasMismatch);
    }
    let weight = Tensor::cat(&weights, 0).map_err(|_| NoFusion::InputWidthMismatch)?;
    let bias = if biases.is_empty() {
        None
    } else {
        Some(Tensor::cat(&biases, 0).map_err(|_| NoFusion::BiasMismatch)?)
    };
    let splits = [q.out_features, q.out_features + k.out_features];
    let total_out = q.out_features + k.out_features + v.out_features;
    let packed = AdaptLinear::from_dense(candle_nn::Linear::new(weight, bias), inp, total_out);
    Ok((packed, splits))
}

fn split_parts(
    linear: &AdaptLinear,
    splits: [usize; 2],
) -> Result<(AdaptLinear, AdaptLinear, AdaptLinear)> {
    let Some(base) = linear.dense_base() else {
        candle_core::bail!("qkv::split_parts: packed base is not dense");
    };
    let w = base.weight();
    let total = w.dim(0)?;
    let inp = linear.in_features;
    let ranges = [
        (0, splits[0]),
        (splits[0], splits[1] - splits[0]),
        (splits[1], total - splits[1]),
    ];
    let make = |(start, len): (usize, usize)| -> Result<AdaptLinear> {
        let wp = w.narrow(0, start, len)?.contiguous()?;
        let bp = match base.bias() {
            Some(b) => Some(b.narrow(0, start, len)?.contiguous()?),
            None => None,
        };
        Ok(AdaptLinear::from_dense(
            candle_nn::Linear::new(wp, bp),
            inp,
            len,
        ))
    };
    Ok((make(ranges[0])?, make(ranges[1])?, make(ranges[2])?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qkv_apply_rope_promoted_matches_native_vs_f32_across_kernel_and_fallback() {
        let dev = candle_core::Device::Cpu;
        let x_bf16 = Tensor::ones((1, 2, 2, 4), DType::BF16, &dev).unwrap();
        let cos_bf16 = Tensor::ones((2, 2), DType::BF16, &dev).unwrap();
        let sin_bf16 = Tensor::zeros((2, 2), DType::BF16, &dev).unwrap();
        let out_native = apply_rope(
            &x_bf16,
            RopeTables::new(&cos_bf16, &sin_bf16),
            RopeStyle::AdjacentPair,
            RotationAxes::TokenMajor,
            None,
            RopeDtype::Promoted,
        )
        .unwrap();
        assert_eq!(out_native.dtype(), DType::BF16);

        let sin_f32 = Tensor::zeros((2, 2), DType::F32, &dev).unwrap();
        let out_sin_f32 = apply_rope(
            &x_bf16,
            RopeTables::new(&cos_bf16, &sin_f32),
            RopeStyle::AdjacentPair,
            RotationAxes::TokenMajor,
            None,
            RopeDtype::Promoted,
        )
        .unwrap();
        assert_eq!(out_sin_f32.dtype(), DType::F32);
    }
}
