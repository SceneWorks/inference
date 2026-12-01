//! Shared MLX conditioning modules (`SW-7008` / `ENG-12` / `COMP-5` / `COMP-3` / `DEC-13`).
//!
//! Single MLX home for the six shared conditioning mechanisms wired through
//! [`crate::block_stack::MlxBlockStack`] and [`RefBundle`]:
//!
//! - [`ControlNetResidualInjector`] — grid-aligned `post_block` scaled residual addition +
//!   spatial boundary rebuild helper (`resize_grid_aligned_spatial_nchw`).
//! - [`VaceHintInjector`] — grid-aligned VACE hint `post_block` injection + spatio-temporal
//!   control grid rebuild helper (`rebuild_vace_control_grid`).
//! - [`DecoupledExtraKvInjector`] & [`attend_decoupled_bhsd`] — geometry-free IP-Adapter / PuLID /
//!   InstantID decoupled cross-attention `extra_kv` injection routed through [`AttentionOp`].
//! - [`ReferenceTokenConcatenator`] — sequence-axis reference-token concatenation, RoPE position
//!   offset assembly, and target/reference unconcat slicing distinguishing
//!   [`ReferenceConcatMode::OwnGeometry`] vs [`ReferenceConcatMode::TargetGridAnchor`].
//! - [`BackendRefBundle`] — MLX specialization of [`RefBundle`] separating grid-aligned and
//!   geometry-free entries with fail-closed boundary transitions (`DEC-13`).

use mlx_rs::ops::{add, concatenate_axis, gt, multiply};
use mlx_rs::{Array, Dtype};

pub use gen_core::conditioning_module::{
    classify_conditioning_kind, BoundaryAction, BoundaryEntryDecision, BoundaryRebuildSupport,
    BoundaryTransitionPlan, ConditioningBoundaryError, ConditioningGeometryClass,
    ConditioningHookSeam, ConditioningModuleKind, ConditioningModuleSpec,
    ConditioningTransitionError, ControlResidualHook, ControlResidualSchedule,
    ExtraKvConditioningHook, ExtraKvSchedule, GeometryFreeEntry, GridAlignedEntry, PhaseGeometry,
    RefBundle, ReferenceConcatMode, ReferenceConcatPlacement, ReferenceConcatPlan,
    ReferenceSegment, RouteConditioningDeclaration, TypedConditioningBundle, VaceControlGridLayout,
    VaceHintHook,
};

use crate::array::{contiguous, scalar, slice_range};
use crate::attention::{AttentionOp, AttnMask, AttnPolicy};
use crate::block_stack::{BlockHookContext, BlockPostResult, BlockStackHooks, ExtraKvPayload};
use crate::{Error, Result};

// ─────────────────────────────────────────────────────────────────────────────────────────────
// 1. ControlNet residual injector (GridAligned, post_block)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Shared MLX ControlNet / Fun-Controlnet-Union `post_block` residual injector (`COMP-3`,
/// `COMP-5`).
///
/// Supports both pre-scaled residuals (matching FLUX.1 / Qwen-Image exact numeric order) and
/// on-the-fly scaled residuals (`hidden + residual * scale`, matching FLUX.2). When `residuals`
/// is empty or `scale == 0.0`, [`Self::is_inert`] returns `true` so [`crate::block_stack::MlxBlockStack`]
/// executes its `AP3` zero-overhead fast path.
#[derive(Clone, Debug)]
pub struct ControlNetResidualInjector {
    residuals: Vec<Array>,
    schedule: ControlResidualSchedule,
    scale: f32,
    pre_scaled: bool,
}

impl ControlNetResidualInjector {
    /// Construct an injector that multiplies each matched residual by `scale` at injection time.
    pub fn new(residuals: Vec<Array>, schedule: ControlResidualSchedule, scale: f32) -> Self {
        Self {
            residuals,
            schedule,
            scale,
            pre_scaled: false,
        }
    }

    /// Construct an injector from residuals already pre-scaled by `scale` (preserving the exact
    /// pre-scaled multiplication order of FLUX.1 and Qwen-Image).
    pub fn from_pre_scaled(
        residuals: Vec<Array>,
        schedule: ControlResidualSchedule,
        scale: f32,
    ) -> Self {
        Self {
            residuals,
            schedule,
            scale,
            pre_scaled: true,
        }
    }

    /// Pre-scale raw `residuals` once by `scale` and construct an injector with `schedule`.
    pub fn pre_scale(
        residuals: &[Array],
        schedule: ControlResidualSchedule,
        scale: f32,
    ) -> Result<Self> {
        let required = schedule.required_residuals();
        if scale == 0.0 || required == 0 {
            return Ok(Self::empty());
        }
        if residuals.len() < required {
            return Err(Error::Msg(format!(
                "ControlNetResidualInjector::pre_scale: schedule requires {required} residual(s), \
                 but only {} were provided",
                residuals.len()
            )));
        }
        let s = scalar(scale);
        let scaled = residuals
            .iter()
            .map(|r| Ok(multiply(r, &s)?))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self::from_pre_scaled(scaled, schedule, scale))
    }

    /// Inert empty injector (`is_inert() == true`).
    pub fn empty() -> Self {
        Self {
            residuals: Vec::new(),
            schedule: ControlResidualSchedule::PerBlock { count: 0 },
            scale: 0.0,
            pre_scaled: true,
        }
    }

    /// Alias for [`Self::empty`] matching [`ControlResidualHook::none`].
    pub fn none() -> Self {
        Self::empty()
    }

    #[inline]
    pub fn is_inert(&self) -> bool {
        self.scale == 0.0 || self.schedule.required_residuals() == 0
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    pub fn schedule(&self) -> &ControlResidualSchedule {
        &self.schedule
    }

    pub fn residuals(&self) -> &[Array] {
        &self.residuals
    }

    /// Add the scheduled ControlNet residual (if any) for `block_idx` onto `hidden`.
    ///
    /// Fails closed with a typed error if the schedule requests a residual slot missing from
    /// `self.residuals` (`DEC-13`).
    pub fn apply_to_hidden(&self, block_idx: usize, hidden: Array) -> Result<Array> {
        if self.is_inert() {
            return Ok(hidden);
        }
        let Some(res_idx) = self.schedule.residual_index(block_idx) else {
            return Ok(hidden);
        };
        let res = self.residuals.get(res_idx).ok_or_else(|| {
            Error::Msg(format!(
                "ControlNetResidualInjector: block {block_idx} requires residual index {res_idx}, \
                 but only {} residual(s) were provided",
                self.residuals.len()
            ))
        })?;
        if self.pre_scaled {
            Ok(add(&hidden, res)?)
        } else {
            Ok(add(&hidden, &multiply(res, scalar(self.scale))?)?)
        }
    }
}

impl BlockStackHooks<Array> for ControlNetResidualInjector {
    type ExtraKv = ();

    #[inline]
    fn is_inert(&self) -> bool {
        ControlNetResidualInjector::is_inert(self)
    }

    fn post_block(
        &mut self,
        state: Array,
        ctx: &BlockHookContext<'_>,
    ) -> gen_core::Result<BlockPostResult<Array>> {
        let next = self
            .apply_to_hidden(ctx.local_index, state)
            .map_err(gen_core::Error::from)?;
        Ok(BlockPostResult::Continue(next))
    }
}

/// Dual-stream MMDiT hook: adds ControlNet residuals to the image stream `.1` of `(txt, img)`.
impl BlockStackHooks<(Array, Array)> for ControlNetResidualInjector {
    type ExtraKv = ();

    #[inline]
    fn is_inert(&self) -> bool {
        ControlNetResidualInjector::is_inert(self)
    }

    fn post_block(
        &mut self,
        (txt, img): (Array, Array),
        ctx: &BlockHookContext<'_>,
    ) -> gen_core::Result<BlockPostResult<(Array, Array)>> {
        let img = self
            .apply_to_hidden(ctx.local_index, img)
            .map_err(gen_core::Error::from)?;
        Ok(BlockPostResult::Continue((txt, img)))
    }
}

/// Resize a grid-aligned 4-D `[B, C, H, W]` latent/hint tensor to `[B, C, dst_h, dst_w]` using
/// `gen_core`'s exact half-pixel-clamped bilinear law, preserving the input dtype.
pub fn resize_grid_aligned_spatial_nchw(x: &Array, dst_h: usize, dst_w: usize) -> Result<Array> {
    let sh = x.shape();
    if sh.len() != 4 {
        return Err(Error::Msg(format!(
            "resize_grid_aligned_spatial_nchw: expected 4-D [B, C, H, W], got {sh:?}"
        )));
    }
    let (b, c, src_h, src_w) = (
        sh[0] as usize,
        sh[1] as usize,
        sh[2] as usize,
        sh[3] as usize,
    );
    if b == 0 || c == 0 || src_h == 0 || src_w == 0 || dst_h == 0 || dst_w == 0 {
        return Err(Error::Msg(format!(
            "resize_grid_aligned_spatial_nchw: dimensions must be non-zero, \
             got src=({b}, {c}, {src_h}, {src_w}), dst=({dst_h}, {dst_w})"
        )));
    }
    if src_h == dst_h && src_w == dst_w {
        return Ok(x.clone());
    }
    let orig_dtype = x.dtype();
    let f32_arr = contiguous(&x.as_dtype(Dtype::Float32)?)?;
    crate::exec_policy::materialize(&f32_arr)?;
    let src = f32_arr
        .try_as_slice::<f32>()
        .map_err(|e| Error::Msg(format!("resize_grid_aligned_spatial_nchw readback: {e}")))?;
    let resized =
        gen_core::resize_bilinear_half_pixel_clamp_f32(src, b, c, src_h, src_w, dst_h, dst_w)?;
    let out = Array::from_slice(&resized, &[b as i32, c as i32, dst_h as i32, dst_w as i32]);
    Ok(out.as_dtype(orig_dtype)?)
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// 2. VACE hint injector (GridAligned, post_block + spatio-temporal grid rebuild)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Shared MLX Wan-VACE hint injector (`COMP-3`, `COMP-5`).
///
/// Injects `hints[slot] * scales[slot]` into the main DiT stream at each block index listed in
/// `vace_layers`. Implements [`BlockStackHooks<Array>`] with `AP3` inert fast path when no hints
/// are active.
#[derive(Clone, Debug)]
pub struct VaceHintInjector {
    vace_layers: Vec<usize>,
    hints: Vec<Array>,
    scales: Vec<f32>,
}

impl VaceHintInjector {
    pub fn new(vace_layers: Vec<usize>, hints: Vec<Array>, scales: Vec<f32>) -> Result<Self> {
        if vace_layers.len() != hints.len() || scales.len() != hints.len() {
            return Err(Error::Msg(format!(
                "VaceHintInjector length mismatch: vace_layers={}, hints={}, scales={}",
                vace_layers.len(),
                hints.len(),
                scales.len()
            )));
        }
        Ok(Self {
            vace_layers,
            hints,
            scales,
        })
    }

    #[inline]
    pub fn is_inert(&self) -> bool {
        self.hints.is_empty() || self.scales.iter().all(|&s| s == 0.0)
    }

    pub fn hint_slot(&self, block_idx: usize) -> Option<usize> {
        self.vace_layers
            .iter()
            .position(|&layer| layer == block_idx)
    }

    /// Add the scheduled VACE hint (if any) for `block_idx` onto `hidden`.
    pub fn apply_post_block(&self, block_idx: usize, hidden: Array) -> Result<Array> {
        let Some(slot) = self.hint_slot(block_idx) else {
            return Ok(hidden);
        };
        let scale = self.scales[slot];
        if scale == 0.0 {
            return Ok(hidden);
        }
        Ok(add(&hidden, &multiply(&self.hints[slot], scalar(scale))?)?)
    }
}

impl BlockStackHooks<Array> for VaceHintInjector {
    type ExtraKv = ();

    #[inline]
    fn is_inert(&self) -> bool {
        VaceHintInjector::is_inert(self)
    }

    fn post_block(
        &mut self,
        state: Array,
        ctx: &BlockHookContext<'_>,
    ) -> gen_core::Result<BlockPostResult<Array>> {
        let next = self
            .apply_post_block(ctx.local_index, state)
            .map_err(gen_core::Error::from)?;
        Ok(BlockPostResult::Continue(next))
    }
}

/// Rebuild a 4-D Wan-VACE control latent `[C, F, H, W]` at
/// `(layout.num_ref_frames + target_latent_frames, target_h, target_w)` with layout-aware handling
/// of leading reference frames, 32-ch video latents, and 64-ch 8×8 pixel-unshuffled binary masks:
///
/// - Leading `layout.num_ref_frames` frames are preserved separately and resized spatially without
///   temporally mixing into video frames.
/// - Trailing video frames (`num_ref_frames..F`) are temporally resampled with nearest-exact
///   indexing to `target_latent_frames`.
/// - Video channels (`0..video_channels`) are resized spatially with half-pixel-clamped bilinear
///   interpolation.
/// - Mask channels (`video_channels..video_channels + mask_channels`) are unfolded from
///   `[s², F', H, W]` back to pixel-resolution `[F', 1, H*s, W*s]` (exact inverse of
///   `prepare_masks`), resized spatially to `[F', 1, target_h*s, target_w*s]`, binarized (`> 0.5`),
///   and re-unfolded back to `[s², F', target_h, target_w]`.
///
/// Fails closed if any source or target dimension is zero, if the channel layout does not match
/// `layout` (e.g. non-96-ch tensors for Wan), or if `src_f <= layout.num_ref_frames`.
pub fn rebuild_vace_control_grid(
    control: &Array,
    target_latent_frames: usize,
    target_h: usize,
    target_w: usize,
    layout: VaceControlGridLayout,
) -> Result<Array> {
    let sh = control.shape();
    if sh.len() != 4 {
        return Err(Error::Msg(format!(
            "rebuild_vace_control_grid: expected 4-D [C, F, H, W], got {sh:?}"
        )));
    }
    let (c, src_f, src_h, src_w) = (
        sh[0] as usize,
        sh[1] as usize,
        sh[2] as usize,
        sh[3] as usize,
    );
    if c == 0
        || src_f == 0
        || src_h == 0
        || src_w == 0
        || target_latent_frames == 0
        || target_h == 0
        || target_w == 0
    {
        return Err(Error::Msg(format!(
            "rebuild_vace_control_grid: source and target dimensions must be non-zero, \
             got src=({c}, {src_f}, {src_h}, {src_w}), target=({target_latent_frames}, {target_h}, {target_w})"
        )));
    }
    let src_video_f = layout.validate_tensor(c, src_f)?;
    let num_ref = layout.num_ref_frames;
    let total_out_f = num_ref.checked_add(target_latent_frames).ok_or_else(|| {
        Error::Msg("rebuild_vace_control_grid: output frame count overflow".into())
    })?;
    if src_video_f == target_latent_frames && src_h == target_h && src_w == target_w {
        return Ok(control.clone());
    }

    // Preserve leading reference frames [0..num_ref] unmixed; resample video segment [num_ref..src_f].
    let temporal = if src_video_f == target_latent_frames {
        control.clone()
    } else {
        let mut idx: Vec<i32> = Vec::with_capacity(total_out_f);
        for r in 0..num_ref {
            idx.push(r as i32);
        }
        for i in 0..target_latent_frames {
            let s = (((i as f64) + 0.5) * (src_video_f as f64) / (target_latent_frames as f64))
                .floor() as i64;
            let clamped = s.clamp(0, src_video_f as i64 - 1) as usize;
            idx.push((num_ref + clamped) as i32);
        }
        let idx_arr = Array::from_slice(&idx, &[total_out_f as i32]);
        control.take_axis(&idx_arr, 1)?
    };

    if src_h == target_h && src_w == target_w {
        return Ok(temporal);
    }

    let video_c = layout.video_channels;
    let s = layout.vae_stride;
    let src_mask_h = src_h.checked_mul(s).ok_or_else(|| {
        Error::Msg("rebuild_vace_control_grid: source mask height overflow".into())
    })?;
    let src_mask_w = src_w.checked_mul(s).ok_or_else(|| {
        Error::Msg("rebuild_vace_control_grid: source mask width overflow".into())
    })?;
    let dst_mask_h = target_h.checked_mul(s).ok_or_else(|| {
        Error::Msg("rebuild_vace_control_grid: target mask height overflow".into())
    })?;
    let dst_mask_w = target_w.checked_mul(s).ok_or_else(|| {
        Error::Msg("rebuild_vace_control_grid: target mask width overflow".into())
    })?;

    // 1. Video channels [0..video_c]: [C_v, F', H, W] -> [F', C_v, H, W] -> bilinear -> [C_v, F', target_h, target_w].
    let video_part = slice_range(&temporal, 0, 0, video_c as i32)?;
    let video_fchw = video_part.transpose_axes(&[1, 0, 2, 3])?;
    let video_resized = resize_grid_aligned_spatial_nchw(&video_fchw, target_h, target_w)?
        .transpose_axes(&[1, 0, 2, 3])?;

    // 2. Mask channels [video_c..c]: unfold [s², F', H, W] -> [F', 1, H*s, W*s] (exact inverse of
    //    `prepare_masks`), bilinear resize -> binarize (> 0.5) -> re-unfold [s², F', target_h, target_w].
    let mask_part = slice_range(&temporal, 0, video_c as i32, c as i32)?;
    let orig_dtype = mask_part.dtype();
    let s_i = s as i32;
    let out_f_i = total_out_f as i32;
    let mask_full = mask_part
        .as_dtype(Dtype::Float32)?
        .reshape(&[s_i, s_i, out_f_i, src_h as i32, src_w as i32])?
        .transpose_axes(&[2, 3, 0, 4, 1])?
        .reshape(&[out_f_i, 1, src_mask_h as i32, src_mask_w as i32])?;
    let mask_full_resized = resize_grid_aligned_spatial_nchw(&mask_full, dst_mask_h, dst_mask_w)?;
    let mask_bin = gt(&mask_full_resized, scalar(0.5))?.as_dtype(orig_dtype)?;
    let mask_resized = mask_bin
        .reshape(&[out_f_i, target_h as i32, s_i, target_w as i32, s_i])?
        .transpose_axes(&[2, 4, 0, 1, 3])?
        .reshape(&[
            layout.mask_channels as i32,
            out_f_i,
            target_h as i32,
            target_w as i32,
        ])?;

    Ok(concatenate_axis(&[&video_resized, &mask_resized], 0)?)
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// 3. Decoupled extra-KV injector (GeometryFree: IP-Adapter / PuLID / InstantID face IP)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Per-block decoupled cross-attention K/V payload delivered through [`BlockStackHooks::extra_kv`].
#[derive(Clone, Debug)]
pub struct DecoupledKvPayload {
    /// Key tensor `[B, H, N_kv, D_head]`.
    pub k: Array,
    /// Value tensor `[B, H, N_kv, D_head]`.
    pub v: Array,
    /// Conditioning residual scale (`ip_adapter_scale` / `id_weight`).
    pub scale: f32,
    /// Adapter/CA slot index matching the schedule.
    pub slot_index: usize,
}

/// Shared MLX decoupled cross-attention `extra_kv` injector for IP-Adapter, PuLID, and InstantID
/// face-IP conditioning (`COMP-3`, `COMP-5`).
///
/// Geometry-free: K/V slots depend only on the reference/face tokens, never on target `(H, W)`.
#[derive(Clone, Debug)]
pub struct DecoupledExtraKvInjector {
    kv_slots: Vec<(Array, Array)>,
    schedule: ExtraKvSchedule,
    scale: f32,
}

impl DecoupledExtraKvInjector {
    pub fn new(kv_slots: Vec<(Array, Array)>, schedule: ExtraKvSchedule, scale: f32) -> Self {
        Self {
            kv_slots,
            schedule,
            scale,
        }
    }

    #[inline]
    pub fn is_inert(&self) -> bool {
        self.scale == 0.0 || self.kv_slots.is_empty() || self.schedule.num_slots() == 0
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    pub fn schedule(&self) -> &ExtraKvSchedule {
        &self.schedule
    }

    pub fn slot_for_block(&self, block_idx: usize) -> Option<DecoupledKvPayload> {
        if self.is_inert() {
            return None;
        }
        let slot_index = self.schedule.slot_index(block_idx)?;
        let (k, v) = self.kv_slots.get(slot_index)?;
        Some(DecoupledKvPayload {
            k: k.clone(),
            v: v.clone(),
            scale: self.scale,
            slot_index,
        })
    }
}

impl<S> BlockStackHooks<S> for DecoupledExtraKvInjector {
    type ExtraKv = DecoupledKvPayload;

    #[inline]
    fn is_inert(&self) -> bool {
        DecoupledExtraKvInjector::is_inert(self)
    }

    fn extra_kv(
        &mut self,
        _state: &S,
        ctx: &BlockHookContext<'_>,
    ) -> gen_core::Result<Option<ExtraKvPayload<Self::ExtraKv>>> {
        Ok(self
            .slot_for_block(ctx.local_index)
            .map(|payload| ExtraKvPayload::new(ctx.global_index, payload)))
    }
}

/// Shared decoupled cross-attention residual computation routed through [`AttentionOp::attend_bhsd`]
/// (`SW-6986` / `COMP-5`):
///
/// Given query `[B, H, S_q, D_head]` and K/V `[B, H, S_kv, D_head]`, computes
/// `weight_scale · reshape([B, S_q, H·D_head], SDPA(q, k, v, attn_scale))`.
pub fn attend_decoupled_bhsd(
    query_bhsd: &Array,
    k_bhsd: &Array,
    v_bhsd: &Array,
    attn_scale: f32,
    weight_scale: f32,
    policy: AttnPolicy<'_>,
) -> Result<Array> {
    let sh = query_bhsd.shape();
    if sh.len() != 4 {
        return Err(Error::Msg(format!(
            "attend_decoupled_bhsd: expected 4-D [B, H, S, D], got {sh:?}"
        )));
    }
    let (b, heads, head_dim) = (sh[0], sh[1], sh[3]);
    let dtype = query_bhsd.dtype();
    let o = AttentionOp::attend_bhsd(
        query_bhsd,
        k_bhsd,
        v_bhsd,
        attn_scale,
        AttnMask::None,
        policy,
    )?;
    let o = o
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[b, -1, heads * head_dim])?;
    Ok(multiply(&o, &Array::from(weight_scale).as_dtype(dtype)?)?)
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// 4. Reference-token concatenation (OwnGeometry vs TargetGridAnchor)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// One reference token tensor paired with its geometry semantics and RoPE offset.
pub struct ReferenceTokenInput<'a> {
    pub id: String,
    pub tokens: &'a Array,
    pub mode: ReferenceConcatMode,
    pub rope_offset: [i64; 4],
    pub rebuild_support: BoundaryRebuildSupport,
}

impl<'a> ReferenceTokenInput<'a> {
    pub fn own_geometry(id: impl Into<String>, tokens: &'a Array, rope_offset: [i64; 4]) -> Self {
        Self {
            id: id.into(),
            tokens,
            mode: ReferenceConcatMode::OwnGeometry,
            rope_offset,
            rebuild_support: BoundaryRebuildSupport::Supported,
        }
    }

    pub fn target_grid_anchor(
        id: impl Into<String>,
        tokens: &'a Array,
        rope_offset: [i64; 4],
        rebuild_support: BoundaryRebuildSupport,
    ) -> Self {
        Self {
            id: id.into(),
            tokens,
            mode: ReferenceConcatMode::TargetGridAnchor,
            rope_offset,
            rebuild_support,
        }
    }
}

/// Shared MLX sequence-axis reference-token concatenator and unconcat slicer (`COMP-5`).
pub struct ReferenceTokenConcatenator;

impl ReferenceTokenConcatenator {
    /// Concatenate `target` `[B, S_target, D]` with `refs` `[B, S_i, D]` along axis `1` in
    /// `placement` order (`Suffix` = `[target, ref_0, ...]`, `Prefix` = `[ref_0, ..., target]`).
    pub fn concat_tokens(
        target: &Array,
        refs: &[ReferenceTokenInput<'_>],
        placement: ReferenceConcatPlacement,
    ) -> Result<(Array, ReferenceConcatPlan)> {
        let t_sh = target.shape();
        if t_sh.len() != 3 {
            return Err(Error::Msg(format!(
                "ReferenceTokenConcatenator::concat_tokens: expected 3-D [B, S, D] target, got {t_sh:?}"
            )));
        }
        let target_len = t_sh[1] as usize;
        let mut specs = Vec::with_capacity(refs.len());
        let mut arrays: Vec<&Array> = Vec::with_capacity(refs.len() + 1);

        if placement == ReferenceConcatPlacement::Suffix {
            arrays.push(target);
        }
        for r in refs {
            let r_sh = r.tokens.shape();
            if r_sh.len() != 3 || r_sh[0] != t_sh[0] || r_sh[2] != t_sh[2] {
                return Err(Error::Msg(format!(
                    "ReferenceTokenConcatenator: reference '{}' shape {r_sh:?} incompatible with target {t_sh:?}",
                    r.id
                )));
            }
            specs.push((
                r.id.clone(),
                r.mode,
                r_sh[1] as usize,
                r.rope_offset,
                r.rebuild_support.clone(),
            ));
            arrays.push(r.tokens);
        }
        if placement == ReferenceConcatPlacement::Prefix {
            arrays.push(target);
        }

        let plan = match placement {
            ReferenceConcatPlacement::Suffix => ReferenceConcatPlan::suffix(target_len, specs),
            ReferenceConcatPlacement::Prefix => ReferenceConcatPlan::prefix(target_len, specs),
        };
        let joint = if arrays.len() == 1 {
            target.clone()
        } else {
            concatenate_axis(&arrays, 1)?
        };
        Ok((joint, plan))
    }

    /// Slice the target token range back out of a concatenated sequence `[B, S_total, D]`.
    pub fn slice_target_tokens(joint: &Array, plan: &ReferenceConcatPlan) -> Result<Array> {
        slice_range(
            joint,
            1,
            plan.target_range.start as i32,
            plan.target_range.end as i32,
        )
    }

    /// Slice reference `ref_index` out of a concatenated sequence `[B, S_total, D]`.
    pub fn slice_reference_tokens(
        joint: &Array,
        plan: &ReferenceConcatPlan,
        ref_index: usize,
    ) -> Result<Array> {
        let seg = plan.references.get(ref_index).ok_or_else(|| {
            Error::Msg(format!(
                "ReferenceTokenConcatenator: ref_index {ref_index} out of range (len={})",
                plan.references.len()
            ))
        })?;
        slice_range(
            joint,
            1,
            seg.token_range.start as i32,
            seg.token_range.end as i32,
        )
    }

    /// Assemble 4-axis RoPE position IDs `[t/id, y, x, extra]` for target + reference grids.
    pub fn build_rope_positions(
        target_ids: &[[i64; 4]],
        ref_grids: &[(usize, usize, [i64; 4])],
        placement: ReferenceConcatPlacement,
    ) -> Vec<[i64; 4]> {
        let ref_total: usize = ref_grids.iter().map(|(h, w, _)| h * w).sum();
        let mut out = Vec::with_capacity(target_ids.len() + ref_total);
        if placement == ReferenceConcatPlacement::Suffix {
            out.extend_from_slice(target_ids);
        }
        for &(h, w, offset) in ref_grids {
            for y in 0..h {
                for x in 0..w {
                    out.push([
                        offset[0],
                        offset[1] + y as i64,
                        offset[2] + x as i64,
                        offset[3],
                    ]);
                }
            }
        }
        if placement == ReferenceConcatPlacement::Prefix {
            out.extend_from_slice(target_ids);
        }
        out
    }
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// 5. BackendRefBundle: MLX tensor-backed RefBundle
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// MLX backend [`RefBundle`] separating grid-aligned (`G = Array`) and geometry-free (`F = Array`)
/// conditioning payloads with typed boundary transitions (`COMP-5`, `DEC-13`).
#[derive(Clone, Debug)]
pub struct BackendRefBundle<G = Array, F = Array> {
    inner: RefBundle<G, F>,
}

impl<G, F> Default for BackendRefBundle<G, F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<G, F> BackendRefBundle<G, F> {
    pub fn new() -> Self {
        Self {
            inner: RefBundle::new(),
        }
    }

    pub fn from_inner(inner: RefBundle<G, F>) -> Self {
        Self { inner }
    }

    pub fn inner(&self) -> &RefBundle<G, F> {
        &self.inner
    }

    pub fn inner_mut(&mut self) -> &mut RefBundle<G, F> {
        &mut self.inner
    }

    pub fn into_inner(self) -> RefBundle<G, F> {
        self.inner
    }

    /// Execute a validated boundary transition from `from` to `to`, carrying `geometry_free`
    /// untouched and invoking `rebuild` only for `grid_aligned` entries when geometry changes.
    pub fn execute_boundary_transition(
        self,
        from: PhaseGeometry,
        to: PhaseGeometry,
        rebuild: impl FnMut(&GridAlignedEntry<G>, PhaseGeometry) -> Result<G>,
    ) -> Result<(Self, BoundaryTransitionPlan)> {
        match self.inner.into_transition_to(from, to, rebuild) {
            Ok((next, plan)) => Ok((Self { inner: next }, plan)),
            Err(ConditioningTransitionError::Boundary(err)) => {
                let core_err: gen_core::Error = err.into();
                Err(core_err.into())
            }
            Err(ConditioningTransitionError::RebuildFailed { error, .. }) => Err(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block_stack::{
        BlockGroupKind, BlockGroupLayout, BlockStackConfig, BlockStackLayout, MlxBlockStack,
    };
    use gen_core::CancelFlag;

    #[test]
    fn controlnet_residual_injector_runs_on_mlx_block_stack_and_supports_ap3_inert_fast_path() {
        let layout = BlockStackLayout::single_group(
            "mlx_ctrl_test",
            BlockGroupLayout::new("double_blocks", "blocks.", BlockGroupKind::DoubleStream, 4),
        );
        let stack = MlxBlockStack::new(layout).unwrap();
        let cfg = BlockStackConfig::resident_default();
        let cancel = CancelFlag::default();
        let blocks = [0usize, 1, 2, 3];

        let r0 = Array::from_slice(&[2.0f32, 4.0], &[1, 1, 2]);
        let r1 = Array::from_slice(&[6.0f32, 8.0], &[1, 1, 2]);
        let mut hook = ControlNetResidualInjector::new(
            vec![r0, r1],
            ControlResidualSchedule::Interval {
                num_blocks: 4,
                num_residuals: 2,
            },
            0.5,
        );
        assert!(!hook.is_inert());

        let init_txt = Array::from_slice(&[1.0f32, 1.0], &[1, 1, 2]);
        let init_img = Array::from_slice(&[0.0f32, 0.0], &[1, 1, 2]);
        let ((txt_out, img_out), diag) = stack
            .run_resident(
                0,
                &blocks,
                &cfg,
                &cancel,
                (init_txt, init_img),
                &mut hook,
                |_b, (t, i), _kv, _ctx| Ok((t, i)),
            )
            .unwrap();
        assert_eq!(diag.blocks_executed, 4);
        crate::exec_policy::materialize_all([&txt_out, &img_out]).unwrap();
        // txt untouched; img gets 2*(r0*0.5) + 2*(r1*0.5) = [2+6, 4+8] = [8, 12]
        assert_eq!(txt_out.as_slice::<f32>(), &[1.0, 1.0]);
        assert_eq!(img_out.as_slice::<f32>(), &[8.0, 12.0]);

        // Zero scale => inert fast path (no residual add)
        let mut inert = ControlNetResidualInjector::new(
            vec![Array::from_slice(&[100.0f32, 100.0], &[1, 1, 2])],
            ControlResidualSchedule::PerBlock { count: 4 },
            0.0,
        );
        assert!(inert.is_inert());
        let (img_only, _) = stack
            .run_resident(
                0,
                &blocks,
                &cfg,
                &cancel,
                Array::from_slice(&[3.0f32, 5.0], &[1, 1, 2]),
                &mut inert,
                |_b, x, _kv, _ctx| Ok(x),
            )
            .unwrap();
        crate::exec_policy::materialize(&img_only).unwrap();
        assert_eq!(img_only.as_slice::<f32>(), &[3.0, 5.0]);
    }

    #[test]
    fn vace_hint_injector_and_grid_rebuild_work_on_mlx() {
        let layout = BlockStackLayout::single_group(
            "mlx_vace_test",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::CrossAttention, 4),
        );
        let stack = MlxBlockStack::new(layout).unwrap();
        let cfg = BlockStackConfig::resident_default();
        let cancel = CancelFlag::default();
        let blocks = [0usize, 1, 2, 3];

        let h0 = Array::from_slice(&[10.0f32, 20.0], &[1, 1, 2]);
        let h2 = Array::from_slice(&[4.0f32, 8.0], &[1, 1, 2]);
        let mut hook = VaceHintInjector::new(vec![0, 2], vec![h0, h2], vec![0.5, 0.25]).unwrap();

        let (out, _) = stack
            .run_resident(
                0,
                &blocks,
                &cfg,
                &cancel,
                Array::from_slice(&[1.0f32, 2.0], &[1, 1, 2]),
                &mut hook,
                |_b, x, _kv, _ctx| Ok(x),
            )
            .unwrap();
        crate::exec_policy::materialize(&out).unwrap();
        // [1,2] + [5,10] + [1,2] = [7, 14]
        assert_eq!(out.as_slice::<f32>(), &[7.0, 14.0]);

        // Rebuild 96-ch Wan-VACE control latent with num_ref=1 and a sharp mid-block spatial step
        // edge at pixel resolution (W_pix = 3*8 = 24 -> edge at x=12, mid-way inside latent col 1;
        // resizing to target_w=6 -> W_pix = 48 must yield clean left-24 zeros, right-24 ones with
        // no 8-pixel sawtooth/Venetian-blind artifacts).
        let (num_ref, src_video_f, src_h, src_w) = (1usize, 2usize, 2usize, 3usize);
        let (dst_video_f, dst_h, dst_w) = (4usize, 4usize, 6usize);
        let src_f = num_ref + src_video_f;

        // Distinct per-frame video values: ref frame = 100.0, video frames = 1.0 / 2.0.
        let mut video_data = vec![0.0f32; 32 * src_f * src_h * src_w];
        for c in 0..32 {
            for f in 0..src_f {
                let val = if f < num_ref {
                    100.0
                } else {
                    (f - num_ref + 1) as f32
                };
                for y in 0..src_h {
                    for x in 0..src_w {
                        let idx = ((c * src_f + f) * src_h + y) * src_w + x;
                        video_data[idx] = val;
                    }
                }
            }
        }
        let video_arr =
            Array::from_slice(&video_data, &[32, src_f as i32, src_h as i32, src_w as i32]);

        // Pixel-resolution binary mask: ref frame all 0, video frames left half 0 / right half 1.
        let (h_pix, w_pix) = (src_h * 8, src_w * 8);
        let mut mask_pix = vec![0.0f32; src_f * h_pix * w_pix];
        for f in num_ref..src_f {
            for y in 0..h_pix {
                for x in (w_pix / 2)..w_pix {
                    mask_pix[(f * h_pix + y) * w_pix + x] = 1.0;
                }
            }
        }
        // Pack exactly like Wan `prepare_masks`: [F, H, 8, W, 8] -> permute(2,4,0,1,3) -> [64, F, H, W].
        let mask_packed =
            Array::from_slice(&mask_pix, &[src_f as i32, src_h as i32, 8, src_w as i32, 8])
                .transpose_axes(&[2, 4, 0, 1, 3])
                .unwrap()
                .reshape(&[64, src_f as i32, src_h as i32, src_w as i32])
                .unwrap();
        let ctrl = concatenate_axis(&[&video_arr, &mask_packed], 0).unwrap();

        let layout = VaceControlGridLayout::wan_96ch(num_ref);
        let rebuilt = rebuild_vace_control_grid(&ctrl, dst_video_f, dst_h, dst_w, layout).unwrap();
        let expected_f = num_ref + dst_video_f;
        assert_eq!(
            rebuilt.shape(),
            &[96, expected_f as i32, dst_h as i32, dst_w as i32]
        );

        // (b) Leading reference frame stays unmixed (video channels == 100.0, mask == 0.0) while
        // video frames stay in {1.0, 2.0} (never mixed with ref frame 100.0).
        let ref_video =
            contiguous(&slice_range(&slice_range(&rebuilt, 0, 0, 32).unwrap(), 1, 0, 1).unwrap())
                .unwrap();
        let vid_video = contiguous(
            &slice_range(
                &slice_range(&rebuilt, 0, 0, 32).unwrap(),
                1,
                1,
                expected_f as i32,
            )
            .unwrap(),
        )
        .unwrap();
        let mask_out = contiguous(&slice_range(&rebuilt, 0, 32, 96).unwrap()).unwrap();
        let mask_unpacked = contiguous(
            &mask_out
                .reshape(&[8, 8, expected_f as i32, dst_h as i32, dst_w as i32])
                .unwrap()
                .transpose_axes(&[2, 3, 0, 4, 1])
                .unwrap()
                .reshape(&[expected_f as i32, (dst_h * 8) as i32, (dst_w * 8) as i32])
                .unwrap(),
        )
        .unwrap();
        crate::exec_policy::materialize_all([&ref_video, &vid_video, &mask_out, &mask_unpacked])
            .unwrap();
        assert!(ref_video
            .as_slice::<f32>()
            .iter()
            .all(|&v| (v - 100.0).abs() < 1e-4));
        assert!(vid_video.as_slice::<f32>().iter().all(|&v| v < 10.0));
        // (c) Strictly binary {0.0, 1.0} and clean step edge at dst_w*8/2 = 24 with zero sawtooth.
        assert!(mask_out
            .as_slice::<f32>()
            .iter()
            .all(|&v| v == 0.0 || v == 1.0));
        let (dst_h_pix, dst_w_pix) = (dst_h * 8, dst_w * 8);
        let unpacked = mask_unpacked.as_slice::<f32>();
        for f in 0..expected_f {
            for y in 0..dst_h_pix {
                for x in 0..dst_w_pix {
                    let v = unpacked[(f * dst_h_pix + y) * dst_w_pix + x];
                    let expected = if f < num_ref || x < dst_w_pix / 2 {
                        0.0
                    } else {
                        1.0
                    };
                    assert_eq!(v, expected, "mask mismatch at f={f}, y={y}, x={x}");
                }
            }
        }

        // Fail closed on non-96-ch channel count or src_f <= num_ref.
        let bad_ch = Array::from_slice(&[1.0f32; 4 * 2 * 2 * 2], &[4, 2, 2, 2]);
        assert!(
            rebuild_vace_control_grid(&bad_ch, 2, 4, 4, VaceControlGridLayout::wan_96ch(0))
                .is_err()
        );
        assert!(
            rebuild_vace_control_grid(&ctrl, 2, 4, 4, VaceControlGridLayout::wan_96ch(src_f))
                .is_err()
        );
    }

    #[test]
    fn conditioning_resize_and_vace_rebuild_reject_zero_dimensions() {
        let zero_h = Array::zeros::<f32>(&[1, 4, 0, 4]).unwrap();
        // Same-size 0 == 0 must still fail closed before any short-circuit.
        assert!(resize_grid_aligned_spatial_nchw(&zero_h, 0, 4).is_err());
        assert!(resize_grid_aligned_spatial_nchw(&zero_h, 4, 4).is_err());
        let zero_b = Array::zeros::<f32>(&[0, 4, 4, 4]).unwrap();
        assert!(resize_grid_aligned_spatial_nchw(&zero_b, 4, 4).is_err());
        let ok_4d = Array::ones::<f32>(&[1, 4, 4, 4]).unwrap();
        assert!(resize_grid_aligned_spatial_nchw(&ok_4d, 0, 4).is_err());
        assert!(resize_grid_aligned_spatial_nchw(&ok_4d, 4, 0).is_err());

        let zero_f = Array::zeros::<f32>(&[96, 0, 2, 2]).unwrap();
        assert!(
            rebuild_vace_control_grid(&zero_f, 2, 2, 2, VaceControlGridLayout::wan_96ch(0))
                .is_err()
        );
        let zero_w = Array::zeros::<f32>(&[96, 2, 2, 0]).unwrap();
        assert!(
            rebuild_vace_control_grid(&zero_w, 2, 2, 0, VaceControlGridLayout::wan_96ch(0))
                .is_err()
        );
        let ok_vace = Array::ones::<f32>(&[96, 2, 2, 2]).unwrap();
        assert!(
            rebuild_vace_control_grid(&ok_vace, 0, 2, 2, VaceControlGridLayout::wan_96ch(0))
                .is_err()
        );
        assert!(
            rebuild_vace_control_grid(&ok_vace, 2, 0, 2, VaceControlGridLayout::wan_96ch(0))
                .is_err()
        );
    }

    #[test]
    fn controlnet_residual_injector_fails_closed_on_truncated_residuals() {
        let layout = BlockStackLayout::single_group(
            "mlx_ctrl_fail_closed",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::SingleStream, 4),
        );
        let stack = MlxBlockStack::new(layout).unwrap();
        let cfg = BlockStackConfig::resident_default();
        let cancel = CancelFlag::default();
        let blocks = [0usize, 1, 2, 3];

        // Truncated vector: schedule expects 2 residuals, only 1 supplied.
        let r0 = Array::from_slice(&[1.0f32, 2.0], &[1, 1, 2]);
        let mut hook = ControlNetResidualInjector::new(
            vec![r0.clone()],
            ControlResidualSchedule::Interval {
                num_blocks: 4,
                num_residuals: 2,
            },
            1.0,
        );
        assert!(!hook.is_inert());
        let err = stack
            .run_resident(
                0,
                &blocks,
                &cfg,
                &cancel,
                Array::from_slice(&[0.0f32, 0.0], &[1, 1, 2]),
                &mut hook,
                |_b, x, _kv, _ctx| Ok(x),
            )
            .unwrap_err();
        assert!(
            err.to_string().contains("requires residual index 1"),
            "unexpected error: {err}"
        );

        // pre_scale also fails closed upfront on truncated residuals.
        assert!(ControlNetResidualInjector::pre_scale(
            &[r0],
            ControlResidualSchedule::MappedLayers(vec![0, 2]),
            1.0,
        )
        .is_err());

        // Explicit none() stays inert.
        assert!(ControlNetResidualInjector::none().is_inert());
    }

    #[test]
    fn decoupled_extra_kv_injector_delivers_payload_and_attends_via_attention_op() {
        let layout = BlockStackLayout::single_group(
            "mlx_ip_test",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::DoubleStream, 4),
        );
        let stack = MlxBlockStack::new(layout).unwrap();
        let cfg = BlockStackConfig::resident_default();
        let cancel = CancelFlag::default();
        let blocks = [0usize, 1, 2, 3];

        // 2 slots injected every 2nd block (0 and 2)
        let k0 = Array::from_slice(&[1.0f32, 0.0, 0.0, 1.0], &[1, 1, 2, 2]);
        let v0 = Array::from_slice(&[2.0f32, 4.0, 6.0, 8.0], &[1, 1, 2, 2]);
        let k1 = k0.clone();
        let v1 = v0.clone();
        let mut hook = DecoupledExtraKvInjector::new(
            vec![(k0, v0), (k1, v1)],
            ExtraKvSchedule::EveryN {
                stride: 2,
                max_blocks: 4,
                slot_offset: 0,
            },
            0.5,
        );

        let mut injected_blocks = Vec::new();
        let q = Array::from_slice(&[1.0f32, 0.0], &[1, 1, 1, 2]);
        let (out, diag) = stack
            .run_resident(
                0,
                &blocks,
                &cfg,
                &cancel,
                Array::from_slice(&[0.0f32, 0.0], &[1, 1, 2]),
                &mut hook,
                |_b, state, kv, ctx| {
                    if let Some(payload) = kv {
                        injected_blocks.push((ctx.local_index, payload.payload.slot_index));
                        let residual = attend_decoupled_bhsd(
                            &q,
                            &payload.payload.k,
                            &payload.payload.v,
                            (2.0f32).powf(-0.5),
                            payload.payload.scale,
                            AttnPolicy::dense(),
                        )?;
                        Ok(add(&state, &residual)?)
                    } else {
                        Ok(state)
                    }
                },
            )
            .unwrap();
        assert_eq!(injected_blocks, vec![(0, 0), (2, 1)]);
        assert_eq!(diag.extra_kv_injections, 2);
        crate::exec_policy::materialize(&out).unwrap();
        assert_eq!(out.shape(), &[1, 1, 2]);
    }

    #[test]
    fn reference_token_concatenator_round_trips_and_backend_ref_bundle_transitions() {
        let target = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[1, 2, 2]);
        let ref_a = Array::from_slice(&[10.0f32, 20.0], &[1, 1, 2]);
        let ref_b = Array::from_slice(&[30.0f32, 40.0, 50.0, 60.0], &[1, 2, 2]);

        let (joint, plan) = ReferenceTokenConcatenator::concat_tokens(
            &target,
            &[
                ReferenceTokenInput::own_geometry("ref_a", &ref_a, [10, 0, 0, 0]),
                ReferenceTokenInput::target_grid_anchor(
                    "keyframe_0",
                    &ref_b,
                    [0, 0, 0, 0],
                    BoundaryRebuildSupport::Supported,
                ),
            ],
            ReferenceConcatPlacement::Suffix,
        )
        .unwrap();
        assert_eq!(joint.shape(), &[1, 5, 2]);
        assert_eq!(plan.target_range, 0..2);

        let sliced_target = ReferenceTokenConcatenator::slice_target_tokens(&joint, &plan).unwrap();
        let sliced_ref_a =
            ReferenceTokenConcatenator::slice_reference_tokens(&joint, &plan, 0).unwrap();
        crate::exec_policy::materialize_all([&sliced_target, &sliced_ref_a]).unwrap();
        assert_eq!(sliced_target.as_slice::<f32>(), &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(sliced_ref_a.as_slice::<f32>(), &[10.0, 20.0]);

        // BackendRefBundle boundary transition: resize grid-aligned ControlNet latent, preserve IP tokens.
        let low = PhaseGeometry::image(64, 64, 8, 2);
        let full = PhaseGeometry::image(128, 128, 8, 2);
        let mut bundle = BackendRefBundle::<Array, Array>::new();
        bundle.inner_mut().push_instantid_composite(
            "instantid.face_ip",
            Array::from_slice(&[0.25f32, 0.75], &[1, 1, 2]),
            "instantid.identitynet",
            low,
            BoundaryRebuildSupport::Supported,
            Array::from_slice(&[1.0f32; 4 * 8 * 8], &[1, 4, 8, 8]),
        );

        let (next, transition_plan) = bundle
            .execute_boundary_transition(low, full, |entry, target_geo| {
                resize_grid_aligned_spatial_nchw(
                    &entry.data,
                    target_geo.latent_height() as usize,
                    target_geo.latent_width() as usize,
                )
            })
            .unwrap();
        assert_eq!(transition_plan.rebuilds_required(), 1);
        assert_eq!(transition_plan.carried_forward_count(), 1);
        assert_eq!(next.inner().grid_aligned()[0].data.shape(), &[1, 4, 16, 16]);
        let ip = &next.inner().geometry_free()[0].data;
        crate::exec_policy::materialize(ip).unwrap();
        assert_eq!(ip.as_slice::<f32>(), &[0.25, 0.75]);
    }
}
