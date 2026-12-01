//! Shared Candle conditioning modules (`SW-7008` / `ENG-12` / `COMP-5` / `COMP-3` / `DEC-13`).
//!
//! Single Candle home for the six shared conditioning mechanisms wired through
//! [`crate::block_stack::CandleBlockStack`] and [`RefBundle`]:
//!
//! - [`ControlNetResidualInjector`] — grid-aligned `post_block` scaled residual addition +
//!   spatial boundary rebuild helper (`resize_grid_aligned_spatial_nchw`).
//! - [`VaceHintInjector`] — grid-aligned VACE hint `post_block` injection + spatio-temporal
//!   control grid rebuild helper (`rebuild_vace_control_grid`).
//! - [`DecoupledExtraKvInjector`] & [`attend_decoupled_bhsd`] — geometry-free IP-Adapter / PuLID /
//!   InstantID decoupled cross-attention `extra_kv` injection routed through
//!   [`candle_layers::attention::AttentionOp`].
//! - [`ReferenceTokenConcatenator`] — sequence-axis reference-token concatenation, RoPE position
//!   offset assembly, and target/reference unconcat slicing distinguishing
//!   [`ReferenceConcatMode::OwnGeometry`] vs [`ReferenceConcatMode::TargetGridAnchor`].
//! - [`BackendRefBundle`] — Candle specialization of [`RefBundle`] separating grid-aligned and
//!   geometry-free entries with fail-closed boundary transitions (`DEC-13`).

use candle_core::{DType, Tensor};
use candle_nn::ops::softmax_last_dim;

pub use gen_core::conditioning_module::{
    classify_conditioning_kind, BoundaryAction, BoundaryEntryDecision, BoundaryRebuildSupport,
    BoundaryTransitionPlan, ConditioningBoundaryError, ConditioningGeometryClass,
    ConditioningHookSeam, ConditioningModuleKind, ConditioningModuleSpec,
    ConditioningTransitionError, ControlResidualHook, ControlResidualSchedule,
    ExtraKvConditioningHook, ExtraKvSchedule, GeometryFreeEntry, GridAlignedEntry, PhaseGeometry,
    RefBundle, ReferenceConcatMode, ReferenceConcatPlacement, ReferenceConcatPlan,
    ReferenceSegment, RouteConditioningDeclaration, TypedConditioningBundle, VaceHintHook,
};

use crate::block_stack::{BlockHookContext, BlockPostResult, BlockStackHooks, ExtraKvPayload};
use crate::{CandleError, Result};

// ─────────────────────────────────────────────────────────────────────────────────────────────
// 1. ControlNet residual injector (GridAligned, post_block)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Shared Candle ControlNet / Fun-Controlnet-Union `post_block` residual injector (`COMP-3`,
/// `COMP-5`).
///
/// Supports both pre-scaled residuals (FLUX.1 / Qwen-Image) and on-the-fly scaled residuals
/// (`hidden + residual * scale`, FLUX.2). When `residuals` is empty or `scale == 0.0`,
/// [`Self::is_inert`] returns `true` so [`crate::block_stack::CandleBlockStack`] executes its
/// `AP3` zero-overhead fast path.
#[derive(Clone, Debug)]
pub struct ControlNetResidualInjector {
    residuals: Vec<Tensor>,
    schedule: ControlResidualSchedule,
    scale: f32,
    pre_scaled: bool,
}

impl ControlNetResidualInjector {
    /// Construct an injector that multiplies each matched residual by `scale` at injection time.
    pub fn new(residuals: Vec<Tensor>, schedule: ControlResidualSchedule, scale: f32) -> Self {
        Self {
            residuals,
            schedule,
            scale,
            pre_scaled: false,
        }
    }

    /// Construct an injector from residuals already pre-scaled by `scale`.
    pub fn from_pre_scaled(
        residuals: Vec<Tensor>,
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
        residuals: &[Tensor],
        schedule: ControlResidualSchedule,
        scale: f32,
    ) -> Result<Self> {
        if residuals.is_empty() || scale == 0.0 {
            return Ok(Self::from_pre_scaled(Vec::new(), schedule, 0.0));
        }
        let scaled = residuals
            .iter()
            .map(|r| Ok((r * (scale as f64))?))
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

    #[inline]
    pub fn is_inert(&self) -> bool {
        self.residuals.is_empty() || self.scale == 0.0
    }

    pub fn scale(&self) -> f32 {
        self.scale
    }

    pub fn schedule(&self) -> &ControlResidualSchedule {
        &self.schedule
    }

    pub fn residuals(&self) -> &[Tensor] {
        &self.residuals
    }

    /// Add the scheduled ControlNet residual (if any) for `block_idx` onto `hidden`.
    pub fn apply_to_hidden(&self, block_idx: usize, hidden: Tensor) -> Result<Tensor> {
        if self.is_inert() {
            return Ok(hidden);
        }
        let Some(res_idx) = self.schedule.residual_index(block_idx) else {
            return Ok(hidden);
        };
        let Some(res) = self.residuals.get(res_idx) else {
            return Ok(hidden);
        };
        let delta = if self.pre_scaled {
            res.clone()
        } else {
            (res * (self.scale as f64))?
        };
        let delta = if delta.dtype() != hidden.dtype() {
            delta.to_dtype(hidden.dtype())?
        } else {
            delta
        };
        Ok((&hidden + &delta)?)
    }
}

impl BlockStackHooks<Tensor> for ControlNetResidualInjector {
    type ExtraKv = ();

    #[inline]
    fn is_inert(&self) -> bool {
        ControlNetResidualInjector::is_inert(self)
    }

    fn post_block(
        &mut self,
        state: Tensor,
        ctx: &BlockHookContext<'_>,
    ) -> gen_core::Result<BlockPostResult<Tensor>> {
        let next = self
            .apply_to_hidden(ctx.local_index, state)
            .map_err(gen_core::Error::from)?;
        Ok(BlockPostResult::Continue(next))
    }
}

/// Dual-stream MMDiT hook: adds ControlNet residuals to the image stream `.1` of `(txt, img)`.
impl BlockStackHooks<(Tensor, Tensor)> for ControlNetResidualInjector {
    type ExtraKv = ();

    #[inline]
    fn is_inert(&self) -> bool {
        ControlNetResidualInjector::is_inert(self)
    }

    fn post_block(
        &mut self,
        (txt, img): (Tensor, Tensor),
        ctx: &BlockHookContext<'_>,
    ) -> gen_core::Result<BlockPostResult<(Tensor, Tensor)>> {
        let img = self
            .apply_to_hidden(ctx.local_index, img)
            .map_err(gen_core::Error::from)?;
        Ok(BlockPostResult::Continue((txt, img)))
    }
}

/// Resize a grid-aligned 4-D `[B, C, H, W]` latent/hint tensor to `[B, C, dst_h, dst_w]` using
/// `gen_core`'s exact half-pixel-clamped bilinear law, preserving the original device and dtype.
pub fn resize_grid_aligned_spatial_nchw(x: &Tensor, dst_h: usize, dst_w: usize) -> Result<Tensor> {
    let (b, c, src_h, src_w) = x.dims4().map_err(|e| {
        CandleError::Msg(format!(
            "resize_grid_aligned_spatial_nchw: expected 4-D [B, C, H, W], got {:?}: {e}",
            x.dims()
        ))
    })?;
    if src_h == dst_h && src_w == dst_w {
        return Ok(x.clone());
    }
    let orig_dtype = x.dtype();
    let orig_device = x.device().clone();
    let host = x
        .to_device(&candle_core::Device::Cpu)?
        .to_dtype(DType::F32)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let resized =
        gen_core::resize_bilinear_half_pixel_clamp_f32(&host, b, c, src_h, src_w, dst_h, dst_w)?;
    let out = Tensor::from_vec(resized, (b, c, dst_h, dst_w), &orig_device)?;
    Ok(if orig_dtype != DType::F32 {
        out.to_dtype(orig_dtype)?
    } else {
        out
    })
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// 2. VACE hint injector (GridAligned, post_block + spatio-temporal grid rebuild)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Shared Candle Wan-VACE hint injector (`COMP-3`, `COMP-5`).
///
/// Injects `hints[slot] * scales[slot]` into the main DiT stream at each block index listed in
/// `vace_layers`. Implements [`BlockStackHooks<Tensor>`] with `AP3` inert fast path when no hints
/// are active.
#[derive(Clone, Debug)]
pub struct VaceHintInjector {
    vace_layers: Vec<usize>,
    hints: Vec<Tensor>,
    scales: Vec<f32>,
}

impl VaceHintInjector {
    pub fn new(vace_layers: Vec<usize>, hints: Vec<Tensor>, scales: Vec<f32>) -> Result<Self> {
        if vace_layers.len() != hints.len() || scales.len() != hints.len() {
            return Err(CandleError::Msg(format!(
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
    pub fn apply_post_block(&self, block_idx: usize, hidden: Tensor) -> Result<Tensor> {
        let Some(slot) = self.hint_slot(block_idx) else {
            return Ok(hidden);
        };
        let scale = self.scales[slot];
        if scale == 0.0 {
            return Ok(hidden);
        }
        let delta = (&self.hints[slot] * (scale as f64))?;
        let delta = if delta.dtype() != hidden.dtype() {
            delta.to_dtype(hidden.dtype())?
        } else {
            delta
        };
        Ok((&hidden + &delta)?)
    }
}

impl BlockStackHooks<Tensor> for VaceHintInjector {
    type ExtraKv = ();

    #[inline]
    fn is_inert(&self) -> bool {
        VaceHintInjector::is_inert(self)
    }

    fn post_block(
        &mut self,
        state: Tensor,
        ctx: &BlockHookContext<'_>,
    ) -> gen_core::Result<BlockPostResult<Tensor>> {
        let next = self
            .apply_post_block(ctx.local_index, state)
            .map_err(gen_core::Error::from)?;
        Ok(BlockPostResult::Continue(next))
    }
}

/// Rebuild a 5-D VACE control latent `[B, C, F, H, W]` at `(target_frames, target_h, target_w)`
/// using nearest-exact temporal resampling followed by half-pixel-clamped spatial bilinear resize.
pub fn rebuild_vace_control_grid(
    control: &Tensor,
    target_frames: usize,
    target_h: usize,
    target_w: usize,
) -> Result<Tensor> {
    let (b, c, src_f, src_h, src_w) = control.dims5().map_err(|e| {
        CandleError::Msg(format!(
            "rebuild_vace_control_grid: expected 5-D [B, C, F, H, W], got {:?}: {e}",
            control.dims()
        ))
    })?;
    if target_frames == 0 || target_h == 0 || target_w == 0 {
        return Err(CandleError::Msg(format!(
            "rebuild_vace_control_grid: target dimensions must be non-zero, got ({target_frames}, {target_h}, {target_w})"
        )));
    }
    if src_f == target_frames && src_h == target_h && src_w == target_w {
        return Ok(control.clone());
    }

    let temporal = if src_f == target_frames {
        control.clone()
    } else {
        let idx: Vec<u32> = (0..target_frames)
            .map(|i| {
                let s =
                    (((i as f64) + 0.5) * (src_f as f64) / (target_frames as f64)).floor() as i64;
                s.clamp(0, src_f as i64 - 1) as u32
            })
            .collect();
        let idx_t = Tensor::from_vec(idx, target_frames, control.device())?;
        control.index_select(&idx_t, 2)?
    };

    if src_h == target_h && src_w == target_w {
        return Ok(temporal);
    }

    // [B, C, F', H, W] -> [B*F', C, H, W] -> spatial bilinear resize -> [B, C, F', target_h, target_w]
    let bfchw = temporal.permute((0, 2, 1, 3, 4))?.contiguous()?.reshape((
        b * target_frames,
        c,
        src_h,
        src_w,
    ))?;
    let resized = resize_grid_aligned_spatial_nchw(&bfchw, target_h, target_w)?;
    Ok(resized
        .reshape((b, target_frames, c, target_h, target_w))?
        .permute((0, 2, 1, 3, 4))?
        .contiguous()?)
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// 3. Decoupled extra-KV injector (GeometryFree: IP-Adapter / PuLID / InstantID face IP)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Per-block decoupled cross-attention K/V payload delivered through [`BlockStackHooks::extra_kv`].
#[derive(Clone, Debug)]
pub struct DecoupledKvPayload {
    /// Key tensor `[B, H, N_kv, D_head]`.
    pub k: Tensor,
    /// Value tensor `[B, H, N_kv, D_head]`.
    pub v: Tensor,
    /// Conditioning residual scale (`ip_adapter_scale` / `id_weight`).
    pub scale: f32,
    /// Adapter/CA slot index matching the schedule.
    pub slot_index: usize,
}

/// Shared Candle decoupled cross-attention `extra_kv` injector for IP-Adapter, PuLID, and InstantID
/// face-IP conditioning (`COMP-3`, `COMP-5`).
///
/// Geometry-free: K/V slots depend only on the reference/face tokens, never on target `(H, W)`.
#[derive(Clone, Debug)]
pub struct DecoupledExtraKvInjector {
    kv_slots: Vec<(Tensor, Tensor)>,
    schedule: ExtraKvSchedule,
    scale: f32,
}

impl DecoupledExtraKvInjector {
    pub fn new(kv_slots: Vec<(Tensor, Tensor)>, schedule: ExtraKvSchedule, scale: f32) -> Self {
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

/// Shared decoupled cross-attention residual computation routed through
/// [`candle_layers::attention::AttentionOp::attend_bhsd_budgeted`] (`SW-6986` / `COMP-5`):
///
/// Given query `[B, H, S_q, D_head]` and K/V `[B, H, S_kv, D_head]`, computes
/// `weight_scale · reshape([B, S_q, H·D_head], SDPA(q, k, v, attn_scale))`.
pub fn attend_decoupled_bhsd(
    query_bhsd: &Tensor,
    k_bhsd: &Tensor,
    v_bhsd: &Tensor,
    attn_scale: f64,
    weight_scale: f64,
    scores_budget: usize,
) -> candle_core::Result<Tensor> {
    let (b, heads, seq_q, head_dim) = query_bhsd.dims4()?;
    let o = candle_layers::attention::AttentionOp::attend_bhsd_budgeted(
        query_bhsd,
        k_bhsd,
        v_bhsd,
        attn_scale,
        None,
        softmax_last_dim,
        scores_budget,
    )?;
    let o = o
        .transpose(1, 2)?
        .contiguous()?
        .reshape((b, seq_q, heads * head_dim))?;
    o * weight_scale
}

// ─────────────────────────────────────────────────────────────────────────────────────────────
// 4. Reference-token concatenation (OwnGeometry vs TargetGridAnchor)
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// One reference token tensor paired with its geometry semantics and RoPE offset.
pub struct ReferenceTokenInput<'a> {
    pub id: String,
    pub tokens: &'a Tensor,
    pub mode: ReferenceConcatMode,
    pub rope_offset: [i64; 4],
    pub rebuild_support: BoundaryRebuildSupport,
}

impl<'a> ReferenceTokenInput<'a> {
    pub fn own_geometry(id: impl Into<String>, tokens: &'a Tensor, rope_offset: [i64; 4]) -> Self {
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
        tokens: &'a Tensor,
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

/// Shared Candle sequence-axis reference-token concatenator and unconcat slicer (`COMP-5`).
pub struct ReferenceTokenConcatenator;

impl ReferenceTokenConcatenator {
    /// Concatenate `target` `[B, S_target, D]` with `refs` `[B, S_i, D]` along dim `1` in
    /// `placement` order (`Suffix` = `[target, ref_0, ...]`, `Prefix` = `[ref_0, ..., target]`).
    pub fn concat_tokens(
        target: &Tensor,
        refs: &[ReferenceTokenInput<'_>],
        placement: ReferenceConcatPlacement,
    ) -> Result<(Tensor, ReferenceConcatPlan)> {
        let (b, target_len, d) = target.dims3().map_err(|e| {
            CandleError::Msg(format!(
                "ReferenceTokenConcatenator::concat_tokens: expected 3-D [B, S, D] target, got {:?}: {e}",
                target.dims()
            ))
        })?;
        let mut specs = Vec::with_capacity(refs.len());
        let mut tensors: Vec<&Tensor> = Vec::with_capacity(refs.len() + 1);

        if placement == ReferenceConcatPlacement::Suffix {
            tensors.push(target);
        }
        for r in refs {
            let (rb, r_len, rd) = r.tokens.dims3().map_err(|e| {
                CandleError::Msg(format!(
                    "ReferenceTokenConcatenator: reference '{}' expected 3-D [B, S, D], got {:?}: {e}",
                    r.id,
                    r.tokens.dims()
                ))
            })?;
            if rb != b || rd != d {
                return Err(CandleError::Msg(format!(
                    "ReferenceTokenConcatenator: reference '{}' shape [{rb}, {r_len}, {rd}] incompatible with target [{b}, {target_len}, {d}]",
                    r.id
                )));
            }
            specs.push((
                r.id.clone(),
                r.mode,
                r_len,
                r.rope_offset,
                r.rebuild_support.clone(),
            ));
            tensors.push(r.tokens);
        }
        if placement == ReferenceConcatPlacement::Prefix {
            tensors.push(target);
        }

        let plan = match placement {
            ReferenceConcatPlacement::Suffix => ReferenceConcatPlan::suffix(target_len, specs),
            ReferenceConcatPlacement::Prefix => ReferenceConcatPlan::prefix(target_len, specs),
        };
        let joint = if tensors.len() == 1 {
            target.clone()
        } else {
            Tensor::cat(&tensors, 1)?
        };
        Ok((joint, plan))
    }

    /// Slice the target token range back out of a concatenated sequence `[B, S_total, D]`.
    pub fn slice_target_tokens(joint: &Tensor, plan: &ReferenceConcatPlan) -> Result<Tensor> {
        Ok(joint
            .narrow(1, plan.target_range.start, plan.target_len())?
            .contiguous()?)
    }

    /// Slice reference `ref_index` out of a concatenated sequence `[B, S_total, D]`.
    pub fn slice_reference_tokens(
        joint: &Tensor,
        plan: &ReferenceConcatPlan,
        ref_index: usize,
    ) -> Result<Tensor> {
        let seg = plan.references.get(ref_index).ok_or_else(|| {
            CandleError::Msg(format!(
                "ReferenceTokenConcatenator: ref_index {ref_index} out of range (len={})",
                plan.references.len()
            ))
        })?;
        Ok(joint
            .narrow(1, seg.token_range.start, seg.token_len())?
            .contiguous()?)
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
// 5. BackendRefBundle: Candle tensor-backed RefBundle
// ─────────────────────────────────────────────────────────────────────────────────────────────

/// Candle backend [`RefBundle`] separating grid-aligned (`G = Tensor`) and geometry-free
/// (`F = Tensor`) conditioning payloads with typed boundary transitions (`COMP-5`, `DEC-13`).
#[derive(Clone, Debug)]
pub struct BackendRefBundle<G = Tensor, F = Tensor> {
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
        BlockGroupKind, BlockGroupLayout, BlockStackConfig, BlockStackLayout, CandleBlockStack,
    };
    use candle_core::Device;
    use gen_core::CancelFlag;

    #[test]
    fn controlnet_residual_injector_runs_on_candle_block_stack_and_supports_ap3_inert_fast_path() {
        let dev = Device::Cpu;
        let layout = BlockStackLayout::single_group(
            "candle_ctrl_test",
            BlockGroupLayout::new("double_blocks", "blocks.", BlockGroupKind::DoubleStream, 4),
        );
        let stack = CandleBlockStack::new(layout).unwrap();
        let cfg = BlockStackConfig::resident_default();
        let cancel = CancelFlag::default();
        let blocks = [0usize, 1, 2, 3];

        let r0 = Tensor::from_slice(&[2.0f32, 4.0], (1, 1, 2), &dev).unwrap();
        let r1 = Tensor::from_slice(&[6.0f32, 8.0], (1, 1, 2), &dev).unwrap();
        let mut hook = ControlNetResidualInjector::new(
            vec![r0, r1],
            ControlResidualSchedule::Interval {
                num_blocks: 4,
                num_residuals: 2,
            },
            0.5,
        );
        assert!(!hook.is_inert());

        let init_txt = Tensor::from_slice(&[1.0f32, 1.0], (1, 1, 2), &dev).unwrap();
        let init_img = Tensor::from_slice(&[0.0f32, 0.0], (1, 1, 2), &dev).unwrap();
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
        assert_eq!(
            txt_out.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            [1.0, 1.0]
        );
        assert_eq!(
            img_out.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            [8.0, 12.0]
        );

        let mut inert = ControlNetResidualInjector::new(
            vec![Tensor::from_slice(&[100.0f32, 100.0], (1, 1, 2), &dev).unwrap()],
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
                Tensor::from_slice(&[3.0f32, 5.0], (1, 1, 2), &dev).unwrap(),
                &mut inert,
                |_b, x, _kv, _ctx| Ok(x),
            )
            .unwrap();
        assert_eq!(
            img_only.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            [3.0, 5.0]
        );
    }

    #[test]
    fn vace_hint_injector_and_grid_rebuild_work_on_candle() {
        let dev = Device::Cpu;
        let layout = BlockStackLayout::single_group(
            "candle_vace_test",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::CrossAttention, 4),
        );
        let stack = CandleBlockStack::new(layout).unwrap();
        let cfg = BlockStackConfig::resident_default();
        let cancel = CancelFlag::default();
        let blocks = [0usize, 1, 2, 3];

        let h0 = Tensor::from_slice(&[10.0f32, 20.0], (1, 1, 2), &dev).unwrap();
        let h2 = Tensor::from_slice(&[4.0f32, 8.0], (1, 1, 2), &dev).unwrap();
        let mut hook = VaceHintInjector::new(vec![0, 2], vec![h0, h2], vec![0.5, 0.25]).unwrap();

        let (out, _) = stack
            .run_resident(
                0,
                &blocks,
                &cfg,
                &cancel,
                Tensor::from_slice(&[1.0f32, 2.0], (1, 1, 2), &dev).unwrap(),
                &mut hook,
                |_b, x, _kv, _ctx| Ok(x),
            )
            .unwrap();
        assert_eq!(
            out.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            [7.0, 14.0]
        );

        let ctrl = Tensor::ones((1, 2, 2, 2, 2), DType::F32, &dev).unwrap();
        let rebuilt = rebuild_vace_control_grid(&ctrl, 4, 4, 4).unwrap();
        assert_eq!(rebuilt.dims(), &[1, 2, 4, 4, 4]);
    }

    #[test]
    fn decoupled_extra_kv_injector_delivers_payload_and_attends_via_attention_op() {
        let dev = Device::Cpu;
        let layout = BlockStackLayout::single_group(
            "candle_ip_test",
            BlockGroupLayout::new("blocks", "blocks.", BlockGroupKind::DoubleStream, 4),
        );
        let stack = CandleBlockStack::new(layout).unwrap();
        let cfg = BlockStackConfig::resident_default();
        let cancel = CancelFlag::default();
        let blocks = [0usize, 1, 2, 3];

        let k0 = Tensor::from_slice(&[1.0f32, 0.0, 0.0, 1.0], (1, 1, 2, 2), &dev).unwrap();
        let v0 = Tensor::from_slice(&[2.0f32, 4.0, 6.0, 8.0], (1, 1, 2, 2), &dev).unwrap();
        let mut hook = DecoupledExtraKvInjector::new(
            vec![(k0.clone(), v0.clone()), (k0, v0)],
            ExtraKvSchedule::EveryN {
                stride: 2,
                max_blocks: 4,
                slot_offset: 0,
            },
            0.5,
        );

        let mut injected_blocks = Vec::new();
        let q = Tensor::from_slice(&[1.0f32, 0.0], (1, 1, 1, 2), &dev).unwrap();
        let (out, diag) = stack
            .run_resident(
                0,
                &blocks,
                &cfg,
                &cancel,
                Tensor::zeros((1, 1, 2), DType::F32, &dev).unwrap(),
                &mut hook,
                |_b, state, kv, ctx| {
                    if let Some(payload) = kv {
                        injected_blocks.push((ctx.local_index, payload.payload.slot_index));
                        let residual = attend_decoupled_bhsd(
                            &q,
                            &payload.payload.k,
                            &payload.payload.v,
                            (2.0f64).powf(-0.5),
                            payload.payload.scale as f64,
                            crate::ATTN_SCORES_BUDGET,
                        )?;
                        Ok((&state + &residual)?)
                    } else {
                        Ok(state)
                    }
                },
            )
            .unwrap();
        assert_eq!(injected_blocks, vec![(0, 0), (2, 1)]);
        assert_eq!(diag.extra_kv_injections, 2);
        assert_eq!(out.dims(), &[1, 1, 2]);
    }

    #[test]
    fn reference_token_concatenator_round_trips_and_backend_ref_bundle_transitions() {
        let dev = Device::Cpu;
        let target = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0], (1, 2, 2), &dev).unwrap();
        let ref_a = Tensor::from_slice(&[10.0f32, 20.0], (1, 1, 2), &dev).unwrap();
        let ref_b = Tensor::from_slice(&[30.0f32, 40.0, 50.0, 60.0], (1, 2, 2), &dev).unwrap();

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
        assert_eq!(joint.dims(), &[1, 5, 2]);
        assert_eq!(plan.target_range, 0..2);

        let sliced_target = ReferenceTokenConcatenator::slice_target_tokens(&joint, &plan).unwrap();
        let sliced_ref_a =
            ReferenceTokenConcatenator::slice_reference_tokens(&joint, &plan, 0).unwrap();
        assert_eq!(
            sliced_target
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            [1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            sliced_ref_a
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            [10.0, 20.0]
        );

        let low = PhaseGeometry::image(64, 64, 8, 2);
        let full = PhaseGeometry::image(128, 128, 8, 2);
        let mut bundle = BackendRefBundle::<Tensor, Tensor>::new();
        bundle.inner_mut().push_instantid_composite(
            "instantid.face_ip",
            Tensor::from_slice(&[0.25f32, 0.75], (1, 1, 2), &dev).unwrap(),
            "instantid.identitynet",
            low,
            BoundaryRebuildSupport::Supported,
            Tensor::ones((1, 4, 8, 8), DType::F32, &dev).unwrap(),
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
        assert_eq!(next.inner().grid_aligned()[0].data.dims(), &[1, 4, 16, 16]);
        assert_eq!(
            next.inner().geometry_free()[0]
                .data
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            [0.25, 0.75]
        );
    }
}
