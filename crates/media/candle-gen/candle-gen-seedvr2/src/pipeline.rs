//! SeedVR2 image-mode pipeline — candle port of `mlx-gen-seedvr2/src/pipeline.rs` (sc-5157).
//!
//! One-step super-resolution: preprocess the LR image (bicubic upscale to target, optional `softness`
//! pre-blur, [-1,1]) → VAE encode → conditioning latent (encoded latent + ones-mask) → concat fresh
//! noise → DiT (one step) → `latents = noise − DiT_out` → VAE decode → crop → LAB+wavelet color
//! correction → RGB8.
//!
//! **Video mode (sc-5926):** the 5-D temporal pass. `generate_video` sizes a temporal chunk against
//! the device VRAM budget ([`crate::video`]), runs each chunk through the same `T`-aware
//! encode/condition/denoise/decode path, per-frame color-corrects, and cross-fades chunk overlaps to
//! close the causal-VAE seam. It falls back to a per-frame (`T=1`) path under tight memory, and to
//! per-frame **spatial tiling** when even one full-resolution frame exceeds the budget (HD).
//!
//! The negative-prompt conditioning is a precomputed embedding (bundled `data/neg_embed.safetensors`,
//! no runtime text encoder), loaded at construction.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use candle_gen::block_stack::BlockStackDiagnostics;
use candle_gen::candle_core::{DType, Device, Result, Tensor};
use candle_gen::codecs::{LatentCodec, SEEDVR2_TILING_LAW};
use candle_gen::driver::{
    run_candle_driver_slices, DriverEvaluationKind, DriverRefusalReasons, DriverRunState,
    DriverStepInfo, DriverSupport, FamilyDriver, SliceInput, SliceSpec, StepHooks,
};
use candle_gen::exec_policy::CandleExecPolicy;
use candle_gen::gen_core::exec_policy::ExecPolicy as _;
use candle_gen::gen_core::tiling::{SpatialTiling, TilingConfig};
use candle_gen::gen_core::{
    self, imageops, BoundaryState, CancelFlag, GenerationRequest, Image, LoadShape, OffloadPolicy,
    Progress, Quant,
};
use candle_gen::{CandleError, Result as CResult};
use rand::{rngs::StdRng, SeedableRng};

use crate::config::{DitConfig, TIMESTEP};
use crate::dit::Seedvr2Transformer;
use crate::vae::Seedvr2Vae;
use crate::video::{self, Chunk, ChunkPlan, Seedvr2Route};
use crate::weights::SourceWeights;
use crate::{color, convert};

fn core_err(err: CandleError) -> gen_core::Error {
    err.into()
}

fn to_candle_err(err: CandleError) -> candle_gen::candle_core::Error {
    match err {
        CandleError::Candle(inner) => inner,
        other => candle_gen::candle_core::Error::Msg(other.to_string()),
    }
}

/// Prediction seam for [`Seedvr2Driver`], allowing production DiT forwards across all five
/// SeedVR2 routes and weights-free Tier 0 conformance tests to share one [`FamilyDriver`].
pub trait Seedvr2Forward {
    /// Prepare unit noise entering restoration unit `unit_index` (defaults to reusing `current`).
    fn prepare_unit_noise(&self, _unit_index: usize, current: &Tensor) -> CResult<Tensor> {
        Ok(current.clone())
    }

    /// Predict `dit_out` for `noise` at `unit_index` so `Seedvr2Driver` evaluates `noise − dit_out`.
    fn predict(&self, unit_index: usize, noise: &Tensor) -> CResult<Tensor>;
}

impl<F> Seedvr2Forward for F
where
    F: Fn(usize, &Tensor) -> CResult<Tensor>,
{
    fn predict(&self, unit_index: usize, noise: &Tensor) -> CResult<Tensor> {
        self(unit_index, noise)
    }
}

struct UnitForward<P, F> {
    prepare: P,
    predict: F,
}

impl<P, F> Seedvr2Forward for UnitForward<P, F>
where
    P: Fn(usize, &Tensor) -> CResult<Tensor>,
    F: Fn(usize, &Tensor) -> CResult<Tensor>,
{
    fn prepare_unit_noise(&self, unit_index: usize, current: &Tensor) -> CResult<Tensor> {
        (self.prepare)(unit_index, current)
    }

    fn predict(&self, unit_index: usize, noise: &Tensor) -> CResult<Tensor> {
        (self.predict)(unit_index, noise)
    }
}

/// Typed [`FamilyDriver`] executing SeedVR2's 1-step Euler restoration (`x_clean = noise − dit_out`).
pub struct Seedvr2Driver<F> {
    sigmas: Vec<f32>,
    forward: F,
    support: DriverSupport,
}

impl<F> Seedvr2Driver<F> {
    /// Construct a SeedVR2 driver with an explicit restoration schedule (`len == total_steps + 1`).
    pub fn new(sigmas: Vec<f32>, forward: F) -> Self {
        Self {
            sigmas,
            forward,
            support: DriverSupport {
                driver_id: "candle_seedvr2",
                arbitrary_slice: false,
                carry_history: false,
                reset_history: false,
                renoise_from_clean: false,
                geometry_change: false,
                read_only_boundary_estimate: false,
                previous_estimate_capture: false,
                uses_global_rng: false,
                refusal_reasons: DriverRefusalReasons::default(),
            },
        }
    }

    /// Construct a SeedVR2 driver over `unit_count` 1-step restoration units at `TIMESTEP -> 0.0`.
    pub fn for_units(unit_count: usize, forward: F) -> Self {
        let mut sigmas = vec![TIMESTEP as f32; unit_count];
        sigmas.push(0.0);
        Self::new(sigmas, forward)
    }
}

impl<F: Seedvr2Forward> FamilyDriver<Tensor> for Seedvr2Driver<F> {
    fn support(&self) -> &DriverSupport {
        &self.support
    }

    fn run_slice(
        &self,
        input: SliceInput<'_, Tensor>,
        state: &mut DriverRunState,
        hooks: &mut StepHooks<'_, Tensor>,
    ) -> gen_core::Result<BoundaryState<Tensor>> {
        self.support.validate_slice(&input, state)?;
        if input.cancel.is_cancelled() {
            return Err(gen_core::Error::Canceled);
        }
        if self.sigmas.len() <= input.span.end {
            return Err(gen_core::Error::Msg(format!(
                "seedvr2 driver: schedule length {} too short for span {:?}",
                self.sigmas.len(),
                input.span
            )));
        }
        state.enter_slice(&input)?;
        candle_gen::execution::schedule_f64(
            "seedvr2_one_step_euler_v1",
            &[TIMESTEP, 0.0],
            "noise_minus_dit_output",
        );
        let mut current = match input.state {
            BoundaryState::XSigma(latent)
            | BoundaryState::CleanEstimate { latent, .. }
            | BoundaryState::RouteSpecific { state: latent, .. } => latent,
        };
        for step in input.span.clone() {
            if input.cancel.is_cancelled() {
                return Err(gen_core::Error::Canceled);
            }
            let info = DriverStepInfo {
                pass: input.pass,
                phase: input.phase,
                outer_step: step,
                total_outer_steps: input.total_steps,
                eval_in_step: 0,
                kind: DriverEvaluationKind::Trajectory,
                sigma: self.sigmas[step],
                next_sigma: self.sigmas[step + 1],
            };
            hooks.observe(&info, &current)?;
            let unit_noise = self
                .forward
                .prepare_unit_noise(step, &current)
                .map_err(core_err)?;
            let dit_out = self.forward.predict(step, &unit_noise).map_err(core_err)?;
            state.record_evaluation(DriverEvaluationKind::Trajectory);
            let denoised = (&unit_noise - &dit_out)
                .map_err(CandleError::from)
                .map_err(core_err)?;
            current = hooks.post_step(&info, denoised)?;
            hooks.materialize(&info, &current)?;
            state.record_outer_step(step);
            hooks.emit_progress(&info);
            if input.cancel.is_cancelled() {
                return Err(gen_core::Error::Canceled);
            }
        }
        state.finish_slice(input.span.end);
        Ok(BoundaryState::XSigma(current))
    }
}

/// Clamp an explicit chunk to the live memory plan and record execution policy.
fn resolve_chunk_plan(plan: ChunkPlan, chunk_override: Option<i32>) -> ChunkPlan {
    let selected = video::resolve_chunk_plan(plan, chunk_override);
    candle_gen::execution::policy(
        "seedvr2_budget_route",
        serde_json::json!(format!("{selected:?}")),
    );
    selected
}

/// Post-decode color-correction luminance weight (the reference `apply_color_correction` default).
const LUMINANCE_WEIGHT: f32 = 0.8;

/// Memory-residency configuration for SeedVR2 (`SW-7450` / `OPT-23`, `equiv-memory`).
///
/// Controls:
/// 1. **Staged VAE/DiT residency** (`stage_residency`): never hold the 3D VAE and 3B/7B DiT
///    co-resident on device — encode → drop VAE → 1-step DiT denoise → drop DiT → decode → drop VAE.
/// 2. **1-block DiT streaming** (`dit_block_window`): stream DiT blocks through the single-owner
///    [`candle_gen::block_stack::CandleBlockStack`] seam (default window `Some(1)` in optimized
///    composition, cutting 7B DiT residency from ~14 GB to ~1 block + tiny trunk).
/// 3. **Bounded VAE decode tiling** (`vae_tiling`): decode through [`LatentCodec::decode_tiled`]
///    under [`SEEDVR2_TILING_LAW`], composable with both still images and temporal video chunks.
#[derive(Clone, Debug, Default)]
pub struct Seedvr2ResidencyConfig {
    pub stage_residency: bool,
    pub dit_block_window: Option<usize>,
    pub vae_tiling: Option<TilingConfig>,
}

impl PartialEq for Seedvr2ResidencyConfig {
    fn eq(&self, other: &Self) -> bool {
        let same_tiling = match (self.vae_tiling, other.vae_tiling) {
            (None, None) => true,
            (Some(a), Some(b)) => {
                let same_sp = match (a.spatial, b.spatial) {
                    (None, None) => true,
                    (Some(x), Some(y)) => x.tile_px == y.tile_px && x.overlap_px == y.overlap_px,
                    _ => false,
                };
                let same_tp = match (a.temporal, b.temporal) {
                    (None, None) => true,
                    (Some(x), Some(y)) => {
                        x.tile_frames == y.tile_frames && x.overlap_frames == y.overlap_frames
                    }
                    _ => false,
                };
                same_sp && same_tp
            }
            _ => false,
        };
        self.stage_residency == other.stage_residency
            && self.dit_block_window == other.dit_block_window
            && same_tiling
    }
}

impl Eq for Seedvr2ResidencyConfig {}

impl Seedvr2ResidencyConfig {
    /// Historical default: VAE and full DiT stay co-resident; untiled VAE decode.
    pub fn resident() -> Self {
        Self::default()
    }

    /// Optimized composition (`equiv-memory`): staged VAE/DiT residency + 1-block DiT streaming.
    pub fn staged_streamed() -> Self {
        Self {
            stage_residency: true,
            dit_block_window: Some(1),
            vae_tiling: None,
        }
    }

    /// Attach a bounded VAE decode tiling config.
    pub fn with_vae_tiling(mut self, tiling: TilingConfig) -> Self {
        self.vae_tiling = Some(tiling);
        self
    }

    /// Resolve the active residency configuration from load-time (`OffloadPolicy`, `LoadShape`)
    /// and per-request (`GenerationRequest::memory`) overrides, validating out-of-domain knobs.
    pub fn from_load_and_request(
        id: &str,
        offload_policy: OffloadPolicy,
        load_shape: LoadShape,
        req: &GenerationRequest,
    ) -> gen_core::Result<Self> {
        let mut cfg = Self {
            stage_residency: matches!(offload_policy, OffloadPolicy::Sequential),
            dit_block_window: matches!(load_shape, LoadShape::DeferredMaterialization).then_some(1),
            vae_tiling: None,
        };
        if let Some(mem) = req.memory {
            if mem.stage_residency {
                cfg.stage_residency = true;
            }
            if mem.stream_transformer_blocks {
                let window = match mem.transformer_window_size {
                    Some(0) => {
                        return Err(gen_core::Error::Unsupported(format!(
                            "{id}: transformer_window_size must be >= 1 (got 0)"
                        )));
                    }
                    Some(w) => w as usize,
                    None => 1,
                };
                cfg.dit_block_window = Some(window);
            } else if mem.transformer_window_size == Some(0) {
                return Err(gen_core::Error::Unsupported(format!(
                    "{id}: transformer_window_size must be >= 1 (got 0)"
                )));
            }
            if mem.tile_vae_decode {
                let tile_px = mem
                    .decode_tile_edge
                    .unwrap_or(u32::from(SEEDVR2_TILING_LAW.spatial.max_tile_px));
                let overlap_px = mem
                    .decode_overlap
                    .unwrap_or(u32::from(SEEDVR2_TILING_LAW.spatial.overlap_px))
                    .min(tile_px / 2);
                SEEDVR2_TILING_LAW.check_quality_bound(
                    SEEDVR2_TILING_LAW.spatial.quality_class,
                    tile_px,
                    overlap_px,
                )?;
                cfg.vae_tiling = Some(TilingConfig {
                    spatial: Some(SpatialTiling {
                        tile_px: tile_px as i32,
                        overlap_px: overlap_px as i32,
                    }),
                    temporal: None,
                });
            }
        }
        Ok(cfg)
    }

    /// True if either staged residency or DiT block streaming is engaged.
    pub fn uses_staged_or_streamed(&self) -> bool {
        self.stage_residency || self.dit_block_window.is_some()
    }

    /// Peak resident weight footprint (bytes) under this residency configuration.
    pub fn effective_weights_bytes(
        &self,
        vae_bytes: usize,
        dit_bytes: usize,
        num_layers: usize,
    ) -> usize {
        let dit_resident = match self.dit_block_window {
            Some(window) => {
                let layers = num_layers.max(1);
                let w = window.clamp(1, layers);
                let block_bytes = (dit_bytes / layers).saturating_mul(w);
                // Conservative 5% trunk allowance (patch_in/out, txt_in, emb_in, norms).
                let trunk_bytes = dit_bytes / 20;
                block_bytes.saturating_add(trunk_bytes).min(dit_bytes)
            }
            None => dit_bytes,
        };
        if self.stage_residency {
            vae_bytes.max(dit_resident)
        } else {
            vae_bytes.saturating_add(dit_resident)
        }
    }
}

/// Snapshot of staged residency and `BlockStack` streaming counters from [`Seedvr2StagedPipeline`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seedvr2StageStatsSnapshot {
    pub vae_loads: usize,
    pub vae_drops: usize,
    pub dit_loads: usize,
    pub dit_drops: usize,
    pub max_co_resident_components: usize,
    pub dit_windows_opened: usize,
    pub dit_blocks_materialized: usize,
    pub dit_blocks_executed: usize,
    pub vae_tiled_decodes: usize,
    pub peak_device_intermediate_bytes: usize,
}

#[derive(Default)]
struct Seedvr2StageStats {
    vae_loads: AtomicUsize,
    vae_drops: AtomicUsize,
    dit_loads: AtomicUsize,
    dit_drops: AtomicUsize,
    live_components: AtomicUsize,
    max_co_resident_components: AtomicUsize,
    dit_windows_opened: AtomicUsize,
    dit_blocks_materialized: AtomicUsize,
    dit_blocks_executed: AtomicUsize,
    vae_tiled_decodes: AtomicUsize,
    live_device_intermediate_bytes: AtomicUsize,
    peak_device_intermediate_bytes: AtomicUsize,
}

impl Seedvr2StageStats {
    fn enter_component(&self, is_vae: bool) -> ComponentSlotGuard<'_> {
        if is_vae {
            self.vae_loads.fetch_add(1, Ordering::SeqCst);
        } else {
            self.dit_loads.fetch_add(1, Ordering::SeqCst);
        }
        let live = self.live_components.fetch_add(1, Ordering::SeqCst) + 1;
        self.max_co_resident_components
            .fetch_max(live, Ordering::SeqCst);
        ComponentSlotGuard {
            stats: self,
            is_vae,
        }
    }

    fn record_dit_diag(&self, diag: &BlockStackDiagnostics) {
        self.dit_windows_opened
            .fetch_add(diag.windows_opened as usize, Ordering::SeqCst);
        self.dit_blocks_materialized
            .fetch_add(diag.blocks_materialized as usize, Ordering::SeqCst);
        self.dit_blocks_executed
            .fetch_add(diag.blocks_executed as usize, Ordering::SeqCst);
    }

    fn record_vae_tiled_decode(&self) {
        self.vae_tiled_decodes.fetch_add(1, Ordering::SeqCst);
    }

    fn track_device_intermediate<T>(&self, value: T, bytes: usize) -> TrackedIntermediate<'_, T> {
        let live = self
            .live_device_intermediate_bytes
            .fetch_add(bytes, Ordering::SeqCst)
            + bytes;
        self.peak_device_intermediate_bytes
            .fetch_max(live, Ordering::SeqCst);
        TrackedIntermediate {
            value,
            _guard: DeviceIntermediateGuard { stats: self, bytes },
        }
    }

    fn snapshot(&self) -> Seedvr2StageStatsSnapshot {
        Seedvr2StageStatsSnapshot {
            vae_loads: self.vae_loads.load(Ordering::SeqCst),
            vae_drops: self.vae_drops.load(Ordering::SeqCst),
            dit_loads: self.dit_loads.load(Ordering::SeqCst),
            dit_drops: self.dit_drops.load(Ordering::SeqCst),
            max_co_resident_components: self.max_co_resident_components.load(Ordering::SeqCst),
            dit_windows_opened: self.dit_windows_opened.load(Ordering::SeqCst),
            dit_blocks_materialized: self.dit_blocks_materialized.load(Ordering::SeqCst),
            dit_blocks_executed: self.dit_blocks_executed.load(Ordering::SeqCst),
            vae_tiled_decodes: self.vae_tiled_decodes.load(Ordering::SeqCst),
            peak_device_intermediate_bytes: self
                .peak_device_intermediate_bytes
                .load(Ordering::SeqCst),
        }
    }
}

struct DeviceIntermediateGuard<'a> {
    stats: &'a Seedvr2StageStats,
    bytes: usize,
}

impl Drop for DeviceIntermediateGuard<'_> {
    fn drop(&mut self) {
        self.stats
            .live_device_intermediate_bytes
            .fetch_sub(self.bytes, Ordering::SeqCst);
    }
}

struct TrackedIntermediate<'a, T> {
    value: T,
    _guard: DeviceIntermediateGuard<'a>,
}

impl<T> std::ops::Deref for TrackedIntermediate<'_, T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        &self.value
    }
}

fn tensor_bytes(t: &Tensor) -> usize {
    t.elem_count().saturating_mul(t.dtype().size_in_bytes())
}

/// Complete each staged video unit's Encode -> Denoise -> Decode lifecycle before advancing to the
/// next unit so inter-phase device intermediates (`noise`, `cond`, `denoised`) stay bounded to
/// O(1 unit) instead of growing with total clip length.
fn run_staged_video_units<U, Enc, Den>(
    units: &[U],
    mut encode_unit: impl FnMut(usize, &U) -> CResult<Enc>,
    mut denoise_unit: impl FnMut(usize, &U, Enc) -> CResult<Den>,
    mut decode_unit: impl FnMut(usize, &U, Den) -> CResult<()>,
) -> CResult<()> {
    for (idx, unit) in units.iter().enumerate() {
        let encoded = encode_unit(idx, unit)?;
        let denoised = denoise_unit(idx, unit, encoded)?;
        decode_unit(idx, unit, denoised)?;
    }
    Ok(())
}

struct ComponentSlotGuard<'a> {
    stats: &'a Seedvr2StageStats,
    is_vae: bool,
}

impl Drop for ComponentSlotGuard<'_> {
    fn drop(&mut self) {
        self.stats.live_components.fetch_sub(1, Ordering::SeqCst);
        if self.is_vae {
            self.stats.vae_drops.fetch_add(1, Ordering::SeqCst);
        } else {
            self.stats.dit_drops.fetch_add(1, Ordering::SeqCst);
        }
    }
}

pub struct Seedvr2Pipeline {
    pub vae: Seedvr2Vae,
    pub transformer: Seedvr2Transformer,
    neg_embed: Tensor,
    dtype: DType,
    device: Device,
    /// Resident weight bytes (VAE + DiT at `dtype`) — drives the video memory-budget chunk sizer.
    weights_bytes: usize,
    /// Optional bounded VAE decode tiling config (`LatentCodec::decode_tiled`).
    vae_tiling: Option<TilingConfig>,
}

/// Estimate resident weight bytes for the video memory budget: the raw `fp16` checkpoint file sizes
/// scaled by the load `dtype` (`BF16` keeps the 2 B/param footprint, `F32` doubles it). File sizes
/// (vs summing per-tensor) match the wan `dit_resident_bytes` convention; the safetensors header
/// overhead is negligible.
fn resident_weight_bytes(files: &[&std::path::Path], dt: DType) -> usize {
    let raw: u64 = files
        .iter()
        .filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len()))
        .sum();
    let ratio = match dt {
        DType::F32 => 2.0, // fp16-on-disk → f32 resident
        _ => 1.0,          // bf16/fp16 resident
    };
    (raw as f64 * ratio) as usize
}

/// The bundled precomputed negative-prompt embedding → `(1, Lt, 5120)` at `dt`.
fn load_neg_embed(dt: DType, dev: &Device) -> CResult<Tensor> {
    const BYTES: &[u8] = include_bytes!("../data/neg_embed.safetensors");
    let map = candle_gen::candle_core::safetensors::load_buffer(BYTES, dev)?;
    let emb = map
        .get("embedding")
        .ok_or_else(|| CandleError::Msg("seedvr2 neg-embed: missing `embedding`".into()))?;
    Ok(emb.to_dtype(dt)?.unsqueeze(0)?)
}

/// Deterministic N(0,1) noise of a 5-D shape (CPU `StdRng`/ChaCha, launch-portable per seed).
fn seeded_normal5(
    seed: u64,
    shape: (usize, usize, usize, usize, usize),
    dt: DType,
    dev: &Device,
) -> CResult<Tensor> {
    candle_gen::execution::stream("seedvr2_chunk_or_tile_noise", seed);
    candle_gen::execution::runtime(dev, dt);
    candle_gen::execution::policy(
        "seedvr2_noise_shape",
        serde_json::json!([shape.0, shape.1, shape.2, shape.3, shape.4]),
    );
    let (a, b, c, d, e) = shape;
    let mut rng = StdRng::seed_from_u64(seed);
    let data = candle_gen::seeded_normal_vec(&mut rng, a * b * c * d * e);
    Ok(Tensor::from_vec(data, shape, dev)?.to_dtype(dt)?)
}

/// `(1,3,H,W)` in [-1,1] → RGB8 [`Image`].
fn decoded_to_image(decoded: &Tensor) -> Result<Image> {
    let (_b, _c, h, w) = decoded.dims4()?;
    let scaled = ((decoded.clamp(-1f32, 1f32)? + 1.0)? * 127.5)?;
    let u8s = candle_gen::round_rgb8(&scaled)?.to_device(&Device::Cpu)?;
    let chw = u8s.squeeze(0)?; // (3,H,W)
    let pixels = chw.permute((1, 2, 0))?.flatten_all()?.to_vec1::<u8>()?;
    Ok(Image {
        width: w as u32,
        height: h as u32,
        pixels,
    })
}

/// Bail with the typed [`CandleError::Canceled`] when the caller's cooperative cancel flag has
/// tripped.
fn check_canceled(cancel: Option<&CancelFlag>) -> CResult<()> {
    if cancel.is_some_and(CancelFlag::is_cancelled) {
        return Err(CandleError::Canceled);
    }
    Ok(())
}

/// Per-frame color-correct a decoded clip `(1,3,T,Hc,Wc)` against `style` `(1,3,Ts,Hc,Wc)` with
/// cooperative per-frame cancellation (`F-163`).
fn frames_from_decoded_with_cancel(
    decoded: &Tensor,
    style: &Tensor,
    count: usize,
    cancel: Option<&CancelFlag>,
) -> CResult<Vec<Image>> {
    let style_t = style.dim(2)?;
    let mut out = Vec::with_capacity(count);
    for t in 0..count {
        check_canceled(cancel)?;
        let d = decoded.narrow(2, t, 1)?.squeeze(2)?; // (1,3,Hc,Wc)
        let s = style
            .narrow(2, t.min(style_t.saturating_sub(1)), 1)?
            .squeeze(2)?;
        let corrected = color::apply_color_correction(
            &d.to_dtype(DType::F32)?,
            &s.to_dtype(DType::F32)?,
            LUMINANCE_WEIGHT,
        )?;
        out.push(decoded_to_image(&corrected)?);
    }
    Ok(out)
}

/// Normalize accumulated weighted spatial tiles (`acc / wsum`), surfacing an explicit error when a
/// tiled run produced no tile contributions instead of panicking.
fn finalize_tiled_accumulators(acc: Option<Tensor>, wsum: Option<Tensor>) -> CResult<Tensor> {
    let acc = acc.ok_or_else(|| {
        CandleError::Msg("seedvr2 tiled upscale: plan produced no accumulated tiles".into())
    })?;
    let wsum = wsum.ok_or_else(|| {
        CandleError::Msg("seedvr2 tiled upscale: plan produced no accumulated weights".into())
    })?;
    Ok(acc.broadcast_div(&wsum)?)
}

/// Determine the budget [`ChunkPlan`] associated with a [`Seedvr2Route`] so `generate_video_for_route`
/// records identical `"seedvr2_budget_route"` policy observability across chunked, per-frame, and
/// memory-fallback tiled video routes.
fn chunk_plan_for_video_route(
    route: &Seedvr2Route,
    weights_bytes: usize,
    width: usize,
    height: usize,
    safe_gib: f64,
) -> Option<ChunkPlan> {
    match route {
        Seedvr2Route::VideoTemporalChunked { chunk_frames, .. } => {
            Some(ChunkPlan::Chunked(*chunk_frames))
        }
        Seedvr2Route::VideoPerFrame { .. } => Some(ChunkPlan::PerFrame),
        Seedvr2Route::VideoSpatialTiled { .. }
            if width.max(height) as i32 <= video::VAE_SAFE_DECODE_EDGE_PX =>
        {
            Some(video::plan_chunk_size_with(
                weights_bytes,
                height as i32,
                width as i32,
                safe_gib,
            ))
        }
        _ => None,
    }
}

/// Decode 5-D latents via either untiled [`Seedvr2Vae::decode`] or bounded
/// [`LatentCodec::decode_tiled`] when `vae_tiling` is active, then crop spatially to
/// `(true_h, true_w)`.
fn decode_crop_5d_with_tiling(
    vae: &Seedvr2Vae,
    latents: &Tensor,
    true_h: usize,
    true_w: usize,
    vae_tiling: Option<&TilingConfig>,
    cancel: Option<&CancelFlag>,
    stats: Option<&Seedvr2StageStats>,
) -> CResult<Tensor> {
    check_canceled(cancel)?;
    let decoded = match vae_tiling {
        Some(cfg) => {
            if let Some(s) = stats {
                s.record_vae_tiled_decode();
            }
            LatentCodec::decode_tiled(vae, latents, cfg, cancel)?
        }
        None => vae.decode(latents)?,
    };
    Ok(decoded
        .narrow(3, 0, true_h)?
        .narrow(4, 0, true_w)?
        .contiguous()?)
}

/// Preprocess one LR `Image` → `(1,3,height,width)` in `[-1,1]` at `dtype` on `device`.
fn preprocess_image(
    image: &Image,
    width: usize,
    height: usize,
    softness: f32,
    dtype: DType,
    device: &Device,
) -> CResult<Tensor> {
    candle_gen::execution::policy(
        "seedvr2_preprocess",
        serde_json::json!({
            "softness_bits": softness.clamp(0.0, 1.0).to_bits(),
            "luminance_weight_bits": LUMINANCE_WEIGHT.to_bits(), "resize": "bicubic-u8-v1"
        }),
    );
    let (ih, iw) = (image.height as usize, image.width as usize);
    let resized: Vec<f32> = if softness > 0.0 {
        let factor = 1.0 + softness.clamp(0.0, 1.0) * 7.0;
        let dw = ((width as f32 / factor) as usize).max(2);
        let dh = ((height as f32 / factor) as usize).max(2);
        let down = imageops::resize_bicubic_u8(&image.pixels, ih, iw, dh, dw)?;
        let down_u8: Vec<u8> = down
            .iter()
            .map(|&v| v.round().clamp(0.0, 255.0) as u8)
            .collect();
        imageops::resize_bicubic_u8(&down_u8, dh, dw, height, width)?
    } else {
        imageops::resize_bicubic_u8(&image.pixels, ih, iw, height, width)?
    };
    let arr = Tensor::from_vec(resized, (height, width, 3), device)?;
    let arr = arr.affine(2.0 / 255.0, -1.0)?;
    Ok(arr
        .permute((2, 0, 1))?
        .unsqueeze(0)?
        .to_dtype(dtype)?
        .contiguous()?)
}

/// Preprocess one temporal chunk `[start, start+len)` of `frames` (last-frame padded) → `(1,3,len,H,W)`.
#[allow(clippy::too_many_arguments)]
fn preprocess_video_chunk(
    frames: &[Image],
    start: i32,
    len: i32,
    width: usize,
    height: usize,
    softness: f32,
    dtype: DType,
    device: &Device,
) -> CResult<Tensor> {
    let n = frames.len() as i32;
    let mut per = Vec::with_capacity(len as usize);
    for j in 0..len {
        let idx = (start + j).clamp(0, n - 1) as usize;
        per.push(
            preprocess_image(&frames[idx], width, height, softness, dtype, device)?.unsqueeze(2)?,
        );
    }
    let refs: Vec<&Tensor> = per.iter().collect();
    Ok(Tensor::cat(&refs, 2)?)
}

/// Accumulate one feather-weighted spatial tile `(1,3,T,th,tw)` into full-frame `(acc, wsum)`.
#[allow(clippy::too_many_arguments)]
fn accumulate_spatial_tile(
    decoded: &Tensor,
    t: video::SpatialTile,
    height: usize,
    width: usize,
    overlap: i32,
    dtype: DType,
    device: &Device,
    acc: &mut Option<Tensor>,
    wsum: &mut Option<Tensor>,
) -> CResult<()> {
    let (y0, x0) = (t.y0 as usize, t.x0 as usize);
    let (th, tw) = ((t.y1 - t.y0) as usize, (t.x1 - t.x0) as usize);
    let (h_i, w_i) = (height as i32, width as i32);
    let wvec = video::feather_weight(
        th as i32,
        tw as i32,
        t.y0 > 0,
        t.y1 < h_i,
        t.x0 > 0,
        t.x1 < w_i,
        overlap,
    );
    let weight = Tensor::from_vec(wvec, (1, 1, 1, th, tw), device)?.to_dtype(dtype)?;
    let (pad_r, pad_b) = (width - x0 - tw, height - y0 - th);
    let wdec = decoded
        .broadcast_mul(&weight)?
        .pad_with_zeros(3, y0, pad_b)?
        .pad_with_zeros(4, x0, pad_r)?;
    let wpad = weight
        .pad_with_zeros(3, y0, pad_b)?
        .pad_with_zeros(4, x0, pad_r)?;
    let next_acc = match acc.take() {
        Some(a) => a.add(&wdec)?,
        None => wdec,
    };
    *acc = Some(next_acc);
    let next_wsum = match wsum.take() {
        Some(a) => a.add(&wpad)?,
        None => wpad,
    };
    *wsum = Some(next_wsum);
    Ok(())
}

impl Seedvr2Pipeline {
    /// Build from already-converted candle-layout VAE + DiT weights + a neg-embed (parity tests).
    pub fn from_parts(
        vae: Seedvr2Vae,
        transformer: Seedvr2Transformer,
        neg_embed: Tensor,
        dtype: DType,
        device: Device,
    ) -> Self {
        Self {
            vae,
            transformer,
            neg_embed,
            dtype,
            device,
            weights_bytes: 0,
            vae_tiling: None,
        }
    }

    /// Attach or clear a bounded VAE decode [`TilingConfig`] (`LatentCodec::decode_tiled`).
    pub fn with_vae_tiling(mut self, tiling: Option<TilingConfig>) -> Self {
        self.vae_tiling = tiling;
        self
    }

    /// Mutably attach or clear a bounded VAE decode [`TilingConfig`].
    pub fn set_vae_tiling(&mut self, tiling: Option<TilingConfig>) {
        self.vae_tiling = tiling;
    }

    /// Load from a raw `numz/SeedVR2_comfyUI` checkpoint dir with optional DiT block streaming
    /// (`dit_block_window`) and bounded VAE decode tiling (`vae_tiling`).
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_residency(
        raw_dir: impl AsRef<Path>,
        dit_file: &str,
        cfg: &DitConfig,
        dt: DType,
        device: &Device,
        quant: Option<Quant>,
        dit_block_window: Option<usize>,
        vae_tiling: Option<TilingConfig>,
    ) -> CResult<Self> {
        let dir = raw_dir.as_ref();
        let vae_path = dir.join("ema_vae_fp16.safetensors");
        let dit_path = dir.join(dit_file);
        let vae_bytes = resident_weight_bytes(&[vae_path.as_path()], dt);
        let dit_bytes = resident_weight_bytes(&[dit_path.as_path()], dt);
        let residency = Seedvr2ResidencyConfig {
            stage_residency: false,
            dit_block_window,
            vae_tiling,
        };
        let vae_w = SourceWeights::open(&vae_path, device, dt, |k| vec![k.to_owned()])?;
        let vae = Seedvr2Vae::from_weights(&vae_w)?;
        drop(vae_w);
        let transformer = match dit_block_window {
            Some(window) => Seedvr2Transformer::load_streamed_from_file(
                &dit_path, cfg, dt, device, quant, window,
            )?,
            None => {
                let dit_w = SourceWeights::open(&dit_path, device, dt, convert::dit_targets)?;
                let mut tr = Seedvr2Transformer::from_weights(&dit_w, cfg)?;
                if let Some(q) = quant {
                    tr.quantize(q)?;
                }
                tr
            }
        };
        let neg_embed = load_neg_embed(dt, device)?;
        let mut p = Self::from_parts(vae, transformer, neg_embed, dt, device.clone());
        p.weights_bytes = residency.effective_weights_bytes(vae_bytes, dit_bytes, cfg.num_layers);
        p.vae_tiling = vae_tiling;
        Ok(p)
    }

    /// Load from a raw `numz/SeedVR2_comfyUI` checkpoint dir: convert in-memory (no Python), cast to
    /// `dt`, attach the bundled neg-embed. `dit_file` selects 3B/7B.
    pub fn load(
        raw_dir: impl AsRef<std::path::Path>,
        dit_file: &str,
        cfg: &DitConfig,
        dt: DType,
        device: &Device,
    ) -> CResult<Self> {
        let dir = raw_dir.as_ref();
        let vae_path = dir.join("ema_vae_fp16.safetensors");
        let dit_path = dir.join(dit_file);
        let weights_bytes = resident_weight_bytes(&[vae_path.as_path(), dit_path.as_path()], dt);
        // Stream each checkpoint one at a time and convert+cast tensor-by-tensor: the raw fp16 map is
        // consumed (moved into `convert_*`) and each raw tensor drops as its `dt` cast is produced, so
        // the raw set and the cast copy never both live for all weights (peak load memory ~1× rather
        // than 2×/3× — sc-9042/F-058). VAE is fully built (and its raw map freed) before the 7B DiT is
        // read, bounding peak further. Loaded values are identical to the prior two-phase convert+cast.
        let vae_w = SourceWeights::open(&vae_path, device, dt, |k| vec![k.to_owned()])?;
        let vae = Seedvr2Vae::from_weights(&vae_w)?;
        drop(vae_w);
        let dit_w = SourceWeights::open(&dit_path, device, dt, convert::dit_targets)?;
        let transformer = Seedvr2Transformer::from_weights(&dit_w, cfg)?;
        let neg_embed = load_neg_embed(dt, device)?;
        let mut p = Self::from_parts(vae, transformer, neg_embed, dt, device.clone());
        p.weights_bytes = weights_bytes;
        Ok(p)
    }

    /// Quantize the DiT Linears to `quant` (`Q4_0`/`Q8_0`) — Linear-only (sc-5927); the VAE stays
    /// dense. Call once after [`Self::load`], before the pipeline is shared. `weights_bytes` is
    /// intentionally **not** reduced — keeping the dense estimate makes the video chunk-size budget
    /// conservative (quant shrinks the weights, not the activations, so the headroom stays safe).
    pub fn quantize(&mut self, quant: Quant) -> CResult<()> {
        self.transformer.quantize(quant)
    }

    /// Resident weight bytes (VAE + DiT at `dtype`) used by the video/image budget planners.
    pub fn weights_bytes(&self) -> usize {
        self.weights_bytes
    }

    /// Build the static condition `[latent, ones-mask]` → `(B, 17, T', h, w)`.
    fn condition(latent: &Tensor) -> Result<Tensor> {
        let (b, _c, t, h, w) = latent.dims5()?;
        let mask = Tensor::ones((b, 1, t, h, w), latent.dtype(), latent.device())?;
        Tensor::cat(&[latent, &mask], 1)
    }

    fn dit_forward(&self, noise: &Tensor, condition: &Tensor) -> CResult<Tensor> {
        let model_input = Tensor::cat(&[noise, condition], 1)?; // (B,33,T',h,w)
        Ok(self
            .transformer
            .forward(&model_input, &self.neg_embed, TIMESTEP)?)
    }

    /// One denoise step driven through [`Seedvr2Driver`] (`[TIMESTEP, 0.0]`): `noise − DiT_out`.
    fn denoise(&self, noise: &Tensor, condition: &Tensor) -> CResult<Tensor> {
        let driver = Seedvr2Driver::for_units(1, |_step, current_noise: &Tensor| {
            self.dit_forward(current_noise, condition)
        });
        let cancel = CancelFlag::default();
        let mut st = DriverRunState::new();
        let mut on_progress = |_| {};
        let mut hooks = StepHooks::new(&mut on_progress);
        let out = run_candle_driver_slices(
            &driver,
            [SliceSpec::full(1)],
            BoundaryState::XSigma(noise.clone()),
            1,
            0,
            &cancel,
            None,
            &mut st,
            &mut hooks,
            |_, out, _| Ok(out),
        )?;
        let BoundaryState::XSigma(latents) = out else {
            return Err(CandleError::Msg(
                "seedvr2 driver returned non-XSigma state".into(),
            ));
        };
        Ok(latents)
    }

    /// Decode latents and crop to `(true_h, true_w)` (first frame) → `(1,3,true_h,true_w)`.
    fn decode_crop(&self, latents: &Tensor, true_h: usize, true_w: usize) -> Result<Tensor> {
        self.decode_crop_with_override(latents, true_h, true_w, None, None)
            .map_err(to_candle_err)
    }

    fn decode_crop_with_override(
        &self,
        latents: &Tensor,
        true_h: usize,
        true_w: usize,
        vae_tiling: Option<&TilingConfig>,
        cancel: Option<&CancelFlag>,
    ) -> CResult<Tensor> {
        let decoded =
            self.decode_crop_5d_with_override(latents, true_h, true_w, vae_tiling, cancel)?;
        Ok(decoded.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?)
    }

    /// Full model path (no color correction): preprocessed image + injected noise → decoded crop.
    /// Public for the golden parity harness (the engine-level parity check).
    pub fn run_model(
        &self,
        processed: &Tensor,
        noise: &Tensor,
        true_h: usize,
        true_w: usize,
    ) -> Result<Tensor> {
        let latent = self.vae.encode(processed)?;
        let cond = Self::condition(&latent)?;
        let latents = self.denoise(noise, &cond).map_err(to_candle_err)?;
        self.decode_crop(&latents, true_h, true_w)
    }

    /// End-to-end upscale: LR `image` → `(width, height)` super-resolved RGB8 image.
    ///
    /// Spatial-tiles when a single full-resolution pass would exceed the memory budget (sc-6225) — the
    /// image analog of the video path's HD-tiling fallback (sc-5926). See [`Self::generate_budgeted`].
    ///
    /// `cancel` is the caller's cooperative cancel flag, checked before each spatial tile on the
    /// tiled path (sc-12465/F-013 — a tiled 4096² still is up to 9 full encode→DiT→decode passes,
    /// so a mid-image cancel must not wait for the whole image); the one-pass path is a single unit
    /// and relies on the caller's per-image check (the gen-core per-step cancel contract).
    pub fn generate(
        &self,
        image: &Image,
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
        cancel: Option<&CancelFlag>,
    ) -> CResult<Image> {
        self.generate_with_progress(image, width, height, seed, softness, cancel, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_progress(
        &self,
        image: &Image,
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
        cancel: Option<&CancelFlag>,
        on_step: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Image> {
        self.generate_budgeted_with_progress(
            image,
            width,
            height,
            seed,
            softness,
            video::safe_budget_gib(),
            cancel,
            on_step,
        )
    }

    /// [`Self::generate`] with the safe peak-GB ceiling injected.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_budgeted(
        &self,
        image: &Image,
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
        safe_gib: f64,
        cancel: Option<&CancelFlag>,
    ) -> CResult<Image> {
        self.generate_budgeted_with_progress(
            image, width, height, seed, softness, safe_gib, cancel, None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn generate_budgeted_with_progress(
        &self,
        image: &Image,
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
        safe_gib: f64,
        cancel: Option<&CancelFlag>,
        on_step: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Image> {
        let resolved =
            video::resolve_still_route(width as i32, height as i32, self.weights_bytes, safe_gib);
        self.generate_still_for_route_with_policy(
            image,
            width,
            height,
            seed,
            softness,
            &resolved.route,
            resolved.over_budget,
            resolved.over_vae_cap,
            None,
            cancel,
            on_step,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_still_for_route(
        &self,
        image: &Image,
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
        route: &Seedvr2Route,
        cancel: Option<&CancelFlag>,
        on_step: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Image> {
        self.generate_still_for_route_with_tiling(
            image, width, height, seed, softness, route, None, cancel, on_step,
        )
    }

    /// [`Self::generate_still_for_route`] with an optional per-request bounded VAE decode
    /// [`TilingConfig`] override (so a `tile_vae_decode`-only request reuses the warm resident
    /// pipeline instead of loading a second pipeline in staged mode).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_still_for_route_with_tiling(
        &self,
        image: &Image,
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
        route: &Seedvr2Route,
        vae_tiling: Option<&TilingConfig>,
        cancel: Option<&CancelFlag>,
        on_step: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Image> {
        let over_vae_cap = width.max(height) as i32 > video::VAE_SAFE_DECODE_EDGE_PX;
        let over_budget = matches!(route, Seedvr2Route::StillSpatialTiled { .. })
            && (!over_vae_cap
                || matches!(
                    video::plan_chunk_size(self.weights_bytes, height as i32, width as i32),
                    ChunkPlan::OverBudget { .. }
                ));
        self.generate_still_for_route_with_policy(
            image,
            width,
            height,
            seed,
            softness,
            route,
            over_budget,
            over_vae_cap,
            vae_tiling,
            cancel,
            on_step,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_still_for_route_with_policy(
        &self,
        image: &Image,
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
        route: &Seedvr2Route,
        over_budget: bool,
        over_vae_cap: bool,
        vae_tiling: Option<&TilingConfig>,
        cancel: Option<&CancelFlag>,
        on_step: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Image> {
        candle_gen::execution::policy(
            "seedvr2_still_route",
            serde_json::json!({
                "tiled": over_budget || over_vae_cap, "memory_fallback": over_budget,
                "decoder_cap_fallback": over_vae_cap
            }),
        );
        match route {
            Seedvr2Route::StillSinglePass => self.generate_single_pass_unit(
                image, width, height, seed, softness, vae_tiling, cancel, on_step,
            ),
            Seedvr2Route::StillSpatialTiled {
                tile_edge_px,
                overlap_px,
                tiles,
            } => self.generate_tiled_with_plan(
                image,
                width,
                height,
                seed,
                softness,
                *tile_edge_px,
                *overlap_px,
                tiles,
                vae_tiling,
                cancel,
                on_step,
            ),
            _ => Err(CandleError::Msg(
                "seedvr2: expected a still route for image generation".into(),
            )),
        }
    }

    fn prepare_frame_unit(
        &self,
        image: &Image,
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
    ) -> CResult<(Tensor, Tensor, Tensor)> {
        let processed = self.preprocess(image, width, height, softness)?; // (1,3,H,W)
        let latent = self.vae.encode(&processed)?;
        let (_b, _c, lt, lh, lw) = latent.dims5()?;
        let noise = seeded_normal5(seed, (1, 16, lt, lh, lw), self.dtype, &self.device)?;
        let cond = Self::condition(&latent)?;
        Ok((processed, noise, cond))
    }

    fn finish_frame_unit(
        &self,
        latents: &Tensor,
        processed: &Tensor,
        height: usize,
        width: usize,
        vae_tiling: Option<&TilingConfig>,
        cancel: Option<&CancelFlag>,
    ) -> CResult<Image> {
        let decoded = self.decode_crop_with_override(latents, height, width, vae_tiling, cancel)?; // (1,3,H,W)
        let corrected = color::apply_color_correction(
            &decoded.to_dtype(DType::F32)?,
            &processed.to_dtype(DType::F32)?,
            LUMINANCE_WEIGHT,
        )?;
        Ok(decoded_to_image(&corrected)?)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_driver_units(
        units: usize,
        width: usize,
        height: usize,
        seed: u64,
        device: &Device,
        cancel: Option<&CancelFlag>,
        prepare: impl Fn(usize, &Tensor) -> CResult<Tensor>,
        predict: impl Fn(usize, &Tensor) -> CResult<Tensor>,
        on_post_step: &mut dyn FnMut(&DriverStepInfo, Tensor) -> gen_core::Result<Tensor>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> CResult<()> {
        let fallback_cancel = CancelFlag::default();
        let cancel_flag = cancel.unwrap_or(&fallback_cancel);
        let driver = Seedvr2Driver::for_units(units, UnitForward { prepare, predict });
        let mut st = DriverRunState::new();
        let mut hooks = StepHooks::new(on_progress);
        hooks.on_post_step = Some(on_post_step);
        let mut spec = SliceSpec::full(units);
        spec.geometry = Some((width as u32, height as u32));
        let dummy = Tensor::zeros((1,), DType::F32, device)?;
        run_candle_driver_slices(
            &driver,
            [spec],
            BoundaryState::XSigma(dummy),
            units,
            seed,
            cancel_flag,
            None,
            &mut st,
            &mut hooks,
            |_, out, _| Ok(out),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_single_pass_unit(
        &self,
        image: &Image,
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
        vae_tiling: Option<&TilingConfig>,
        cancel: Option<&CancelFlag>,
        mut on_step: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Image> {
        let active: RefCell<Option<(Tensor, Tensor)>> = RefCell::new(None);
        let result_img: RefCell<Option<Image>> = RefCell::new(None);
        let mut progress = |p: Progress| {
            if let (Some(cb), Progress::Step { current, total }) = (on_step.as_deref_mut(), p) {
                cb(current as usize, total as usize);
            }
        };
        let mut post_step = |_info: &DriverStepInfo, latents: Tensor| -> gen_core::Result<Tensor> {
            let (processed, _) = active
                .borrow_mut()
                .take()
                .ok_or_else(|| gen_core::Error::Msg("seedvr2: missing frame state".into()))?;
            let img = self
                .finish_frame_unit(&latents, &processed, height, width, vae_tiling, cancel)
                .map_err(core_err)?;
            *result_img.borrow_mut() = Some(img);
            Ok(latents)
        };
        Self::run_driver_units(
            1,
            width,
            height,
            seed,
            &self.device,
            cancel,
            |_unit, _cur| {
                let (processed, noise, cond) =
                    self.prepare_frame_unit(image, width, height, seed, softness)?;
                *active.borrow_mut() = Some((processed, cond));
                Ok(noise)
            },
            |_unit, noise| {
                let (_, cond) = active
                    .borrow()
                    .as_ref()
                    .map(|(p, c)| (p.clone(), c.clone()))
                    .ok_or_else(|| CandleError::Msg("seedvr2: unit not prepared".into()))?;
                self.dit_forward(noise, &cond)
            },
            &mut post_step,
            &mut progress,
        )?;
        result_img.into_inner().ok_or_else(|| {
            CandleError::Msg("seedvr2 single-pass upscale: produced no frame".into())
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_tiled_with_plan(
        &self,
        image: &Image,
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
        tile: i32,
        overlap: i32,
        plan: &[video::SpatialTile],
        vae_tiling: Option<&TilingConfig>,
        cancel: Option<&CancelFlag>,
        on_step: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Image> {
        let processed = self
            .preprocess(image, width, height, softness)?
            .unsqueeze(2)?; // (1,3,1,H,W)
        let decoded = self.run_frame_tiled_with_plan(
            &processed, seed, tile, overlap, plan, vae_tiling, cancel, on_step,
        )?;
        self.frames_from_decoded(&decoded, &processed, 1, cancel)?
            .into_iter()
            .next()
            .ok_or_else(|| CandleError::Msg("seedvr2 tiled upscale: produced no frame".into()))
    }

    /// LR `Image` → `(1,3,height,width)` in [-1,1] at the model dtype. Bicubic resize to target;
    /// optional `softness` pre-blur via a smaller round-trip.
    pub fn preprocess(
        &self,
        image: &Image,
        width: usize,
        height: usize,
        softness: f32,
    ) -> CResult<Tensor> {
        preprocess_image(image, width, height, softness, self.dtype, &self.device)
    }

    // -----------------------------------------------------------------------
    // video mode (sc-5926): multi-frame 5-D pass + temporal chunking/overlap + HD tiling
    // -----------------------------------------------------------------------

    /// Decode latents and crop spatially to `(true_h, true_w)`, **keeping all `T` frames** →
    /// `(B,3,T,true_h,true_w)`. The 5-D analog of `Self::decode_crop` (which keeps only frame 0).
    pub fn decode_crop_5d(&self, latents: &Tensor, true_h: usize, true_w: usize) -> Result<Tensor> {
        self.decode_crop_5d_with_override(latents, true_h, true_w, None, None)
            .map_err(to_candle_err)
    }

    fn decode_crop_5d_with_override(
        &self,
        latents: &Tensor,
        true_h: usize,
        true_w: usize,
        vae_tiling: Option<&TilingConfig>,
        cancel: Option<&CancelFlag>,
    ) -> CResult<Tensor> {
        decode_crop_5d_with_tiling(
            &self.vae,
            latents,
            true_h,
            true_w,
            vae_tiling.or(self.vae_tiling.as_ref()),
            cancel,
            None,
        )
    }

    /// Multi-frame model path (no color correction): a preprocessed clip `(1,3,T,H,W)` + injected
    /// noise `(1,16,T',h,w)` → decoded crop `(1,3,T,true_h,true_w)`. The video analog of
    /// [`Self::run_model`]; `encode`/`condition`/`denoise` are already `T`-aware. Public for the harness.
    pub fn run_model_5d(
        &self,
        processed: &Tensor,
        noise: &Tensor,
        true_h: usize,
        true_w: usize,
    ) -> Result<Tensor> {
        let latent = self.vae.encode(processed)?;
        let cond = Self::condition(&latent)?;
        let latents = self.denoise(noise, &cond).map_err(to_candle_err)?;
        self.decode_crop_5d(&latents, true_h, true_w)
    }

    /// Per-frame color-correct a decoded clip `(1,3,T,Hc,Wc)` against its preprocessed `style`
    /// `(1,3,Ts,Hc,Wc)` → `count` RGB8 frames. Frame `t` matches style frame `min(t, Ts-1)`.
    fn frames_from_decoded(
        &self,
        decoded: &Tensor,
        style: &Tensor,
        count: usize,
        cancel: Option<&CancelFlag>,
    ) -> CResult<Vec<Image>> {
        frames_from_decoded_with_cancel(decoded, style, count, cancel)
    }

    /// Preprocess one temporal chunk: pixel-frames `[start, start+len)` of `frames`, clamping past the
    /// end to the last real frame (last-frame padding) → `(1,3,len,H,W)` in `[-1,1]`.
    fn preprocess_chunk(
        &self,
        frames: &[Image],
        start: i32,
        len: i32,
        width: usize,
        height: usize,
        softness: f32,
    ) -> CResult<Tensor> {
        let n = frames.len() as i32;
        let mut per = Vec::with_capacity(len as usize);
        for j in 0..len {
            let idx = (start + j).clamp(0, n - 1) as usize;
            per.push(
                self.preprocess(&frames[idx], width, height, softness)?
                    .unsqueeze(2)?, // (1,3,1,H,W)
            );
        }
        let refs: Vec<&Tensor> = per.iter().collect();
        Ok(Tensor::cat(&refs, 2)?)
    }

    /// End-to-end **video** upscale: a sequence of LR `frames` → upscaled `(width, height)` RGB8
    /// frames (same count). Sizes the temporal chunk against the memory budget (or `chunk_override`),
    /// processes each chunk through the 5-D model path with one-step Euler, per-frame color-corrects,
    /// and cross-fades chunk overlaps to close the causal-VAE seam ([`crate::video`]). Falls back to
    /// the per-frame (`T=1`) path under tight memory, and to per-frame **spatial tiling** when even one
    /// full-resolution frame exceeds the budget (HD), so peak stays bounded at any resolution.
    ///
    /// `cancel` is the caller's cooperative cancel flag (the gen-core video per-step cancel contract,
    /// sc-8972/sc-11227; mirrors `Sam3VideoModel::propagate`): checked before each (seconds-to-minutes)
    /// chunk/frame — and before each spatial tile within a tiled frame (sc-12465) — so a mid-clip
    /// cancel is honored promptly instead of after the whole upscale, surfacing
    /// the typed [`CandleError::Canceled`]. `progress` is invoked `(units_done, units_total)` after each
    /// completed chunk/frame (real per-unit progress, 1-based `units_done`), replacing the old
    /// fixed-placeholder single step; `units_total` is the number of chunks (chunked path) or frames
    /// (per-frame / spatial-tiling paths).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_video(
        &self,
        frames: &[Image],
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
        chunk_override: Option<i32>,
        cancel: Option<&CancelFlag>,
        progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Vec<Image>> {
        if frames.is_empty() {
            candle_gen::execution::policy(
                "seedvr2_video_processing",
                serde_json::json!({
                    "softness_bits": softness.to_bits(), "luminance_weight_bits": LUMINANCE_WEIGHT.to_bits(),
                    "frame_count": 0, "size": [width, height]
                }),
            );
            return Ok(Vec::new());
        }
        let resolved = video::resolve_video_route(
            frames.len(),
            width as i32,
            height as i32,
            self.weights_bytes,
            video::safe_budget_gib(),
            chunk_override,
        );
        self.generate_video_for_route_with_policy(
            frames,
            width,
            height,
            seed,
            softness,
            &resolved.route,
            resolved.chunk_plan,
            None,
            cancel,
            progress,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_video_for_route(
        &self,
        frames: &[Image],
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
        route: &Seedvr2Route,
        cancel: Option<&CancelFlag>,
        progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Vec<Image>> {
        self.generate_video_for_route_with_tiling(
            frames, width, height, seed, softness, route, None, cancel, progress,
        )
    }

    /// [`Self::generate_video_for_route`] with an optional per-request bounded VAE decode
    /// [`TilingConfig`] override (so a `tile_vae_decode`-only request reuses the warm resident
    /// pipeline instead of loading a second pipeline in staged mode).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_video_for_route_with_tiling(
        &self,
        frames: &[Image],
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
        route: &Seedvr2Route,
        vae_tiling: Option<&TilingConfig>,
        cancel: Option<&CancelFlag>,
        progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Vec<Image>> {
        let chunk_plan = chunk_plan_for_video_route(
            route,
            self.weights_bytes,
            width,
            height,
            video::safe_budget_gib(),
        );
        self.generate_video_for_route_with_policy(
            frames, width, height, seed, softness, route, chunk_plan, vae_tiling, cancel, progress,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_video_for_route_with_policy(
        &self,
        frames: &[Image],
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
        route: &Seedvr2Route,
        chunk_plan: Option<ChunkPlan>,
        vae_tiling: Option<&TilingConfig>,
        cancel: Option<&CancelFlag>,
        progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Vec<Image>> {
        candle_gen::execution::policy(
            "seedvr2_video_processing",
            serde_json::json!({
                "softness_bits": softness.to_bits(), "luminance_weight_bits": LUMINANCE_WEIGHT.to_bits(),
                "frame_count": frames.len(), "size": [width, height]
            }),
        );
        if let Some(plan) = chunk_plan {
            resolve_chunk_plan(plan, None);
        }
        match route {
            Seedvr2Route::VideoTemporalChunked {
                chunk_frames,
                overlap_frames,
                chunks,
            } => self.generate_video_temporal_chunked(
                frames,
                width,
                height,
                seed,
                softness,
                *chunk_frames,
                *overlap_frames,
                chunks,
                vae_tiling,
                cancel,
                progress,
            ),
            Seedvr2Route::VideoPerFrame { .. } => self.generate_video_per_frame(
                frames, width, height, seed, softness, vae_tiling, cancel, progress,
            ),
            Seedvr2Route::VideoSpatialTiled {
                tile_edge_px,
                overlap_px,
                tiles_per_frame,
                ..
            } => self.generate_video_tiled_with_plan(
                frames,
                width,
                height,
                seed,
                softness,
                *tile_edge_px,
                *overlap_px,
                tiles_per_frame,
                vae_tiling,
                cancel,
                progress,
            ),
            _ => Err(CandleError::Msg(
                "seedvr2: expected a video route for video clip generation".into(),
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_video_temporal_chunked(
        &self,
        frames: &[Image],
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
        chunk: i32,
        overlap: i32,
        plan: &[Chunk],
        vae_tiling: Option<&TilingConfig>,
        cancel: Option<&CancelFlag>,
        mut progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Vec<Image>> {
        let n = frames.len() as i32;
        if n == 0 || plan.is_empty() {
            return Ok(Vec::new());
        }
        candle_gen::execution::policy(
            "seedvr2_temporal_chunks",
            serde_json::json!({
                "chunk": chunk, "overlap": overlap,
                "units": plan.iter().map(|c| (c.start, c.len)).collect::<Vec<_>>()
            }),
        );
        let total = plan.len();
        let active: RefCell<Option<(Tensor, Tensor, Chunk)>> = RefCell::new(None);
        let out: RefCell<Vec<Image>> = RefCell::new(Vec::with_capacity(n.max(0) as usize));
        let mut on_progress = |p: Progress| {
            if let (Some(cb), Progress::Step { current, total }) = (progress.as_deref_mut(), p) {
                cb(current as usize, total as usize);
            }
        };
        let mut post_step = |_info: &DriverStepInfo, latents: Tensor| -> gen_core::Result<Tensor> {
            let (clip, _, c) = active
                .borrow_mut()
                .take()
                .ok_or_else(|| gen_core::Error::Msg("seedvr2: missing chunk state".into()))?;
            let decoded = self
                .decode_crop_5d_with_override(&latents, height, width, vae_tiling, cancel)
                .map_err(core_err)?;
            let real_count = video::real_frame_count(c.start, c.len, n) as usize;
            let chunk_imgs = self
                .frames_from_decoded(&decoded, &clip, real_count, cancel)
                .map_err(core_err)?;
            video::assemble_overlap_chunk(&mut out.borrow_mut(), c.start, chunk_imgs, n, overlap);
            Ok(latents)
        };
        Self::run_driver_units(
            total,
            width,
            height,
            seed,
            &self.device,
            cancel,
            |chunk_idx, _cur| {
                let c = plan[chunk_idx];
                let clip =
                    self.preprocess_chunk(frames, c.start, c.len, width, height, softness)?;
                let latent = self.vae.encode(&clip)?;
                let (_b, _c, lt, lh, lw) = latent.dims5()?;
                let noise = seeded_normal5(seed, (1, 16, lt, lh, lw), self.dtype, &self.device)?;
                let cond = Self::condition(&latent)?;
                *active.borrow_mut() = Some((clip, cond, c));
                Ok(noise)
            },
            |_chunk_idx, noise| {
                let (_, cond, _) = active
                    .borrow()
                    .as_ref()
                    .map(|(clip, cond, c)| (clip.clone(), cond.clone(), *c))
                    .ok_or_else(|| CandleError::Msg("seedvr2: chunk unit not prepared".into()))?;
                self.dit_forward(noise, &cond)
            },
            &mut post_step,
            &mut on_progress,
        )?;
        Ok(out.into_inner())
    }

    /// Per-frame (`T=1`) video fallback driven through [`Seedvr2Driver`] + [`run_candle_driver_slices`].
    #[allow(clippy::too_many_arguments)]
    fn generate_video_per_frame(
        &self,
        frames: &[Image],
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
        vae_tiling: Option<&TilingConfig>,
        cancel: Option<&CancelFlag>,
        mut progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Vec<Image>> {
        candle_gen::execution::policy("seedvr2_video_route", serde_json::json!("per_frame"));
        let total = frames.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        let active: RefCell<Option<(Tensor, Tensor)>> = RefCell::new(None);
        let out: RefCell<Vec<Image>> = RefCell::new(Vec::with_capacity(total));
        let mut on_progress = |p: Progress| {
            if let (Some(cb), Progress::Step { current, total }) = (progress.as_deref_mut(), p) {
                cb(current as usize, total as usize);
            }
        };
        let mut post_step = |_info: &DriverStepInfo, latents: Tensor| -> gen_core::Result<Tensor> {
            let (processed, _) = active
                .borrow_mut()
                .take()
                .ok_or_else(|| gen_core::Error::Msg("seedvr2: missing frame state".into()))?;
            let img = self
                .finish_frame_unit(&latents, &processed, height, width, vae_tiling, cancel)
                .map_err(core_err)?;
            out.borrow_mut().push(img);
            Ok(latents)
        };
        Self::run_driver_units(
            total,
            width,
            height,
            seed,
            &self.device,
            cancel,
            |frame_idx, _cur| {
                let (processed, noise, cond) =
                    self.prepare_frame_unit(&frames[frame_idx], width, height, seed, softness)?;
                *active.borrow_mut() = Some((processed, cond));
                Ok(noise)
            },
            |_frame_idx, noise| {
                let (_, cond) = active
                    .borrow()
                    .as_ref()
                    .map(|(p, c)| (p.clone(), c.clone()))
                    .ok_or_else(|| {
                        CandleError::Msg("seedvr2: per-frame unit not prepared".into())
                    })?;
                self.dit_forward(noise, &cond)
            },
            &mut post_step,
            &mut on_progress,
        )?;
        Ok(out.into_inner())
    }

    /// HD spatial-tiling video path (sc-5201): each frame is upscaled per-frame (`T=1`) with its
    /// spatial tiles driven through [`Seedvr2Driver`].
    #[allow(clippy::too_many_arguments)]
    fn generate_video_tiled_with_plan(
        &self,
        frames: &[Image],
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
        tile: i32,
        overlap: i32,
        plan: &[video::SpatialTile],
        vae_tiling: Option<&TilingConfig>,
        cancel: Option<&CancelFlag>,
        mut progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Vec<Image>> {
        let total = frames.len();
        let mut out = Vec::with_capacity(total);
        for (i, f) in frames.iter().enumerate() {
            check_canceled(cancel)?;
            let processed = self.preprocess(f, width, height, softness)?.unsqueeze(2)?; // (1,3,1,H,W)
            let decoded = self.run_frame_tiled_with_plan(
                &processed, seed, tile, overlap, plan, vae_tiling, cancel, None,
            )?;
            let imgs = self.frames_from_decoded(&decoded, &processed, 1, cancel)?;
            out.push(imgs.into_iter().next().ok_or_else(|| {
                CandleError::Msg("seedvr2 tiled upscale: produced no frame".into())
            })?);
            if let Some(cb) = progress.as_deref_mut() {
                cb(i + 1, total);
            }
            check_canceled(cancel)?;
        }
        Ok(out)
    }

    /// Upscale one preprocessed frame `(1,3,1,H,W)` by spatial tiling through [`Seedvr2Driver`].
    pub fn run_frame_tiled(
        &self,
        processed: &Tensor,
        seed: u64,
        tile: i32,
        overlap: i32,
        cancel: Option<&CancelFlag>,
    ) -> CResult<Tensor> {
        self.run_frame_tiled_with_progress(processed, seed, tile, overlap, cancel, None)
    }

    /// [`Self::run_frame_tiled`] with a per-tile progress hook driven through [`Seedvr2Driver`] +
    /// [`run_candle_driver_slices`].
    #[allow(clippy::too_many_arguments)]
    pub fn run_frame_tiled_with_progress(
        &self,
        processed: &Tensor,
        seed: u64,
        tile: i32,
        overlap: i32,
        cancel: Option<&CancelFlag>,
        on_step: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Tensor> {
        let (_b, _c, _t, height, width) = processed.dims5()?; // (1,3,1,H,W)
        let plan = video::plan_spatial_tiles(height as i32, width as i32, tile, overlap);
        self.run_frame_tiled_with_plan(processed, seed, tile, overlap, &plan, None, cancel, on_step)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_frame_tiled_with_plan(
        &self,
        processed: &Tensor,
        seed: u64,
        tile: i32,
        overlap: i32,
        plan: &[video::SpatialTile],
        vae_tiling: Option<&TilingConfig>,
        cancel: Option<&CancelFlag>,
        mut on_step: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Tensor> {
        if plan.is_empty() {
            return Err(CandleError::Msg(
                "seedvr2 tiled upscale: spatial tile plan has no tiles".into(),
            ));
        }
        let (_b, _c, _t, height, width) = processed.dims5()?; // (1,3,T,H,W)
        candle_gen::execution::policy(
            "seedvr2_spatial_tiles",
            serde_json::json!({
                "tile": tile, "overlap": overlap, "height": height, "width": width,
                "plan": format!("{plan:?}")
            }),
        );
        let n_tiles = plan.len();
        let active: RefCell<Option<(video::SpatialTile, usize, usize, Tensor)>> =
            RefCell::new(None);
        let acc: RefCell<Option<Tensor>> = RefCell::new(None);
        let wsum: RefCell<Option<Tensor>> = RefCell::new(None);
        let mut on_progress = |p: Progress| {
            if let (Some(cb), Progress::Step { current, total }) = (on_step.as_deref_mut(), p) {
                cb(current as usize, total as usize);
            }
        };
        let mut post_step = |_info: &DriverStepInfo, latents: Tensor| -> gen_core::Result<Tensor> {
            let (t, th, tw, _) = active
                .borrow_mut()
                .take()
                .ok_or_else(|| gen_core::Error::Msg("seedvr2: missing tile state".into()))?;
            let decoded = self
                .decode_crop_5d_with_override(&latents, th, tw, vae_tiling, cancel)
                .map_err(core_err)?;
            accumulate_spatial_tile(
                &decoded,
                t,
                height,
                width,
                overlap,
                self.dtype,
                &self.device,
                &mut acc.borrow_mut(),
                &mut wsum.borrow_mut(),
            )
            .map_err(core_err)?;
            Ok(decoded)
        };
        Self::run_driver_units(
            n_tiles,
            width,
            height,
            seed,
            &self.device,
            cancel,
            |tile_idx, _cur| {
                let t = plan[tile_idx];
                let (th, tw) = ((t.y1 - t.y0) as usize, (t.x1 - t.x0) as usize);
                let (y0, x0) = (t.y0 as usize, t.x0 as usize);
                let tile_clip = processed.narrow(3, y0, th)?.narrow(4, x0, tw)?;
                let latent = self.vae.encode(&tile_clip)?;
                let (_b, _c, lt, lh, lw) = latent.dims5()?;
                let noise = seeded_normal5(seed, (1, 16, lt, lh, lw), self.dtype, &self.device)?;
                let cond = Self::condition(&latent)?;
                *active.borrow_mut() = Some((t, th, tw, cond));
                Ok(noise)
            },
            |_tile_idx, noise| {
                let (_, _, _, cond) = active
                    .borrow()
                    .as_ref()
                    .map(|(t, th, tw, cond)| (*t, *th, *tw, cond.clone()))
                    .ok_or_else(|| CandleError::Msg("seedvr2: tile unit not prepared".into()))?;
                self.dit_forward(noise, &cond)
            },
            &mut post_step,
            &mut on_progress,
        )?;
        finalize_tiled_accumulators(acc.into_inner(), wsum.into_inner())
    }

    /// Upscale a multi-frame preprocessed clip `(1,3,T,H,W)` by spatial tiling through
    /// [`Seedvr2Driver`], preserving temporal coherence across all `T` frames within each tile.
    pub fn run_clip_tiled(
        &self,
        processed: &Tensor,
        seed: u64,
        tile: i32,
        overlap: i32,
        cancel: Option<&CancelFlag>,
    ) -> CResult<Tensor> {
        self.run_frame_tiled_with_progress(processed, seed, tile, overlap, cancel, None)
    }
}

type VaeFactory = Arc<dyn Fn() -> CResult<Seedvr2Vae> + Send + Sync>;
type DitFactory = Arc<dyn Fn() -> CResult<Seedvr2Transformer> + Send + Sync>;

enum StagedComponentSource {
    CheckpointDir {
        vae_path: PathBuf,
        dit_path: PathBuf,
        cfg: DitConfig,
        quant: Option<Quant>,
    },
    Factories {
        load_vae: VaeFactory,
        load_dit: DitFactory,
    },
}

/// Staged VAE/DiT residency + 1-block [`candle_gen::block_stack::CandleBlockStack`] DiT streaming SeedVR2 pipeline
/// (`SW-7450` / `OPT-23`, `equiv-memory`).
///
/// Unlike [`Seedvr2Pipeline`], this pipeline never holds the 3D VAE and the 3B/7B DiT co-resident:
///
/// 1. **Phase 1 (Encode):** load VAE → encode unit(s) into compact conditioning latents → drop VAE + sync.
/// 2. **Phase 2 (Denoise):** load DiT (trunk + 1-block `CandleBlockStack` streaming when
///    `dit_block_window` is `Some(1)`) → run 1-step Euler via [`Seedvr2Driver`] → drop DiT + sync.
/// 3. **Phase 3 (Decode):** load VAE → decode via [`Seedvr2Vae::decode`] or bounded
///    [`LatentCodec::decode_tiled`] → drop VAE + sync.
///
/// Outputs are numerically equivalent to [`Seedvr2Pipeline`] across both image (`T=1`) and video
/// (`T>1`) routes while cutting 7B peak weight residency from ~15 GiB down to < 1 GiB.
pub struct Seedvr2StagedPipeline {
    source: StagedComponentSource,
    neg_embed: Tensor,
    dtype: DType,
    device: Device,
    weights_bytes: usize,
    residency: Seedvr2ResidencyConfig,
    stats: Seedvr2StageStats,
}

impl Seedvr2StagedPipeline {
    /// Construct a staged/streamed SeedVR2 pipeline backed by a raw `numz/SeedVR2_comfyUI`
    /// checkpoint directory. Validates file presence and loads only the tiny bundled negative
    /// embedding (~0.6 MB); VAE and DiT stay unloaded until their respective phases run.
    #[allow(clippy::too_many_arguments)]
    pub fn from_checkpoint_dir(
        raw_dir: impl AsRef<Path>,
        dit_file: &str,
        cfg: &DitConfig,
        dt: DType,
        device: &Device,
        quant: Option<Quant>,
        residency: Seedvr2ResidencyConfig,
    ) -> CResult<Self> {
        let dir = raw_dir.as_ref();
        let vae_path = dir.join("ema_vae_fp16.safetensors");
        let dit_path = dir.join(dit_file);
        if !vae_path.is_file() {
            return Err(CandleError::Msg(format!(
                "seedvr2 staged load: missing VAE checkpoint {}",
                vae_path.display()
            )));
        }
        if !dit_path.is_file() {
            return Err(CandleError::Msg(format!(
                "seedvr2 staged load: missing DiT checkpoint {}",
                dit_path.display()
            )));
        }
        let vae_bytes = resident_weight_bytes(&[vae_path.as_path()], dt);
        let dit_bytes = resident_weight_bytes(&[dit_path.as_path()], dt);
        let weights_bytes = residency.effective_weights_bytes(vae_bytes, dit_bytes, cfg.num_layers);
        let neg_embed = load_neg_embed(dt, device)?;
        Ok(Self {
            source: StagedComponentSource::CheckpointDir {
                vae_path,
                dit_path,
                cfg: *cfg,
                quant,
            },
            neg_embed,
            dtype: dt,
            device: device.clone(),
            weights_bytes,
            residency,
            stats: Seedvr2StageStats::default(),
        })
    }

    /// Construct a staged/streamed SeedVR2 pipeline from component factories (for synthetic
    /// parity tests exercising the exact phase load/drop and `CandleBlockStack` streaming path).
    #[allow(clippy::too_many_arguments)]
    pub fn from_factories(
        load_vae: VaeFactory,
        load_dit: DitFactory,
        neg_embed: Tensor,
        dtype: DType,
        device: Device,
        weights_bytes: usize,
        residency: Seedvr2ResidencyConfig,
    ) -> Self {
        Self {
            source: StagedComponentSource::Factories { load_vae, load_dit },
            neg_embed,
            dtype,
            device,
            weights_bytes,
            residency,
            stats: Seedvr2StageStats::default(),
        }
    }

    /// Effective peak resident weight bytes used by route/chunk planners.
    pub fn weights_bytes(&self) -> usize {
        self.weights_bytes
    }

    /// Active residency configuration.
    pub fn residency(&self) -> &Seedvr2ResidencyConfig {
        &self.residency
    }

    /// Snapshot of VAE/DiT staging and `CandleBlockStack` streaming counters.
    pub fn stats(&self) -> Seedvr2StageStatsSnapshot {
        self.stats.snapshot()
    }

    fn sync_after_drop(&self) {
        let _ = CandleExecPolicy::new(self.device.clone()).synchronize();
    }

    fn with_vae<R>(
        &self,
        cancel: Option<&CancelFlag>,
        f: impl FnOnce(&Seedvr2Vae) -> CResult<R>,
    ) -> CResult<R> {
        check_canceled(cancel)?;
        let vae =
            match &self.source {
                StagedComponentSource::CheckpointDir { vae_path, .. } => {
                    let vae_w = SourceWeights::open(vae_path, &self.device, self.dtype, |k| {
                        vec![k.to_owned()]
                    })?;
                    Seedvr2Vae::from_weights(&vae_w)?
                }
                StagedComponentSource::Factories { load_vae, .. } => load_vae()?,
            };
        let guard = self.stats.enter_component(true);
        let result = f(&vae);
        drop(vae);
        drop(guard);
        self.sync_after_drop();
        result
    }

    fn with_dit<R>(
        &self,
        cancel: Option<&CancelFlag>,
        f: impl FnOnce(&Seedvr2Transformer) -> CResult<R>,
    ) -> CResult<R> {
        check_canceled(cancel)?;
        let dit = match &self.source {
            StagedComponentSource::CheckpointDir {
                dit_path,
                cfg,
                quant,
                ..
            } => match self.residency.dit_block_window {
                Some(window) => Seedvr2Transformer::load_streamed_from_file(
                    dit_path,
                    cfg,
                    self.dtype,
                    &self.device,
                    *quant,
                    window,
                )?,
                None => {
                    let dit_w = SourceWeights::open(
                        dit_path,
                        &self.device,
                        self.dtype,
                        convert::dit_targets,
                    )?;
                    let mut tr = Seedvr2Transformer::from_weights(&dit_w, cfg)?;
                    if let Some(q) = *quant {
                        tr.quantize(q)?;
                    }
                    tr
                }
            },
            StagedComponentSource::Factories { load_dit, .. } => load_dit()?,
        };
        let guard = self.stats.enter_component(false);
        let result = f(&dit);
        drop(dit);
        drop(guard);
        self.sync_after_drop();
        result
    }

    fn dit_forward_recorded(
        &self,
        dit: &Seedvr2Transformer,
        noise: &Tensor,
        condition: &Tensor,
        cancel: Option<&CancelFlag>,
    ) -> CResult<Tensor> {
        let fallback_cancel = CancelFlag::default();
        let cancel_flag = cancel.unwrap_or(&fallback_cancel);
        let model_input = Tensor::cat(&[noise, condition], 1)?;
        let (out, diag) =
            dit.forward_with_cancel(&model_input, &self.neg_embed, TIMESTEP, cancel_flag)?;
        self.stats.record_dit_diag(&diag);
        Ok(out)
    }

    /// Staged 1-frame model path (no color correction): encode (VAE only) → drop VAE →
    /// 1-step Euler denoise (DiT only, streamed if configured) → drop DiT → decode (VAE only) → drop VAE.
    pub fn run_model(
        &self,
        processed: &Tensor,
        noise: &Tensor,
        true_h: usize,
        true_w: usize,
    ) -> CResult<Tensor> {
        let cond = self.with_vae(None, |vae| {
            let latent = vae.encode(processed)?;
            Ok(Seedvr2Pipeline::condition(&latent)?)
        })?;
        let latents = self.with_dit(None, |dit| {
            let dit_out = self.dit_forward_recorded(dit, noise, &cond, None)?;
            Ok((noise - &dit_out)?)
        })?;
        self.with_vae(None, |vae| {
            let decoded = decode_crop_5d_with_tiling(
                vae,
                &latents,
                true_h,
                true_w,
                self.residency.vae_tiling.as_ref(),
                None,
                Some(&self.stats),
            )?;
            Ok(decoded.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?)
        })
    }

    /// Staged multi-frame 5-D model path (no color correction): encode → drop VAE → denoise →
    /// drop DiT → decode (with optional bounded `vae_tiling`) → drop VAE.
    pub fn run_model_5d(
        &self,
        processed: &Tensor,
        noise: &Tensor,
        true_h: usize,
        true_w: usize,
    ) -> CResult<Tensor> {
        let cond = self.with_vae(None, |vae| {
            let latent = vae.encode(processed)?;
            Ok(Seedvr2Pipeline::condition(&latent)?)
        })?;
        let latents = self.with_dit(None, |dit| {
            let dit_out = self.dit_forward_recorded(dit, noise, &cond, None)?;
            Ok((noise - &dit_out)?)
        })?;
        self.with_vae(None, |vae| {
            decode_crop_5d_with_tiling(
                vae,
                &latents,
                true_h,
                true_w,
                self.residency.vae_tiling.as_ref(),
                None,
                Some(&self.stats),
            )
        })
    }

    /// Staged spatial-tiled pass over a preprocessed `(1,3,T,H,W)` frame or temporal chunk:
    /// Phase 1 loads VAE once to encode all tiles, Phase 2 loads DiT once (streamed!) to denoise
    /// all tiles via [`Seedvr2Driver`], Phase 3 loads VAE once to decode + feather-blend all tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn run_clip_tiled_with_plan(
        &self,
        processed: &Tensor,
        seed: u64,
        tile: i32,
        overlap: i32,
        plan: &[video::SpatialTile],
        cancel: Option<&CancelFlag>,
        mut on_step: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Tensor> {
        if plan.is_empty() {
            return Err(CandleError::Msg(
                "seedvr2 tiled upscale: spatial tile plan has no tiles".into(),
            ));
        }
        let (_b, _c, _t, height, width) = processed.dims5()?;
        candle_gen::execution::policy(
            "seedvr2_spatial_tiles",
            serde_json::json!({
                "tile": tile, "overlap": overlap, "height": height, "width": width,
                "staged": true, "dit_block_window": self.residency.dit_block_window,
                "plan": format!("{plan:?}")
            }),
        );
        let n_tiles = plan.len();

        // Phase 1: VAE encode all spatial tiles, then release VAE.
        let encoded_tiles: Vec<(video::SpatialTile, usize, usize, Tensor, Tensor)> = self
            .with_vae(cancel, |vae| {
                let mut out = Vec::with_capacity(n_tiles);
                for &t in plan {
                    check_canceled(cancel)?;
                    let (th, tw) = ((t.y1 - t.y0) as usize, (t.x1 - t.x0) as usize);
                    let (y0, x0) = (t.y0 as usize, t.x0 as usize);
                    let tile_clip = processed.narrow(3, y0, th)?.narrow(4, x0, tw)?;
                    let latent = vae.encode(&tile_clip)?;
                    let (_b, _c, lt, lh, lw) = latent.dims5()?;
                    let noise =
                        seeded_normal5(seed, (1, 16, lt, lh, lw), self.dtype, &self.device)?;
                    let cond = Seedvr2Pipeline::condition(&latent)?;
                    out.push((t, th, tw, noise, cond));
                }
                Ok(out)
            })?;

        // Phase 2: 1-step Euler DiT denoise over all tiles via Seedvr2Driver, then release DiT.
        let denoised_tiles: RefCell<Vec<Tensor>> = RefCell::new(Vec::with_capacity(n_tiles));
        self.with_dit(cancel, |dit| {
            let mut on_progress = |p: Progress| {
                if let (Some(cb), Progress::Step { current, total }) = (on_step.as_deref_mut(), p) {
                    cb(current as usize, total as usize);
                }
            };
            let mut post_step =
                |_info: &DriverStepInfo, latents: Tensor| -> gen_core::Result<Tensor> {
                    denoised_tiles.borrow_mut().push(latents.clone());
                    Ok(latents)
                };
            Seedvr2Pipeline::run_driver_units(
                n_tiles,
                width,
                height,
                seed,
                &self.device,
                cancel,
                |tile_idx, _cur| Ok(encoded_tiles[tile_idx].3.clone()),
                |tile_idx, noise| {
                    self.dit_forward_recorded(dit, noise, &encoded_tiles[tile_idx].4, cancel)
                },
                &mut post_step,
                &mut on_progress,
            )
        })?;
        let denoised = denoised_tiles.into_inner();
        let tile_geoms: Vec<(video::SpatialTile, usize, usize)> = encoded_tiles
            .into_iter()
            .map(|(t, th, tw, _, _)| (t, th, tw))
            .collect();

        // Phase 3: VAE decode + feather-blend all tiles, then release VAE.
        self.with_vae(cancel, |vae| {
            let mut acc: Option<Tensor> = None;
            let mut wsum: Option<Tensor> = None;
            for ((t, th, tw), latents) in tile_geoms.into_iter().zip(denoised) {
                check_canceled(cancel)?;
                let decoded = decode_crop_5d_with_tiling(
                    vae,
                    &latents,
                    th,
                    tw,
                    self.residency.vae_tiling.as_ref(),
                    cancel,
                    Some(&self.stats),
                )?;
                drop(latents);
                accumulate_spatial_tile(
                    &decoded,
                    t,
                    height,
                    width,
                    overlap,
                    self.dtype,
                    &self.device,
                    &mut acc,
                    &mut wsum,
                )?;
            }
            finalize_tiled_accumulators(acc, wsum)
        })
    }

    /// Execute a compiled [`Seedvr2Route`] still upscale with staged VAE/DiT residency.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_still_for_route(
        &self,
        image: &Image,
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
        route: &Seedvr2Route,
        cancel: Option<&CancelFlag>,
        mut on_step: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Image> {
        candle_gen::execution::policy(
            "seedvr2_residency_policy",
            serde_json::json!({
                "stage_residency": self.residency.stage_residency,
                "dit_block_window": self.residency.dit_block_window,
                "vae_tiling": self.residency.vae_tiling.is_some(),
            }),
        );
        match route {
            Seedvr2Route::StillSinglePass => {
                check_canceled(cancel)?;
                let processed =
                    preprocess_image(image, width, height, softness, self.dtype, &self.device)?;
                let (noise, cond) = self.with_vae(cancel, |vae| {
                    let latent = vae.encode(&processed)?;
                    let (_b, _c, lt, lh, lw) = latent.dims5()?;
                    let noise =
                        seeded_normal5(seed, (1, 16, lt, lh, lw), self.dtype, &self.device)?;
                    let cond = Seedvr2Pipeline::condition(&latent)?;
                    Ok((noise, cond))
                })?;
                let latents: RefCell<Option<Tensor>> = RefCell::new(None);
                self.with_dit(cancel, |dit| {
                    let mut on_progress = |p: Progress| {
                        if let (Some(cb), Progress::Step { current, total }) =
                            (on_step.as_deref_mut(), p)
                        {
                            cb(current as usize, total as usize);
                        }
                    };
                    let mut post_step =
                        |_info: &DriverStepInfo, denoised: Tensor| -> gen_core::Result<Tensor> {
                            *latents.borrow_mut() = Some(denoised.clone());
                            Ok(denoised)
                        };
                    Seedvr2Pipeline::run_driver_units(
                        1,
                        width,
                        height,
                        seed,
                        &self.device,
                        cancel,
                        |_unit, _cur| Ok(noise.clone()),
                        |_unit, cur_noise| self.dit_forward_recorded(dit, cur_noise, &cond, cancel),
                        &mut post_step,
                        &mut on_progress,
                    )
                })?;
                let denoised = latents.into_inner().ok_or_else(|| {
                    CandleError::Msg("seedvr2 staged single-pass: produced no latent".into())
                })?;
                let decoded = self.with_vae(cancel, |vae| {
                    let d5 = decode_crop_5d_with_tiling(
                        vae,
                        &denoised,
                        height,
                        width,
                        self.residency.vae_tiling.as_ref(),
                        cancel,
                        Some(&self.stats),
                    )?;
                    Ok(d5.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?)
                })?;
                let corrected = color::apply_color_correction(
                    &decoded.to_dtype(DType::F32)?,
                    &processed.to_dtype(DType::F32)?,
                    LUMINANCE_WEIGHT,
                )?;
                Ok(decoded_to_image(&corrected)?)
            }
            Seedvr2Route::StillSpatialTiled {
                tile_edge_px,
                overlap_px,
                tiles,
            } => {
                check_canceled(cancel)?;
                let processed =
                    preprocess_image(image, width, height, softness, self.dtype, &self.device)?
                        .unsqueeze(2)?;
                let decoded = self.run_clip_tiled_with_plan(
                    &processed,
                    seed,
                    *tile_edge_px,
                    *overlap_px,
                    tiles,
                    cancel,
                    on_step,
                )?;
                frames_from_decoded_with_cancel(&decoded, &processed, 1, cancel)?
                    .into_iter()
                    .next()
                    .ok_or_else(|| {
                        CandleError::Msg("seedvr2 staged tiled upscale: produced no frame".into())
                    })
            }
            _ => Err(CandleError::Msg(
                "seedvr2 staged: expected a still route for image generation".into(),
            )),
        }
    }

    /// Execute a compiled [`Seedvr2Route`] video upscale with staged VAE/DiT residency and
    /// optional 1-block DiT streaming + bounded VAE decode tiling.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_video_for_route(
        &self,
        frames: &[Image],
        width: usize,
        height: usize,
        seed: u64,
        softness: f32,
        route: &Seedvr2Route,
        cancel: Option<&CancelFlag>,
        mut progress: Option<&mut dyn FnMut(usize, usize)>,
    ) -> CResult<Vec<Image>> {
        candle_gen::execution::policy(
            "seedvr2_residency_policy",
            serde_json::json!({
                "stage_residency": self.residency.stage_residency,
                "dit_block_window": self.residency.dit_block_window,
                "vae_tiling": self.residency.vae_tiling.is_some(),
            }),
        );
        let n = frames.len() as i32;
        if n == 0 {
            return Ok(Vec::new());
        }
        match route {
            Seedvr2Route::VideoTemporalChunked {
                chunk_frames,
                overlap_frames,
                chunks,
            } => {
                if chunks.is_empty() {
                    return Ok(Vec::new());
                }
                candle_gen::execution::policy(
                    "seedvr2_temporal_chunks",
                    serde_json::json!({
                        "chunk": chunk_frames, "overlap": overlap_frames, "staged": true,
                        "units": chunks.iter().map(|c| (c.start, c.len)).collect::<Vec<_>>()
                    }),
                );
                let total = chunks.len();
                let mut out: Vec<Image> = Vec::with_capacity(n as usize);
                // Complete each temporal chunk's staged Encode -> Denoise -> Decode lifecycle
                // before advancing so inter-phase device tensors remain bounded to O(1 chunk).
                run_staged_video_units(
                    chunks,
                    |_idx, &c| {
                        let (noise, cond) = self.with_vae(cancel, |vae| {
                            check_canceled(cancel)?;
                            let clip = preprocess_video_chunk(
                                frames,
                                c.start,
                                c.len,
                                width,
                                height,
                                softness,
                                self.dtype,
                                &self.device,
                            )?;
                            let latent = vae.encode(&clip)?;
                            let (_b, _c, lt, lh, lw) = latent.dims5()?;
                            let noise = seeded_normal5(
                                seed,
                                (1, 16, lt, lh, lw),
                                self.dtype,
                                &self.device,
                            )?;
                            let cond = Seedvr2Pipeline::condition(&latent)?;
                            Ok((noise, cond))
                        })?;
                        let bytes = tensor_bytes(&noise) + tensor_bytes(&cond);
                        Ok(self.stats.track_device_intermediate((noise, cond), bytes))
                    },
                    |idx, _c, encoded| {
                        let denoised_cell: RefCell<Option<Tensor>> = RefCell::new(None);
                        self.with_dit(cancel, |dit| {
                            let mut on_progress = |p: Progress| {
                                if let (Some(cb), Progress::Step { .. }) =
                                    (progress.as_deref_mut(), p)
                                {
                                    cb(idx + 1, total);
                                }
                            };
                            let mut post_step =
                                |_info: &DriverStepInfo,
                                 latents: Tensor|
                                 -> gen_core::Result<Tensor> {
                                    *denoised_cell.borrow_mut() = Some(latents.clone());
                                    Ok(latents)
                                };
                            Seedvr2Pipeline::run_driver_units(
                                1,
                                width,
                                height,
                                seed,
                                &self.device,
                                cancel,
                                |_unit, _cur| Ok(encoded.0.clone()),
                                |_unit, noise| {
                                    self.dit_forward_recorded(dit, noise, &encoded.1, cancel)
                                },
                                &mut post_step,
                                &mut on_progress,
                            )
                        })?;
                        let denoised = denoised_cell.into_inner().ok_or_else(|| {
                            CandleError::Msg("seedvr2 staged chunk: produced no latent".into())
                        })?;
                        let bytes = tensor_bytes(&denoised);
                        let tracked = self.stats.track_device_intermediate(denoised, bytes);
                        drop(encoded);
                        Ok(tracked)
                    },
                    |_idx, &c, denoised| {
                        self.with_vae(cancel, |vae| {
                            check_canceled(cancel)?;
                            let decoded = decode_crop_5d_with_tiling(
                                vae,
                                &denoised,
                                height,
                                width,
                                self.residency.vae_tiling.as_ref(),
                                cancel,
                                Some(&self.stats),
                            )?;
                            let real_count = video::real_frame_count(c.start, c.len, n) as usize;
                            let style = preprocess_video_chunk(
                                frames,
                                c.start,
                                real_count as i32,
                                width,
                                height,
                                softness,
                                self.dtype,
                                &self.device,
                            )?;
                            let chunk_imgs = frames_from_decoded_with_cancel(
                                &decoded, &style, real_count, cancel,
                            )?;
                            video::assemble_overlap_chunk(
                                &mut out,
                                c.start,
                                chunk_imgs,
                                n,
                                *overlap_frames,
                            );
                            Ok(())
                        })?;
                        drop(denoised);
                        Ok(())
                    },
                )?;
                Ok(out)
            }
            Seedvr2Route::VideoPerFrame { .. } => {
                let total = frames.len();
                let mut out = Vec::with_capacity(total);
                // Complete each frame's staged Encode -> Denoise -> Decode lifecycle before
                // advancing so device intermediates remain bounded to O(1 frame).
                run_staged_video_units(
                    frames,
                    |_idx, frame| {
                        let (noise, cond) = self.with_vae(cancel, |vae| {
                            check_canceled(cancel)?;
                            let processed = preprocess_image(
                                frame,
                                width,
                                height,
                                softness,
                                self.dtype,
                                &self.device,
                            )?;
                            let latent = vae.encode(&processed)?;
                            let (_b, _c, lt, lh, lw) = latent.dims5()?;
                            let noise = seeded_normal5(
                                seed,
                                (1, 16, lt, lh, lw),
                                self.dtype,
                                &self.device,
                            )?;
                            let cond = Seedvr2Pipeline::condition(&latent)?;
                            Ok((noise, cond))
                        })?;
                        let bytes = tensor_bytes(&noise) + tensor_bytes(&cond);
                        Ok(self.stats.track_device_intermediate((noise, cond), bytes))
                    },
                    |idx, _frame, encoded| {
                        let denoised_cell: RefCell<Option<Tensor>> = RefCell::new(None);
                        self.with_dit(cancel, |dit| {
                            let mut on_progress = |p: Progress| {
                                if let (Some(cb), Progress::Step { .. }) =
                                    (progress.as_deref_mut(), p)
                                {
                                    cb(idx + 1, total);
                                }
                            };
                            let mut post_step =
                                |_info: &DriverStepInfo,
                                 latents: Tensor|
                                 -> gen_core::Result<Tensor> {
                                    *denoised_cell.borrow_mut() = Some(latents.clone());
                                    Ok(latents)
                                };
                            Seedvr2Pipeline::run_driver_units(
                                1,
                                width,
                                height,
                                seed,
                                &self.device,
                                cancel,
                                |_unit, _cur| Ok(encoded.0.clone()),
                                |_unit, noise| {
                                    self.dit_forward_recorded(dit, noise, &encoded.1, cancel)
                                },
                                &mut post_step,
                                &mut on_progress,
                            )
                        })?;
                        let denoised = denoised_cell.into_inner().ok_or_else(|| {
                            CandleError::Msg("seedvr2 staged frame: produced no latent".into())
                        })?;
                        let bytes = tensor_bytes(&denoised);
                        let tracked = self.stats.track_device_intermediate(denoised, bytes);
                        drop(encoded);
                        Ok(tracked)
                    },
                    |_idx, frame, denoised| {
                        let img = self.with_vae(cancel, |vae| {
                            check_canceled(cancel)?;
                            let processed = preprocess_image(
                                frame,
                                width,
                                height,
                                softness,
                                self.dtype,
                                &self.device,
                            )?;
                            let decoded = decode_crop_5d_with_tiling(
                                vae,
                                &denoised,
                                height,
                                width,
                                self.residency.vae_tiling.as_ref(),
                                cancel,
                                Some(&self.stats),
                            )?
                            .narrow(2, 0, 1)?
                            .squeeze(2)?
                            .contiguous()?;
                            let corrected = color::apply_color_correction(
                                &decoded.to_dtype(DType::F32)?,
                                &processed.to_dtype(DType::F32)?,
                                LUMINANCE_WEIGHT,
                            )?;
                            Ok(decoded_to_image(&corrected)?)
                        })?;
                        drop(denoised);
                        out.push(img);
                        Ok(())
                    },
                )?;
                Ok(out)
            }
            Seedvr2Route::VideoSpatialTiled {
                tile_edge_px,
                overlap_px,
                tiles_per_frame,
                ..
            } => {
                let total = frames.len();
                let mut out = Vec::with_capacity(total);
                for (i, f) in frames.iter().enumerate() {
                    check_canceled(cancel)?;
                    let processed =
                        preprocess_image(f, width, height, softness, self.dtype, &self.device)?
                            .unsqueeze(2)?;
                    let decoded = self.run_clip_tiled_with_plan(
                        &processed,
                        seed,
                        *tile_edge_px,
                        *overlap_px,
                        tiles_per_frame,
                        cancel,
                        None,
                    )?;
                    let imgs = frames_from_decoded_with_cancel(&decoded, &processed, 1, cancel)?;
                    out.push(imgs.into_iter().next().ok_or_else(|| {
                        CandleError::Msg("seedvr2 staged tiled upscale: produced no frame".into())
                    })?);
                    if let Some(cb) = progress.as_deref_mut() {
                        cb(i + 1, total);
                    }
                    check_canceled(cancel)?;
                }
                Ok(out)
            }
            _ => Err(CandleError::Msg(
                "seedvr2 staged: expected a video route for video clip generation".into(),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_canceled_surfaces_typed_canceled_only_on_trip() {
        assert!(check_canceled(None).is_ok(), "no flag → no-op");
        let flag = CancelFlag::new();
        assert!(check_canceled(Some(&flag)).is_ok(), "untripped → no-op");
        flag.cancel();
        assert!(
            matches!(check_canceled(Some(&flag)), Err(CandleError::Canceled)),
            "tripped → typed Canceled"
        );
    }

    #[test]
    fn frames_from_decoded_honors_cancel_and_decodes_when_untripped() {
        let decoded = Tensor::zeros((1, 3, 2, 4, 4), DType::F32, &Device::Cpu).unwrap();
        let style = Tensor::zeros((1, 3, 1, 4, 4), DType::F32, &Device::Cpu).unwrap();
        let flag = CancelFlag::new();
        let frames = frames_from_decoded_with_cancel(&decoded, &style, 2, Some(&flag)).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!((frames[0].width, frames[0].height), (4, 4));

        flag.cancel();
        let canceled = frames_from_decoded_with_cancel(&decoded, &style, 2, Some(&flag));
        assert!(
            matches!(canceled, Err(CandleError::Canceled)),
            "tripped cancel flag must abort frames_from_decoded before decoding"
        );
    }

    #[test]
    fn finalize_tiled_accumulators_errors_cleanly_when_empty() {
        let missing_acc = finalize_tiled_accumulators(None, None);
        assert!(
            matches!(missing_acc, Err(CandleError::Msg(_))),
            "empty tile accumulator must return Err(CandleError::Msg), not panic"
        );
        let one = Tensor::ones((1, 3, 1, 2, 2), DType::F32, &Device::Cpu).unwrap();
        let missing_wsum = finalize_tiled_accumulators(Some(one.clone()), None);
        assert!(
            matches!(missing_wsum, Err(CandleError::Msg(_))),
            "missing tile weights must return Err(CandleError::Msg), not panic"
        );
        let two = (&one * 2.0).unwrap();
        let four = (&one * 4.0).unwrap();
        let normalized = finalize_tiled_accumulators(Some(four), Some(two))
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(normalized.iter().all(|&v| (v - 2.0).abs() < 1e-6));
    }

    #[test]
    fn chunk_plan_for_video_spatial_tiled_preserves_budget_route_when_under_vae_cap() {
        let tiled = Seedvr2Route::VideoSpatialTiled {
            frame_count: 4,
            tile_edge_px: 512,
            overlap_px: 64,
            tiles_per_frame: vec![],
        };
        let huge_weights = 500 * 1024 * 1024 * 1024usize;
        let under_cap = chunk_plan_for_video_route(&tiled, huge_weights, 1024, 1024, 8.0);
        assert!(
            matches!(under_cap, Some(ChunkPlan::OverBudget { .. })),
            "memory-fallback tiled route within VAE cap must keep its ChunkPlan for policy observability"
        );
        let over_cap = chunk_plan_for_video_route(&tiled, huge_weights, 2048, 2048, 8.0);
        assert!(
            over_cap.is_none(),
            "VAE-cap tiled route has no chunk plan fallback"
        );
    }

    /// sc-12465 / F-013: verify the [`Seedvr2Driver`] spatial-tile unit loop checks cancellation at
    /// every tile boundary (no tiles run after cancel is tripped, pre-cancel runs 0 tiles, untripped
    /// runs all 9 tiles of a 4096² plan).
    #[test]
    fn spatial_tile_loop_cancels_between_tiles() {
        let plan = video::plan_spatial_tiles(
            4096,
            4096,
            video::VAE_SAFE_DECODE_EDGE_PX,
            video::SPATIAL_OVERLAP,
        );
        assert_eq!(plan.len(), 9, "4096² @ tile 1536 must be a 3×3 plan");
        let n_tiles = plan.len();

        let flag = CancelFlag::new();
        let tiles_done = std::cell::Cell::new(0usize);
        let driver = Seedvr2Driver::for_units(n_tiles, |_tile, x: &Tensor| {
            tiles_done.set(tiles_done.get() + 1);
            Ok((x * 0.0)?)
        });
        let mut st = DriverRunState::new();
        let mut on_p = |_| {};
        let mut hooks = StepHooks::new(&mut on_p);
        let init = Tensor::zeros((1,), DType::F32, &Device::Cpu).unwrap();
        let result = run_candle_driver_slices(
            &driver,
            [SliceSpec::full(n_tiles)],
            BoundaryState::XSigma(init),
            n_tiles,
            0,
            &flag,
            None,
            &mut st,
            &mut hooks,
            |_, out, _| Ok(out),
        );
        assert!(result.is_ok(), "untripped flag must not abort the loop");
        assert_eq!(tiles_done.get(), n_tiles);

        for trip_after in [0usize, 1, 3] {
            let flag = CancelFlag::new();
            if trip_after == 0 {
                flag.cancel();
            }
            let tiles_done = std::cell::Cell::new(0usize);
            let driver = Seedvr2Driver::for_units(n_tiles, |_tile, x: &Tensor| {
                tiles_done.set(tiles_done.get() + 1);
                if tiles_done.get() == trip_after {
                    flag.cancel();
                }
                Ok((x * 0.0)?)
            });
            let mut st = DriverRunState::new();
            let mut on_p = |_| {};
            let mut hooks = StepHooks::new(&mut on_p);
            let init = Tensor::zeros((1,), DType::F32, &Device::Cpu).unwrap();
            let result = run_candle_driver_slices(
                &driver,
                [SliceSpec::full(n_tiles)],
                BoundaryState::XSigma(init),
                n_tiles,
                0,
                &flag,
                None,
                &mut st,
                &mut hooks,
                |_, out, _| Ok(out),
            );
            assert!(
                matches!(result, Err(CandleError::Canceled)),
                "tripped flag must surface the typed Canceled (trip_after={trip_after})"
            );
            assert_eq!(
                tiles_done.get(),
                trip_after,
                "no tile may run after the flag trips (trip_after={trip_after})"
            );
        }
    }

    /// The per-unit progress contract (sc-11227): the loops report `(done, total)` with `done`
    /// running 1..=total (monotonic, 1-based, ending exactly at `total`) — real per-chunk/per-frame
    /// progress, NOT the old fixed `Step { current: 1, total: 1 }` placeholder that jumped to "done".
    /// This asserts the callback-driving arithmetic the three loops share (`cb(i + 1, total)`).
    #[test]
    fn progress_callback_reports_monotonic_one_based_units() {
        for total in [1usize, 4, 20] {
            let mut seen: Vec<(usize, usize)> = Vec::new();
            // Mirror the loops' `if let Some(cb) = progress.as_deref_mut() { cb(i + 1, total) }`.
            let mut cb = |done: usize, tot: usize| seen.push((done, tot));
            let mut progress: Option<&mut dyn FnMut(usize, usize)> = Some(&mut cb);
            for i in 0..total {
                if let Some(cb) = progress.as_deref_mut() {
                    cb(i + 1, total);
                }
            }
            assert_eq!(seen.len(), total, "one progress event per completed unit");
            assert_eq!(seen.first().copied(), Some((1, total)), "1-based start");
            assert_eq!(seen.last().copied(), Some((total, total)), "ends at total");
            assert!(
                seen.windows(2).all(|w| w[1].0 > w[0].0),
                "strictly increasing (monotonic real progress, not a fixed placeholder): {seen:?}"
            );
        }
    }
}

#[cfg(test)]
mod execution_identity_tests {
    use super::*;

    fn report(
        plan: ChunkPlan,
        requested: Option<i32>,
    ) -> candle_gen::gen_core::generator::ExecutionIdentity {
        let attempt = candle_gen::execution::Attempt::begin();
        let _selected = resolve_chunk_plan(plan, requested);
        let _noise = seeded_normal5(5, (1, 1, 1, 1, 1), DType::F32, &Device::Cpu).unwrap();
        candle_gen::execution::schedule_f64(
            "seedvr2_one_step_euler_v1",
            &[TIMESTEP, 0.0],
            "noise_minus_dit_output",
        );
        let output = candle_gen::gen_core::GenerationOutput::Video {
            frames: vec![Image {
                width: 1,
                height: 1,
                pixels: vec![0; 3],
            }],
            fps: 24,
            audio: None,
        };
        attempt.finish_image(&crate::descriptor(), &output)
    }

    #[test]
    fn report_binds_effective_budget_fallback_and_clamped_chunk() {
        let safe = report(ChunkPlan::Chunked(8), None);
        assert!(safe.resolved().is_some());
        assert_eq!(safe, report(ChunkPlan::Chunked(8), Some(128)));
        assert_ne!(safe, report(ChunkPlan::Chunked(16), None));
        let per_frame = report(ChunkPlan::PerFrame, Some(128));
        assert_ne!(safe, per_frame);
        assert_eq!(per_frame, report(ChunkPlan::PerFrame, None));
        assert_ne!(
            per_frame,
            report(
                ChunkPlan::OverBudget {
                    needed_gib: 20.0,
                    safe_gib: 2.0
                },
                Some(128)
            )
        );
    }

    #[test]
    fn repeated_tile_streams_keep_the_active_still_output_index() {
        let attempt = candle_gen::execution::Attempt::begin();
        for output in 0..2 {
            candle_gen::execution::draw("image_initial_noise", 9 + output as u64, output);
            for _tile in 0..2 {
                let _noise =
                    seeded_normal5(9 + output as u64, (1, 1, 1, 1, 1), DType::F32, &Device::Cpu)
                        .unwrap();
            }
        }
        candle_gen::execution::schedule_f64(
            "seedvr2_one_step_euler_v1",
            &[TIMESTEP, 0.0],
            "noise_minus_dit_output",
        );
        let output = candle_gen::gen_core::GenerationOutput::Images(vec![
            Image {
                width: 1,
                height: 1,
                pixels: vec![0; 3],
            },
            Image {
                width: 1,
                height: 1,
                pixels: vec![0; 3],
            },
        ]);
        let identity = attempt.finish_image(&crate::descriptor(), &output);
        let resolved = identity.resolved().unwrap();
        resolved
            .validate(crate::descriptor().id, "candle", 2)
            .unwrap();
        let candle_gen::gen_core::generator::ExecutionRandomness::Draws { draws, .. } =
            &resolved.randomness
        else {
            panic!("draws")
        };
        assert_eq!(
            draws.iter().map(|d| d.output_index).collect::<Vec<_>>(),
            [0, 0, 0, 1, 1, 1]
        );
        assert_eq!(
            draws.iter().map(|d| d.seed.unwrap()).collect::<Vec<_>>(),
            [9, 9, 9, 10, 10, 10]
        );
    }
}

#[cfg(test)]
mod driver_conformance_tests {
    use super::*;
    use candle_gen::driver::conformance::{verify_driver_conformance, ConformanceCase};

    fn make_constant(val: f32) -> Tensor {
        Tensor::from_vec(vec![val; 16 * 2 * 2], (1, 16, 1, 2, 2), &Device::Cpu).unwrap()
    }

    #[test]
    fn seedvr2_driver_passes_tier0_conformance_without_weights() {
        let report = verify_driver_conformance(ConformanceCase {
            total_steps: 4,
            split_at: 2,
            seed: 7,
            base_geometry: (512, 512),
            alt_geometry: (1024, 1024),
            make_driver: || {
                Box::new(Seedvr2Driver::for_units(4, |_step, noise: &Tensor| {
                    Ok((noise * 0.25)?)
                }))
            },
            make_initial: || make_constant(1.0),
            latents_equal: |a, b| {
                let va = a.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                let vb = b.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                va.len() == vb.len() && va.iter().zip(vb).all(|(x, y)| x.to_bits() == y.to_bits())
            },
        })
        .expect("Candle Seedvr2Driver passes Tier 0 conformance");
        assert_eq!(report.driver_id, "candle_seedvr2");
        assert_eq!(report.total_steps, 4);
        assert!(report.verified_cancellation);
    }

    #[test]
    fn seedvr2_driver_computes_one_step_euler_restoration_and_unit_cancellation() {
        let driver = Seedvr2Driver::for_units(1, |_unit, _noise: &Tensor| Ok(make_constant(0.375)));
        let cancel = CancelFlag::default();
        let mut st = DriverRunState::new();
        let mut on_progress = |_| {};
        let mut hooks = StepHooks::new(&mut on_progress);
        let out = run_candle_driver_slices(
            &driver,
            [SliceSpec::full(1)],
            BoundaryState::XSigma(make_constant(1.0)),
            1,
            5,
            &cancel,
            None,
            &mut st,
            &mut hooks,
            |_, out, _| Ok(out),
        )
        .unwrap();
        let BoundaryState::XSigma(tensor) = out else {
            panic!("expected XSigma");
        };
        let vals = tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(vals.iter().all(|&v| (v - 0.625).abs() < 1e-6));

        let c1 = CancelFlag::default();
        let c1_hook = c1.clone();
        let mut st1 = DriverRunState::new();
        let mut ticks = 0usize;
        let mut on_p1 = |_: Progress| {
            ticks += 1;
            c1_hook.cancel();
        };
        let mut hooks1 = StepHooks::new(&mut on_p1);
        let canceled = run_candle_driver_slices(
            &driver,
            [SliceSpec::full(1)],
            BoundaryState::XSigma(make_constant(1.0)),
            1,
            5,
            &c1,
            None,
            &mut st1,
            &mut hooks1,
            |_, out, _| Ok(out),
        );
        assert!(matches!(canceled, Err(CandleError::Canceled)));
        assert_eq!(ticks, 1);
    }

    #[test]
    fn residency_config_resolves_load_and_request_and_refuses_invalid_knobs() {
        let base_req = GenerationRequest {
            width: 512,
            height: 512,
            count: 1,
            ..Default::default()
        };
        let resident = Seedvr2ResidencyConfig::from_load_and_request(
            "seedvr2_7b",
            OffloadPolicy::Resident,
            LoadShape::EagerMaterialization,
            &base_req,
        )
        .unwrap();
        assert_eq!(resident, Seedvr2ResidencyConfig::resident());
        assert!(!resident.uses_staged_or_streamed());

        let staged_streamed = Seedvr2ResidencyConfig::from_load_and_request(
            "seedvr2_7b",
            OffloadPolicy::Sequential,
            LoadShape::DeferredMaterialization,
            &base_req,
        )
        .unwrap();
        assert_eq!(staged_streamed, Seedvr2ResidencyConfig::staged_streamed());
        assert!(staged_streamed.uses_staged_or_streamed());

        let req_tiled = GenerationRequest {
            memory: Some(gen_core::GenerationMemory {
                stage_residency: true,
                stream_transformer_blocks: true,
                transformer_window_size: Some(1),
                tile_vae_decode: true,
                decode_tile_edge: Some(512),
                decode_overlap: Some(64),
                ..Default::default()
            }),
            ..base_req.clone()
        };
        let resolved = Seedvr2ResidencyConfig::from_load_and_request(
            "seedvr2_7b",
            OffloadPolicy::Resident,
            LoadShape::EagerMaterialization,
            &req_tiled,
        )
        .unwrap();
        assert!(resolved.stage_residency);
        assert_eq!(resolved.dit_block_window, Some(1));
        assert!(resolved.vae_tiling.is_some());

        let bad_window = GenerationRequest {
            memory: Some(gen_core::GenerationMemory {
                stream_transformer_blocks: true,
                transformer_window_size: Some(0),
                ..Default::default()
            }),
            ..base_req.clone()
        };
        assert!(Seedvr2ResidencyConfig::from_load_and_request(
            "seedvr2_7b",
            OffloadPolicy::Resident,
            LoadShape::EagerMaterialization,
            &bad_window,
        )
        .is_err());

        let bad_tile = GenerationRequest {
            memory: Some(gen_core::GenerationMemory {
                tile_vae_decode: true,
                decode_tile_edge: Some(128),
                decode_overlap: Some(64),
                ..Default::default()
            }),
            ..base_req
        };
        assert!(Seedvr2ResidencyConfig::from_load_and_request(
            "seedvr2_7b",
            OffloadPolicy::Resident,
            LoadShape::EagerMaterialization,
            &bad_tile,
        )
        .is_err());

        // 7B BF16 effective weights drop from ~15 GiB resident to ~1.1 GiB staged+1-block-streamed.
        let vae_bytes = 500_000_000usize;
        let dit_bytes = 14_500_000_000usize;
        let resident_bytes = resident.effective_weights_bytes(vae_bytes, dit_bytes, 36);
        let opt_bytes = staged_streamed.effective_weights_bytes(vae_bytes, dit_bytes, 36);
        assert_eq!(resident_bytes, vae_bytes + dit_bytes);
        assert!(
            opt_bytes < 1_300_000_000,
            "staged+1-block 7B weights must drop well below full DiT, got {opt_bytes}"
        );
    }

    #[test]
    fn dit_block_stack_layout_is_single_owner_streamable_with_one_block_default() {
        for layers in [32usize, 36] {
            let layout = crate::dit::dit_block_stack_layout(layers);
            assert_eq!(layout.groups.len(), 1);
            assert_eq!(layout.groups[0].count, layers);
            assert_eq!(layout.groups[0].weight_prefix, "blocks.");
            assert!(layout.groups[0].streamable);
            assert_eq!(layout.groups[0].default_window_size, Some(1));
        }
    }

    #[test]
    fn staged_with_vae_and_with_dit_abort_before_loading_when_cancelled() {
        let staged = Seedvr2StagedPipeline::from_factories(
            Arc::new(|| panic!("with_vae must check cancel before loading VAE")),
            Arc::new(|| panic!("with_dit must check cancel before loading DiT")),
            Tensor::zeros((1, 1, 1), DType::F32, &Device::Cpu).unwrap(),
            DType::F32,
            Device::Cpu,
            0,
            Seedvr2ResidencyConfig::staged_streamed(),
        );
        let cancel = CancelFlag::new();
        cancel.cancel();

        let vae_res = staged.with_vae(Some(&cancel), |_| Ok(()));
        assert!(
            matches!(vae_res, Err(CandleError::Canceled)),
            "expected Canceled from with_vae, got {vae_res:?}"
        );
        let dit_res = staged.with_dit(Some(&cancel), |_| Ok(()));
        assert!(
            matches!(dit_res, Err(CandleError::Canceled)),
            "expected Canceled from with_dit, got {dit_res:?}"
        );
        let stats = staged.stats();
        assert_eq!(stats.vae_loads, 0);
        assert_eq!(stats.dit_loads, 0);
    }

    #[test]
    fn staged_video_units_bound_peak_device_intermediates_across_chunks_and_frames() {
        // Weights-free verification that `run_staged_video_units` keeps peak device intermediates
        // O(1 unit) as chunk count (1 vs 3 chunks) and per-frame count (1 vs 4 frames) increase,
        // while preserving bit-for-bit assembled output equivalence and zero leaks on cancel.
        let make_frame = |idx: u8| -> Image {
            let mut pixels = vec![0u8; 4 * 4 * 3];
            for (p, b) in pixels.iter_mut().enumerate() {
                *b = idx.wrapping_mul(37).wrapping_add(p as u8);
            }
            Image {
                pixels,
                width: 4,
                height: 4,
            }
        };
        let encode_chunk_synth = |chunk_start: i32, chunk_len: i32| -> CResult<(Tensor, Tensor)> {
            let lt = ((chunk_len as usize).saturating_sub(1) / 4) + 1;
            let noise_len = 16 * lt * 4 * 4;
            let noise_data: Vec<f32> = (0..noise_len)
                .map(|i| ((i as i32 + chunk_start * 13) % 29) as f32 * 0.05)
                .collect();
            let noise = Tensor::from_vec(noise_data, (1, 16, lt, 4, 4), &Device::Cpu)?;
            let cond = Tensor::full(
                (chunk_start as f32 + 1.0) * 0.1,
                (1, 17, lt, 4, 4),
                &Device::Cpu,
            )?;
            Ok((noise, cond))
        };
        let denoise_synth = |noise: &Tensor, cond: &Tensor| -> CResult<Tensor> {
            let cond_slice = cond.narrow(1, 0, 16)?;
            Ok(noise.sub(&cond_slice)?)
        };
        let render_chunk_imgs = |latents: &Tensor, real_count: usize| -> CResult<Vec<Image>> {
            let mean = latents.mean_all()?.to_scalar::<f32>()?;
            let base = ((mean * 100.0).rem_euclid(200.0)) as u8;
            Ok((0..real_count)
                .map(|t| Image {
                    pixels: vec![base.wrapping_add(t as u8 * 7); 4 * 4 * 3],
                    width: 4,
                    height: 4,
                })
                .collect())
        };

        let run_bounded_chunks =
            |num_frames: i32| -> (Vec<Image>, Seedvr2StageStatsSnapshot, usize) {
                let chunks = video::plan_chunks(num_frames, 8, 2);
                let stats = Seedvr2StageStats::default();
                let mut out: Vec<Image> = Vec::with_capacity(num_frames as usize);
                run_staged_video_units(
                    &chunks,
                    |_idx, &c| {
                        let _vae = stats.enter_component(true);
                        let (noise, cond) = encode_chunk_synth(c.start, c.len)?;
                        let bytes = tensor_bytes(&noise) + tensor_bytes(&cond);
                        Ok(stats.track_device_intermediate((noise, cond), bytes))
                    },
                    |_idx, _c, encoded| {
                        let _dit = stats.enter_component(false);
                        let denoised = denoise_synth(&encoded.0, &encoded.1)?;
                        let bytes = tensor_bytes(&denoised);
                        let tracked = stats.track_device_intermediate(denoised, bytes);
                        drop(encoded);
                        Ok(tracked)
                    },
                    |_idx, &c, denoised| {
                        let _vae = stats.enter_component(true);
                        let real_count =
                            video::real_frame_count(c.start, c.len, num_frames) as usize;
                        let chunk_imgs = render_chunk_imgs(&denoised, real_count)?;
                        video::assemble_overlap_chunk(&mut out, c.start, chunk_imgs, num_frames, 2);
                        drop(denoised);
                        Ok(())
                    },
                )
                .unwrap();
                let live = stats.live_device_intermediate_bytes.load(Ordering::SeqCst);
                (out, stats.snapshot(), live)
            };

        // 1 chunk (8 frames) vs 3 chunks (15 frames, chunk=8, overlap=2 -> 3 chunks).
        assert_eq!(video::plan_chunks(8, 8, 2).len(), 1);
        assert_eq!(video::plan_chunks(15, 8, 2).len(), 3);
        let (_out1, stats1, live1) = run_bounded_chunks(8);
        let (out3, stats3, live3) = run_bounded_chunks(15);

        assert_eq!(live1, 0);
        assert_eq!(live3, 0);
        assert!(stats1.peak_device_intermediate_bytes > 0);
        assert_eq!(
            stats3.peak_device_intermediate_bytes, stats1.peak_device_intermediate_bytes,
            "peak device intermediates for 3 chunks must equal 1 chunk (O(1 chunk) bound)"
        );
        assert_eq!(stats3.max_co_resident_components, 1);
        assert_eq!(stats3.vae_loads, stats3.vae_drops);
        assert_eq!(stats3.dit_loads, stats3.dit_drops);

        // Reference all-at-once 3-phase execution produces bit-for-bit identical assembled frames.
        let ref_chunks = video::plan_chunks(15, 8, 2);
        let ref_encoded: Vec<_> = ref_chunks
            .iter()
            .map(|&c| (c, encode_chunk_synth(c.start, c.len).unwrap()))
            .collect();
        let ref_denoised: Vec<_> = ref_encoded
            .iter()
            .map(|(_, (n, cond))| denoise_synth(n, cond).unwrap())
            .collect();
        let mut ref_out: Vec<Image> = Vec::with_capacity(15);
        for (&c, lat) in ref_chunks.iter().zip(ref_denoised.iter()) {
            let real_count = video::real_frame_count(c.start, c.len, 15) as usize;
            let imgs = render_chunk_imgs(lat, real_count).unwrap();
            video::assemble_overlap_chunk(&mut ref_out, c.start, imgs, 15, 2);
        }
        assert_eq!(out3.len(), ref_out.len());
        for (a, b) in out3.iter().zip(ref_out.iter()) {
            assert_eq!(a.pixels, b.pixels);
        }

        // Per-frame staged path: 1 frame vs 4 frames must have identical O(1 frame) peak.
        let run_bounded_frames = |count: usize| -> (Seedvr2StageStatsSnapshot, usize) {
            let frames: Vec<Image> = (0..count).map(|i| make_frame(i as u8)).collect();
            let stats = Seedvr2StageStats::default();
            run_staged_video_units(
                &frames,
                |idx, _f| {
                    let _vae = stats.enter_component(true);
                    let (noise, cond) = encode_chunk_synth(idx as i32, 1)?;
                    let bytes = tensor_bytes(&noise) + tensor_bytes(&cond);
                    Ok::<_, CandleError>(stats.track_device_intermediate((noise, cond), bytes))
                },
                |_idx, _f, encoded| {
                    let _dit = stats.enter_component(false);
                    let denoised = denoise_synth(&encoded.0, &encoded.1)?;
                    let bytes = tensor_bytes(&denoised);
                    let tracked = stats.track_device_intermediate(denoised, bytes);
                    drop(encoded);
                    Ok::<_, CandleError>(tracked)
                },
                |_idx, _f, denoised| {
                    let _vae = stats.enter_component(true);
                    let _imgs = render_chunk_imgs(&denoised, 1)?;
                    drop(denoised);
                    Ok::<_, CandleError>(())
                },
            )
            .unwrap();
            let live = stats.live_device_intermediate_bytes.load(Ordering::SeqCst);
            (stats.snapshot(), live)
        };
        let (fstats1, flive1) = run_bounded_frames(1);
        let (fstats4, flive4) = run_bounded_frames(4);
        assert_eq!(flive1, 0);
        assert_eq!(flive4, 0);
        assert_eq!(
            fstats4.peak_device_intermediate_bytes, fstats1.peak_device_intermediate_bytes,
            "per-frame peak device intermediates for 4 frames must equal 1 frame"
        );

        // Mid-clip cancellation releases all tracked device intermediates cleanly.
        let cancel_stats = Seedvr2StageStats::default();
        let cancel_chunks = video::plan_chunks(15, 8, 2);
        let cancel_res = run_staged_video_units(
            &cancel_chunks,
            |_idx, &c| {
                let _vae = cancel_stats.enter_component(true);
                let (noise, cond) = encode_chunk_synth(c.start, c.len)?;
                let bytes = tensor_bytes(&noise) + tensor_bytes(&cond);
                Ok::<_, CandleError>(cancel_stats.track_device_intermediate((noise, cond), bytes))
            },
            |idx, _c, encoded| {
                if idx == 1 {
                    return Err(CandleError::Canceled);
                }
                let _dit = cancel_stats.enter_component(false);
                let denoised = denoise_synth(&encoded.0, &encoded.1)?;
                let bytes = tensor_bytes(&denoised);
                let tracked = cancel_stats.track_device_intermediate(denoised, bytes);
                drop(encoded);
                Ok::<_, CandleError>(tracked)
            },
            |_idx, _c, denoised| {
                drop(denoised);
                Ok::<_, CandleError>(())
            },
        );
        assert!(matches!(cancel_res, Err(CandleError::Canceled)));
        assert_eq!(
            cancel_stats
                .live_device_intermediate_bytes
                .load(Ordering::SeqCst),
            0,
            "mid-clip cancellation must drop all tracked intermediates"
        );
    }
}

#[cfg(test)]
mod residency_parity_tests {
    use super::*;
    use crate::config::VaeConfig;
    use crate::weights::Weights;

    fn tiny_vae_cfg() -> VaeConfig {
        VaeConfig {
            in_channels: 3,
            out_channels: 3,
            latent_channels: 16,
            block_out_channels: [4, 4, 4, 4],
            enc_layers_per_block: 1,
            dec_layers_per_block: 1,
            temporal_down_blocks: 2,
            temporal_up_blocks: 2,
            scaling_factor: 0.9152,
            spatial_scale: 8,
            group_norm_groups: 2,
            group_norm_eps: 1e-6,
        }
    }

    fn tiny_dit_cfg() -> DitConfig {
        DitConfig {
            vid_in_channels: 33,
            vid_out_channels: 16,
            vid_dim: 16,
            txt_in_dim: 16,
            heads: 2,
            head_dim: 8,
            expand_ratio: 2,
            num_layers: 3,
            mm_layers: 1,
            patch_t: 1,
            patch_h: 2,
            patch_w: 2,
            rope_dim: 6,
            rope_on_text: true,
            rope_pixel: false,
            swiglu_mlp: true,
            use_output_ada: true,
            last_layer_vid_only: true,
            norm_eps: 1e-5,
            window: (4, 3, 3),
        }
    }

    fn det_tensor(shape: &[usize], seed: f32, scale: f32) -> Tensor {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * 0.173 + seed * 1.31).sin()) * scale)
            .collect();
        Tensor::from_vec(data, shape, &Device::Cpu).unwrap()
    }

    fn insert_conv3d(
        w: &mut Weights,
        prefix: &str,
        out_c: usize,
        in_c: usize,
        k: (usize, usize, usize),
        seed: f32,
    ) {
        w.insert(
            format!("{prefix}.weight"),
            det_tensor(&[out_c, in_c, k.0, k.1, k.2], seed, 0.08),
        );
        w.insert(
            format!("{prefix}.bias"),
            det_tensor(&[out_c], seed + 0.3, 0.02),
        );
    }

    fn insert_resnet(w: &mut Weights, prefix: &str, c_in: usize, c_out: usize, seed: f32) {
        w.insert(
            format!("{prefix}.norm1.weight"),
            Tensor::ones(c_in, DType::F32, &Device::Cpu).unwrap(),
        );
        w.insert(
            format!("{prefix}.norm1.bias"),
            Tensor::zeros(c_in, DType::F32, &Device::Cpu).unwrap(),
        );
        insert_conv3d(w, &format!("{prefix}.conv1"), c_out, c_in, (3, 3, 3), seed);
        w.insert(
            format!("{prefix}.norm2.weight"),
            Tensor::ones(c_out, DType::F32, &Device::Cpu).unwrap(),
        );
        w.insert(
            format!("{prefix}.norm2.bias"),
            Tensor::zeros(c_out, DType::F32, &Device::Cpu).unwrap(),
        );
        insert_conv3d(
            w,
            &format!("{prefix}.conv2"),
            c_out,
            c_out,
            (3, 3, 3),
            seed + 1.0,
        );
        if c_in != c_out {
            insert_conv3d(
                w,
                &format!("{prefix}.conv_shortcut"),
                c_out,
                c_in,
                (1, 1, 1),
                seed + 2.0,
            );
        }
    }

    fn insert_mid_attn(w: &mut Weights, prefix: &str, c: usize, seed: f32) {
        w.insert(
            format!("{prefix}.group_norm.weight"),
            Tensor::ones(c, DType::F32, &Device::Cpu).unwrap(),
        );
        w.insert(
            format!("{prefix}.group_norm.bias"),
            Tensor::zeros(c, DType::F32, &Device::Cpu).unwrap(),
        );
        for (j, leaf) in ["to_q", "to_k", "to_v", "to_out.0"].iter().enumerate() {
            w.insert(
                format!("{prefix}.{leaf}.weight"),
                det_tensor(&[c, c], seed + j as f32, 0.1),
            );
            w.insert(
                format!("{prefix}.{leaf}.bias"),
                det_tensor(&[c], seed + j as f32 + 0.5, 0.02),
            );
        }
    }

    fn synthetic_vae_weights(cfg: &VaeConfig) -> Arc<Weights> {
        let mut w = Weights::empty();
        let c = cfg.block_out_channels[0];
        insert_conv3d(
            &mut w,
            "encoder.conv_in",
            c,
            cfg.in_channels,
            (3, 3, 3),
            1.0,
        );
        for (idx, &temporal) in [false, true, true, false].iter().enumerate() {
            let p = format!("encoder.down_blocks.{idx}");
            for r in 0..cfg.enc_layers_per_block {
                insert_resnet(&mut w, &format!("{p}.resnets.{r}"), c, c, 10.0 + idx as f32);
            }
            if idx < 3 {
                let kt = if temporal { 3 } else { 1 };
                insert_conv3d(
                    &mut w,
                    &format!("{p}.downsamplers.0.conv"),
                    c,
                    c,
                    (kt, 3, 3),
                    20.0 + idx as f32,
                );
            }
        }
        insert_resnet(&mut w, "encoder.mid_block.resnets.0", c, c, 30.0);
        insert_mid_attn(&mut w, "encoder.mid_block.attentions.0", c, 31.0);
        insert_resnet(&mut w, "encoder.mid_block.resnets.1", c, c, 32.0);
        w.insert(
            "encoder.conv_norm_out.weight",
            Tensor::ones(c, DType::F32, &Device::Cpu).unwrap(),
        );
        w.insert(
            "encoder.conv_norm_out.bias",
            Tensor::zeros(c, DType::F32, &Device::Cpu).unwrap(),
        );
        insert_conv3d(
            &mut w,
            "encoder.conv_out",
            cfg.latent_channels * 2,
            c,
            (3, 3, 3),
            35.0,
        );

        insert_conv3d(
            &mut w,
            "decoder.conv_in",
            c,
            cfg.latent_channels,
            (3, 3, 3),
            40.0,
        );
        insert_resnet(&mut w, "decoder.mid_block.resnets.0", c, c, 41.0);
        insert_mid_attn(&mut w, "decoder.mid_block.attentions.0", c, 42.0);
        insert_resnet(&mut w, "decoder.mid_block.resnets.1", c, c, 43.0);
        for (idx, &temporal) in [true, true, false, false].iter().enumerate() {
            let p = format!("decoder.up_blocks.{idx}");
            for r in 0..cfg.dec_layers_per_block {
                insert_resnet(&mut w, &format!("{p}.resnets.{r}"), c, c, 50.0 + idx as f32);
            }
            if idx < 3 {
                let tf = if temporal { 2 } else { 1 };
                insert_conv3d(
                    &mut w,
                    &format!("{p}.upsamplers.0.upscale_conv"),
                    c * 4 * tf,
                    c,
                    (1, 1, 1),
                    60.0 + idx as f32,
                );
                insert_conv3d(
                    &mut w,
                    &format!("{p}.upsamplers.0.conv"),
                    c,
                    c,
                    (3, 3, 3),
                    70.0 + idx as f32,
                );
            }
        }
        w.insert(
            "decoder.conv_norm_out.weight",
            Tensor::ones(c, DType::F32, &Device::Cpu).unwrap(),
        );
        w.insert(
            "decoder.conv_norm_out.bias",
            Tensor::zeros(c, DType::F32, &Device::Cpu).unwrap(),
        );
        insert_conv3d(
            &mut w,
            "decoder.conv_out",
            cfg.out_channels,
            c,
            (3, 3, 3),
            80.0,
        );
        Arc::new(w)
    }

    fn insert_linear(
        w: &mut Weights,
        prefix: &str,
        out_d: usize,
        in_d: usize,
        bias: bool,
        seed: f32,
    ) {
        w.insert(
            format!("{prefix}.weight"),
            det_tensor(&[out_d, in_d], seed, 0.08),
        );
        if bias {
            w.insert(
                format!("{prefix}.bias"),
                det_tensor(&[out_d], seed + 0.5, 0.02),
            );
        }
    }

    fn insert_ada(w: &mut Weights, prefix: &str, dim: usize, seed: f32) {
        for (j, name) in [
            "attn_shift",
            "attn_scale",
            "attn_gate",
            "mlp_shift",
            "mlp_scale",
            "mlp_gate",
        ]
        .iter()
        .enumerate()
        {
            w.insert(
                format!("{prefix}.{name}"),
                det_tensor(&[dim], seed + j as f32 * 0.2, 0.05),
            );
        }
    }

    fn insert_mlp(
        w: &mut Weights,
        prefix: &str,
        dim: usize,
        expand: usize,
        swiglu: bool,
        seed: f32,
    ) {
        let hidden = dim * expand;
        if swiglu {
            insert_linear(w, &format!("{prefix}.proj_in"), hidden, dim, false, seed);
            insert_linear(
                w,
                &format!("{prefix}.proj_in_gate"),
                hidden,
                dim,
                false,
                seed + 1.0,
            );
            insert_linear(
                w,
                &format!("{prefix}.proj_out"),
                dim,
                hidden,
                false,
                seed + 2.0,
            );
        } else {
            insert_linear(w, &format!("{prefix}.proj_in"), hidden, dim, true, seed);
            insert_linear(
                w,
                &format!("{prefix}.proj_out"),
                dim,
                hidden,
                true,
                seed + 1.0,
            );
        }
    }

    fn synthetic_dit_weights(cfg: &DitConfig) -> Arc<Weights> {
        let mut w = Weights::empty();
        let d = cfg.vid_dim;
        let patch_in = cfg.patch_t * cfg.patch_h * cfg.patch_w * cfg.vid_in_channels;
        let patch_out = cfg.patch_t * cfg.patch_h * cfg.patch_w * cfg.vid_out_channels;
        insert_linear(&mut w, "vid_in.proj", d, patch_in, true, 1.0);
        insert_linear(&mut w, "txt_in", d, cfg.txt_in_dim, true, 2.0);
        insert_linear(&mut w, "emb_in.proj_in", d, 256, true, 3.0);
        insert_linear(&mut w, "emb_in.proj_hid", d, d, true, 4.0);
        insert_linear(&mut w, "emb_in.proj_out", d * 6, d, true, 5.0);
        insert_linear(&mut w, "vid_out.proj", patch_out, d, true, 6.0);
        if cfg.use_output_ada {
            w.insert(
                "vid_out_norm.weight",
                Tensor::ones(d, DType::F32, &Device::Cpu).unwrap(),
            );
            w.insert("out_shift", det_tensor(&[d], 7.0, 0.02));
            w.insert("out_scale", det_tensor(&[d], 8.0, 0.02));
        }
        let nf = cfg.rope_dim / 6;
        let rope_freqs = det_tensor(&[nf.max(1)], 9.0, 0.2);
        for i in 0..cfg.num_layers {
            let p = format!("blocks.{i}");
            let s = 100.0 + i as f32 * 10.0;
            let shared = i >= cfg.mm_layers;
            let is_last = cfg.last_layer_vid_only && i == cfg.num_layers - 1;
            insert_linear(
                &mut w,
                &format!("{p}.attn.proj_qkv_vid"),
                3 * d,
                d,
                false,
                s,
            );
            insert_linear(
                &mut w,
                &format!("{p}.attn.proj_out_vid"),
                d,
                d,
                true,
                s + 1.0,
            );
            w.insert(
                format!("{p}.attn.norm_q_vid.weight"),
                Tensor::ones(cfg.head_dim, DType::F32, &Device::Cpu).unwrap(),
            );
            w.insert(
                format!("{p}.attn.norm_k_vid.weight"),
                Tensor::ones(cfg.head_dim, DType::F32, &Device::Cpu).unwrap(),
            );
            if shared {
                for key in [
                    "proj_qkv_vid.weight",
                    "proj_out_vid.weight",
                    "proj_out_vid.bias",
                    "norm_q_vid.weight",
                    "norm_k_vid.weight",
                ] {
                    let src = w.require(&format!("{p}.attn.{key}")).unwrap().clone();
                    let dst = key.replace("_vid", "_txt");
                    w.insert(format!("{p}.attn.{dst}"), src);
                }
            } else {
                insert_linear(
                    &mut w,
                    &format!("{p}.attn.proj_qkv_txt"),
                    3 * d,
                    d,
                    false,
                    s + 2.0,
                );
                insert_linear(
                    &mut w,
                    &format!("{p}.attn.proj_out_txt"),
                    d,
                    d,
                    true,
                    s + 3.0,
                );
                w.insert(
                    format!("{p}.attn.norm_q_txt.weight"),
                    Tensor::ones(cfg.head_dim, DType::F32, &Device::Cpu).unwrap(),
                );
                w.insert(
                    format!("{p}.attn.norm_k_txt.weight"),
                    Tensor::ones(cfg.head_dim, DType::F32, &Device::Cpu).unwrap(),
                );
            }
            w.insert(format!("{p}.attn.rope.freqs"), rope_freqs.clone());
            if shared {
                insert_mlp(
                    &mut w,
                    &format!("{p}.mlp.all"),
                    d,
                    cfg.expand_ratio,
                    cfg.swiglu_mlp,
                    s + 4.0,
                );
                insert_ada(&mut w, &format!("{p}.ada.params_all"), d, s + 7.0);
            } else {
                insert_mlp(
                    &mut w,
                    &format!("{p}.mlp.vid"),
                    d,
                    cfg.expand_ratio,
                    cfg.swiglu_mlp,
                    s + 4.0,
                );
                insert_ada(&mut w, &format!("{p}.ada.params_vid"), d, s + 7.0);
                if !is_last {
                    insert_mlp(
                        &mut w,
                        &format!("{p}.mlp.txt"),
                        d,
                        cfg.expand_ratio,
                        cfg.swiglu_mlp,
                        s + 8.0,
                    );
                    insert_ada(&mut w, &format!("{p}.ada.params_txt"), d, s + 9.0);
                }
            }
        }
        Arc::new(w)
    }

    /// Build a raw-dialect DiT checkpoint map (mirroring MLX's `synthetic_raw_dit_weights`) so
    /// `convert::convert_dit` and `Seedvr2Transformer::load_streamed_from_file` both exercise
    /// the real checkpoint key-renaming, `.all` aliasing, `STREAMED_TRUNK_PREFIXES`, and
    /// `SourceWeights::open_filtered` path.
    fn synthetic_raw_dit_weights(cfg: &DitConfig) -> Weights {
        let mut w = Weights::empty();
        let d = cfg.vid_dim;
        let patch_in = cfg.patch_t * cfg.patch_h * cfg.patch_w * cfg.vid_in_channels;
        let patch_out = cfg.patch_t * cfg.patch_h * cfg.patch_w * cfg.vid_out_channels;
        insert_linear(&mut w, "vid_in.proj", d, patch_in, true, 1.0);
        insert_linear(&mut w, "txt_in", d, cfg.txt_in_dim, true, 2.0);
        insert_linear(&mut w, "emb_in.proj_in", d, 256, true, 3.0);
        insert_linear(&mut w, "emb_in.proj_hid", d, d, true, 4.0);
        insert_linear(&mut w, "emb_in.proj_out", d * 6, d, true, 5.0);
        insert_linear(&mut w, "vid_out.proj", patch_out, d, true, 6.0);
        if cfg.use_output_ada {
            w.insert(
                "vid_out_norm.weight",
                Tensor::ones(d, DType::F32, &Device::Cpu).unwrap(),
            );
            w.insert("vid_out_ada.out_shift", det_tensor(&[d], 7.0, 0.02));
            w.insert("vid_out_ada.out_scale", det_tensor(&[d], 8.0, 0.02));
        }
        let nf = (cfg.rope_dim / 6).max(1);
        let rope_freqs = det_tensor(&[nf], 9.0, 0.2);
        for i in 0..cfg.num_layers {
            let p = format!("blocks.{i}");
            let s = 100.0 + i as f32 * 10.0;
            let shared = i >= cfg.mm_layers;
            let is_last = cfg.last_layer_vid_only && i == cfg.num_layers - 1;
            if shared {
                insert_linear(
                    &mut w,
                    &format!("{p}.attn.proj_qkv.all"),
                    3 * d,
                    d,
                    false,
                    s,
                );
                insert_linear(
                    &mut w,
                    &format!("{p}.attn.proj_out.all"),
                    d,
                    d,
                    true,
                    s + 1.0,
                );
                w.insert(
                    format!("{p}.attn.norm_q.all.weight"),
                    Tensor::ones(cfg.head_dim, DType::F32, &Device::Cpu).unwrap(),
                );
                w.insert(
                    format!("{p}.attn.norm_k.all.weight"),
                    Tensor::ones(cfg.head_dim, DType::F32, &Device::Cpu).unwrap(),
                );
                insert_mlp(
                    &mut w,
                    &format!("{p}.mlp.all"),
                    d,
                    cfg.expand_ratio,
                    cfg.swiglu_mlp,
                    s + 4.0,
                );
                insert_ada(&mut w, &format!("{p}.ada.all"), d, s + 7.0);
            } else {
                insert_linear(
                    &mut w,
                    &format!("{p}.attn.proj_qkv.vid"),
                    3 * d,
                    d,
                    false,
                    s,
                );
                insert_linear(
                    &mut w,
                    &format!("{p}.attn.proj_out.vid"),
                    d,
                    d,
                    true,
                    s + 1.0,
                );
                w.insert(
                    format!("{p}.attn.norm_q.vid.weight"),
                    Tensor::ones(cfg.head_dim, DType::F32, &Device::Cpu).unwrap(),
                );
                w.insert(
                    format!("{p}.attn.norm_k.vid.weight"),
                    Tensor::ones(cfg.head_dim, DType::F32, &Device::Cpu).unwrap(),
                );
                insert_linear(
                    &mut w,
                    &format!("{p}.attn.proj_qkv.txt"),
                    3 * d,
                    d,
                    false,
                    s + 2.0,
                );
                insert_linear(
                    &mut w,
                    &format!("{p}.attn.proj_out.txt"),
                    d,
                    d,
                    true,
                    s + 3.0,
                );
                w.insert(
                    format!("{p}.attn.norm_q.txt.weight"),
                    Tensor::ones(cfg.head_dim, DType::F32, &Device::Cpu).unwrap(),
                );
                w.insert(
                    format!("{p}.attn.norm_k.txt.weight"),
                    Tensor::ones(cfg.head_dim, DType::F32, &Device::Cpu).unwrap(),
                );
                insert_mlp(
                    &mut w,
                    &format!("{p}.mlp.vid"),
                    d,
                    cfg.expand_ratio,
                    cfg.swiglu_mlp,
                    s + 4.0,
                );
                insert_ada(&mut w, &format!("{p}.ada.vid"), d, s + 7.0);
                if !is_last {
                    insert_mlp(
                        &mut w,
                        &format!("{p}.mlp.txt"),
                        d,
                        cfg.expand_ratio,
                        cfg.swiglu_mlp,
                        s + 8.0,
                    );
                    insert_ada(&mut w, &format!("{p}.ada.txt"), d, s + 9.0);
                }
            }
            w.insert(format!("{p}.attn.rope.rope.freqs"), rope_freqs.clone());
        }
        w
    }

    fn synthetic_lr_image(w: u32, h: u32, phase: u32) -> Image {
        let mut pixels = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                pixels.push(((x * 7 + y * 3 + phase * 11) % 256) as u8);
                pixels.push(((x * 5 + y * 9 + phase * 17) % 256) as u8);
                pixels.push(((x * 11 + y * 5 + phase * 23) % 256) as u8);
            }
        }
        Image {
            width: w,
            height: h,
            pixels,
        }
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn staged_and_one_block_streamed_image_matches_resident() {
        let vae_cfg = tiny_vae_cfg();
        let dit_cfg = tiny_dit_cfg();
        let vae_w = synthetic_vae_weights(&vae_cfg);
        let raw_dit = synthetic_raw_dit_weights(&dit_cfg);
        let neg = det_tensor(&[1, 4, dit_cfg.txt_in_dim], 3.5, 0.25);

        // Write a real tiny raw safetensors checkpoint so file-backed 1-block CandleBlockStack
        // streaming (`Seedvr2Transformer::load_streamed_from_file` + `STREAMED_TRUNK_PREFIXES` +
        // `SourceWeights::open_filtered`) is exercised end-to-end, mirroring MLX.
        let tmp = tempfile::tempdir().unwrap();
        let dit_path = tmp.path().join("tiny_dit.safetensors");
        {
            let map: std::collections::HashMap<String, Tensor> = raw_dit
                .keys()
                .map(|k| (k.to_string(), raw_dit.get(k).unwrap().clone()))
                .collect();
            candle_gen::candle_core::safetensors::save(&map, &dit_path).unwrap();
        }
        let dit_w = convert::convert_dit(raw_dit, DType::F32).unwrap();

        let resident = Seedvr2Pipeline::from_parts(
            Seedvr2Vae::from_weights_with_config(vae_w.as_ref(), &vae_cfg).unwrap(),
            Seedvr2Transformer::from_weights(&dit_w, &dit_cfg).unwrap(),
            neg.clone(),
            DType::F32,
            Device::Cpu,
        );

        let vae_w_f = vae_w.clone();
        let dit_path_f = dit_path.clone();
        let staged = Seedvr2StagedPipeline::from_factories(
            Arc::new(move || Seedvr2Vae::from_weights_with_config(vae_w_f.as_ref(), &vae_cfg)),
            Arc::new(move || {
                Seedvr2Transformer::load_streamed_from_file(
                    &dit_path_f,
                    &dit_cfg,
                    DType::F32,
                    &Device::Cpu,
                    None,
                    1,
                )
            }),
            neg,
            DType::F32,
            Device::Cpu,
            0,
            Seedvr2ResidencyConfig::staged_streamed(),
        );

        // 1. Direct run_model parity (32x32 image, latent 1x16x1x4x4).
        let processed = det_tensor(&[1, 3, 32, 32], 1.2, 0.5);
        let noise = det_tensor(&[1, 16, 1, 4, 4], 2.4, 0.5);
        let res_out = resident.run_model(&processed, &noise, 32, 32).unwrap();
        let stg_out = staged.run_model(&processed, &noise, 32, 32).unwrap();
        let diff = max_abs_diff(&res_out, &stg_out);
        assert!(
            diff < 1e-5,
            "staged+streamed image run_model diverged: {diff}"
        );

        // 2. Full StillSinglePass and StillSpatialTiled parity.
        let lr = synthetic_lr_image(16, 16, 0);
        let res_single = resident
            .generate_still_for_route(
                &lr,
                32,
                32,
                7,
                0.0,
                &Seedvr2Route::StillSinglePass,
                None,
                None,
            )
            .unwrap();
        let stg_single = staged
            .generate_still_for_route(
                &lr,
                32,
                32,
                7,
                0.0,
                &Seedvr2Route::StillSinglePass,
                None,
                None,
            )
            .unwrap();
        assert_eq!(res_single.pixels, stg_single.pixels);

        let tiles = video::plan_spatial_tiles(48, 48, 32, 16);
        let tiled_route = Seedvr2Route::StillSpatialTiled {
            tile_edge_px: 32,
            overlap_px: 16,
            tiles,
        };
        let res_tiled = resident
            .generate_still_for_route(&lr, 48, 48, 11, 0.0, &tiled_route, None, None)
            .unwrap();
        let stg_tiled = staged
            .generate_still_for_route(&lr, 48, 48, 11, 0.0, &tiled_route, None, None)
            .unwrap();
        assert_eq!(res_tiled.pixels, stg_tiled.pixels);

        let stats = staged.stats();
        assert_eq!(
            stats.max_co_resident_components, 1,
            "VAE and DiT must never be co-resident in staged mode"
        );
        assert_eq!(stats.vae_loads, stats.vae_drops);
        assert_eq!(stats.dit_loads, stats.dit_drops);
        assert!(stats.dit_windows_opened >= dit_cfg.num_layers * 3);
        assert_eq!(stats.dit_blocks_materialized, stats.dit_blocks_executed);

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED pipeline::residency_parity_tests::staged_and_one_block_streamed_image_matches_resident"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn staged_and_one_block_streamed_video_and_tiled_vae_matches_resident() {
        let vae_cfg = tiny_vae_cfg();
        let dit_cfg = tiny_dit_cfg();
        let vae_w = synthetic_vae_weights(&vae_cfg);
        let dit_w = synthetic_dit_weights(&dit_cfg);
        let neg = det_tensor(&[1, 4, dit_cfg.txt_in_dim], 4.5, 0.25);

        let resident = Seedvr2Pipeline::from_parts(
            Seedvr2Vae::from_weights_with_config(vae_w.as_ref(), &vae_cfg).unwrap(),
            Seedvr2Transformer::from_weights(dit_w.as_ref(), &dit_cfg).unwrap(),
            neg.clone(),
            DType::F32,
            Device::Cpu,
        );

        let vae_w_f = vae_w.clone();
        let dit_w_f = dit_w.clone();
        let staged = Seedvr2StagedPipeline::from_factories(
            Arc::new(move || Seedvr2Vae::from_weights_with_config(vae_w_f.as_ref(), &vae_cfg)),
            Arc::new(move || {
                Seedvr2Transformer::from_weights_streamed(dit_w_f.clone(), &dit_cfg, None, 1)
            }),
            neg,
            DType::F32,
            Device::Cpu,
            0,
            Seedvr2ResidencyConfig::staged_streamed(),
        );

        // 1. Multi-frame 5-D model path parity (T=8 -> latentT=2 -> decodedT=8).
        let clip = det_tensor(&[1, 3, 8, 32, 32], 0.9, 0.4);
        let noise = det_tensor(&[1, 16, 2, 4, 4], 1.7, 0.4);
        let res_5d = resident.run_model_5d(&clip, &noise, 32, 32).unwrap();
        let stg_5d = staged.run_model_5d(&clip, &noise, 32, 32).unwrap();
        assert_eq!(res_5d.dims(), &[1, 3, 8, 32, 32]);
        assert!(max_abs_diff(&res_5d, &stg_5d) < 1e-5);

        // 2. Multi-chunk temporal video route parity (10 frames, chunk=8, overlap=4 -> 2 chunks).
        let frames: Vec<Image> = (0..10u32).map(|t| synthetic_lr_image(16, 16, t)).collect();
        let chunks = video::plan_chunks(10, 8, 4);
        assert_eq!(chunks.len(), 2);
        let route = Seedvr2Route::VideoTemporalChunked {
            chunk_frames: 8,
            overlap_frames: 4,
            chunks,
        };
        let res_vid = resident
            .generate_video_for_route(&frames, 32, 32, 13, 0.0, &route, None, None)
            .unwrap();
        let stg_vid = staged
            .generate_video_for_route(&frames, 32, 32, 13, 0.0, &route, None, None)
            .unwrap();
        assert_eq!(res_vid.len(), 10);
        assert_eq!(stg_vid.len(), 10);
        for (a, b) in res_vid.iter().zip(stg_vid.iter()) {
            assert_eq!(a.pixels, b.pixels);
        }

        // 3. Multi-frame LatentCodec::decode_tiled preserves all 8 frames (T=8, 64x64 tiled at 32px).
        let z = det_tensor(&[1, 16, 2, 8, 8], 5.1, 0.3);
        let tiled_cfg = TilingConfig {
            spatial: Some(SpatialTiling {
                tile_px: 32,
                overlap_px: 16,
            }),
            temporal: None,
        };
        let decoded_untiled = resident.vae.decode(&z).unwrap();
        let decoded_tiled = LatentCodec::decode_tiled(&resident.vae, &z, &tiled_cfg, None).unwrap();
        assert_eq!(decoded_untiled.dims(), &[1, 3, 8, 64, 64]);
        assert_eq!(decoded_tiled.dims(), &[1, 3, 8, 64, 64]);

        let stats = staged.stats();
        assert_eq!(stats.max_co_resident_components, 1);
        assert_eq!(stats.vae_loads, stats.vae_drops);
        assert_eq!(stats.dit_loads, stats.dit_drops);
        assert!(stats.dit_windows_opened >= dit_cfg.num_layers * 3);
        assert_eq!(stats.dit_blocks_materialized, stats.dit_blocks_executed);

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED pipeline::residency_parity_tests::staged_and_one_block_streamed_video_and_tiled_vae_matches_resident"
        );
    }
}
