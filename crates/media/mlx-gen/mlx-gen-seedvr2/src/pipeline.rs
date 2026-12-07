//! SeedVR2 image-mode pipeline (sc-4813).
//!
//! Ties the VAE + DiT into the one-step super-resolution path of the mflux reference
//! `SeedVR2.generate_image`: preprocess the LR image (PIL-bicubic upscale to target, optional
//! `softness` pre-blur, [-1,1]) → VAE encode → conditioning latent (encoded latent + ones-mask) →
//! concat fresh noise → DiT (one step) → 1-step Euler (`latents = noise − DiT_out`) → VAE decode →
//! crop → LAB+wavelet color correction ([`crate::color`]) → RGB8.
//!
//! The negative-prompt conditioning is a precomputed embedding (`pos_emb.safetensors`, no runtime
//! text encoder), bundled in the crate (`data/neg_embed.safetensors`) and loaded at construction.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use mlx_gen::block_stack::BlockStackDiagnostics;
use mlx_gen::codecs::{LatentCodec, SEEDVR2_TILING_LAW};
use mlx_gen::driver::{
    run_mlx_driver_slices, DriverEvaluationKind, DriverRefusalReasons, DriverRunState,
    DriverStepInfo, DriverSupport, FamilyDriver, SliceInput, SliceSpec, StepHooks,
};
use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::gen_core::tiling::{SpatialTiling, TilingConfig};
use mlx_gen::gen_core::{self, BoundaryState, GenerationRequest, LoadShape, OffloadPolicy};
use mlx_gen::image::{decoded_to_image, resize_bicubic_u8};
use mlx_gen::vae_tiling::accumulate_along_axis;
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Error, Image, Progress, Result};
use mlx_rs::ops::{concatenate_axis, divide, multiply, subtract};
use mlx_rs::{random, Array, Dtype};

use crate::config::DitConfig;
use crate::dit::Seedvr2Transformer;
use crate::vae::Seedvr2Vae;
use crate::video::{self, Chunk, ChunkPlan, Seedvr2Route};
use crate::{color, convert};

/// The 1-step Euler timestep (= `num_train_steps`, which the SeedVR2 scheduler defaults to 1000).
pub const TIMESTEP: f32 = 1000.0;
/// Post-decode color-correction luminance weight (the reference `apply_color_correction` default).
const LUMINANCE_WEIGHT: f32 = 0.8;

fn core_err(err: Error) -> gen_core::Error {
    err.into()
}

/// Forward prediction seam for [`Seedvr2Driver`], allowing production DiT forwards across all
/// five SeedVR2 routes and weights-free Tier 0 conformance tests to share one [`FamilyDriver`].
pub trait Seedvr2Forward {
    /// Prepare unit noise entering restoration unit `unit_index` (defaults to reusing `current`).
    fn prepare_unit_noise(&self, _unit_index: usize, current: &Array) -> Result<Array> {
        Ok(current.clone())
    }

    /// Predict `dit_out` for `noise` at `unit_index` so `Seedvr2Driver` evaluates `noise − dit_out`.
    fn predict(&self, unit_index: usize, noise: &Array) -> Result<Array>;
}

impl<F> Seedvr2Forward for F
where
    F: Fn(usize, &Array) -> Result<Array>,
{
    fn predict(&self, unit_index: usize, noise: &Array) -> Result<Array> {
        self(unit_index, noise)
    }
}

struct UnitForward<P, F> {
    prepare: P,
    predict: F,
}

impl<P, F> Seedvr2Forward for UnitForward<P, F>
where
    P: Fn(usize, &Array) -> Result<Array>,
    F: Fn(usize, &Array) -> Result<Array>,
{
    fn prepare_unit_noise(&self, unit_index: usize, current: &Array) -> Result<Array> {
        (self.prepare)(unit_index, current)
    }

    fn predict(&self, unit_index: usize, noise: &Array) -> Result<Array> {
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
                driver_id: "mlx_seedvr2",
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
        let mut sigmas = vec![TIMESTEP; unit_count];
        sigmas.push(0.0);
        Self::new(sigmas, forward)
    }
}

impl<F: Seedvr2Forward> FamilyDriver<Array> for Seedvr2Driver<F> {
    fn support(&self) -> &DriverSupport {
        &self.support
    }

    fn run_slice(
        &self,
        input: SliceInput<'_, Array>,
        state: &mut DriverRunState,
        hooks: &mut StepHooks<'_, Array>,
    ) -> gen_core::Result<BoundaryState<Array>> {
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
            let denoised = subtract(&unit_noise, &dit_out)
                .map_err(Error::from)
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

/// Memory-residency configuration for MLX SeedVR2 (`SW-7450` / `OPT-23`, `equiv-memory`).
///
/// Controls:
/// 1. **Staged VAE/DiT residency** (`stage_residency`): never hold the 3D VAE and 3B/7B DiT
///    co-resident in unified memory — encode → materialize → drop VAE + `clear_cache` → 1-step
///    DiT denoise → materialize → drop DiT + `clear_cache` → decode → drop VAE + `clear_cache`.
/// 2. **1-block DiT streaming** (`dit_block_window`): stream DiT blocks through the single-owner
///    [`mlx_gen::block_stack::MlxBlockStack`] seam (default window `Some(1)` in optimized
///    composition, cutting 7B DiT residency from ~14 GB to ~1 block + tiny trunk).
/// 3. **Bounded VAE decode tiling** (`vae_tiling`): decode through [`LatentCodec::decode_tiled`]
///    (`mlx_gen::vae_tiling::tiled_decode_with_hooks` under [`SEEDVR2_TILING_LAW`]), composed with
///    both still decode and temporal video chunking.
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

    /// Attach a bounded VAE decode tiling config (`LatentCodec::decode_tiled`).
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

/// Snapshot of staged residency and `MlxBlockStack` streaming counters from [`Seedvr2StagedPipeline`].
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

/// Complete each staged video unit's Encode -> Denoise -> Decode lifecycle before advancing to the
/// next unit so unified-memory inter-phase intermediates (`noise`, `cond`, `denoised`) stay
/// bounded to O(1 unit) instead of growing with total clip length.
fn run_staged_video_units<U, Enc, Den>(
    units: &[U],
    mut encode_unit: impl FnMut(usize, &U) -> Result<Enc>,
    mut denoise_unit: impl FnMut(usize, &U, Enc) -> Result<Den>,
    mut decode_unit: impl FnMut(usize, &U, Den) -> Result<()>,
) -> Result<()> {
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

/// Decode 5-D latents through either untiled [`Seedvr2Vae::decode`] or bounded
/// [`LatentCodec::decode_tiled`] (`mlx_gen::vae_tiling::tiled_decode_with_hooks`) when
/// `vae_tiling` is active, then crop spatially to `(true_h, true_w)`.
fn decode_crop_5d_with_tiling(
    vae: &Seedvr2Vae,
    latents: &Array,
    true_h: i32,
    true_w: i32,
    vae_tiling: Option<&TilingConfig>,
    cancel: Option<&CancelFlag>,
    stats: Option<&Seedvr2StageStats>,
) -> Result<Array> {
    if cancel.is_some_and(CancelFlag::is_cancelled) {
        return Err(Error::Canceled);
    }
    let decoded = match vae_tiling {
        Some(cfg) => {
            if let Some(s) = stats {
                s.record_vae_tiled_decode();
            }
            LatentCodec::decode_tiled(vae, latents, cfg, cancel)?
        }
        None => vae.decode(latents)?,
    };
    let h_idx = Array::from_slice(&(0..true_h).collect::<Vec<i32>>(), &[true_h]);
    let w_idx = Array::from_slice(&(0..true_w).collect::<Vec<i32>>(), &[true_w]);
    Ok(decoded.take_axis(h_idx, 3)?.take_axis(w_idx, 4)?)
}

/// Preprocess one LR `Image` → `(1,3,height,width)` in `[-1,1]` at `dtype`.
fn preprocess_image(
    image: &Image,
    width: i32,
    height: i32,
    softness: f32,
    dtype: Dtype,
) -> Result<Array> {
    mlx_gen::video_execution::policy(
        "seedvr2_preprocess",
        serde_json::json!({
            "softness_bits":softness.clamp(0.0,1.0).to_bits(),"target":[width,height],
            "luminance_weight_bits":LUMINANCE_WEIGHT.to_bits()
        }),
    );
    let (ih, iw) = (image.height as usize, image.width as usize);
    let (oh, ow) = (height as usize, width as usize);
    let resized: Vec<f32> = if softness > 0.0 {
        let factor = 1.0 + softness.clamp(0.0, 1.0) * 7.0;
        let dw = ((width as f32 / factor) as usize).max(2);
        let dh = ((height as f32 / factor) as usize).max(2);
        let down = resize_bicubic_u8(&image.pixels, ih, iw, dh, dw)?;
        let down_u8: Vec<u8> = down
            .iter()
            .map(|&v| v.round().clamp(0.0, 255.0) as u8)
            .collect();
        resize_bicubic_u8(&down_u8, dh, dw, oh, ow)?
    } else {
        resize_bicubic_u8(&image.pixels, ih, iw, oh, ow)?
    };
    let arr = Array::from_slice(&resized, &[height, width, 3]);
    let arr = subtract(
        &multiply(&arr, Array::from_f32(2.0 / 255.0))?,
        Array::from_f32(1.0),
    )?;
    Ok(arr
        .transpose_axes(&[2, 0, 1])?
        .expand_dims(0)?
        .as_dtype(dtype)?)
}

/// Preprocess one temporal chunk `[start, start+len)` of `frames` (last-frame padded) → `(1,3,len,H,W)`.
fn preprocess_video_chunk(
    frames: &[Image],
    start: i32,
    len: i32,
    width: i32,
    height: i32,
    softness: f32,
    dtype: Dtype,
) -> Result<Array> {
    let n = frames.len() as i32;
    let mut per = Vec::with_capacity(len as usize);
    for j in 0..len {
        let idx = (start + j).clamp(0, n - 1) as usize;
        per.push(preprocess_image(&frames[idx], width, height, softness, dtype)?.expand_dims(2)?);
    }
    let refs: Vec<&Array> = per.iter().collect();
    Ok(concatenate_axis(&refs, 2)?)
}

/// Per-frame color-correct a decoded clip `(1,3,T,Hc,Wc)` against `style` `(1,3,Ts,Hc,Wc)`.
fn frames_from_decoded_with_cancel(
    decoded: &Array,
    style: &Array,
    count: i32,
    cancel: &CancelFlag,
) -> Result<Vec<Image>> {
    let style_t = style.shape()[2];
    let mut out = Vec::with_capacity(count as usize);
    for t in 0..count {
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let d = decoded.take_axis(Array::from_int(t), 2)?;
        let s = style.take_axis(Array::from_int(t.min(style_t - 1)), 2)?;
        let corrected = color::apply_color_correction(
            &d.as_dtype(Dtype::Float32)?,
            &s.as_dtype(Dtype::Float32)?,
            LUMINANCE_WEIGHT,
        )?;
        out.push(decoded_to_image(&corrected)?);
    }
    Ok(out)
}

/// Effective VAE decode tiling for a `(height, width)` target: honors an explicit config, and
/// automatically engages [`SEEDVR2_TILING_LAW`]-safe spatial VAE tiling if a temporal chunk
/// exceeds [`video::VAE_SAFE_DECODE_EDGE_PX`].
fn resolve_effective_vae_tiling(
    explicit: Option<&TilingConfig>,
    width: i32,
    height: i32,
) -> Option<TilingConfig> {
    if let Some(cfg) = explicit {
        return Some(*cfg);
    }
    if width.max(height) > video::VAE_SAFE_DECODE_EDGE_PX {
        return Some(TilingConfig {
            spatial: Some(SpatialTiling {
                tile_px: video::VAE_SAFE_DECODE_EDGE_PX,
                overlap_px: video::SPATIAL_OVERLAP,
            }),
            temporal: None,
        });
    }
    None
}

pub struct Seedvr2Pipeline {
    pub vae: Seedvr2Vae,
    pub transformer: Seedvr2Transformer,
    neg_embed: Option<Array>,
    dtype: Dtype,
    quant_bits: Option<i32>,
    /// Resident weight bytes (VAE + DiT at `dtype`) — drives the video memory-budget chunk sizer.
    weights_bytes: usize,
    /// Optional bounded VAE decode tiling config (`LatentCodec::decode_tiled`).
    vae_tiling: Option<TilingConfig>,
}

/// Cast the floating checkpoint tensors while preserving source-native operators and their scales.
fn cast_weights(w: &Weights, dt: Dtype) -> Result<Weights> {
    let mut out = w.clone();
    out.cast_all(dt)?;
    Ok(out)
}

/// Prepare raw SeedVR2 DiT weights exactly as the production loader does: cast each source tensor
/// once, then duplicate the converted shared-block keys as refcounted handles of that cast buffer.
fn prepare_dit(raw: &Weights, dt: Dtype) -> Result<Weights> {
    convert::convert_dit(&cast_weights(raw, dt)?)
}

/// Estimate resident weight bytes for the video memory budget: the raw `fp16` checkpoint file sizes
/// scaled by the load `dtype` (`Bfloat16` keeps the 2 B/param footprint, `Float32` doubles it). File
/// sizes (vs summing per-tensor) match the wan `dit_resident_bytes` convention; the safetensors header
/// overhead is negligible. The raw file stores each shared-block attention tensor once (under
/// `.all`), and since [`Seedvr2Pipeline::load`] casts before duplicating the `_vid`/`_txt` handles
/// (F-012) the resident model holds one buffer per source tensor too — so this file-size estimate
/// matches the actual resident bytes (it previously under-counted the duplicated ~1.15 GB on 3B).
fn resident_weight_bytes(files: &[&std::path::Path], dt: Dtype) -> usize {
    let raw: u64 = files
        .iter()
        .filter_map(|p| std::fs::metadata(p).ok().map(|m| m.len()))
        .sum();
    let ratio = match dt {
        Dtype::Float32 => 2.0, // fp16-on-disk → f32 resident
        _ => 1.0,              // bf16/fp16 resident
    };
    (raw as f64 * ratio) as usize
}

/// The bundled precomputed negative-prompt embedding → `(1, 58, 5120)` at `dt`.
fn load_neg_embed(dt: Dtype) -> Result<Array> {
    const BYTES: &[u8] = include_bytes!("../data/neg_embed.safetensors");
    let dir = std::env::temp_dir();
    let path = dir.join("mlx_gen_seedvr2_neg_embed.safetensors");
    // Materialize atomically: write to a process-unique temp file, then `rename` into place (atomic
    // on POSIX). The previous `!exists() { write }` left a *partial* file if a write was interrupted,
    // which every later run then `exists()`-skipped and failed to deserialize, and blindly trusted a
    // pre-existing (stale or hostile) file. Rewriting+renaming each load self-heals corruption and
    // overwrites a planted file; the embed is tiny (~0.6 MB) so the cost is negligible.
    // sc-5276 — filed as F-026 of the 2026-06-13 review, whose document is not in this repo; the
    // in-tree reviews reuse F-026 for three unrelated findings, so cite the story.
    let tmp = dir.join(format!(
        "mlx_gen_seedvr2_neg_embed.{}.tmp",
        std::process::id()
    ));
    std::fs::write(&tmp, BYTES)?;
    std::fs::rename(&tmp, &path)?;
    let w = Weights::from_file(&path)?;
    // Materialize at load (sc-24245) so the first denoise never waits on this read.
    w.materialize()?;
    Ok(w.require("embedding")?.as_dtype(dt)?.expand_dims(0)?)
}

impl Seedvr2Pipeline {
    /// Build from already-converted (MLX-layout) VAE + DiT weights. Used by the parity tests with an
    /// injected neg-embed; `generate` is unavailable until [`Self::load`] sets the bundled embed.
    pub fn from_weights(vae_w: &Weights, dit_w: &Weights, cfg: &DitConfig) -> Result<Self> {
        Ok(Self {
            vae: Seedvr2Vae::from_weights(vae_w)?,
            transformer: Seedvr2Transformer::from_weights(dit_w, cfg)?,
            neg_embed: None,
            dtype: Dtype::Float32,
            quant_bits: None,
            weights_bytes: 0,
            vae_tiling: None,
        })
    }

    /// Build from pre-constructed VAE + DiT + negative embedding (used by tiny synthetic parity
    /// fixtures and custom residency tests).
    pub fn from_parts(
        vae: Seedvr2Vae,
        transformer: Seedvr2Transformer,
        neg_embed: Option<Array>,
        dtype: Dtype,
    ) -> Self {
        Self {
            vae,
            transformer,
            neg_embed,
            dtype,
            quant_bits: None,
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

    /// Load from a raw `numz/SeedVR2_comfyUI` checkpoint dir: convert in-memory (no Python), cast to
    /// `dt`, and attach the bundled neg-embed. `dit_file` selects 3B/7B.
    pub fn load(
        raw_dir: impl AsRef<std::path::Path>,
        dit_file: &str,
        cfg: &DitConfig,
        dt: Dtype,
    ) -> Result<Self> {
        let dir = raw_dir.as_ref();
        let vae_path = dir.join("ema_vae_fp16.safetensors");
        let dit_path = dir.join(dit_file);
        let cancel = CancelFlag::new();
        let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
        let _vae_plan = mlx_gen::weight_plan::compile_mlx_component_source(
            &crate::weight_plan::seedvr2_vae_plan(),
            "vae",
            &mlx_gen::WeightsSource::File(vae_path.clone()),
            None,
            None,
            &cancel,
            &mut hooks,
        )?;
        let _dit_plan = mlx_gen::weight_plan::compile_mlx_component_source(
            &crate::weight_plan::seedvr2_transformer_plan(cfg.num_layers.max(1) as usize),
            "transformer",
            &mlx_gen::WeightsSource::File(dit_path.clone()),
            None,
            None,
            &cancel,
            &mut hooks,
        )?;
        let weights_bytes = resident_weight_bytes(&[&vae_path, &dit_path], dt);
        let vae_w = cast_weights(&convert::convert_vae(&Weights::from_file(&vae_path)?)?, dt)?;
        // DiT: cast BEFORE converting (F-012). `convert_dit` duplicates each shared-block
        // `.attn.{proj_qkv,proj_out,norm_q,norm_k}.all` tensor into `_vid`/`_txt` keys as two
        // refcounted handles of ONE array; casting after the duplication gave each key its own
        // `as_dtype` node, materializing two identical buffers per shared tensor (~1.15 GB extra
        // on the 3B at bf16 — MLX does not CSE across arrays). Casting first makes both keys
        // share the single cast buffer. The reorder is exact for every key: `cast_weights` is
        // key-independent and `convert_dit` is dtype-independent (renames + handle clones only).
        // The VAE has no duplicated keys, so its order stays as-is.
        let dit_w = prepare_dit(&Weights::from_file(&dit_path)?, dt)?;
        let mut p = Self::from_weights(&vae_w, &dit_w, cfg)?;
        // Materialize at load, after the cast and before the registry's `quantize` (sc-24245; see
        // `mlx_gen_qwen_image::loader::load_transformer_with`).
        vae_w.materialize_accessed()?;
        dit_w.materialize_accessed()?;
        p.neg_embed = Some(load_neg_embed(dt)?);
        p.dtype = dt;
        p.weights_bytes = weights_bytes;
        Ok(p)
    }

    /// The bundled negative-prompt embedding `(1,58,5120)` (set by [`Self::load`]).
    pub fn neg_embed(&self) -> Option<&Array> {
        self.neg_embed.as_ref()
    }

    /// Quantize the DiT Linears to `bits` (4 or 8) — group-wise affine, Linear-only (sc-5198). The
    /// VAE stays dense (conv-dominated; its tiny attention Linears are left at `dtype`). `weights_bytes`
    /// is intentionally **not** reduced — keeping the dense estimate makes the video chunk-size budget
    /// conservative (quant shrinks weights, not activations, so the headroom is safe).
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.transformer.quantize(bits)?;
        self.quant_bits = Some(bits);
        Ok(())
    }

    /// Resident weight bytes (VAE + DiT at `dtype`) used by the budget & route planners.
    pub fn weights_bytes(&self) -> usize {
        self.weights_bytes
    }

    /// Encode the preprocessed image to the conditioning latent `(B,16,T',h,w)` (scaled mean).
    pub fn encode(&self, processed: &Array) -> Result<Array> {
        self.vae.encode(processed)
    }

    /// Build the static condition `[latent, ones-mask]` → `(B, 17, T', h, w)`.
    pub fn condition(latent: &Array) -> Result<Array> {
        let sh = latent.shape();
        let mask =
            Array::ones::<f32>(&[sh[0], 1, sh[2], sh[3], sh[4]])?.as_dtype(latent.dtype())?;
        Ok(concatenate_axis(&[latent, &mask], 1)?)
    }

    fn dit_forward(
        &self,
        noise: &Array,
        condition: &Array,
        neg_embed: &Array,
        timestep: &Array,
    ) -> Result<Array> {
        let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
        let model_input = concatenate_axis(&[noise, condition], 1)?; // (B,33,T',h,w)
        self.transformer.forward(&model_input, neg_embed, timestep)
    }

    /// One denoise step driven through [`Seedvr2Driver`] (`[TIMESTEP, 0.0]`): `noise − DiT_out`.
    pub fn denoise(
        &self,
        noise: &Array,
        condition: &Array,
        neg_embed: &Array,
        timestep: &Array,
    ) -> Result<Array> {
        let driver = Seedvr2Driver::for_units(1, |_step, current_noise: &Array| {
            self.dit_forward(current_noise, condition, neg_embed, timestep)
        });
        let cancel = CancelFlag::new();
        let mut st = DriverRunState::new();
        let mut on_progress = |_| {};
        let mut hooks = StepHooks::new(&mut on_progress);
        let out = run_mlx_driver_slices(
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
            return Err(Error::Msg(
                "seedvr2 driver returned non-XSigma state".into(),
            ));
        };
        Ok(latents)
    }

    /// Decode latents and crop to `(true_h, true_w)` → `(B,3,true_h,true_w)`.
    pub fn decode_crop(&self, latents: &Array, true_h: i32, true_w: i32) -> Result<Array> {
        self.decode_crop_with_override(latents, true_h, true_w, None, None)
    }

    fn decode_crop_with_override(
        &self,
        latents: &Array,
        true_h: i32,
        true_w: i32,
        vae_tiling: Option<&TilingConfig>,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        let decoded =
            self.decode_crop_5d_with_override(latents, true_h, true_w, vae_tiling, cancel)?;
        Ok(decoded.take_axis(Array::from_int(0), 2)?)
    }

    /// Full model path (no color correction): preprocessed image + injected noise → decoded crop.
    pub fn run_model(
        &self,
        processed: &Array,
        noise: &Array,
        neg_embed: &Array,
        timestep: &Array,
        true_h: i32,
        true_w: i32,
    ) -> Result<Array> {
        let latent = self.encode(processed)?;
        let cond = Self::condition(&latent)?;
        let latents = self.denoise(noise, &cond, neg_embed, timestep)?;
        self.decode_crop(&latents, true_h, true_w)
    }

    /// End-to-end upscale: LR `image` → `(width, height)` super-resolved RGB8 image.
    ///
    /// `softness` (0..1) pre-blurs the input by round-tripping through a `1 + 7·softness`× smaller
    /// size (the reference `--softness`). Both dims must be multiples of 16 (the registry validates).
    ///
    /// Spatial-tiles when a single full-resolution pass would exceed the memory budget (sc-6067) — the
    /// image analog of the video path's HD-tiling fallback (sc-5201). See [`Self::generate_budgeted`].
    pub fn generate(
        &self,
        image: &Image,
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        cancel: &CancelFlag,
    ) -> Result<Image> {
        // Progress-free wrapper (unchanged public API): the registry path uses
        // `generate_with_progress` to thread the folded per-tile / per-image bar (F-162/F-164).
        self.generate_with_progress(image, width, height, seed, softness, cancel, &mut |_, _| {})
    }

    /// [`Self::generate`] with a per-tile progress hook (F-162/F-164, sc-11133): `on_step(tile_idx,
    /// n_tiles)` fires once per completed tile on the spatial-tiling path, and once as `(1, 1)` on the
    /// single-pass path, so the registry can fold a monotone, non-restarting bar across the count loop.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_progress(
        &self,
        image: &Image,
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        cancel: &CancelFlag,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Image> {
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

    /// [`Self::generate`] with the safe peak-GB ceiling injected (so the spatial-tiling path is
    /// unit-testable without a multi-GB target — mirrors [`crate::video::plan_chunk_size_with`]).
    /// When even a single full-resolution pass would exceed `safe_gib`, the image is upscaled by
    /// feather-blended spatial tiling ([`Self::run_frame_tiled`], the parity-gated sc-5201 tiler)
    /// rather than one allocation that would blow past Metal's max single-buffer size and panic the
    /// worker (sc-6067); otherwise the one-pass still path runs (numerically unchanged from before).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_budgeted(
        &self,
        image: &Image,
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        safe_gib: f64,
        cancel: &CancelFlag,
    ) -> Result<Image> {
        self.generate_budgeted_with_progress(
            image,
            width,
            height,
            seed,
            softness,
            safe_gib,
            cancel,
            &mut |_, _| {},
        )
    }

    /// [`Self::generate_budgeted`] with the per-tile progress hook threaded through (F-162/F-164):
    /// the tiled branch reports `(tile_idx, n_tiles)` per tile; the single-pass branch reports `(1, 1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_budgeted_with_progress(
        &self,
        image: &Image,
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        safe_gib: f64,
        cancel: &CancelFlag,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Image> {
        let resolved = video::resolve_still_route(width, height, self.weights_bytes, safe_gib);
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

    /// Execute one single-pass still image upscale (or one `VideoPerFrame` frame) through
    /// [`Seedvr2Driver`] and [`run_mlx_driver_slices`].
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_still_for_route(
        &self,
        image: &Image,
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        route: &Seedvr2Route,
        cancel: &CancelFlag,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Image> {
        self.generate_still_for_route_with_tiling(
            image, width, height, seed, softness, route, None, cancel, on_step,
        )
    }

    /// [`Self::generate_still_for_route`] with an optional per-request bounded VAE decode
    /// [`TilingConfig`] override (so a `tile_vae_decode`-only request reuses the warm resident
    /// pipeline without reloading or co-residency).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_still_for_route_with_tiling(
        &self,
        image: &Image,
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        route: &Seedvr2Route,
        vae_tiling: Option<&TilingConfig>,
        cancel: &CancelFlag,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Image> {
        let over_vae_cap = width.max(height) > video::VAE_SAFE_DECODE_EDGE_PX;
        let over_budget = matches!(route, Seedvr2Route::StillSpatialTiled { .. })
            && (!over_vae_cap
                || matches!(
                    video::plan_chunk_size(self.weights_bytes, height, width),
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
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        route: &Seedvr2Route,
        over_budget: bool,
        over_vae_cap: bool,
        vae_tiling: Option<&TilingConfig>,
        cancel: &CancelFlag,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Image> {
        mlx_gen::video_execution::policy(
            "seedvr2_image_route",
            serde_json::json!({"over_budget":over_budget,"over_vae_cap":over_vae_cap,"dtype":format!("{:?}",self.dtype),"quant_bits":self.quant_bits,"softness_bits":softness.to_bits()}),
        );
        match route {
            Seedvr2Route::StillSinglePass => self.generate_single_pass_unit(
                image, width, height, seed, softness, vae_tiling, cancel, on_step,
            ),
            Seedvr2Route::StillSpatialTiled {
                overlap_px, tiles, ..
            } => self.generate_tiled_with_plan(
                image,
                width,
                height,
                seed,
                softness,
                *overlap_px,
                tiles,
                vae_tiling,
                cancel,
                on_step,
            ),
            _ => Err(Error::Msg(
                "seedvr2: expected a still route for image generation".into(),
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_frame_unit(
        &self,
        image: &Image,
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
    ) -> Result<(Array, Array, Array)> {
        let processed = self.preprocess(image, width, height, softness)?; // (1,3,H,W)
        let latent = self.encode(&processed)?;
        let sh = latent.shape();
        let key = random::key(seed)?;
        mlx_gen::video_execution::draw_current("seedvr2_same_seed_per_chunk_or_tile", seed);
        mlx_gen::video_execution::sampling(
            "seedvr2",
            "one_step_euler",
            "flow_velocity",
            serde_json::json!({"timestep_bits":TIMESTEP.to_bits()}),
        );
        mlx_gen::video_execution::schedule("seedvr2", &[1.0, 0.0]);
        let noise = random::normal::<f32>(&[1, 16, sh[2], sh[3], sh[4]], None, None, Some(&key))?
            .as_dtype(self.dtype)?;
        let cond = Self::condition(&latent)?;
        Ok((processed, noise, cond))
    }

    fn finish_frame_unit(
        &self,
        latents: &Array,
        processed: &Array,
        height: i32,
        width: i32,
        vae_tiling: Option<&TilingConfig>,
        cancel: Option<&CancelFlag>,
    ) -> Result<Image> {
        let decoded = self.decode_crop_with_override(latents, height, width, vae_tiling, cancel)?; // (1,3,H,W)
        let style = processed
            .take_axis(
                Array::from_slice(&(0..height).collect::<Vec<i32>>(), &[height]),
                2,
            )?
            .take_axis(
                Array::from_slice(&(0..width).collect::<Vec<i32>>(), &[width]),
                3,
            )?;
        let corrected = color::apply_color_correction(
            &decoded.as_dtype(Dtype::Float32)?,
            &style.as_dtype(Dtype::Float32)?,
            LUMINANCE_WEIGHT,
        )?;
        decoded_to_image(&corrected)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_driver_units(
        units: usize,
        width: i32,
        height: i32,
        seed: u64,
        cancel: &CancelFlag,
        prepare: impl Fn(usize, &Array) -> Result<Array>,
        predict: impl Fn(usize, &Array) -> Result<Array>,
        on_post_step: &mut dyn FnMut(&DriverStepInfo, Array) -> gen_core::Result<Array>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<()> {
        let driver = Seedvr2Driver::for_units(units, UnitForward { prepare, predict });
        let mut st = DriverRunState::new();
        let mut hooks = StepHooks::new(on_progress);
        hooks.on_post_step = Some(on_post_step);
        let mut spec = SliceSpec::full(units);
        spec.geometry = Some((width as u32, height as u32));
        run_mlx_driver_slices(
            &driver,
            [spec],
            BoundaryState::XSigma(Array::from_f32(0.0)),
            units,
            seed,
            cancel,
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
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        vae_tiling: Option<&TilingConfig>,
        cancel: &CancelFlag,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Image> {
        let neg = self
            .neg_embed
            .as_ref()
            .ok_or_else(|| Error::Msg("seedvr2: negative embedding not loaded — construct via Seedvr2Pipeline::load, not from_weights".into()))?;
        let ts = Array::from_f32(TIMESTEP);
        let active: RefCell<Option<(Array, Array)>> = RefCell::new(None);
        let result_img: RefCell<Option<Image>> = RefCell::new(None);
        let mut progress = |p: Progress| {
            if let Progress::Step { current, total } = p {
                on_step(current as usize, total as usize);
            }
        };
        let mut post_step = |_info: &DriverStepInfo, latents: Array| -> gen_core::Result<Array> {
            let (processed, _) = active
                .borrow_mut()
                .take()
                .ok_or_else(|| gen_core::Error::Msg("seedvr2: missing frame state".into()))?;
            let img = self
                .finish_frame_unit(
                    &latents,
                    &processed,
                    height,
                    width,
                    vae_tiling,
                    Some(cancel),
                )
                .map_err(core_err)?;
            *result_img.borrow_mut() = Some(img);
            Ok(latents)
        };
        Self::run_driver_units(
            1,
            width,
            height,
            seed,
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
                    .ok_or_else(|| Error::Msg("seedvr2: unit not prepared".into()))?;
                self.dit_forward(noise, &cond, neg, &ts)
            },
            &mut post_step,
            &mut progress,
        )?;
        Ok(result_img
            .into_inner()
            .expect("one single-pass still image produced"))
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_tiled_with_plan(
        &self,
        image: &Image,
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        overlap: i32,
        plan: &[video::SpatialTile],
        vae_tiling: Option<&TilingConfig>,
        cancel: &CancelFlag,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Image> {
        let neg = self
            .neg_embed
            .as_ref()
            .ok_or_else(|| Error::Msg("seedvr2: negative embedding not loaded — construct via Seedvr2Pipeline::load, not from_weights".into()))?
            .clone();
        let processed = self.preprocess_frame(image, width, height, softness)?; // (1,3,1,H,W)
        let decoded = self.run_frame_tiled_with_plan(
            &processed, seed, overlap, plan, &neg, vae_tiling, cancel, on_step,
        )?;
        self.frames_from_decoded(&decoded, &processed, 1, cancel)?
            .into_iter()
            .next()
            .ok_or_else(|| Error::Msg("seedvr2 tiled upscale: produced no frame".into()))
    }

    /// Preprocess one LR `Image` to a single-frame clip `(1,3,1,height,width)` in `[-1,1]` at the model
    /// dtype (the `preprocess` image + a temporal axis). Public for the tiling gate.
    pub fn preprocess_frame(
        &self,
        image: &Image,
        width: i32,
        height: i32,
        softness: f32,
    ) -> Result<Array> {
        Ok(self
            .preprocess(image, width, height, softness)?
            .expand_dims(2)?)
    }

    /// LR `Image` → `(1,3,height,width)` in `[-1,1]` at the model dtype. PIL-exact bicubic resize to
    /// the target; optional `softness` pre-blur via a smaller round-trip.
    fn preprocess(&self, image: &Image, width: i32, height: i32, softness: f32) -> Result<Array> {
        preprocess_image(image, width, height, softness, self.dtype)
    }

    // -----------------------------------------------------------------------
    // video mode (sc-4814): multi-frame 5-D pass + temporal chunking/overlap
    // -----------------------------------------------------------------------

    /// Decode latents and crop spatially to `(true_h, true_w)`, **keeping all `T` frames** →
    /// `(B,3,T,true_h,true_w)`. The 5-D analog of [`Self::decode_crop`] (which keeps only frame 0).
    /// Composes with [`LatentCodec::decode_tiled`] (`mlx_gen::vae_tiling::tiled_decode_with_hooks`)
    /// whenever bounded VAE tiling is configured or the target exceeds [`video::VAE_SAFE_DECODE_EDGE_PX`].
    pub fn decode_crop_5d(&self, latents: &Array, true_h: i32, true_w: i32) -> Result<Array> {
        self.decode_crop_5d_with_override(latents, true_h, true_w, None, None)
    }

    fn decode_crop_5d_with_override(
        &self,
        latents: &Array,
        true_h: i32,
        true_w: i32,
        vae_tiling: Option<&TilingConfig>,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        let effective =
            resolve_effective_vae_tiling(vae_tiling.or(self.vae_tiling.as_ref()), true_w, true_h);
        decode_crop_5d_with_tiling(
            &self.vae,
            latents,
            true_h,
            true_w,
            effective.as_ref(),
            cancel,
            None,
        )
    }

    /// [`Self::decode_crop_5d`] with an explicit [`TilingConfig`] and cancellation handle.
    pub fn decode_crop_5d_tiled(
        &self,
        latents: &Array,
        true_h: i32,
        true_w: i32,
        tiling: &TilingConfig,
        cancel: Option<&CancelFlag>,
    ) -> Result<Array> {
        decode_crop_5d_with_tiling(
            &self.vae,
            latents,
            true_h,
            true_w,
            Some(tiling),
            cancel,
            None,
        )
    }

    /// Multi-frame model path (no color correction): a preprocessed clip `(1,3,T,H,W)` + injected
    /// noise `(1,16,T',h,w)` → decoded crop `(1,3,T,true_h,true_w)`. The video analog of
    /// [`Self::run_model`]; `encode`/`condition`/`denoise` are already `T`-aware.
    pub fn run_model_5d(
        &self,
        processed: &Array,
        noise: &Array,
        neg_embed: &Array,
        timestep: &Array,
        true_h: i32,
        true_w: i32,
    ) -> Result<Array> {
        let latent = self.encode(processed)?;
        let cond = Self::condition(&latent)?;
        let latents = self.denoise(noise, &cond, neg_embed, timestep)?;
        self.decode_crop_5d(&latents, true_h, true_w)
    }

    /// Per-frame color-correct a decoded clip `(1,3,T,Hc,Wc)` against its preprocessed `style`
    /// `(1,3,Ts,Hc,Wc)` → `count` RGB8 frames. `count` includes only real frames needed by
    /// assembly, never trailing last-frame padding. Frame `t` matches style frame `min(t, Ts-1)`
    /// (the reference `to_uint8_frames`).
    fn frames_from_decoded(
        &self,
        decoded: &Array,
        style: &Array,
        count: i32,
        cancel: &CancelFlag,
    ) -> Result<Vec<Image>> {
        let style_t = style.shape()[2];
        let mut out = Vec::with_capacity(count as usize);
        for t in 0..count {
            // F-163: per-frame color correction is single-threaded host math (5-level wavelet + three
            // full-frame sorts, `as_slice`-materialized), so a whole chunk of it was uncancellable.
            // Each iteration already forces the prior frame's work to host, making this a genuine
            // per-frame yield point (no `eval` needed) — bounds cancel latency to one frame.
            if cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
            let d = decoded.take_axis(Array::from_int(t), 2)?; // (1,3,Hc,Wc)
            let s = style.take_axis(Array::from_int(t.min(style_t - 1)), 2)?;
            let corrected = color::apply_color_correction(
                &d.as_dtype(Dtype::Float32)?,
                &s.as_dtype(Dtype::Float32)?,
                LUMINANCE_WEIGHT,
            )?;
            out.push(decoded_to_image(&corrected)?);
        }
        Ok(out)
    }

    /// Preprocess one temporal chunk: pixel-frames `[start, start+len)` of `frames`, clamping past the
    /// end to the last real frame (last-frame padding) → `(1,3,len,H,W)` in `[-1,1]`.
    fn preprocess_chunk(
        &self,
        frames: &[Image],
        start: i32,
        len: i32,
        width: i32,
        height: i32,
        softness: f32,
    ) -> Result<Array> {
        let n = frames.len() as i32;
        let mut per = Vec::with_capacity(len as usize);
        for j in 0..len {
            let idx = (start + j).clamp(0, n - 1) as usize;
            per.push(
                self.preprocess(&frames[idx], width, height, softness)?
                    .expand_dims(2)?,
            );
        }
        let refs: Vec<&Array> = per.iter().collect();
        Ok(concatenate_axis(&refs, 2)?)
    }

    /// End-to-end **video** upscale: a sequence of LR `frames` → upscaled `(width, height)` RGB8
    /// frames (same count). Sizes the temporal chunk against the memory budget (or `chunk_override`),
    /// processes each chunk through the 5-D model path with one-step Euler via [`Seedvr2Driver`],
    /// per-frame color-corrects, and cross-fades chunk overlaps to close the causal-VAE seam
    /// ([`crate::video`]). Falls back to per-frame (`T=1`) under tight memory, and to per-frame
    /// **spatial tiling** when even one full-resolution frame exceeds the budget (HD — sc-5201).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_video(
        &self,
        frames: &[Image],
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        chunk_override: Option<i32>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Image>> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        let resolved = video::resolve_video_route(
            frames.len(),
            width,
            height,
            self.weights_bytes,
            video::safe_budget_gib(),
            chunk_override,
        );
        self.generate_video_for_route(
            frames,
            width,
            height,
            seed,
            softness,
            &resolved.route,
            cancel,
            on_progress,
        )
    }

    /// Execute a compiled [`Seedvr2Route`] video upscale via [`Seedvr2Driver`] and [`run_mlx_driver_slices`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_video_for_route(
        &self,
        frames: &[Image],
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        route: &Seedvr2Route,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Image>> {
        self.generate_video_for_route_with_tiling(
            frames,
            width,
            height,
            seed,
            softness,
            route,
            None,
            cancel,
            on_progress,
        )
    }

    /// [`Self::generate_video_for_route`] with an optional per-request bounded VAE decode
    /// [`TilingConfig`] override (so a `tile_vae_decode`-only request reuses the warm resident
    /// pipeline without reloading or co-residency).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn generate_video_for_route_with_tiling(
        &self,
        frames: &[Image],
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        route: &Seedvr2Route,
        vae_tiling: Option<&TilingConfig>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Image>> {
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
                on_progress,
            ),
            Seedvr2Route::VideoPerFrame { .. } => self.generate_video_per_frame(
                frames,
                width,
                height,
                seed,
                softness,
                vae_tiling,
                cancel,
                on_progress,
            ),
            Seedvr2Route::VideoSpatialTiled {
                overlap_px,
                tiles_per_frame,
                ..
            } => self.generate_video_tiled_with_plan(
                frames,
                width,
                height,
                seed,
                softness,
                *overlap_px,
                tiles_per_frame,
                vae_tiling,
                cancel,
                on_progress,
            ),
            _ => Err(Error::Msg(
                "seedvr2: expected a video route for video clip generation".into(),
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_video_temporal_chunked(
        &self,
        frames: &[Image],
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        chunk: i32,
        overlap: i32,
        plan: &[Chunk],
        vae_tiling: Option<&TilingConfig>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Image>> {
        let n = frames.len() as i32;
        if n == 0 || plan.is_empty() {
            return Ok(Vec::new());
        }
        mlx_gen::video_execution::policy(
            "seedvr2_video_chunks",
            serde_json::json!({"chunk":chunk,"overlap":overlap,"plan":format!("{plan:?}"),"dtype":format!("{:?}",self.dtype),"quant_bits":self.quant_bits,"softness_bits":softness.to_bits()}),
        );
        let neg = self
            .neg_embed
            .as_ref()
            .ok_or_else(|| Error::Msg("seedvr2: negative embedding not loaded — construct via Seedvr2Pipeline::load, not from_weights".into()))?;
        let ts = Array::from_f32(TIMESTEP);
        let total_chunks = plan.len();
        let active: RefCell<Option<(Array, Array, Chunk)>> = RefCell::new(None);
        let out: RefCell<Vec<Image>> = RefCell::new(Vec::with_capacity(n as usize));

        let mut post_step = |_info: &DriverStepInfo, latents: Array| -> gen_core::Result<Array> {
            let (clip, _, c) = active
                .borrow_mut()
                .take()
                .ok_or_else(|| gen_core::Error::Msg("seedvr2: missing chunk state".into()))?;
            let decoded = self
                .decode_crop_5d_with_override(&latents, height, width, vae_tiling, Some(cancel))
                .map_err(core_err)?;
            let real_count = video::real_frame_count(c.start, c.len, n);
            let chunk_frames = self
                .frames_from_decoded(&decoded, &clip, real_count, cancel)
                .map_err(core_err)?;
            video::assemble_overlap_chunk(&mut out.borrow_mut(), c.start, chunk_frames, n, overlap);
            Ok(latents)
        };
        Self::run_driver_units(
            total_chunks,
            width,
            height,
            seed,
            cancel,
            |chunk_idx, _cur| {
                let c = plan[chunk_idx];
                let clip =
                    self.preprocess_chunk(frames, c.start, c.len, width, height, softness)?;
                let latent = self.encode(&clip)?;
                let sh = latent.shape();
                let key = random::key(seed)?;
                mlx_gen::video_execution::draw_current("seedvr2_same_seed_per_chunk_or_tile", seed);
                mlx_gen::video_execution::sampling(
                    "seedvr2",
                    "one_step_euler",
                    "flow_velocity",
                    serde_json::json!({"timestep_bits":TIMESTEP.to_bits()}),
                );
                mlx_gen::video_execution::schedule("seedvr2", &[1.0, 0.0]);
                let noise =
                    random::normal::<f32>(&[1, 16, sh[2], sh[3], sh[4]], None, None, Some(&key))?
                        .as_dtype(self.dtype)?;
                let cond = Self::condition(&latent)?;
                *active.borrow_mut() = Some((clip, cond, c));
                Ok(noise)
            },
            |_chunk_idx, noise| {
                let (_, cond, _) = active
                    .borrow()
                    .as_ref()
                    .map(|(clip, cond, c)| (clip.clone(), cond.clone(), *c))
                    .ok_or_else(|| Error::Msg("seedvr2: chunk unit not prepared".into()))?;
                self.dit_forward(noise, &cond, neg, &ts)
            },
            &mut post_step,
            on_progress,
        )?;
        Ok(out.into_inner())
    }

    /// Per-frame (`T=1`) video fallback driven through [`Seedvr2Driver`] + [`run_mlx_driver_slices`].
    #[allow(clippy::too_many_arguments)]
    fn generate_video_per_frame(
        &self,
        frames: &[Image],
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        vae_tiling: Option<&TilingConfig>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Image>> {
        let total = frames.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        let neg = self
            .neg_embed
            .as_ref()
            .ok_or_else(|| Error::Msg("seedvr2: negative embedding not loaded — construct via Seedvr2Pipeline::load, not from_weights".into()))?;
        let ts = Array::from_f32(TIMESTEP);
        let active: RefCell<Option<(Array, Array)>> = RefCell::new(None);
        let out: RefCell<Vec<Image>> = RefCell::new(Vec::with_capacity(total));
        let mut post_step = |_info: &DriverStepInfo, latents: Array| -> gen_core::Result<Array> {
            let (processed, _) = active
                .borrow_mut()
                .take()
                .ok_or_else(|| gen_core::Error::Msg("seedvr2: missing frame state".into()))?;
            let img = self
                .finish_frame_unit(
                    &latents,
                    &processed,
                    height,
                    width,
                    vae_tiling,
                    Some(cancel),
                )
                .map_err(core_err)?;
            out.borrow_mut().push(img);
            Ok(latents)
        };
        Self::run_driver_units(
            total,
            width,
            height,
            seed,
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
                    .ok_or_else(|| Error::Msg("seedvr2: per-frame unit not prepared".into()))?;
                self.dit_forward(noise, &cond, neg, &ts)
            },
            &mut post_step,
            on_progress,
        )?;
        Ok(out.into_inner())
    }

    /// HD spatial-tiling video path (`sc-5201` + `SW-7450` / `OPT-23`):
    ///
    /// When `frames.len() >= MIN_CHUNK_FRAMES` and a multi-frame temporal chunk at the tile's
    /// spatial footprint fits `safe_gib`, composes temporal chunking (`plan_chunks` + overlap
    /// cross-fade) with spatial tiling ([`Self::run_frame_tiled_with_plan`] on `(1,3,T,H,W)`) so
    /// HD video preserves temporal coherence while keeping peak memory bounded by one spatial tile.
    /// Otherwise falls back cleanly to per-frame (`T=1`) spatial tiling.
    #[allow(clippy::too_many_arguments)]
    fn generate_video_tiled_with_plan(
        &self,
        frames: &[Image],
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        overlap: i32,
        plan: &[video::SpatialTile],
        vae_tiling: Option<&TilingConfig>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Image>> {
        let tile_h = plan.iter().map(|t| t.y1 - t.y0).max().unwrap_or(height);
        let tile_w = plan.iter().map(|t| t.x1 - t.x0).max().unwrap_or(width);
        if frames.len() >= video::MIN_CHUNK_FRAMES as usize {
            if let ChunkPlan::Chunked(chunk_frames) = video::plan_chunk_size_with(
                self.weights_bytes,
                tile_h,
                tile_w,
                video::safe_budget_gib(),
            ) {
                return self.generate_video_temporal_spatial_tiled_with_tiling(
                    frames,
                    width,
                    height,
                    seed,
                    softness,
                    chunk_frames,
                    video::DEFAULT_OVERLAP,
                    overlap,
                    plan,
                    vae_tiling,
                    cancel,
                    on_progress,
                );
            }
        }
        let neg = self
            .neg_embed
            .as_ref()
            .ok_or_else(|| Error::Msg("seedvr2: negative embedding not loaded — construct via Seedvr2Pipeline::load, not from_weights".into()))?
            .clone();
        let total = frames.len() as u32;
        let mut out = Vec::with_capacity(frames.len());
        for (i, f) in frames.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
            let processed = self
                .preprocess(f, width, height, softness)?
                .expand_dims(2)?; // (1,3,1,H,W)
            let decoded = self.run_frame_tiled_with_plan(
                &processed,
                seed,
                overlap,
                plan,
                &neg,
                vae_tiling,
                cancel,
                &mut |_, _| {},
            )?;
            let imgs = self.frames_from_decoded(&decoded, &processed, 1, cancel)?;
            out.push(
                imgs.into_iter()
                    .next()
                    .ok_or_else(|| Error::Msg("seedvr2 tiled upscale: produced no frame".into()))?,
            );
            on_progress(Progress::Step {
                current: i as u32 + 1,
                total,
            });
            if cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
        }
        Ok(out)
    }

    /// Compose temporal chunking (`plan_chunks` + overlap cross-fade) with HD spatial tiling
    /// (`TileFoldAccumulator` over `(1,3,T,H,W)` chunks + optional [`LatentCodec::decode_tiled`]).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_video_temporal_spatial_tiled(
        &self,
        frames: &[Image],
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        chunk_frames: i32,
        overlap_frames: i32,
        spatial_overlap: i32,
        spatial_plan: &[video::SpatialTile],
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Image>> {
        self.generate_video_temporal_spatial_tiled_with_tiling(
            frames,
            width,
            height,
            seed,
            softness,
            chunk_frames,
            overlap_frames,
            spatial_overlap,
            spatial_plan,
            None,
            cancel,
            on_progress,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_video_temporal_spatial_tiled_with_tiling(
        &self,
        frames: &[Image],
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        chunk_frames: i32,
        overlap_frames: i32,
        spatial_overlap: i32,
        spatial_plan: &[video::SpatialTile],
        vae_tiling: Option<&TilingConfig>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Image>> {
        let n = frames.len() as i32;
        if n == 0 {
            return Ok(Vec::new());
        }
        let chunks = video::plan_chunks(n, chunk_frames, overlap_frames);
        let neg = self
            .neg_embed
            .as_ref()
            .ok_or_else(|| Error::Msg("seedvr2: negative embedding not loaded — construct via Seedvr2Pipeline::load, not from_weights".into()))?
            .clone();
        mlx_gen::video_execution::policy(
            "seedvr2_temporal_spatial_tiled",
            serde_json::json!({
                "chunk": chunk_frames,
                "overlap_frames": overlap_frames,
                "spatial_overlap": spatial_overlap,
                "tiles": spatial_plan.len(),
                "chunks": chunks.len(),
            }),
        );
        let total = chunks.len() as u32;
        let mut out = Vec::with_capacity(frames.len());
        for (idx, c) in chunks.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
            let clip = self.preprocess_chunk(frames, c.start, c.len, width, height, softness)?;
            let decoded = self.run_frame_tiled_with_plan(
                &clip,
                seed,
                spatial_overlap,
                spatial_plan,
                &neg,
                vae_tiling,
                cancel,
                &mut |_, _| {},
            )?;
            let real_count = video::real_frame_count(c.start, c.len, n);
            let chunk_imgs = self.frames_from_decoded(&decoded, &clip, real_count, cancel)?;
            video::assemble_overlap_chunk(&mut out, c.start, chunk_imgs, n, overlap_frames);
            on_progress(Progress::Step {
                current: idx as u32 + 1,
                total,
            });
            if cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
        }
        Ok(out)
    }

    /// Upscale a multi-frame preprocessed clip `(1,3,T,H,W)` by spatial tiling through
    /// [`Seedvr2Driver`], preserving temporal coherence across all `T` frames within each tile.
    #[allow(clippy::too_many_arguments)]
    pub fn run_clip_tiled(
        &self,
        processed: &Array,
        seed: u64,
        tile: i32,
        overlap: i32,
        neg: &Array,
        cancel: &CancelFlag,
    ) -> Result<Array> {
        self.run_frame_tiled_with_progress(
            processed,
            seed,
            tile,
            overlap,
            neg,
            cancel,
            &mut |_, _| {},
        )
    }

    /// Upscale one preprocessed frame `(1,3,1,H,W)` by spatial tiling through [`Seedvr2Driver`].
    pub fn run_frame_tiled(
        &self,
        processed: &Array,
        seed: u64,
        tile: i32,
        overlap: i32,
        neg: &Array,
        cancel: &CancelFlag,
    ) -> Result<Array> {
        self.run_frame_tiled_with_progress(
            processed,
            seed,
            tile,
            overlap,
            neg,
            cancel,
            &mut |_, _| {},
        )
    }

    /// [`Self::run_frame_tiled`] with a per-tile progress hook driven by [`Seedvr2Driver`] +
    /// [`run_mlx_driver_slices`].
    #[allow(clippy::too_many_arguments)]
    pub fn run_frame_tiled_with_progress(
        &self,
        processed: &Array,
        seed: u64,
        tile: i32,
        overlap: i32,
        neg: &Array,
        cancel: &CancelFlag,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Array> {
        let sh = processed.shape(); // (1,3,1,H,W)
        let (height, width) = (sh[3], sh[4]);
        let plan = video::plan_spatial_tiles(height, width, tile, overlap);
        self.run_frame_tiled_with_plan(processed, seed, overlap, &plan, neg, None, cancel, on_step)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_frame_tiled_with_plan(
        &self,
        processed: &Array,
        seed: u64,
        overlap: i32,
        plan: &[video::SpatialTile],
        neg: &Array,
        vae_tiling: Option<&TilingConfig>,
        cancel: &CancelFlag,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Array> {
        let sh = processed.shape(); // (1,3,1,H,W)
        let (height, width) = (sh[3], sh[4]);
        let n_tiles = plan.len();
        let ts = Array::from_f32(TIMESTEP);
        let fold = RefCell::new(TileFoldAccumulator::new(plan, height, width));
        let active: RefCell<Option<(video::SpatialTile, i32, i32, Array)>> = RefCell::new(None);
        let mut progress = |p: Progress| {
            if let Progress::Step { current, total } = p {
                on_step(current as usize, total as usize);
            }
        };
        let mut post_step = |info: &DriverStepInfo, latents: Array| -> gen_core::Result<Array> {
            let (t, th, tw, _) = active
                .borrow_mut()
                .take()
                .ok_or_else(|| gen_core::Error::Msg("seedvr2: missing tile state".into()))?;
            let decoded = self
                .decode_crop_5d_with_override(&latents, th, tw, vae_tiling, Some(cancel))
                .map_err(core_err)?;
            let wvec = video::feather_weight(
                th,
                tw,
                t.y0 > 0,
                t.y1 < height,
                t.x0 > 0,
                t.x1 < width,
                overlap,
            );
            let weight = Array::from_slice(&wvec, &[1, 1, 1, th, tw])
                .as_dtype(self.dtype)
                .map_err(Error::from)
                .map_err(core_err)?;
            let weighted = multiply(&decoded, &weight)
                .map_err(Error::from)
                .map_err(core_err)?;
            fold.borrow_mut()
                .push_tile(info.outer_step, &t, weighted, weight)
                .map_err(core_err)?;
            Ok(decoded)
        };
        Self::run_driver_units(
            n_tiles,
            width,
            height,
            seed,
            cancel,
            |tile_idx, _cur| {
                let t = plan[tile_idx];
                let (th, tw) = (t.y1 - t.y0, t.x1 - t.x0);
                mlx_gen::video_execution::policy(
                    "seedvr2_spatial_tile",
                    serde_json::json!({"rect":[t.x0,t.y0,t.x1,t.y1],"overlap":overlap,"dtype":format!("{:?}",self.dtype),"quant_bits":self.quant_bits}),
                );
                let y_idx = Array::from_slice(&(t.y0..t.y1).collect::<Vec<i32>>(), &[th]);
                let x_idx = Array::from_slice(&(t.x0..t.x1).collect::<Vec<i32>>(), &[tw]);
                let tile_clip = processed.take_axis(y_idx, 3)?.take_axis(x_idx, 4)?;
                let latent = self.encode(&tile_clip)?;
                let lsh = latent.shape();
                let key = random::key(seed)?;
                mlx_gen::video_execution::draw_current("seedvr2_same_seed_per_chunk_or_tile", seed);
                mlx_gen::video_execution::sampling(
                    "seedvr2",
                    "one_step_euler",
                    "flow_velocity",
                    serde_json::json!({"timestep_bits":TIMESTEP.to_bits()}),
                );
                mlx_gen::video_execution::schedule("seedvr2", &[1.0, 0.0]);
                let noise = random::normal::<f32>(
                    &[1, 16, lsh[2], lsh[3], lsh[4]],
                    None,
                    None,
                    Some(&key),
                )?
                .as_dtype(self.dtype)?;
                let cond = Self::condition(&latent)?;
                *active.borrow_mut() = Some((t, th, tw, cond));
                Ok(noise)
            },
            |_tile_idx, noise| {
                let (_, _, _, cond) = active
                    .borrow()
                    .as_ref()
                    .map(|(t, th, tw, cond)| (*t, *th, *tw, cond.clone()))
                    .ok_or_else(|| Error::Msg("seedvr2: tile unit not prepared".into()))?;
                self.dit_forward(noise, &cond, neg, &ts)
            },
            &mut post_step,
            &mut progress,
        )?;
        fold.into_inner().finish()
    }
}

type VaeFactory = Arc<dyn Fn() -> Result<Seedvr2Vae> + Send + Sync>;
type DitFactory = Arc<dyn Fn() -> Result<Seedvr2Transformer> + Send + Sync>;

enum StagedComponentSource {
    CheckpointDir {
        vae_path: PathBuf,
        dit_path: PathBuf,
        cfg: DitConfig,
        quant_bits: Option<i32>,
    },
    Factories {
        load_vae: VaeFactory,
        load_dit: DitFactory,
    },
}

/// Staged VAE/DiT residency + 1-block [`mlx_gen::block_stack::MlxBlockStack`] DiT streaming MLX
/// SeedVR2 pipeline (`SW-7450` / `OPT-23`, `equiv-memory`).
///
/// Never holds the 3D VAE and the 3B/7B DiT co-resident in unified memory:
///
/// 1. **Phase 1 (Encode):** load VAE → encode unit(s) → materialize latents → drop VAE + `clear_cache`.
/// 2. **Phase 2 (Denoise):** load DiT (trunk + 1-block `MlxBlockStack` streaming when
///    `dit_block_window` is `Some(1)`) → run 1-step Euler via [`Seedvr2Driver`] → materialize
///    denoised latents → drop DiT + `clear_cache`.
/// 3. **Phase 3 (Decode):** load VAE → decode via [`Seedvr2Vae::decode`] or bounded
///    [`LatentCodec::decode_tiled`] (`mlx_gen::vae_tiling::tiled_decode_with_hooks`) → materialize
///    decoded output → drop VAE + `clear_cache`.
pub struct Seedvr2StagedPipeline {
    source: StagedComponentSource,
    neg_embed: Array,
    dtype: Dtype,
    quant_bits: Option<i32>,
    weights_bytes: usize,
    residency: Seedvr2ResidencyConfig,
    stats: Seedvr2StageStats,
}

impl Seedvr2StagedPipeline {
    /// Construct a staged/streamed MLX SeedVR2 pipeline backed by a raw `numz/SeedVR2_comfyUI`
    /// checkpoint directory. Validates component weight plans and file presence at load, loading
    /// only the tiny bundled negative embedding (~0.6 MB); VAE and DiT load on demand per phase.
    pub fn from_checkpoint_dir(
        raw_dir: impl AsRef<Path>,
        dit_file: &str,
        cfg: &DitConfig,
        dt: Dtype,
        quant_bits: Option<i32>,
        residency: Seedvr2ResidencyConfig,
    ) -> Result<Self> {
        let dir = raw_dir.as_ref();
        let vae_path = dir.join("ema_vae_fp16.safetensors");
        let dit_path = dir.join(dit_file);
        let cancel = CancelFlag::new();
        let mut hooks = mlx_gen::gen_core::weight_plan::NoopLifecycleHooks;
        let _vae_plan = mlx_gen::weight_plan::compile_mlx_component_source(
            &crate::weight_plan::seedvr2_vae_plan(),
            "vae",
            &mlx_gen::WeightsSource::File(vae_path.clone()),
            None,
            None,
            &cancel,
            &mut hooks,
        )?;
        let _dit_plan = mlx_gen::weight_plan::compile_mlx_component_source(
            &crate::weight_plan::seedvr2_transformer_plan(cfg.num_layers.max(1) as usize),
            "transformer",
            &mlx_gen::WeightsSource::File(dit_path.clone()),
            None,
            None,
            &cancel,
            &mut hooks,
        )?;
        let vae_bytes = resident_weight_bytes(&[&vae_path], dt);
        let dit_bytes = resident_weight_bytes(&[&dit_path], dt);
        let weights_bytes =
            residency.effective_weights_bytes(vae_bytes, dit_bytes, cfg.num_layers.max(1) as usize);
        let neg_embed = load_neg_embed(dt)?;
        Ok(Self {
            source: StagedComponentSource::CheckpointDir {
                vae_path,
                dit_path,
                cfg: *cfg,
                quant_bits,
            },
            neg_embed,
            dtype: dt,
            quant_bits,
            weights_bytes,
            residency,
            stats: Seedvr2StageStats::default(),
        })
    }

    /// Construct a staged/streamed MLX SeedVR2 pipeline from component factories (for synthetic
    /// parity tests exercising the exact phase load/drop and `MlxBlockStack` streaming path).
    #[allow(clippy::too_many_arguments)]
    pub fn from_factories(
        load_vae: VaeFactory,
        load_dit: DitFactory,
        neg_embed: Array,
        dtype: Dtype,
        weights_bytes: usize,
        residency: Seedvr2ResidencyConfig,
    ) -> Self {
        Self {
            source: StagedComponentSource::Factories { load_vae, load_dit },
            neg_embed,
            dtype,
            quant_bits: None,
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

    /// Snapshot of VAE/DiT staging and `MlxBlockStack` streaming counters.
    pub fn stats(&self) -> Seedvr2StageStatsSnapshot {
        self.stats.snapshot()
    }

    fn with_vae<R>(
        &self,
        cancel: Option<&CancelFlag>,
        f: impl FnOnce(&Seedvr2Vae) -> Result<R>,
        materialize: impl Fn(&R) -> Result<()>,
    ) -> Result<R> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let vae = match &self.source {
            StagedComponentSource::CheckpointDir { vae_path, .. } => {
                let vae_w = cast_weights(
                    &convert::convert_vae(&Weights::from_file(vae_path)?)?,
                    self.dtype,
                )?;
                let vae = Seedvr2Vae::from_weights(&vae_w)?;
                vae_w.materialize_accessed()?;
                vae
            }
            StagedComponentSource::Factories { load_vae, .. } => load_vae()?,
        };
        let guard = self.stats.enter_component(true);
        let result = f(&vae).and_then(|value| materialize(&value).map(|()| value));
        drop(vae);
        drop(guard);
        mlx_rs::memory::clear_cache();
        result
    }

    fn with_dit<R>(
        &self,
        cancel: Option<&CancelFlag>,
        f: impl FnOnce(&Seedvr2Transformer) -> Result<R>,
        materialize: impl Fn(&R) -> Result<()>,
    ) -> Result<R> {
        if cancel.is_some_and(CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let dit = match &self.source {
            StagedComponentSource::CheckpointDir {
                dit_path,
                cfg,
                quant_bits,
                ..
            } => match self.residency.dit_block_window {
                Some(window) => Seedvr2Transformer::load_streamed_from_file(
                    dit_path,
                    cfg,
                    self.dtype,
                    *quant_bits,
                    window,
                )?,
                None => {
                    let dit_w = prepare_dit(&Weights::from_file(dit_path)?, self.dtype)?;
                    let mut tr = Seedvr2Transformer::from_weights(&dit_w, cfg)?;
                    dit_w.materialize_accessed()?;
                    if let Some(bits) = *quant_bits {
                        tr.quantize(bits)?;
                    }
                    tr
                }
            },
            StagedComponentSource::Factories { load_dit, .. } => load_dit()?,
        };
        let guard = self.stats.enter_component(false);
        let result = f(&dit).and_then(|value| materialize(&value).map(|()| value));
        drop(dit);
        drop(guard);
        mlx_rs::memory::clear_cache();
        result
    }

    fn dit_forward_recorded(
        &self,
        dit: &Seedvr2Transformer,
        noise: &Array,
        condition: &Array,
        neg_embed: &Array,
        timestep: &Array,
        cancel: &CancelFlag,
    ) -> Result<Array> {
        let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
        let model_input = concatenate_axis(&[noise, condition], 1)?;
        let (out, diag) = dit.forward_with_cancel(&model_input, neg_embed, timestep, cancel)?;
        self.stats.record_dit_diag(&diag);
        Ok(out)
    }

    /// Staged 1-frame model path (no color correction): encode (VAE only) → drop VAE →
    /// 1-step Euler denoise (DiT only, 1-block-streamed if configured) → drop DiT →
    /// decode (VAE only, tiled if configured) → drop VAE.
    pub fn run_model(
        &self,
        processed: &Array,
        noise: &Array,
        neg_embed: &Array,
        timestep: &Array,
        true_h: i32,
        true_w: i32,
    ) -> Result<Array> {
        let cancel = CancelFlag::new();
        let cond = self.with_vae(
            Some(&cancel),
            |vae| {
                let latent = vae.encode(processed)?;
                Seedvr2Pipeline::condition(&latent)
            },
            |c| {
                MlxExecPolicy::new().materialize_all([c])?;
                Ok(())
            },
        )?;
        let latents = self.with_dit(
            Some(&cancel),
            |dit| {
                let dit_out =
                    self.dit_forward_recorded(dit, noise, &cond, neg_embed, timestep, &cancel)?;
                Ok(subtract(noise, &dit_out)?)
            },
            |l| {
                MlxExecPolicy::new().materialize_all([l])?;
                Ok(())
            },
        )?;
        let effective =
            resolve_effective_vae_tiling(self.residency.vae_tiling.as_ref(), true_w, true_h);
        self.with_vae(
            Some(&cancel),
            |vae| {
                let decoded = decode_crop_5d_with_tiling(
                    vae,
                    &latents,
                    true_h,
                    true_w,
                    effective.as_ref(),
                    Some(&cancel),
                    Some(&self.stats),
                )?;
                Ok(decoded.take_axis(Array::from_int(0), 2)?)
            },
            |d| {
                MlxExecPolicy::new().materialize_all([d])?;
                Ok(())
            },
        )
    }

    /// Staged multi-frame 5-D model path (no color correction): encode → drop VAE → denoise →
    /// drop DiT → decode (with optional bounded `vae_tiling`) → drop VAE.
    pub fn run_model_5d(
        &self,
        processed: &Array,
        noise: &Array,
        neg_embed: &Array,
        timestep: &Array,
        true_h: i32,
        true_w: i32,
    ) -> Result<Array> {
        let cancel = CancelFlag::new();
        let cond = self.with_vae(
            Some(&cancel),
            |vae| {
                let latent = vae.encode(processed)?;
                Seedvr2Pipeline::condition(&latent)
            },
            |c| {
                MlxExecPolicy::new().materialize_all([c])?;
                Ok(())
            },
        )?;
        let latents = self.with_dit(
            Some(&cancel),
            |dit| {
                let dit_out =
                    self.dit_forward_recorded(dit, noise, &cond, neg_embed, timestep, &cancel)?;
                Ok(subtract(noise, &dit_out)?)
            },
            |l| {
                MlxExecPolicy::new().materialize_all([l])?;
                Ok(())
            },
        )?;
        let effective =
            resolve_effective_vae_tiling(self.residency.vae_tiling.as_ref(), true_w, true_h);
        self.with_vae(
            Some(&cancel),
            |vae| {
                decode_crop_5d_with_tiling(
                    vae,
                    &latents,
                    true_h,
                    true_w,
                    effective.as_ref(),
                    Some(&cancel),
                    Some(&self.stats),
                )
            },
            |d| {
                MlxExecPolicy::new().materialize_all([d])?;
                Ok(())
            },
        )
    }

    /// Staged spatial-tiled pass over a preprocessed `(1,3,T,H,W)` frame or temporal chunk:
    /// Phase 1 loads VAE once to encode all tiles, Phase 2 loads DiT once (1-block-streamed!)
    /// to denoise all tiles via [`Seedvr2Driver`], Phase 3 loads VAE once to decode + fold all tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn run_clip_tiled_with_plan(
        &self,
        processed: &Array,
        seed: u64,
        overlap: i32,
        plan: &[video::SpatialTile],
        neg: &Array,
        cancel: &CancelFlag,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Array> {
        let sh = processed.shape();
        let (height, width) = (sh[3], sh[4]);
        let n_tiles = plan.len();
        let ts = Array::from_f32(TIMESTEP);

        // Phase 1: VAE encode every tile, materialize latents, then drop VAE + clear_cache.
        let encoded_tiles: Vec<(video::SpatialTile, i32, i32, Array, Array)> = self.with_vae(
            Some(cancel),
            |vae| {
                let mut items = Vec::with_capacity(n_tiles);
                for &t in plan {
                    if cancel.is_cancelled() {
                        return Err(Error::Canceled);
                    }
                    let (th, tw) = (t.y1 - t.y0, t.x1 - t.x0);
                    mlx_gen::video_execution::policy(
                        "seedvr2_spatial_tile",
                        serde_json::json!({
                            "rect":[t.x0,t.y0,t.x1,t.y1],"overlap":overlap,
                            "dtype":format!("{:?}",self.dtype),"quant_bits":self.quant_bits,
                            "staged":true,"dit_block_window":self.residency.dit_block_window
                        }),
                    );
                    let y_idx = Array::from_slice(&(t.y0..t.y1).collect::<Vec<i32>>(), &[th]);
                    let x_idx = Array::from_slice(&(t.x0..t.x1).collect::<Vec<i32>>(), &[tw]);
                    let tile_clip = processed.take_axis(y_idx, 3)?.take_axis(x_idx, 4)?;
                    let latent = vae.encode(&tile_clip)?;
                    let lsh = latent.shape();
                    let key = random::key(seed)?;
                    mlx_gen::video_execution::draw_current(
                        "seedvr2_same_seed_per_chunk_or_tile",
                        seed,
                    );
                    mlx_gen::video_execution::sampling(
                        "seedvr2",
                        "one_step_euler",
                        "flow_velocity",
                        serde_json::json!({"timestep_bits":TIMESTEP.to_bits()}),
                    );
                    mlx_gen::video_execution::schedule("seedvr2", &[1.0, 0.0]);
                    let noise = random::normal::<f32>(
                        &[1, 16, lsh[2], lsh[3], lsh[4]],
                        None,
                        None,
                        Some(&key),
                    )?
                    .as_dtype(self.dtype)?;
                    let cond = Seedvr2Pipeline::condition(&latent)?;
                    items.push((t, th, tw, noise, cond));
                }
                Ok(items)
            },
            |items| {
                let refs: Vec<&Array> = items.iter().flat_map(|(_, _, _, n, c)| [n, c]).collect();
                MlxExecPolicy::new().materialize_all(refs)?;
                Ok(())
            },
        )?;

        // Phase 2: 1-step Euler DiT denoise every tile via Seedvr2Driver, materialize, then drop DiT.
        let denoised_tiles: Vec<Array> = self.with_dit(
            Some(cancel),
            |dit| {
                let out: RefCell<Vec<Array>> = RefCell::new(Vec::with_capacity(n_tiles));
                let mut progress = |p: Progress| {
                    if let Progress::Step { current, total } = p {
                        on_step(current as usize, total as usize);
                    }
                };
                let mut post_step =
                    |_info: &DriverStepInfo, latents: Array| -> gen_core::Result<Array> {
                        out.borrow_mut().push(latents.clone());
                        Ok(latents)
                    };
                Seedvr2Pipeline::run_driver_units(
                    n_tiles,
                    width,
                    height,
                    seed,
                    cancel,
                    |tile_idx, _cur| Ok(encoded_tiles[tile_idx].3.clone()),
                    |tile_idx, noise| {
                        self.dit_forward_recorded(
                            dit,
                            noise,
                            &encoded_tiles[tile_idx].4,
                            neg,
                            &ts,
                            cancel,
                        )
                    },
                    &mut post_step,
                    &mut progress,
                )?;
                Ok(out.into_inner())
            },
            |latents| {
                MlxExecPolicy::new().materialize_all(latents.iter())?;
                Ok(())
            },
        )?;

        let tile_geoms: Vec<(video::SpatialTile, i32, i32)> = encoded_tiles
            .into_iter()
            .map(|(t, th, tw, _, _)| (t, th, tw))
            .collect();
        mlx_rs::memory::clear_cache();

        // Phase 3: VAE decode + x-then-y fold all tiles, materialize, then drop VAE + clear_cache.
        self.with_vae(
            Some(cancel),
            |vae| {
                let mut fold = TileFoldAccumulator::new(plan, height, width);
                for (tile_idx, ((t, th, tw), latents)) in
                    tile_geoms.into_iter().zip(denoised_tiles).enumerate()
                {
                    if cancel.is_cancelled() {
                        return Err(Error::Canceled);
                    }
                    let effective =
                        resolve_effective_vae_tiling(self.residency.vae_tiling.as_ref(), tw, th);
                    let decoded = decode_crop_5d_with_tiling(
                        vae,
                        &latents,
                        th,
                        tw,
                        effective.as_ref(),
                        Some(cancel),
                        Some(&self.stats),
                    )?;
                    drop(latents);
                    let wvec = video::feather_weight(
                        th,
                        tw,
                        t.y0 > 0,
                        t.y1 < height,
                        t.x0 > 0,
                        t.x1 < width,
                        overlap,
                    );
                    let weight =
                        Array::from_slice(&wvec, &[1, 1, 1, th, tw]).as_dtype(self.dtype)?;
                    let weighted = multiply(&decoded, &weight)?;
                    fold.push_tile(tile_idx, &t, weighted, weight)?;
                }
                fold.finish()
            },
            |out| {
                MlxExecPolicy::new().materialize_all([out])?;
                Ok(())
            },
        )
    }

    /// Execute a compiled [`Seedvr2Route`] still upscale with staged VAE/DiT residency.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_still_for_route(
        &self,
        image: &Image,
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        route: &Seedvr2Route,
        cancel: &CancelFlag,
        on_step: &mut dyn FnMut(usize, usize),
    ) -> Result<Image> {
        mlx_gen::video_execution::policy(
            "seedvr2_residency_policy",
            serde_json::json!({
                "stage_residency": self.residency.stage_residency,
                "dit_block_window": self.residency.dit_block_window,
                "vae_tiling": self.residency.vae_tiling.is_some(),
            }),
        );
        match route {
            Seedvr2Route::StillSinglePass => {
                if cancel.is_cancelled() {
                    return Err(Error::Canceled);
                }
                let ts = Array::from_f32(TIMESTEP);
                let processed = preprocess_image(image, width, height, softness, self.dtype)?;
                let (noise, cond) = self.with_vae(
                    Some(cancel),
                    |vae| {
                        let latent = vae.encode(&processed)?;
                        let sh = latent.shape();
                        let key = random::key(seed)?;
                        mlx_gen::video_execution::draw_current(
                            "seedvr2_same_seed_per_chunk_or_tile",
                            seed,
                        );
                        mlx_gen::video_execution::sampling(
                            "seedvr2",
                            "one_step_euler",
                            "flow_velocity",
                            serde_json::json!({"timestep_bits":TIMESTEP.to_bits()}),
                        );
                        mlx_gen::video_execution::schedule("seedvr2", &[1.0, 0.0]);
                        let noise = random::normal::<f32>(
                            &[1, 16, sh[2], sh[3], sh[4]],
                            None,
                            None,
                            Some(&key),
                        )?
                        .as_dtype(self.dtype)?;
                        let cond = Seedvr2Pipeline::condition(&latent)?;
                        Ok((noise, cond))
                    },
                    |(n, c)| {
                        MlxExecPolicy::new().materialize_all([n, c])?;
                        Ok(())
                    },
                )?;
                let denoised = self.with_dit(
                    Some(cancel),
                    |dit| {
                        let out: RefCell<Option<Array>> = RefCell::new(None);
                        let mut progress = |p: Progress| {
                            if let Progress::Step { current, total } = p {
                                on_step(current as usize, total as usize);
                            }
                        };
                        let mut post_step =
                            |_info: &DriverStepInfo, latents: Array| -> gen_core::Result<Array> {
                                *out.borrow_mut() = Some(latents.clone());
                                Ok(latents)
                            };
                        Seedvr2Pipeline::run_driver_units(
                            1,
                            width,
                            height,
                            seed,
                            cancel,
                            |_u, _cur| Ok(noise.clone()),
                            |_u, cur_noise| {
                                self.dit_forward_recorded(
                                    dit,
                                    cur_noise,
                                    &cond,
                                    &self.neg_embed,
                                    &ts,
                                    cancel,
                                )
                            },
                            &mut post_step,
                            &mut progress,
                        )?;
                        out.into_inner().ok_or_else(|| {
                            Error::Msg("seedvr2 staged single-pass: produced no latent".into())
                        })
                    },
                    |l| {
                        MlxExecPolicy::new().materialize_all([l])?;
                        Ok(())
                    },
                )?;
                let effective =
                    resolve_effective_vae_tiling(self.residency.vae_tiling.as_ref(), width, height);
                let decoded = self.with_vae(
                    Some(cancel),
                    |vae| {
                        let d5 = decode_crop_5d_with_tiling(
                            vae,
                            &denoised,
                            height,
                            width,
                            effective.as_ref(),
                            Some(cancel),
                            Some(&self.stats),
                        )?;
                        Ok(d5.take_axis(Array::from_int(0), 2)?)
                    },
                    |d| {
                        MlxExecPolicy::new().materialize_all([d])?;
                        Ok(())
                    },
                )?;
                let style = processed
                    .take_axis(
                        Array::from_slice(&(0..height).collect::<Vec<i32>>(), &[height]),
                        2,
                    )?
                    .take_axis(
                        Array::from_slice(&(0..width).collect::<Vec<i32>>(), &[width]),
                        3,
                    )?;
                let corrected = color::apply_color_correction(
                    &decoded.as_dtype(Dtype::Float32)?,
                    &style.as_dtype(Dtype::Float32)?,
                    LUMINANCE_WEIGHT,
                )?;
                decoded_to_image(&corrected)
            }
            Seedvr2Route::StillSpatialTiled {
                overlap_px, tiles, ..
            } => {
                if cancel.is_cancelled() {
                    return Err(Error::Canceled);
                }
                let processed =
                    preprocess_image(image, width, height, softness, self.dtype)?.expand_dims(2)?;
                let decoded = self.run_clip_tiled_with_plan(
                    &processed,
                    seed,
                    *overlap_px,
                    tiles,
                    &self.neg_embed,
                    cancel,
                    on_step,
                )?;
                frames_from_decoded_with_cancel(&decoded, &processed, 1, cancel)?
                    .into_iter()
                    .next()
                    .ok_or_else(|| {
                        Error::Msg("seedvr2 staged tiled upscale: produced no frame".into())
                    })
            }
            _ => Err(Error::Msg(
                "seedvr2 staged: expected a still route for image generation".into(),
            )),
        }
    }

    /// Execute a compiled [`Seedvr2Route`] video upscale with staged VAE/DiT residency,
    /// 1-block `MlxBlockStack` DiT streaming, and composed `VAETiler` / HD spatial tiling.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_video_for_route(
        &self,
        frames: &[Image],
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        route: &Seedvr2Route,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Image>> {
        mlx_gen::video_execution::policy(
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
        let ts = Array::from_f32(TIMESTEP);
        match route {
            Seedvr2Route::VideoTemporalChunked {
                chunk_frames,
                overlap_frames,
                chunks,
            } => {
                if chunks.is_empty() {
                    return Ok(Vec::new());
                }
                mlx_gen::video_execution::policy(
                    "seedvr2_video_chunks",
                    serde_json::json!({
                        "chunk":chunk_frames,"overlap":overlap_frames,"staged":true,
                        "plan":format!("{chunks:?}"),"dtype":format!("{:?}",self.dtype),
                        "quant_bits":self.quant_bits,"softness_bits":softness.to_bits()
                    }),
                );
                let total_chunks = chunks.len();
                let effective =
                    resolve_effective_vae_tiling(self.residency.vae_tiling.as_ref(), width, height);
                let mut out: Vec<Image> = Vec::with_capacity(frames.len());
                // Complete each temporal chunk's staged Encode -> Denoise -> Decode lifecycle
                // before advancing so unified-memory intermediates remain bounded to O(1 chunk).
                run_staged_video_units(
                    chunks,
                    |_idx, &c| {
                        let (noise, cond) = self.with_vae(
                            Some(cancel),
                            |vae| {
                                if cancel.is_cancelled() {
                                    return Err(Error::Canceled);
                                }
                                let clip = preprocess_video_chunk(
                                    frames, c.start, c.len, width, height, softness, self.dtype,
                                )?;
                                let latent = vae.encode(&clip)?;
                                let sh = latent.shape();
                                let key = random::key(seed)?;
                                mlx_gen::video_execution::draw_current(
                                    "seedvr2_same_seed_per_chunk_or_tile",
                                    seed,
                                );
                                mlx_gen::video_execution::sampling(
                                    "seedvr2",
                                    "one_step_euler",
                                    "flow_velocity",
                                    serde_json::json!({"timestep_bits":TIMESTEP.to_bits()}),
                                );
                                mlx_gen::video_execution::schedule("seedvr2", &[1.0, 0.0]);
                                let noise = random::normal::<f32>(
                                    &[1, 16, sh[2], sh[3], sh[4]],
                                    None,
                                    None,
                                    Some(&key),
                                )?
                                .as_dtype(self.dtype)?;
                                let cond = Seedvr2Pipeline::condition(&latent)?;
                                Ok((noise, cond))
                            },
                            |(n, c)| {
                                MlxExecPolicy::new().materialize_all([n, c])?;
                                Ok(())
                            },
                        )?;
                        let bytes = noise.nbytes() + cond.nbytes();
                        Ok(self.stats.track_device_intermediate((noise, cond), bytes))
                    },
                    |idx, _c, encoded| {
                        let denoised = self.with_dit(
                            Some(cancel),
                            |dit| {
                                let out_cell: RefCell<Option<Array>> = RefCell::new(None);
                                let mut chunk_progress = |p: Progress| match p {
                                    Progress::Step { .. } => on_progress(Progress::Step {
                                        current: (idx + 1) as u32,
                                        total: total_chunks as u32,
                                    }),
                                    other => on_progress(other),
                                };
                                let mut post_step =
                                    |_info: &DriverStepInfo,
                                     latents: Array|
                                     -> gen_core::Result<Array> {
                                        *out_cell.borrow_mut() = Some(latents.clone());
                                        Ok(latents)
                                    };
                                Seedvr2Pipeline::run_driver_units(
                                    1,
                                    width,
                                    height,
                                    seed,
                                    cancel,
                                    |_u, _cur| Ok(encoded.0.clone()),
                                    |_u, noise| {
                                        self.dit_forward_recorded(
                                            dit,
                                            noise,
                                            &encoded.1,
                                            &self.neg_embed,
                                            &ts,
                                            cancel,
                                        )
                                    },
                                    &mut post_step,
                                    &mut chunk_progress,
                                )?;
                                out_cell.into_inner().ok_or_else(|| {
                                    Error::Msg("seedvr2 staged chunk: produced no latent".into())
                                })
                            },
                            |l| {
                                MlxExecPolicy::new().materialize_all([l])?;
                                Ok(())
                            },
                        )?;
                        let bytes = denoised.nbytes();
                        let tracked = self.stats.track_device_intermediate(denoised, bytes);
                        drop(encoded);
                        mlx_rs::memory::clear_cache();
                        Ok(tracked)
                    },
                    |_idx, &c, denoised| {
                        self.with_vae(
                            Some(cancel),
                            |vae| {
                                if cancel.is_cancelled() {
                                    return Err(Error::Canceled);
                                }
                                let decoded = decode_crop_5d_with_tiling(
                                    vae,
                                    &denoised,
                                    height,
                                    width,
                                    effective.as_ref(),
                                    Some(cancel),
                                    Some(&self.stats),
                                )?;
                                let real_count = video::real_frame_count(c.start, c.len, n);
                                let style = preprocess_video_chunk(
                                    frames, c.start, real_count, width, height, softness,
                                    self.dtype,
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
                            },
                            |_| Ok(()),
                        )?;
                        drop(denoised);
                        mlx_rs::memory::clear_cache();
                        Ok(())
                    },
                )?;
                Ok(out)
            }
            Seedvr2Route::VideoPerFrame { .. } => {
                let total = frames.len();
                let effective =
                    resolve_effective_vae_tiling(self.residency.vae_tiling.as_ref(), width, height);
                let mut out = Vec::with_capacity(total);
                // Complete each frame's staged Encode -> Denoise -> Decode lifecycle before
                // advancing so unified-memory intermediates remain bounded to O(1 frame).
                run_staged_video_units(
                    frames,
                    |_idx, frame| {
                        let (noise, cond) = self.with_vae(
                            Some(cancel),
                            |vae| {
                                if cancel.is_cancelled() {
                                    return Err(Error::Canceled);
                                }
                                let processed =
                                    preprocess_image(frame, width, height, softness, self.dtype)?;
                                let latent = vae.encode(&processed)?;
                                let sh = latent.shape();
                                let key = random::key(seed)?;
                                mlx_gen::video_execution::draw_current(
                                    "seedvr2_same_seed_per_chunk_or_tile",
                                    seed,
                                );
                                mlx_gen::video_execution::sampling(
                                    "seedvr2",
                                    "one_step_euler",
                                    "flow_velocity",
                                    serde_json::json!({"timestep_bits":TIMESTEP.to_bits()}),
                                );
                                mlx_gen::video_execution::schedule("seedvr2", &[1.0, 0.0]);
                                let noise = random::normal::<f32>(
                                    &[1, 16, sh[2], sh[3], sh[4]],
                                    None,
                                    None,
                                    Some(&key),
                                )?
                                .as_dtype(self.dtype)?;
                                let cond = Seedvr2Pipeline::condition(&latent)?;
                                Ok((noise, cond))
                            },
                            |(n, c)| {
                                MlxExecPolicy::new().materialize_all([n, c])?;
                                Ok(())
                            },
                        )?;
                        let bytes = noise.nbytes() + cond.nbytes();
                        Ok(self.stats.track_device_intermediate((noise, cond), bytes))
                    },
                    |idx, _frame, encoded| {
                        let denoised = self.with_dit(
                            Some(cancel),
                            |dit| {
                                let out_cell: RefCell<Option<Array>> = RefCell::new(None);
                                let mut frame_progress = |p: Progress| match p {
                                    Progress::Step { .. } => on_progress(Progress::Step {
                                        current: (idx + 1) as u32,
                                        total: total as u32,
                                    }),
                                    other => on_progress(other),
                                };
                                let mut post_step =
                                    |_info: &DriverStepInfo,
                                     latents: Array|
                                     -> gen_core::Result<Array> {
                                        *out_cell.borrow_mut() = Some(latents.clone());
                                        Ok(latents)
                                    };
                                Seedvr2Pipeline::run_driver_units(
                                    1,
                                    width,
                                    height,
                                    seed,
                                    cancel,
                                    |_u, _cur| Ok(encoded.0.clone()),
                                    |_u, noise| {
                                        self.dit_forward_recorded(
                                            dit,
                                            noise,
                                            &encoded.1,
                                            &self.neg_embed,
                                            &ts,
                                            cancel,
                                        )
                                    },
                                    &mut post_step,
                                    &mut frame_progress,
                                )?;
                                out_cell.into_inner().ok_or_else(|| {
                                    Error::Msg("seedvr2 staged frame: produced no latent".into())
                                })
                            },
                            |l| {
                                MlxExecPolicy::new().materialize_all([l])?;
                                Ok(())
                            },
                        )?;
                        let bytes = denoised.nbytes();
                        let tracked = self.stats.track_device_intermediate(denoised, bytes);
                        drop(encoded);
                        mlx_rs::memory::clear_cache();
                        Ok(tracked)
                    },
                    |_idx, frame, denoised| {
                        let img = self.with_vae(
                            Some(cancel),
                            |vae| {
                                if cancel.is_cancelled() {
                                    return Err(Error::Canceled);
                                }
                                let processed =
                                    preprocess_image(frame, width, height, softness, self.dtype)?;
                                let decoded = decode_crop_5d_with_tiling(
                                    vae,
                                    &denoised,
                                    height,
                                    width,
                                    effective.as_ref(),
                                    Some(cancel),
                                    Some(&self.stats),
                                )?
                                .take_axis(Array::from_int(0), 2)?;
                                let style = processed
                                    .take_axis(
                                        Array::from_slice(
                                            &(0..height).collect::<Vec<i32>>(),
                                            &[height],
                                        ),
                                        2,
                                    )?
                                    .take_axis(
                                        Array::from_slice(
                                            &(0..width).collect::<Vec<i32>>(),
                                            &[width],
                                        ),
                                        3,
                                    )?;
                                let corrected = color::apply_color_correction(
                                    &decoded.as_dtype(Dtype::Float32)?,
                                    &style.as_dtype(Dtype::Float32)?,
                                    LUMINANCE_WEIGHT,
                                )?;
                                decoded_to_image(&corrected)
                            },
                            |_| Ok(()),
                        )?;
                        drop(denoised);
                        mlx_rs::memory::clear_cache();
                        out.push(img);
                        Ok(())
                    },
                )?;
                Ok(out)
            }
            Seedvr2Route::VideoSpatialTiled {
                overlap_px,
                tiles_per_frame,
                ..
            } => {
                let tile_h = tiles_per_frame
                    .iter()
                    .map(|t| t.y1 - t.y0)
                    .max()
                    .unwrap_or(height);
                let tile_w = tiles_per_frame
                    .iter()
                    .map(|t| t.x1 - t.x0)
                    .max()
                    .unwrap_or(width);
                if frames.len() >= video::MIN_CHUNK_FRAMES as usize {
                    if let ChunkPlan::Chunked(chunk_frames) = video::plan_chunk_size_with(
                        self.weights_bytes,
                        tile_h,
                        tile_w,
                        video::safe_budget_gib(),
                    ) {
                        return self.generate_video_temporal_spatial_tiled(
                            frames,
                            width,
                            height,
                            seed,
                            softness,
                            chunk_frames,
                            video::DEFAULT_OVERLAP,
                            *overlap_px,
                            tiles_per_frame,
                            cancel,
                            on_progress,
                        );
                    }
                }
                let total = frames.len() as u32;
                let mut out = Vec::with_capacity(frames.len());
                for (i, f) in frames.iter().enumerate() {
                    if cancel.is_cancelled() {
                        return Err(Error::Canceled);
                    }
                    let processed =
                        preprocess_image(f, width, height, softness, self.dtype)?.expand_dims(2)?;
                    let decoded = self.run_clip_tiled_with_plan(
                        &processed,
                        seed,
                        *overlap_px,
                        tiles_per_frame,
                        &self.neg_embed,
                        cancel,
                        &mut |_, _| {},
                    )?;
                    let imgs = frames_from_decoded_with_cancel(&decoded, &processed, 1, cancel)?;
                    out.push(imgs.into_iter().next().ok_or_else(|| {
                        Error::Msg("seedvr2 staged tiled upscale: produced no frame".into())
                    })?);
                    on_progress(Progress::Step {
                        current: i as u32 + 1,
                        total,
                    });
                    if cancel.is_cancelled() {
                        return Err(Error::Canceled);
                    }
                }
                Ok(out)
            }
            _ => Err(Error::Msg(
                "seedvr2 staged: expected a video route for video clip generation".into(),
            )),
        }
    }

    /// Compose temporal chunking (`plan_chunks` + overlap cross-fade) with HD spatial tiling
    /// ([`Self::run_clip_tiled_with_plan`]), staged VAE/DiT residency, and 1-block DiT streaming.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_video_temporal_spatial_tiled(
        &self,
        frames: &[Image],
        width: i32,
        height: i32,
        seed: u64,
        softness: f32,
        chunk_frames: i32,
        overlap_frames: i32,
        spatial_overlap: i32,
        spatial_plan: &[video::SpatialTile],
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Vec<Image>> {
        let n = frames.len() as i32;
        if n == 0 {
            return Ok(Vec::new());
        }
        let chunks = video::plan_chunks(n, chunk_frames, overlap_frames);
        mlx_gen::video_execution::policy(
            "seedvr2_temporal_spatial_tiled",
            serde_json::json!({
                "chunk": chunk_frames,
                "overlap_frames": overlap_frames,
                "spatial_overlap": spatial_overlap,
                "tiles": spatial_plan.len(),
                "chunks": chunks.len(),
                "staged": true,
            }),
        );
        let total = chunks.len() as u32;
        let mut out = Vec::with_capacity(frames.len());
        for (idx, c) in chunks.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
            let clip = preprocess_video_chunk(
                frames, c.start, c.len, width, height, softness, self.dtype,
            )?;
            let decoded = self.run_clip_tiled_with_plan(
                &clip,
                seed,
                spatial_overlap,
                spatial_plan,
                &self.neg_embed,
                cancel,
                &mut |_, _| {},
            )?;
            let real_count = video::real_frame_count(c.start, c.len, n);
            let chunk_imgs = frames_from_decoded_with_cancel(&decoded, &clip, real_count, cancel)?;
            video::assemble_overlap_chunk(&mut out, c.start, chunk_imgs, n, overlap_frames);
            on_progress(Progress::Step {
                current: idx as u32 + 1,
                total,
            });
            if cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
        }
        Ok(out)
    }
}

struct TileFoldAccumulator {
    height: i32,
    width: i32,
    row_len: usize,
    acc: Option<Array>,
    wsum: Option<Array>,
    row_acc: Option<Array>,
    row_wsum: Option<Array>,
}

impl TileFoldAccumulator {
    fn new(plan: &[video::SpatialTile], height: i32, width: i32) -> Self {
        let row_len = plan
            .first()
            .map(|first| plan.iter().filter(|t| t.y0 == first.y0).count().max(1))
            .unwrap_or(1);
        Self {
            height,
            width,
            row_len,
            acc: None,
            wsum: None,
            row_acc: None,
            row_wsum: None,
        }
    }

    fn push_tile(
        &mut self,
        tile_idx: usize,
        t: &video::SpatialTile,
        weighted: Array,
        weight: Array,
    ) -> Result<()> {
        let (th, tw) = (t.y1 - t.y0, t.x1 - t.x0);
        self.row_acc = Some(accumulate_along_axis(
            self.row_acc.take(),
            &weighted,
            4,
            t.x0,
            tw,
            self.width,
        )?);
        self.row_wsum = Some(accumulate_along_axis(
            self.row_wsum.take(),
            &weight,
            4,
            t.x0,
            tw,
            self.width,
        )?);
        if (tile_idx + 1).is_multiple_of(self.row_len) {
            let strip = self.row_acc.take().expect("the row opened above");
            let strip_weight = self.row_wsum.take().expect("the row opened above");
            self.acc = Some(accumulate_along_axis(
                self.acc.take(),
                &strip,
                3,
                t.y0,
                th,
                self.height,
            )?);
            self.wsum = Some(accumulate_along_axis(
                self.wsum.take(),
                &strip_weight,
                3,
                t.y0,
                th,
                self.height,
            )?);
        }
        let live: Vec<&Array> = [
            self.row_acc.as_ref(),
            self.row_wsum.as_ref(),
            self.acc.as_ref(),
            self.wsum.as_ref(),
        ]
        .into_iter()
        .flatten()
        .collect();
        MlxExecPolicy::new().materialize_all(live)?;
        Ok(())
    }

    fn finish(self) -> Result<Array> {
        if self.row_acc.is_some() || self.row_wsum.is_some() {
            return Err(Error::Msg(
                "seedvr2 tiled upscale: the tile plan left a row unclosed — it is not the row-major \
                 product grid `plan_spatial_tiles` emits"
                    .into(),
            ));
        }
        let acc = self
            .acc
            .ok_or_else(|| Error::Msg("seedvr2 tiled upscale: plan had no tiles".into()))?;
        let wsum = self
            .wsum
            .ok_or_else(|| Error::Msg("seedvr2 tiled upscale: plan had no tiles".into()))?;
        Ok(divide(&acc, &wsum)?)
    }
}

/// Fold each tile's weighted decode into the full frame, **x axis first** (sc-18320).
#[cfg(test)]
fn fold_spatial_tiles(
    plan: &[video::SpatialTile],
    height: i32,
    width: i32,
    mut weighted_tile: impl FnMut(&video::SpatialTile) -> Result<(Array, Array)>,
    on_step: &mut dyn FnMut(usize, usize),
) -> Result<Array> {
    let n_tiles = plan.len();
    let mut fold = TileFoldAccumulator::new(plan, height, width);
    for (tile_idx, t) in plan.iter().enumerate() {
        let (weighted, weight) = weighted_tile(t)?;
        fold.push_tile(tile_idx, t, weighted, weight)?;
        on_step(tile_idx + 1, n_tiles);
    }
    fold.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The **predecessor assembly**, verbatim: every weighted tile *and* its feather weight padded to
    /// the full frame, added into two full-frame accumulators, divided once at the end. A copy, not a
    /// refactor — grading the fold against a paraphrase of itself would prove nothing.
    fn pad_to_full_reference(
        plan: &[video::SpatialTile],
        height: i32,
        width: i32,
        mut weighted_tile: impl FnMut(&video::SpatialTile) -> Result<(Array, Array)>,
    ) -> Result<Array> {
        let mut acc: Option<Array> = None;
        let mut wsum: Option<Array> = None;
        for t in plan {
            let (weighted, weight) = weighted_tile(t)?;
            let pad_spec = [
                (0, 0),
                (0, 0),
                (0, 0),
                (t.y0, height - t.y1),
                (t.x0, width - t.x1),
            ];
            let wdec = mlx_rs::ops::pad(&weighted, &pad_spec[..], None, None)?;
            let wpad = mlx_rs::ops::pad(&weight, &pad_spec[..], None, None)?;
            acc = Some(match acc {
                Some(a) => mlx_rs::ops::add(&a, &wdec)?,
                None => wdec,
            });
            wsum = Some(match wsum {
                Some(a) => mlx_rs::ops::add(&a, &wpad)?,
                None => wpad,
            });
            MlxExecPolicy::new()
                .materialize_all([acc.as_ref().unwrap(), wsum.as_ref().unwrap()])?;
        }
        Ok(divide(acc.expect("≥1 tile"), wsum.expect("≥1 tile"))?)
    }

    /// sc-18320: the x-then-y fold must reproduce the pad-every-tile-to-the-full-frame assembly it
    /// replaced, on a **ragged** multi-row grid, with the shipped feather weights and a
    /// position-dependent per-tile "decode" that differs between neighbours (so the feather weights
    /// and their accumulated normalizer are both load-bearing — a mis-placed tile, a dropped weight,
    /// or a row closed at the wrong index cannot pass by reconstructing an identity).
    #[test]
    fn spatial_fold_matches_the_pad_to_full_assembly() {
        let (height, width, tile, overlap) = (200, 296, 128, 32);
        let plan = video::plan_spatial_tiles(height, width, tile, overlap);
        let rows = plan.iter().filter(|t| t.x0 == 0).count();
        let cols = plan.iter().filter(|t| t.y0 == 0).count();
        assert!(
            rows > 1 && cols > 1 && plan.len() == rows * cols,
            "the fixture must be a genuine multi-row product grid, got {rows}×{cols} for {} tiles",
            plan.len()
        );
        // `tile_axis` keeps every tile full-size and shifts the LAST one back to land on the edge, so
        // the trailing row/column overlaps its neighbour by more than `overlap`. That irregular stride
        // is the fixture's raggedness — a fold that assumed a uniform stride would place it wrong.
        let last = plan.last().expect("a non-empty plan");
        assert_eq!((last.y1, last.x1), (height, width), "the plan must cover");
        assert!(
            plan.iter()
                .any(|t| t.y0 > 0 && t.y0 % (tile - overlap) != 0)
                || plan
                    .iter()
                    .any(|t| t.x0 > 0 && t.x0 % (tile - overlap) != 0),
            "the fixture must include a shifted-back edge tile"
        );

        // Position-dependent and tile-dependent: value varies with absolute (y, x) AND carries a
        // per-tile offset, so overlapping tiles disagree exactly where the feather blends them.
        let tile_fn = |t: &video::SpatialTile| -> Result<(Array, Array)> {
            let (th, tw) = (t.y1 - t.y0, t.x1 - t.x0);
            let values: Vec<f32> = (0..3 * th * tw)
                .map(|i| {
                    let channel = i / (th * tw);
                    let y = t.y0 + (i / tw % th);
                    let x = t.x0 + (i % tw);
                    ((y as f32) * 0.013 + (x as f32) * 0.007 + (channel as f32) * 0.11).sin()
                        + (t.y0 + t.x0) as f32 * 1e-3
                })
                .collect();
            let decoded = Array::from_slice(&values, &[1, 3, 1, th, tw]);
            let wvec = video::feather_weight(
                th,
                tw,
                t.y0 > 0,
                t.y1 < height,
                t.x0 > 0,
                t.x1 < width,
                overlap,
            );
            let weight = Array::from_slice(&wvec, &[1, 1, 1, th, tw]);
            Ok((multiply(&decoded, &weight)?, weight))
        };

        let reference = pad_to_full_reference(&plan, height, width, tile_fn).unwrap();
        let mut steps = Vec::new();
        let folded = fold_spatial_tiles(&plan, height, width, tile_fn, &mut |done, total| {
            steps.push((done, total))
        })
        .unwrap();
        reference.eval().unwrap();
        folded.eval().unwrap();

        assert_eq!(folded.shape(), &[1, 3, 1, height, width]);
        assert_eq!(folded.shape(), reference.shape());
        let max = folded
            .as_slice::<f32>()
            .iter()
            .zip(reference.as_slice::<f32>())
            .map(|(l, r)| (l - r).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max < 1e-5,
            "the fold moved the assembled frame: max|Δ|={max:.3e}"
        );
        // F-164 liveness is unchanged: one report per tile, 1-based, against the tile count.
        assert_eq!(
            steps,
            (1..=plan.len())
                .map(|i| (i, plan.len()))
                .collect::<Vec<_>>()
        );
    }

    /// sc-18320: the fold closes a row exactly at the grid's row boundaries.
    ///
    /// `row_len` is derived from the plan (count of tiles sharing the first tile's `y0`) rather than
    /// recomputed from geometry, so pin that derivation against what `plan_spatial_tiles` actually
    /// emits: x varies fastest, and `(idx + 1) % row_len == 0` must hold exactly for the tiles that
    /// end a row. Closing a row early would fold a partial strip into the frame at the wrong offset.
    /// A **non-square** grid is load-bearing here — it is what separates a correct derivation from one
    /// that counted rows instead of columns.
    #[test]
    fn spatial_fold_row_boundaries_match_the_plan_grid() {
        let (height, width, tile, overlap) = (200, 296, 128, 32);
        let plan = video::plan_spatial_tiles(height, width, tile, overlap);
        let row_len = plan
            .first()
            .map(|first| plan.iter().filter(|t| t.y0 == first.y0).count().max(1))
            .unwrap_or(1);
        let rows = plan.iter().filter(|t| t.x0 == plan[0].x0).count();
        assert_ne!(rows, row_len, "the grid must not be square");
        assert_eq!(
            rows * row_len,
            plan.len(),
            "the plan must be a product grid"
        );
        for (idx, t) in plan.iter().enumerate() {
            assert_eq!(
                (idx + 1) % row_len == 0,
                t.x1 == width,
                "tile {idx} at x[{}, {}) disagrees with the row boundary",
                t.x0,
                t.x1
            );
        }
    }

    /// sc-18320: a plan that is not the row-major product grid leaves a row open, and the trailing
    /// band would vanish from BOTH accumulators — so the divide would still succeed and quietly return
    /// a frame missing its last strip. Refuse instead. Cannot happen with `plan_spatial_tiles` today;
    /// the guard exists because `row_len` is derived from the plan's layout rather than handed down by
    /// the loop bounds, so a future plan shape could silently violate it.
    #[test]
    fn spatial_fold_refuses_a_plan_that_leaves_a_row_open() {
        let (height, width) = (200, 296);
        let mut plan = video::plan_spatial_tiles(height, width, 128, 32);
        plan.pop().expect("a non-empty plan");
        let result = fold_spatial_tiles(
            &plan,
            height,
            width,
            |t| {
                let (th, tw) = (t.y1 - t.y0, t.x1 - t.x0);
                let ones = vec![1.0f32; (3 * th * tw) as usize];
                let weight = vec![1.0f32; (th * tw) as usize];
                Ok((
                    Array::from_slice(&ones, &[1, 3, 1, th, tw]),
                    Array::from_slice(&weight, &[1, 1, 1, th, tw]),
                ))
            },
            &mut |_, _| {},
        );
        assert!(
            matches!(result, Err(Error::Msg(ref m)) if m.contains("left a row unclosed")),
            "an incomplete grid must be refused, got {result:?}"
        );
    }

    /// sc-18320: a cancel raised by the tile closure aborts the fold rather than being swallowed by
    /// the accumulation, and no progress is reported for the tile that never completed.
    #[test]
    fn spatial_fold_propagates_a_tile_failure_without_reporting_it() {
        let (height, width) = (200, 296);
        let plan = video::plan_spatial_tiles(height, width, 128, 32);
        let mut steps = 0usize;
        let result = fold_spatial_tiles(
            &plan,
            height,
            width,
            |_| Err(Error::Canceled),
            &mut |_, _| steps += 1,
        );
        assert!(matches!(result, Err(Error::Canceled)));
        assert_eq!(steps, 0);
    }

    /// The raw checkpoint keys of one shared block's attention (stored once under `.all`), at the
    /// given shapes, in fp16 (the dtype the real file stores). Values are random so buffers are
    /// genuinely materialized (MLX `full`/broadcast outputs can be stride-0 views); the RNG is
    /// explicitly keyed — the process-global RNG state binds to the first test thread's Metal
    /// stream and panics later tests with "There is no Stream(gpu, 0) in current thread".
    fn synth_shared_attn_block(w: &mut Weights, idx: i32, dim: i32, heads: i32, head_dim: i32) {
        let qkv = 3 * heads * head_dim;
        for (i, (name, shape)) in [
            ("proj_qkv.all.weight", vec![qkv, dim]),
            ("proj_out.all.weight", vec![dim, dim]),
            ("proj_out.all.bias", vec![dim]),
            ("norm_q.all.weight", vec![head_dim]),
            ("norm_k.all.weight", vec![head_dim]),
        ]
        .into_iter()
        .enumerate()
        {
            let key = random::key((idx as u64) << 8 | i as u64).unwrap();
            let a = random::normal::<f32>(&shape, None, None, Some(&key))
                .unwrap()
                .as_dtype(Dtype::Float16)
                .unwrap();
            a.eval().unwrap();
            w.insert(format!("blocks.{idx}.attn.{name}"), a);
        }
    }

    /// F-012 pin: `Seedvr2Pipeline::load`'s cast-then-convert order makes the duplicated
    /// `_vid`/`_txt` keys of a shared block share ONE materialized buffer, where the previous
    /// convert-then-cast order materialized two (each key got its own `as_dtype` node).
    #[test]
    fn cast_then_convert_shares_one_buffer_for_duplicated_keys() {
        let mut raw = Weights::empty();
        synth_shared_attn_block(&mut raw, 10, 64, 2, 32);

        // Exercise the exact preparation function used by `Seedvr2Pipeline::load`.
        let shared = prepare_dit(&raw, Dtype::Float32).unwrap();
        for sub in ["proj_qkv", "proj_out"] {
            let v = shared
                .require(&format!("blocks.10.attn.{sub}_vid.weight"))
                .unwrap();
            let t = shared
                .require(&format!("blocks.10.attn.{sub}_txt.weight"))
                .unwrap();
            assert_eq!(
                v.as_slice::<f32>().as_ptr(),
                t.as_slice::<f32>().as_ptr(),
                "{sub}: _vid/_txt must share one buffer after cast-then-convert"
            );
        }

        // the pre-F-012 order (convert, then per-key cast) demonstrably duplicates the buffer —
        // this is the waste the reorder removes; if MLX ever starts CSE-ing identical cast nodes
        // this assertion (not the fix) is what becomes stale.
        let dup = cast_weights(&convert::convert_dit(&raw).unwrap(), Dtype::Float32).unwrap();
        let v = dup.require("blocks.10.attn.proj_qkv_vid.weight").unwrap();
        let t = dup.require("blocks.10.attn.proj_qkv_txt.weight").unwrap();
        assert_ne!(
            v.as_slice::<f32>().as_ptr(),
            t.as_slice::<f32>().as_ptr(),
            "convert-then-cast materializes two buffers (the F-012 waste)"
        );
    }

    #[test]
    fn prepare_dit_preserves_file_backed_projection_across_shared_streams() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shared.safetensors");
        let base = "blocks.10.attn.proj_out.all";
        let header = serde_json::json!({
            (format!("{base}.weight")): {
                "dtype": "F8_E4M3", "shape": [4, 4], "data_offsets": [0, 16]
            },
            (format!("{base}.weight_scale")): {
                "dtype": "F32", "shape": [], "data_offsets": [16, 20]
            }
        });
        let mut header = serde_json::to_vec(&header).unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend([0x38u8; 16]);
        let scale = 0.251_234_56_f32;
        bytes.extend(scale.to_le_bytes());
        std::fs::write(&path, bytes).unwrap();

        let scope = mlx_gen::gen_core::CheckpointReceiptScope::default();
        let prepared = scope
            .with(|| prepare_dit(&Weights::from_file(&path).unwrap(), Dtype::Bfloat16))
            .unwrap();
        let vid_key = "blocks.10.attn.proj_out_vid.weight";
        let txt_key = "blocks.10.attn.proj_out_txt.weight";
        if mlx_gen::metal_available() {
            let vid = prepared.source_projection(vid_key).unwrap().unwrap();
            let txt = prepared.source_projection(txt_key).unwrap().unwrap();
            let vid = vid.operands();
            let txt = txt.operands();
            assert_eq!(vid[0].1.as_slice::<u8>(), &[0x38; 16]);
            assert_eq!(
                vid[0].1.as_slice::<u8>().as_ptr(),
                txt[0].1.as_slice::<u8>().as_ptr()
            );
            assert_eq!(vid[1].1.as_slice::<f32>(), &[scale]);
            assert_eq!(txt[1].1.as_slice::<f32>(), &[scale]);
        } else {
            assert_eq!(prepared.peek(vid_key).unwrap().dtype(), Dtype::Bfloat16);
            assert_eq!(prepared.peek(txt_key).unwrap().dtype(), Dtype::Bfloat16);
        }
        prepared.materialize().unwrap();
        let facts = scope.facts().expect("a measured physical projection");
        assert_eq!(facts.receipt().tensor_count, 1);
        assert_eq!(facts.receipt().source_bytes, 20);
    }

    /// F-012 measurement harness (synthetic tensors at the real 3B shapes — the real weights are
    /// multi-GB and not fetched in CI): resident bytes of the 22 shared blocks' attention tensors
    /// under the old (convert→cast) vs new (cast→convert) order, at bf16 (the default load dtype).
    /// Expected: old ≈ 2.31 GB, new ≈ 1.15 GB, delta ≈ 1.15 GB. `#[ignore]`: allocates ~3.5 GB
    /// transiently; run manually with
    /// `cargo test --locked -p mlx-gen-seedvr2 --lib f012 -- --ignored --nocapture`.
    #[test]
    #[ignore = "multi-GB measurement harness; run manually with --ignored"]
    fn f012_measure_3b_shared_attn_resident_bytes() {
        use mlx_rs::memory::{clear_cache, get_active_memory};

        // The 3B config: vid_dim 2560, 20 heads × 128, layers 10..32 shared (22 blocks).
        let mut raw = Weights::empty();
        for idx in 10..32 {
            synth_shared_attn_block(&mut raw, idx, 2560, 20, 128);
        }
        // one shared-block attn set = qkv (3·2560·2560) + out (2560²+2560) + 2 norms (128 each)
        let per_block_params: usize = 3 * 2560 * 2560 + 2560 * 2560 + 2560 + 128 + 128;
        let shared_bytes_bf16 = 22 * per_block_params * 2; // 1_153_557_504 ≈ 1.15 GB

        let eval_all = |w: &Weights| {
            let arrays: Vec<&Array> = w.keys().map(|k| w.get(k).unwrap()).collect();
            MlxExecPolicy::new().materialize_all(arrays).unwrap();
        };

        clear_cache();
        let base = get_active_memory();
        let old = cast_weights(&convert::convert_dit(&raw).unwrap(), Dtype::Bfloat16).unwrap();
        eval_all(&old);
        clear_cache();
        let old_bytes = get_active_memory().saturating_sub(base);
        drop(old);
        clear_cache();

        let base = get_active_memory();
        let new = convert::convert_dit(&cast_weights(&raw, Dtype::Bfloat16).unwrap()).unwrap();
        eval_all(&new);
        clear_cache();
        let new_bytes = get_active_memory().saturating_sub(base);

        eprintln!(
            "[F-012] shared-attn resident: old(convert→cast)={old_bytes} B ({:.3} GB)  \
             new(cast→convert)={new_bytes} B ({:.3} GB)  delta={} B ({:.3} GB)  \
             expected shared set={shared_bytes_bf16} B",
            old_bytes as f64 / 1e9,
            new_bytes as f64 / 1e9,
            old_bytes.saturating_sub(new_bytes),
            old_bytes.saturating_sub(new_bytes) as f64 / 1e9,
        );
        let tol = shared_bytes_bf16 / 20; // 5% allocator-granularity slack
        assert!(
            new_bytes.abs_diff(shared_bytes_bf16) < tol,
            "new order must hold ~one bf16 copy: {new_bytes} vs {shared_bytes_bf16}"
        );
        assert!(
            old_bytes
                .saturating_sub(new_bytes)
                .abs_diff(shared_bytes_bf16)
                < tol,
            "reorder must save ~one bf16 copy (~1.15 GB): old {old_bytes} new {new_bytes}"
        );
    }
}

#[cfg(test)]
mod driver_conformance_tests {
    use super::*;
    use mlx_gen::driver::conformance::{verify_driver_conformance, ConformanceCase};

    fn make_constant(val: f32) -> Array {
        Array::from_slice(&[val; 16 * 2 * 2], &[1, 16, 1, 2, 2])
    }

    fn eval_and_vec(a: &Array) -> Vec<f32> {
        a.eval().unwrap();
        a.as_slice::<f32>().to_vec()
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
                Box::new(Seedvr2Driver::for_units(4, |_step, noise: &Array| {
                    Ok(multiply(noise, Array::from_f32(0.25))?)
                }))
            },
            make_initial: || make_constant(1.0),
            latents_equal: |a, b| {
                let va = eval_and_vec(a);
                let vb = eval_and_vec(b);
                va.len() == vb.len() && va.iter().zip(vb).all(|(x, y)| x.to_bits() == y.to_bits())
            },
        })
        .expect("MLX Seedvr2Driver passes Tier 0 conformance");
        assert_eq!(report.driver_id, "mlx_seedvr2");
        assert_eq!(report.total_steps, 4);
        assert!(report.verified_cancellation);
    }

    #[test]
    fn seedvr2_driver_computes_one_step_euler_restoration_and_unit_cancellation() {
        // 1-step Euler: x_clean = noise - dit_out -> 1.0 - 0.375 = 0.625.
        let driver = Seedvr2Driver::for_units(1, |_unit, _noise: &Array| Ok(make_constant(0.375)));
        let cancel = CancelFlag::new();
        let mut st = DriverRunState::new();
        let mut on_progress = |_| {};
        let mut hooks = StepHooks::new(&mut on_progress);
        let out = run_mlx_driver_slices(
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
        let BoundaryState::XSigma(arr) = out else {
            panic!("expected XSigma");
        };
        let vals = eval_and_vec(&arr);
        assert!(vals.iter().all(|&v| (v - 0.625).abs() < 1e-6));

        // Mid-unit cancel on 1-step restoration stops cleanly after step progress emits.
        let c1 = CancelFlag::new();
        let c1_hook = c1.clone();
        let mut st1 = DriverRunState::new();
        let mut ticks = 0usize;
        let mut on_p1 = |_: Progress| {
            ticks += 1;
            c1_hook.cancel();
        };
        let mut hooks1 = StepHooks::new(&mut on_p1);
        let canceled = run_mlx_driver_slices(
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
        assert!(matches!(canceled, Err(Error::Canceled)));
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

        let vae_bytes = 500_000_000usize;
        let dit_bytes = 14_500_000_000usize;
        assert_eq!(
            resident.effective_weights_bytes(vae_bytes, dit_bytes, 36),
            vae_bytes + dit_bytes
        );
        assert!(staged_streamed.effective_weights_bytes(vae_bytes, dit_bytes, 36) < 1_300_000_000);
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
    fn resolve_effective_vae_tiling_engages_automatically_above_vae_safe_cap() {
        assert!(resolve_effective_vae_tiling(None, 1024, 1024).is_none());
        assert!(resolve_effective_vae_tiling(None, 1536, 1536).is_none());
        let hd = resolve_effective_vae_tiling(None, 1920, 1080)
            .expect("HD width > 1536 must engage VAE tiling");
        let sp = hd.spatial.expect("spatial tiling config");
        assert_eq!(sp.tile_px, video::VAE_SAFE_DECODE_EDGE_PX);
        assert_eq!(sp.overlap_px, video::SPATIAL_OVERLAP);

        let custom = TilingConfig {
            spatial: Some(SpatialTiling {
                tile_px: 512,
                overlap_px: 64,
            }),
            temporal: None,
        };
        let got = resolve_effective_vae_tiling(Some(&custom), 512, 512).unwrap();
        assert_eq!(got.spatial.unwrap().tile_px, 512);
    }

    #[test]
    fn spatial_fold_handles_multi_frame_temporal_chunk_5d() {
        let (frames, height, width, tile, overlap) = (8, 96, 128, 64, 16);
        let plan = video::plan_spatial_tiles(height, width, tile, overlap);
        assert!(plan.len() > 1);
        let mut fold = TileFoldAccumulator::new(&plan, height, width);
        for (idx, t) in plan.iter().enumerate() {
            let (th, tw) = (t.y1 - t.y0, t.x1 - t.x0);
            let mut vals = Vec::with_capacity((3 * frames * th * tw) as usize);
            for c in 0..3 {
                for f in 0..frames {
                    for y in 0..th {
                        for x in 0..tw {
                            vals.push(
                                ((t.y0 + y) as f32 * 0.01
                                    + (t.x0 + x) as f32 * 0.02
                                    + f as f32 * 0.1
                                    + c as f32 * 0.3)
                                    .sin(),
                            );
                        }
                    }
                }
            }
            let decoded = Array::from_slice(&vals, &[1, 3, frames, th, tw]);
            let wvec = video::feather_weight(
                th,
                tw,
                t.y0 > 0,
                t.y1 < height,
                t.x0 > 0,
                t.x1 < width,
                overlap,
            );
            let weight = Array::from_slice(&wvec, &[1, 1, 1, th, tw]);
            let weighted = multiply(&decoded, &weight).unwrap();
            fold.push_tile(idx, t, weighted, weight).unwrap();
        }
        let out = fold.finish().unwrap();
        out.eval().unwrap();
        assert_eq!(out.shape(), &[1, 3, frames, height, width]);
        // Identical position-dependent signal across tiles => folded output reconstructs exact signal.
        let mut expected = Vec::with_capacity((3 * frames * height * width) as usize);
        for c in 0..3 {
            for f in 0..frames {
                for y in 0..height {
                    for x in 0..width {
                        expected.push(
                            (y as f32 * 0.01 + x as f32 * 0.02 + f as f32 * 0.1 + c as f32 * 0.3)
                                .sin(),
                        );
                    }
                }
            }
        }
        let flat = out.reshape(&[-1]).unwrap();
        flat.eval().unwrap();
        let got = flat.as_slice::<f32>();
        assert_eq!(got.len(), expected.len());
        assert!(got.iter().all(|v| v.is_finite()));
        let max_abs_diff = got
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_abs_diff < 1e-5,
            "5-D spatial fold diverged from analytical signal: max_abs_diff={max_abs_diff}"
        );
    }

    #[test]
    fn staged_with_vae_and_with_dit_abort_before_loading_when_cancelled() {
        let staged = Seedvr2StagedPipeline::from_factories(
            Arc::new(|| panic!("with_vae must check cancel before loading VAE")),
            Arc::new(|| panic!("with_dit must check cancel before loading DiT")),
            Array::zeros::<f32>(&[1, 1, 1]).unwrap(),
            Dtype::Float32,
            0,
            Seedvr2ResidencyConfig::staged_streamed(),
        );
        let cancel = CancelFlag::new();
        cancel.cancel();

        let vae_res = staged.with_vae(Some(&cancel), |_| Ok(()), |_| Ok(()));
        assert!(
            matches!(vae_res, Err(Error::Canceled)),
            "expected Canceled from with_vae, got {vae_res:?}"
        );
        let dit_res = staged.with_dit(Some(&cancel), |_| Ok(()), |_| Ok(()));
        assert!(
            matches!(dit_res, Err(Error::Canceled)),
            "expected Canceled from with_dit, got {dit_res:?}"
        );
        let stats = staged.stats();
        assert_eq!(stats.vae_loads, 0);
        assert_eq!(stats.dit_loads, 0);
    }

    #[test]
    fn staged_video_units_bound_peak_device_intermediates_across_chunks_and_frames() {
        // Weights-free verification that `run_staged_video_units` keeps peak unified-memory
        // intermediates O(1 unit) as chunk count (1 vs 3 chunks) and per-frame count (1 vs 4
        // frames) increase, while preserving bit-for-bit assembled output equivalence and zero
        // leaks on cancel.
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
        let encode_chunk_synth = |chunk_start: i32, chunk_len: i32| -> Result<(Array, Array)> {
            let lt = ((chunk_len - 1) / 4) + 1;
            let noise_len = (16 * lt * 4 * 4) as usize;
            let noise_data: Vec<f32> = (0..noise_len)
                .map(|i| ((i as i32 + chunk_start * 13) % 29) as f32 * 0.05)
                .collect();
            let noise = Array::from_slice(&noise_data, &[1, 16, lt, 4, 4]);
            let cond_len = (17 * lt * 4 * 4) as usize;
            let cond = Array::from_slice(
                &vec![(chunk_start as f32 + 1.0) * 0.1; cond_len],
                &[1, 17, lt, 4, 4],
            );
            MlxExecPolicy::new().materialize_all([&noise, &cond])?;
            Ok((noise, cond))
        };
        let denoise_synth = |noise: &Array, cond: &Array| -> Result<Array> {
            let c_idx = Array::from_slice(&(0..16i32).collect::<Vec<_>>(), &[16]);
            let cond_slice = cond.take_axis(c_idx, 1)?;
            let out = subtract(noise, &cond_slice)?;
            MlxExecPolicy::new().materialize_all([&out])?;
            Ok(out)
        };
        let render_chunk_imgs = |latents: &Array, real_count: usize| -> Result<Vec<Image>> {
            let vals: &[f32] = latents.as_slice();
            let mean = vals.iter().copied().sum::<f32>() / vals.len().max(1) as f32;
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
                        let bytes = noise.nbytes() + cond.nbytes();
                        Ok(stats.track_device_intermediate((noise, cond), bytes))
                    },
                    |_idx, _c, encoded| {
                        let _dit = stats.enter_component(false);
                        let denoised = denoise_synth(&encoded.0, &encoded.1)?;
                        let bytes = denoised.nbytes();
                        let tracked = stats.track_device_intermediate(denoised, bytes);
                        drop(encoded);
                        mlx_rs::memory::clear_cache();
                        Ok(tracked)
                    },
                    |_idx, &c, denoised| {
                        let _vae = stats.enter_component(true);
                        let real_count =
                            video::real_frame_count(c.start, c.len, num_frames) as usize;
                        let chunk_imgs = render_chunk_imgs(&denoised, real_count)?;
                        video::assemble_overlap_chunk(&mut out, c.start, chunk_imgs, num_frames, 2);
                        drop(denoised);
                        mlx_rs::memory::clear_cache();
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
            "peak unified-memory intermediates for 3 chunks must equal 1 chunk (O(1 chunk) bound)"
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
                    let bytes = noise.nbytes() + cond.nbytes();
                    Ok::<_, Error>(stats.track_device_intermediate((noise, cond), bytes))
                },
                |_idx, _f, encoded| {
                    let _dit = stats.enter_component(false);
                    let denoised = denoise_synth(&encoded.0, &encoded.1)?;
                    let bytes = denoised.nbytes();
                    let tracked = stats.track_device_intermediate(denoised, bytes);
                    drop(encoded);
                    mlx_rs::memory::clear_cache();
                    Ok::<_, Error>(tracked)
                },
                |_idx, _f, denoised| {
                    let _vae = stats.enter_component(true);
                    let _imgs = render_chunk_imgs(&denoised, 1)?;
                    drop(denoised);
                    mlx_rs::memory::clear_cache();
                    Ok::<_, Error>(())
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
            "per-frame peak unified-memory intermediates for 4 frames must equal 1 frame"
        );

        // Mid-clip cancellation releases all tracked intermediates cleanly.
        let cancel_stats = Seedvr2StageStats::default();
        let cancel_chunks = video::plan_chunks(15, 8, 2);
        let cancel_res = run_staged_video_units(
            &cancel_chunks,
            |_idx, &c| {
                let _vae = cancel_stats.enter_component(true);
                let (noise, cond) = encode_chunk_synth(c.start, c.len)?;
                let bytes = noise.nbytes() + cond.nbytes();
                Ok::<_, Error>(cancel_stats.track_device_intermediate((noise, cond), bytes))
            },
            |idx, _c, encoded| {
                if idx == 1 {
                    return Err(Error::Canceled);
                }
                let _dit = cancel_stats.enter_component(false);
                let denoised = denoise_synth(&encoded.0, &encoded.1)?;
                let bytes = denoised.nbytes();
                let tracked = cancel_stats.track_device_intermediate(denoised, bytes);
                drop(encoded);
                Ok::<_, Error>(tracked)
            },
            |_idx, _c, denoised| {
                drop(denoised);
                Ok::<_, Error>(())
            },
        );
        assert!(matches!(cancel_res, Err(Error::Canceled)));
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

    fn det_array(shape: &[i32], seed: f32, scale: f32) -> Array {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        let data: Vec<f32> = (0..n)
            .map(|i| ((i as f32 * 0.173 + seed * 1.31).sin()) * scale)
            .collect();
        Array::from_slice(&data, shape)
    }

    fn insert_conv3d(
        w: &mut Weights,
        prefix: &str,
        out_c: i32,
        in_c: i32,
        k: (i32, i32, i32),
        seed: f32,
    ) {
        // MLX channels-last Conv3d weight layout: [out, kT, kH, kW, in].
        w.insert(
            format!("{prefix}.weight"),
            det_array(&[out_c, k.0, k.1, k.2, in_c], seed, 0.08),
        );
        w.insert(
            format!("{prefix}.bias"),
            det_array(&[out_c], seed + 0.3, 0.02),
        );
    }

    fn insert_resnet(w: &mut Weights, prefix: &str, c_in: i32, c_out: i32, seed: f32) {
        w.insert(
            format!("{prefix}.norm1.weight"),
            Array::ones::<f32>(&[c_in]).unwrap(),
        );
        w.insert(
            format!("{prefix}.norm1.bias"),
            Array::zeros::<f32>(&[c_in]).unwrap(),
        );
        insert_conv3d(w, &format!("{prefix}.conv1"), c_out, c_in, (3, 3, 3), seed);
        w.insert(
            format!("{prefix}.norm2.weight"),
            Array::ones::<f32>(&[c_out]).unwrap(),
        );
        w.insert(
            format!("{prefix}.norm2.bias"),
            Array::zeros::<f32>(&[c_out]).unwrap(),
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

    fn insert_mid_attn(w: &mut Weights, prefix: &str, c: i32, seed: f32) {
        w.insert(
            format!("{prefix}.group_norm.weight"),
            Array::ones::<f32>(&[c]).unwrap(),
        );
        w.insert(
            format!("{prefix}.group_norm.bias"),
            Array::zeros::<f32>(&[c]).unwrap(),
        );
        for (j, leaf) in ["to_q", "to_k", "to_v", "to_out.0"].iter().enumerate() {
            w.insert(
                format!("{prefix}.{leaf}.weight"),
                det_array(&[c, c], seed + j as f32, 0.1),
            );
            w.insert(
                format!("{prefix}.{leaf}.bias"),
                det_array(&[c], seed + j as f32 + 0.5, 0.02),
            );
        }
    }

    fn synthetic_vae_weights(cfg: &VaeConfig) -> Weights {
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
            Array::ones::<f32>(&[c]).unwrap(),
        );
        w.insert(
            "encoder.conv_norm_out.bias",
            Array::zeros::<f32>(&[c]).unwrap(),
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
            Array::ones::<f32>(&[c]).unwrap(),
        );
        w.insert(
            "decoder.conv_norm_out.bias",
            Array::zeros::<f32>(&[c]).unwrap(),
        );
        insert_conv3d(
            &mut w,
            "decoder.conv_out",
            cfg.out_channels,
            c,
            (3, 3, 3),
            80.0,
        );
        w
    }

    fn insert_linear(w: &mut Weights, prefix: &str, out_d: i32, in_d: i32, bias: bool, seed: f32) {
        w.insert(
            format!("{prefix}.weight"),
            det_array(&[out_d, in_d], seed, 0.08),
        );
        if bias {
            w.insert(
                format!("{prefix}.bias"),
                det_array(&[out_d], seed + 0.5, 0.02),
            );
        }
    }

    fn insert_ada(w: &mut Weights, prefix: &str, dim: i32, seed: f32) {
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
                det_array(&[dim], seed + j as f32 * 0.2, 0.05),
            );
        }
    }

    fn insert_mlp(w: &mut Weights, prefix: &str, dim: i32, expand: i32, swiglu: bool, seed: f32) {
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

    /// Build a raw-dialect DiT checkpoint map (so `convert_dit` and `load_streamed_from_file`
    /// both exercise the real checkpoint key-renaming & `.all` aliasing path).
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
            w.insert("vid_out_norm.weight", Array::ones::<f32>(&[d]).unwrap());
            w.insert("vid_out_ada.out_shift", det_array(&[d], 7.0, 0.02));
            w.insert("vid_out_ada.out_scale", det_array(&[d], 8.0, 0.02));
        }
        let nf = (cfg.rope_dim / 6).max(1);
        let rope_freqs = det_array(&[nf], 9.0, 0.2);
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
                    Array::ones::<f32>(&[cfg.head_dim]).unwrap(),
                );
                w.insert(
                    format!("{p}.attn.norm_k.all.weight"),
                    Array::ones::<f32>(&[cfg.head_dim]).unwrap(),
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
                    Array::ones::<f32>(&[cfg.head_dim]).unwrap(),
                );
                w.insert(
                    format!("{p}.attn.norm_k.vid.weight"),
                    Array::ones::<f32>(&[cfg.head_dim]).unwrap(),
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
                    Array::ones::<f32>(&[cfg.head_dim]).unwrap(),
                );
                w.insert(
                    format!("{p}.attn.norm_k.txt.weight"),
                    Array::ones::<f32>(&[cfg.head_dim]).unwrap(),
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

    fn max_abs_diff(a: &Array, b: &Array) -> f32 {
        let af = a.as_dtype(Dtype::Float32).unwrap().reshape(&[-1]).unwrap();
        let bf = b.as_dtype(Dtype::Float32).unwrap().reshape(&[-1]).unwrap();
        af.eval().unwrap();
        bf.eval().unwrap();
        af.as_slice::<f32>()
            .iter()
            .zip(bf.as_slice::<f32>())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn staged_and_one_block_streamed_image_matches_resident() {
        let vae_cfg = tiny_vae_cfg();
        let dit_cfg = tiny_dit_cfg();
        let vae_w = synthetic_vae_weights(&vae_cfg);
        let raw_dit = synthetic_raw_dit_weights(&dit_cfg);
        let dit_w = convert::convert_dit(&raw_dit).unwrap();
        let neg = det_array(&[1, 4, dit_cfg.txt_in_dim], 3.5, 0.25);

        // Write a real tiny raw safetensors checkpoint so file-backed 1-block MlxBlockStack
        // streaming (`load_streamed_from_file`) is exercised end-to-end.
        let tmp = tempfile::tempdir().unwrap();
        let dit_path = tmp.path().join("tiny_dit.safetensors");
        {
            let map: std::collections::HashMap<String, Array> = raw_dit
                .keys()
                .map(|k| (k.to_string(), raw_dit.get(k).unwrap().clone()))
                .collect();
            let arrays: Vec<&Array> = map.values().collect();
            MlxExecPolicy::new().materialize_all(arrays).unwrap();
            Array::save_safetensors(
                map.iter().map(|(k, v)| (k.as_str(), v)),
                None::<&std::collections::HashMap<String, String>>,
                &dit_path,
            )
            .unwrap();
        }

        let resident = Seedvr2Pipeline::from_parts(
            Seedvr2Vae::from_weights_with_config(&vae_w, &vae_cfg).unwrap(),
            Seedvr2Transformer::from_weights(&dit_w, &dit_cfg).unwrap(),
            Some(neg.clone()),
            Dtype::Float32,
        );

        let dit_path_f = dit_path.clone();
        let staged = Seedvr2StagedPipeline::from_factories(
            Arc::new(move || {
                let vae_w = synthetic_vae_weights(&vae_cfg);
                Seedvr2Vae::from_weights_with_config(&vae_w, &vae_cfg)
            }),
            Arc::new(move || {
                Seedvr2Transformer::load_streamed_from_file(
                    &dit_path_f,
                    &dit_cfg,
                    Dtype::Float32,
                    None,
                    1,
                )
            }),
            neg.clone(),
            Dtype::Float32,
            0,
            Seedvr2ResidencyConfig::staged_streamed(),
        );

        // 1. Direct run_model parity (32x32 image).
        let processed = det_array(&[1, 3, 32, 32], 1.2, 0.5);
        let noise = det_array(&[1, 16, 1, 4, 4], 2.4, 0.5);
        let ts = Array::from_f32(TIMESTEP);
        let res_out = resident
            .run_model(&processed, &noise, &neg, &ts, 32, 32)
            .unwrap();
        let stg_out = staged
            .run_model(&processed, &noise, &neg, &ts, 32, 32)
            .unwrap();
        let diff = max_abs_diff(&res_out, &stg_out);
        assert!(diff < 1e-5, "staged+streamed MLX image diverged: {diff}");

        // 2. Full StillSinglePass and StillSpatialTiled parity.
        let lr = synthetic_lr_image(16, 16, 0);
        let cancel = CancelFlag::new();
        let res_single = resident
            .generate_still_for_route(
                &lr,
                32,
                32,
                7,
                0.0,
                &Seedvr2Route::StillSinglePass,
                &cancel,
                &mut |_, _| {},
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
                &cancel,
                &mut |_, _| {},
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
            .generate_still_for_route(&lr, 48, 48, 11, 0.0, &tiled_route, &cancel, &mut |_, _| {})
            .unwrap();
        let stg_tiled = staged
            .generate_still_for_route(&lr, 48, 48, 11, 0.0, &tiled_route, &cancel, &mut |_, _| {})
            .unwrap();
        assert_eq!(res_tiled.pixels, stg_tiled.pixels);

        let stats = staged.stats();
        assert_eq!(
            stats.max_co_resident_components, 1,
            "VAE and DiT must never be co-resident in staged mode"
        );
        assert_eq!(stats.vae_loads, stats.vae_drops);
        assert_eq!(stats.dit_loads, stats.dit_drops);
        assert!(stats.dit_windows_opened >= (dit_cfg.num_layers as usize) * 3);
        assert_eq!(stats.dit_blocks_materialized, stats.dit_blocks_executed);

        crate::model_inference_device::record_model_inference_device();
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED pipeline::residency_parity_tests::staged_and_one_block_streamed_image_matches_resident"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn mlx_hd_spatial_tiling_composed_with_temporal_chunking_and_staged_residency() {
        let vae_cfg = tiny_vae_cfg();
        let dit_cfg = tiny_dit_cfg();
        let vae_w = synthetic_vae_weights(&vae_cfg);
        let dit_w = convert::convert_dit(&synthetic_raw_dit_weights(&dit_cfg)).unwrap();
        let neg = det_array(&[1, 4, dit_cfg.txt_in_dim], 4.5, 0.25);

        let vae_tiling = TilingConfig {
            spatial: Some(SpatialTiling {
                tile_px: 32,
                overlap_px: 16,
            }),
            temporal: None,
        };

        let resident = Seedvr2Pipeline::from_parts(
            Seedvr2Vae::from_weights_with_config(&vae_w, &vae_cfg).unwrap(),
            Seedvr2Transformer::from_weights(&dit_w, &dit_cfg).unwrap(),
            Some(neg.clone()),
            Dtype::Float32,
        )
        .with_vae_tiling(Some(vae_tiling));

        let staged = Seedvr2StagedPipeline::from_factories(
            Arc::new(move || {
                let vae_w = synthetic_vae_weights(&vae_cfg);
                Seedvr2Vae::from_weights_with_config(&vae_w, &vae_cfg)
            }),
            Arc::new(move || {
                let dit_w = convert::convert_dit(&synthetic_raw_dit_weights(&dit_cfg))?;
                Seedvr2Transformer::from_weights_streamed(dit_w, &dit_cfg, None, 1)
            }),
            neg.clone(),
            Dtype::Float32,
            0,
            Seedvr2ResidencyConfig::staged_streamed().with_vae_tiling(vae_tiling),
        );

        // 1. Multi-frame LatentCodec::decode_tiled (VAETiler) preserves all 8 frames (T=8, 64x64).
        let z = det_array(&[1, 16, 2, 8, 8], 5.1, 0.3);
        let decoded_untiled = resident.vae.decode(&z).unwrap();
        let decoded_tiled =
            LatentCodec::decode_tiled(&resident.vae, &z, &vae_tiling, None).unwrap();
        decoded_untiled.eval().unwrap();
        decoded_tiled.eval().unwrap();
        assert_eq!(decoded_untiled.shape(), &[1, 3, 8, 64, 64]);
        assert_eq!(decoded_tiled.shape(), &[1, 3, 8, 64, 64]);

        // 2. Multi-frame 5-D model path with VAETiler + staged + 1-block streaming matches resident.
        let clip = det_array(&[1, 3, 8, 64, 64], 0.9, 0.4);
        let noise = det_array(&[1, 16, 2, 8, 8], 1.7, 0.4);
        let ts = Array::from_f32(TIMESTEP);
        let res_5d = resident
            .run_model_5d(&clip, &noise, &neg, &ts, 64, 64)
            .unwrap();
        let stg_5d = staged
            .run_model_5d(&clip, &noise, &neg, &ts, 64, 64)
            .unwrap();
        assert_eq!(res_5d.shape(), &[1, 3, 8, 64, 64]);
        assert!(max_abs_diff(&res_5d, &stg_5d) < 1e-5);

        // 3. Temporal chunking (10 frames, chunk=8, overlap=4 -> 2 chunks) composed with VAETiler.
        let frames: Vec<Image> = (0..10u32).map(|t| synthetic_lr_image(16, 16, t)).collect();
        let chunks = video::plan_chunks(10, 8, 4);
        assert_eq!(chunks.len(), 2);
        let chunk_route = Seedvr2Route::VideoTemporalChunked {
            chunk_frames: 8,
            overlap_frames: 4,
            chunks,
        };
        let cancel = CancelFlag::new();
        let res_chunked = resident
            .generate_video_for_route(&frames, 64, 64, 13, 0.0, &chunk_route, &cancel, &mut |_| {})
            .unwrap();
        let stg_chunked = staged
            .generate_video_for_route(&frames, 64, 64, 13, 0.0, &chunk_route, &cancel, &mut |_| {})
            .unwrap();
        assert_eq!(res_chunked.len(), 10);
        assert_eq!(stg_chunked.len(), 10);
        for (a, b) in res_chunked.iter().zip(stg_chunked.iter()) {
            assert_eq!(a.pixels, b.pixels);
        }

        // 4. HD spatial tile grid composed with multi-chunk temporal chunking (10 frames,
        //    chunk=8, overlap=4 -> 2 chunks; 64x64 @ tile=48, ov=16 -> 4 spatial tiles),
        //    plus full VideoSpatialTiled route parity.
        let spatial_plan = video::plan_spatial_tiles(64, 64, 48, 16);
        assert_eq!(spatial_plan.len(), 4);
        let res_hd = resident
            .generate_video_temporal_spatial_tiled(
                &frames,
                64,
                64,
                19,
                0.0,
                8,
                4,
                16,
                &spatial_plan,
                &cancel,
                &mut |_| {},
            )
            .unwrap();
        let stg_hd = staged
            .generate_video_temporal_spatial_tiled(
                &frames,
                64,
                64,
                19,
                0.0,
                8,
                4,
                16,
                &spatial_plan,
                &cancel,
                &mut |_| {},
            )
            .unwrap();
        assert_eq!(res_hd.len(), 10);
        assert_eq!(stg_hd.len(), 10);
        for (a, b) in res_hd.iter().zip(stg_hd.iter()) {
            assert_eq!((a.width, a.height), (64, 64));
            assert_eq!(a.pixels, b.pixels);
        }

        let hd_route = Seedvr2Route::VideoSpatialTiled {
            frame_count: 10,
            tile_edge_px: 48,
            overlap_px: 16,
            tiles_per_frame: spatial_plan,
        };
        let res_route_hd = resident
            .generate_video_for_route(&frames, 64, 64, 23, 0.0, &hd_route, &cancel, &mut |_| {})
            .unwrap();
        let stg_route_hd = staged
            .generate_video_for_route(&frames, 64, 64, 23, 0.0, &hd_route, &cancel, &mut |_| {})
            .unwrap();
        assert_eq!(res_route_hd.len(), 10);
        assert_eq!(stg_route_hd.len(), 10);
        for (a, b) in res_route_hd.iter().zip(stg_route_hd.iter()) {
            assert_eq!((a.width, a.height), (64, 64));
            assert_eq!(a.pixels, b.pixels);
        }

        let stats = staged.stats();
        assert_eq!(stats.max_co_resident_components, 1);
        assert_eq!(stats.vae_loads, stats.vae_drops);
        assert_eq!(stats.dit_loads, stats.dit_drops);
        assert!(stats.vae_tiled_decodes >= 3);
        assert!(stats.dit_windows_opened >= (dit_cfg.num_layers as usize) * 3);
        assert_eq!(stats.dit_blocks_materialized, stats.dit_blocks_executed);

        crate::model_inference_device::record_model_inference_device();
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED pipeline::residency_parity_tests::mlx_hd_spatial_tiling_composed_with_temporal_chunking_and_staged_residency"
        );
    }
}
