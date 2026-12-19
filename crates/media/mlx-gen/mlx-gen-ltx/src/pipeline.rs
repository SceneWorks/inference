//! S5 — the **2-stage distilled T2V pipeline**: the denoise loop + the stage transition (2× spatial
//! upsample + re-noise) + video output. Port of the `mlx_video` reference `generate_av.py` video path
//! (`denoise_av` with audio disabled + the `generate_video_with_audio` stage orchestration).
//!
//! The shipped `base_q8` is a **unified split-weight** checkpoint (`split_model.json` `format:
//! "split"`), so the reference takes its `legacy_unified_sampler` branch: **fixed distilled sigmas**
//! ([`STAGE1_SIGMAS`] 8 steps + [`STAGE2_SIGMAS`] 3 steps) and the **legacy dtype-preserving Euler**
//! update. The distilled 2.3 model bakes in guidance, so `effective_cfg_scale = 1.0` → **no CFG**
//! (single forward per step, no negative prompt). T2V has no I2V conditioning state.
//!
//! Flow ([`generate_t2v`]): random noise → stage-1 denoise at half-res → [`upsample_latents`] 2× →
//! re-noise (`noise·σ₂₀ + latent·(1−σ₂₀)`) → stage-2 denoise at full-res → VAE decode →
//! `(x+1)/2·255` uint8 frames `[F, H, W, 3]` (the consuming app muxes these to MP4 — matching the
//! Wan sibling, MP4 encoding is out of the crate).
//!
//! **Precision (S5 gate).** Run in the **f32** regime (latents f32, transformer `Precision::quant_f32`,
//! upsampler/VAE f32) to gate the pipeline *math* — the 2-stage orchestration, the legacy Euler, the
//! re-noise, the flatten/unflatten — bit-tight, isolated from bf16 rounding (consistent with the S3b
//! DiT gate). The bf16-**production** end-to-end px>8 verdict is S6, which wires the real text encoder
//! and the public `generate()`. Honors "divergence is not rounding": the parity test localizes any
//! gap (per-stage latents + decoded frames) rather than writing it off.

use mlx_rs::memory::get_memory_limit;
use mlx_rs::ops::{add, broadcast_to, divide, multiply, subtract};
use mlx_rs::{Array, Dtype};

use mlx_gen::array::scalar;
use mlx_gen::driver::{DriverEvaluationKind, DriverRunState, SliceSpec, StepHooks, StreamId};
use mlx_gen::gen_core::multistream::{
    LearnedUpsamplerComponent, ResolvedSchedule, ScheduleSource, StreamTransition,
    StreamTransitionKind, TransitionBoundaryGuard,
};
use mlx_gen::gen_core::phase::ScaleContext;
use mlx_gen::gen_core::{BoundaryState, EstimateSource};
use mlx_gen::image::resize_lanczos_u8;
use mlx_gen::media::AudioTrack;
use mlx_gen::tiling::{
    budgeted_plan, SpatialTiling, TileCandidates, TilingBudgetError, TilingConfig,
};
use mlx_gen::{AvLatents, CancelFlag, Error, Image, Progress, Result};

use crate::drivers::{
    apply_mlx_stream_transition, LtxMlxAvDistilledDriver, LtxMlxDevGuidedDriver,
    LtxMlxRfAncestralDriver, LtxMlxVideoGridDriver, MlxAudioLayout, MlxAvState, MlxSeededKeyNoise,
    MlxVideoLayout,
};

use crate::audio_vae::AudioDecoder;
use crate::conditioning::{
    append_keyframe_clip_at, apply_conditioning, apply_keyframes, unpatchify_grid, I2vConditioning,
    Keyframe, VideoTokenState,
};
use crate::contiguous;
use crate::continuity::{self, AudioHold};
use crate::positions::{SPATIAL_SCALE, TEMPORAL_SCALE};
use crate::transformer::{
    to_denoised, video_nag_rows_for_grid, video_nag_rows_for_state, AvDiT, AvPerturbation, LtxDiT,
    LtxNagText, LtxVideoNag,
};
use crate::upsampler::{upsample_latents, LatentUpsampler};
use crate::vae::LtxVideoVae;
use crate::vocoder::LtxVocoder;
use gen_core_ltx::ltx_continuity::LtxCarryPlan;
use mlx_gen::gen_core::ltx_continuity::{LtxCarryStage, LtxCarryStageBuffers};

/// Number of distilled denoise passes (stage-1 + stage-2). Drives the per-pass LoRA strength
/// schedule (sc-2687): `pass_scales` on an [`AdapterSpec`](mlx_gen::AdapterSpec) carries one entry
/// per pass. Each denoise stage supplies its index through a request-owned scale context.
pub const NUM_DENOISE_PASSES: usize = 2;

/// Distilled stage-1 sigmas (`DEFAULT_STAGE_1_SIGMAS`, 8 denoise steps).
pub const STAGE1_SIGMAS: [f32; 9] = gen_core_ltx::LTX_STAGE1_SIGMAS;
/// Distilled stage-2 sigmas (`DEFAULT_STAGE_2_SIGMAS`, 3 denoise steps). `STAGE2_SIGMAS[0]` is the
/// stage-transition re-noise scale.
pub const STAGE2_SIGMAS: [f32; 4] = gen_core_ltx::LTX_STAGE2_SIGMAS;

/// DFR temporal-round sigmas (`dfr_pipeline`'s `DISTILLED_SIGMAS[4:]`, 4 denoise steps).
/// `TEMPORAL_SIGMAS[0]` doubles as the tile-entry re-noise scale.
pub const TEMPORAL_SIGMAS: [f32; 5] = gen_core_ltx::LTX_TEMPORAL_SIGMAS;

/// The number of denoise steps the distilled [`STAGE1_SIGMAS`] schedule performs (`len − 1`), and
/// therefore the ONLY value of `req.steps` this engine can honor (sc-19502).
///
/// **Stage-1, deliberately, not the 8+3 total.** `steps` is the caller's denoise-step knob and the
/// catalog's `defaults.steps` is 8; folding the stage-2 refinement passes into it would advertise a
/// legal value (11) that neither the catalog nor the candle lane agrees with, re-opening the exact
/// divergence this const exists to close.
///
/// Derived from the σ table rather than written as `8` for the same reason candle's twin is: the σ
/// waypoints are baked into training, so a literal could silently disagree with the schedule
/// actually being run. This table is byte-identical to `candle-gen-ltx`'s `STAGE1_SIGMAS`, which is
/// what makes one lane-agnostic catalog entry legitimate rather than a papered-over difference.
pub const NATIVE_STEPS: u32 = STAGE1_SIGMAS.len() as u32 - 1;

/// The legacy dtype-preserving Euler update (the `use_legacy_euler` branch): for `σ_next > 0`,
/// `x' = denoised + σ_next·(x − denoised)/σ`; at the final step (`σ_next = 0`), `x' = denoised`.
/// Computed in `x`'s dtype (the σ scalars are cast to it) — algebraically `x + (σ_next − σ)·v` but
/// kept in the reference's exact op order/dtype for bit-parity.
pub fn euler_step(x: &Array, denoised: &Array, sigma: f32, sigma_next: f32) -> Result<Array> {
    if sigma_next <= 0.0 {
        return Ok(denoised.clone());
    }
    let dt = x.dtype();
    let sn = scalar(sigma_next).as_dtype(dt)?;
    let sg = scalar(sigma).as_dtype(dt)?;
    let step = divide(&multiply(&sn, &subtract(x, denoised)?)?, &sg)?;
    Ok(add(denoised, &step)?)
}

/// One stage's denoise loop. Distilled: **no CFG**, **legacy Euler**.
///
/// * `latents` — `(B, 128, F, H, W)` NCFHW, the stage's dtype (f32 here, S5 gate). For I2V this is
///   the conditioned + noised [`I2vConditioning::latent`].
/// * `context` — `(B, ctx, inner)` text embeddings (the connector output / S6's text encoder).
/// * `positions` — `(B, 3, S, 2)` position grid for this stage's latent dims.
/// * `sigmas` — the stage schedule; `sigmas.len() − 1` denoise steps.
/// * `state` — `None` for T2V (uniform per-token σ); `Some` for I2V (per-token `σ·mask`, with the
///   denoised output blended toward the clean conditioning each step — the reference `denoise(...,
///   state=...)` path that pins the conditioned frame).
/// * `on_step` — progress callback, fired once per completed step.
#[allow(clippy::too_many_arguments)]
pub fn denoise(
    dit: &LtxDiT,
    latents: &Array,
    context: &Array,
    positions: &Array,
    sigmas: &[f32],
    state: Option<&I2vConditioning>,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
) -> Result<Array> {
    denoise_with_scales(
        dit, latents, context, positions, sigmas, state, cancel, on_step, None,
    )
}

pub(crate) fn resolve_mlx_schedule(table_id: &str, sigmas: &[f32]) -> Result<ResolvedSchedule> {
    ScheduleSource::ExplicitTable {
        table_id: table_id.to_owned(),
        sigmas: sigmas.to_vec(),
    }
    .resolve()
    .map_err(Into::into)
}

fn unwrap_xsigma_av(boundary: BoundaryState<MlxAvState>) -> (Array, Option<Array>) {
    match boundary {
        BoundaryState::XSigma(st)
        | BoundaryState::CleanEstimate { latent: st, .. }
        | BoundaryState::RouteSpecific { state: st, .. } => (st.video, st.audio),
    }
}

pub(crate) fn stage2_video_transition(spatial_workspace_bytes: u64) -> Result<StreamTransition> {
    StreamTransition::new(
        "stage1_to_stage2_video_spatial_upsample_renoise",
        vec![StreamId::Video],
        StreamTransitionKind::Composed(vec![
            StreamTransitionKind::LatentResample {
                upsampler: Some(LearnedUpsamplerComponent {
                    name: gen_core_ltx::LTX_SPATIAL_UPSAMPLER_COMPONENT_NAME.into(),
                    normalization: gen_core_ltx::LTX_UPSAMPLER_NORMALIZATION.into(),
                    workspace_bytes: spatial_workspace_bytes.max(1),
                }),
                spatial_factor: (2, 2),
                temporal_factor: 1,
            },
            StreamTransitionKind::Renoise {
                sigma: STAGE2_SIGMAS[0],
            },
        ]),
    )
    .map_err(Into::into)
}

pub(crate) fn stage2_audio_transition() -> Result<StreamTransition> {
    StreamTransition::new(
        "stage1_to_stage2_audio_renoise",
        vec![StreamId::Audio],
        StreamTransitionKind::Renoise {
            sigma: STAGE2_SIGMAS[0],
        },
    )
    .map_err(Into::into)
}

#[allow(clippy::too_many_arguments)]
fn denoise_with_scales(
    dit: &LtxDiT,
    latents: &Array,
    context: &Array,
    positions: &Array,
    sigmas: &[f32],
    state: Option<&I2vConditioning>,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
    adapter_scales: Option<&ScaleContext<'_>>,
) -> Result<Array> {
    mlx_gen::video_execution::sampling(
        "ltx_denoise",
        "distilled_euler",
        "denoised_x0",
        serde_json::json!({}),
    );
    mlx_gen::video_execution::schedule("ltx_denoise", sigmas);
    let sh = latents.shape();
    let shape = [sh[0], sh[1], sh[2], sh[3], sh[4]];
    let schedule = resolve_mlx_schedule("ltx_denoise", sigmas)?;
    let total_steps = schedule.num_steps();
    // One fresh RoPE epoch for this stage: `positions` is constant across the loop, so the SPLIT-RoPE
    // tables compute on step 0 and hit the memo for the rest — no per-step positions host copy (sc-7141).
    let rope_epoch = Some(dit.next_rope_epoch());
    let driver = LtxMlxVideoGridDriver::new(
        "mlx_ltx_denoise",
        schedule,
        shape,
        state,
        |flat: &Array, ts: &Array, _sigma: f32, _kind: DriverEvaluationKind| {
            dit.forward_with_scales(
                flat,
                ts,
                context,
                None,
                positions,
                rope_epoch,
                adapter_scales,
            )
        },
    );
    let mut run_state = DriverRunState::new();
    let mut on_progress = |event: Progress| {
        if let Progress::Step { current, .. } = event {
            on_step(current as usize);
        }
    };
    let mut hooks = StepHooks::new(&mut on_progress);
    let out = mlx_gen::run_mlx_driver_slices(
        &driver,
        [SliceSpec::full(total_steps)],
        BoundaryState::XSigma(latents.clone()),
        total_steps,
        0,
        cancel,
        None,
        &mut run_state,
        &mut hooks,
        |_, s, _| Ok(s),
    )?;
    match out {
        BoundaryState::XSigma(lat)
        | BoundaryState::CleanEstimate { latent: lat, .. }
        | BoundaryState::RouteSpecific { state: lat, .. } => Ok(lat),
    }
}

/// Stage-transition re-noise: `noise·scale + latent·(1 − scale)`, dtype-preserving. `1 − scale` is
/// computed in `latent`'s dtype (`array(1) − array(scale)`), matching the reference exactly.
pub fn renoise(latents: &Array, noise: &Array, noise_scale: f32) -> Result<Array> {
    let dt = latents.dtype();
    let s = scalar(noise_scale).as_dtype(dt)?;
    let one_minus = subtract(&scalar(1.0).as_dtype(dt)?, &s)?;
    Ok(add(&multiply(noise, &s)?, &multiply(latents, &one_minus)?)?)
}

/// VAE-decode latents `(B, 128, F, H, W)` → `(F, H, W, 3)` uint8 frames. Reference order:
/// squeeze batch → `(F, H, W, 3)` → `clip((x+1)/2, 0, 1)·255` → uint8.
///
/// sc-6894 F-004 — routes the (previously dead-in-production) [`LtxVideoVae::decode_tiled`] behind the
/// shared memory-budgeted selector. The decoded output dims come from the latent geometry (LTX VAE:
/// ×32 spatial, ×8 **causal** temporal ⇒ `out_f = 1 + (T_lat−1)·8`), so an over-budget decode returns
/// a **catchable** error here instead of SIGKILLing the process inside a single-pass full-video decode.
/// Small outputs select `None` → the original single-pass `decode` (byte-identical to before).
pub fn decode_to_frames(vae: &LtxVideoVae, latents: &Array, cancel: &CancelFlag) -> Result<Array> {
    decode_to_frames_with_tiling(vae, latents, cancel, None)
}

/// Decode with an explicitly admitted spatial tile when the shared memory ladder selected rung 2.
/// `None` preserves the historical budget-driven auto selector byte-for-byte.
pub(crate) fn decode_to_frames_with_tiling(
    vae: &LtxVideoVae,
    latents: &Array,
    cancel: &CancelFlag,
    selected_tiling: Option<&TilingConfig>,
) -> Result<Array> {
    let sh = latents.shape(); // (B, 128, T_lat, H_lat, W_lat)
    let (t_lat, h_lat, w_lat) = (sh[2], sh[3], sh[4]);
    let out_f = 1 + (t_lat - 1) * LtxVideoVae::VAE_TILING.temporal_scale;
    let out_h = h_lat * LtxVideoVae::VAE_TILING.spatial_scale;
    let out_w = w_lat * LtxVideoVae::VAE_TILING.spatial_scale;
    // F-051: honor a cancel issued after `Progress::Decoding` but before the (single-pass or tiled)
    // decode begins; the tiled path additionally checks per tile.
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    let selected = match selected_tiling {
        Some(config) => Some(*config),
        None => auto_tiling_budgeted_ltx(out_h, out_w, out_f)?,
    };
    decode_to_frames_selected(vae, latents, cancel, selected)
}

pub(crate) fn decode_to_frames_selected(
    vae: &LtxVideoVae,
    latents: &Array,
    cancel: &CancelFlag,
    selected: Option<TilingConfig>,
) -> Result<Array> {
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    mlx_gen::video_execution::policy(
        "ltx_vae_decode",
        serde_json::json!({"tiling":format!("{selected:?}"),"latent_dtype":format!("{:?}",latents.dtype())}),
    );
    let decoded = match selected {
        Some(cfg) => vae.decode_tiled(latents, &cfg, cancel)?,
        None => vae.decode(latents)?,
    };
    to_uint8_frames(&decoded)
}

/// `(B=1, 3, F, H, W)` video in ~[-1, 1] → `(F, H, W, 3)` uint8. The reference clips `(x+1)/2` to
/// `[0, 1]` *before* scaling by 255, so the result saturates at 255 (truncating cast).
/// The body is the shared [`mlx_gen::image::video_bcfhw_to_u8_frames`] (identical to Mochi's;
/// sc-27319).
pub fn to_uint8_frames(video: &Array) -> Result<Array> {
    mlx_gen::image::video_bcfhw_to_u8_frames(video, "ltx to_uint8_frames")
}

// --- sc-6894 F-004: LTX VAE decode budgeting ------------------------------------------------------
//
// [`LtxVideoVae::decode_tiled`] shipped parity-validated in sc-2679 S2b but was never wired into the
// pipeline — every production decode ran a single-pass full-video decode with no OOM guard. These
// route it through the shared `budgeted_plan` selector (gen-core) with an LTX cost model fit from the
// real-weight `vae_decode_sweep.rs` anchors. The LTX VAE is causal in time (×8) and upsamples ×32
// spatially, so its per-output-voxel decode working set differs from the Wan VAEs; the constants are
// LTX-specific.

/// **Fixed** decode floor (bytes): the resident decoder weights + base MLX working set, paid
/// regardless of output/tile size. Unlike the Wan VAEs (whose per-voxel cost dwarfs any fixed term),
/// the LTX decoder is light per output voxel (×32 spatial compression) so this ~2.5 GB floor
/// dominates small/mid decodes — omitting it would force a no-fixed model to over-predict the
/// max-size decode by ~140 % and tile pathologically. Fit from `vae_decode_sweep.rs` (5 single-pass
/// points, intercept ~2.5 GB; rounded **up** to 3.3 for headroom — the model must never under-predict).
const LTX_VAE_FIXED_BYTES: u64 = 3_300_000_000;
/// Per-output-voxel cost of the LTX decode's full-output f32 accumulators (`output` [1,3,F,H,W] +
/// `weights` [1,1,F,H,W]) — paid by every tiled plan. Isolated from the single-pass slope minus the
/// 1024²×25 @512-px tiled anchor (~36 B/voxel); rounded **up** to 40.
const LTX_VAE_ACCUM_BYTES_PER_VOXEL: u64 = 40;
/// Per-tile-output-voxel cost of the LTX decoder working set (×32 spatial / ×8 causal-temporal
/// upsample). Fit from the same anchors at ~287 B/voxel; rounded **up** to 300. (Far lighter per
/// voxel than the Wan VAEs — the heavy ×32 upsample runs on a tiny latent.)
const LTX_VAE_TILE_BYTES_PER_OUT_VOXEL: u64 = 300;

/// Candidate spatial tile sizes (output px, multiples of the LTX ×32 spatial scale, overlap 64).
pub(crate) const LTX_VAE_SPATIAL_PX: [i32; 8] = [768, 640, 512, 448, 384, 320, 256, 192];
/// Candidate temporal tiles `(tile_frames, overlap_frames)` in output frames (the causal decoder maps
/// `tile_frames/8` latent frames per tile).
const LTX_VAE_TEMPORAL_FR: [(i32, i32); 4] = [(96, 24), (64, 16), (48, 16), (24, 8)];

/// Estimated concurrent GPU peak (GiB) of an LTX decode whose largest tile spans `tile_*` output
/// voxels while assembling an `out_*` video. Pure (no global state) → unit-testable against the
/// `vae_decode_sweep.rs` anchors. Single-pass is `tile_* == out_*`; a zero tile is the
/// accumulator-only floor.
fn estimated_ltx_decode_peak_gib(
    out_f: i64,
    out_h: i64,
    out_w: i64,
    tile_f: i64,
    tile_h: i64,
    tile_w: i64,
) -> f64 {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let out_voxels = (out_f * out_h * out_w) as f64;
    let tile_voxels = (tile_f * tile_h * tile_w) as f64;
    (LTX_VAE_FIXED_BYTES as f64
        + LTX_VAE_ACCUM_BYTES_PER_VOXEL as f64 * out_voxels
        + LTX_VAE_TILE_BYTES_PER_OUT_VOXEL as f64 * tile_voxels)
        / GIB
}

/// Conservative single-pass LTX VAE decode working-set peak in bytes.
///
/// This is the exact full-output case of the calibrated cost function used by
/// [`auto_tiling_budgeted_ltx`]. It includes that model's fixed decoder/base-working-set floor and
/// decode accumulators/activations, but no DiT or text-encoder composition weights.
pub fn conservative_video_decode_peak_bytes(width: u32, height: u32, frames: u32) -> Option<u64> {
    let voxels = u64::from(width)
        .checked_mul(u64::from(height))?
        .checked_mul(u64::from(frames))?;
    if voxels == 0 {
        return None;
    }
    let variable_per_voxel =
        LTX_VAE_ACCUM_BYTES_PER_VOXEL.checked_add(LTX_VAE_TILE_BYTES_PER_OUT_VOXEL)?;
    LTX_VAE_FIXED_BYTES.checked_add(variable_per_voxel.checked_mul(voxels)?)
}

/// Composable form of [`conservative_video_decode_peak_bytes`].
///
/// The calibrated fixed term mixes decoder residency with backend/runtime working set, so no
/// decoder-only portion is source-grounded. It therefore remains entirely in `working_set_bytes`
/// and `resident_decoder_bytes_included` is conservatively zero.
pub fn conservative_video_decode_memory_profile(
    width: u32,
    height: u32,
    frames: u32,
) -> Option<mlx_gen::VideoDecodeMemoryProfile> {
    mlx_gen::VideoDecodeMemoryProfile::new(
        conservative_video_decode_peak_bytes(width, height, frames)?,
        0,
    )
}

/// **Memory-budgeted** tiling for the LTX VAE decode (sc-6894 F-004): routes the shared
/// [`budgeted_plan`] selector through the LTX cost model. Caller passes the **output** dims (the
/// decoded video size). `Ok(None)` → a single-pass decode already fits; `Err` → a catchable
/// over-budget signal returned before the decode (not a SIGKILL).
pub fn auto_tiling_budgeted_ltx(
    height: i32,
    width: i32,
    out_frames: i32,
) -> Result<Option<TilingConfig>> {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let budget_gib = get_memory_limit() as f64 / GIB;
    plan_ltx_tiling(height, width, out_frames, budget_gib * 0.85)
}

/// Budget continuous decode with the same tile candidates used by ordinary LTX. Long physical
/// windows must use bounded temporal tiles: the short-clip single-pass memory fit does not bound
/// the live activations and allocator residency of a several-hundred-frame MLX graph.
pub(crate) fn window_decode_tiling(
    height: i32,
    width: i32,
    frames: i32,
    spatial: Option<SpatialTiling>,
    budget: u64,
) -> Result<Option<TilingConfig>> {
    let safe_gib = budget as f64 / (1u64 << 30) as f64;
    let max_tile_frames = LTX_VAE_TEMPORAL_FR[0].0;
    plan_ltx_decode(height, width, frames, safe_gib, spatial, max_tile_frames)
}

/// Budget the exact spatial tile admitted by the shared memory contract while retaining LTX's
/// shipped temporal candidate search. A spatial-only override is unsafe for long clips: it can erase
/// the temporal bound selected by [`auto_tiling_budgeted_ltx`]. If the admitted edge cannot fit even
/// with a production temporal tile, this fails before decode instead of silently choosing a smaller
/// spatial parameter than the contract selected.
pub(crate) fn selected_tiling_budgeted_ltx(
    height: i32,
    width: i32,
    out_frames: i32,
    tile_edge: i32,
    overlap: i32,
) -> Result<TilingConfig> {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let safe_gib = get_memory_limit() as f64 / GIB * 0.85;
    plan_ltx_tiling_for_selected_spatial(height, width, out_frames, safe_gib, tile_edge, overlap)
}

fn plan_ltx_tiling_for_selected_spatial(
    height: i32,
    width: i32,
    out_frames: i32,
    safe_gib: f64,
    tile_edge: i32,
    overlap: i32,
) -> Result<TilingConfig> {
    let spatial = SpatialTiling {
        tile_px: tile_edge,
        overlap_px: overlap,
    };
    Ok(plan_ltx_decode(
        height,
        width,
        out_frames,
        safe_gib,
        Some(spatial),
        out_frames,
    )?
    .expect("an explicit spatial selection always produces a config"))
}

fn plan_ltx_decode(
    height: i32,
    width: i32,
    out_frames: i32,
    safe_gib: f64,
    spatial: Option<SpatialTiling>,
    max_tile_frames: i32,
) -> Result<Option<TilingConfig>> {
    let edge = [spatial.map_or(0, |select| select.tile_px)];
    let candidates = TileCandidates {
        spatial_px: if spatial.is_some() {
            &edge
        } else {
            &LTX_VAE_SPATIAL_PX
        },
        spatial_overlap_px: spatial.map_or(64, |select| select.overlap_px),
        temporal: &LTX_VAE_TEMPORAL_FR,
        temporal_overlap_policy: mlx_gen::tiling::TemporalOverlapPolicy::HalfTile,
    };
    let max_edge = i64::from(spatial.map_or(i32::MAX, |select| select.tile_px));
    let plan = budgeted_plan(
        LtxVideoVae::VAE_TILING,
        height,
        width,
        out_frames,
        safe_gib,
        candidates,
        |out_f, out_h, out_w, tile_f, tile_h, tile_w| {
            // The shared planner always considers full extents. Exclude any full axis outside
            // the admitted bounds, while preserving the zero-tile accumulator probe.
            if tile_f != 0
                && (tile_f > i64::from(max_tile_frames) || tile_h > max_edge || tile_w > max_edge)
            {
                f64::INFINITY
            } else {
                estimated_ltx_decode_peak_gib(out_f, out_h, out_w, tile_f, tile_h, tile_w)
            }
        },
    )
    .map_err(|error| ltx_decode_budget_error(width, height, out_frames, error))?;

    Ok(match spatial {
        Some(spatial) => Some(TilingConfig {
            spatial: Some(spatial),
            ..plan.unwrap_or_default()
        }),
        None => plan,
    })
}

/// Pure LTX tile selector behind [`auto_tiling_budgeted_ltx`] (the `safe_gib` ceiling is injected so it
/// is unit-testable without touching the global memory limit). Supplies the LTX cost model + candidate
/// grid to the shared [`budgeted_plan`].
fn plan_ltx_tiling(
    height: i32,
    width: i32,
    out_frames: i32,
    safe_gib: f64,
) -> Result<Option<TilingConfig>> {
    plan_ltx_decode(height, width, out_frames, safe_gib, None, out_frames)
}

/// Map gen-core's neutral [`TilingBudgetError`] to an LTX-facing catchable decode error.
fn ltx_decode_budget_error(
    width: i32,
    height: i32,
    out_frames: i32,
    e: TilingBudgetError,
) -> Error {
    match e {
        TilingBudgetError::AccumulatorsExceedBudget {
            projected_gib,
            safe_gib,
        } => Error::Msg(format!(
            "ltx vae decode: assembling a {width}×{height}×{out_frames} video needs ~{projected_gib:.0} \
             GB just for the output buffers, over this machine's ~{safe_gib:.0} GB safe budget. Reduce \
             the resolution or frame count."
        )),
        TilingBudgetError::SmallestTileExceedsBudget {
            projected_gib,
            safe_gib,
        } => Error::Msg(format!(
            "ltx vae decode: a {width}×{height}×{out_frames} video peaks at ~{projected_gib:.0} GB even \
             with the smallest tile, over this machine's ~{safe_gib:.0} GB safe budget. Reduce the \
             resolution or frame count."
        )),
    }
}

/// Render one preview sample (sc-5637) from the **in-progress training adapter** already installed on
/// `dit`: seeded single-frame noise → the distilled **stage-1** Euler denoise (the real
/// [`STAGE1_SIGMAS`] schedule, no CFG) → VAE decode → the first frame as an [`Image`]. A single-stage
/// stripped [`generate_t2v_latents`] for the trainer's periodic preview (the 2× upsample + stage-2 are
/// a quality refinement skipped here to keep the per-cadence cost low). `context` is the pre-encoded
/// prompt embedding `(1, L, 4096)`; `positions` is the single-frame grid of the `(latent_h, latent_w)`
/// preview latent (a training canvas, so `h ≠ w` in general); `dtype` is the trainer compute dtype. No progress/cancel plumbing — the caller drives the cadence.
pub(crate) fn render_sample(
    dit: &LtxDiT,
    vae: &LtxVideoVae,
    context: &Array,
    positions: &Array,
    seed: u64,
    (latent_h, latent_w): (usize, usize),
    dtype: Dtype,
) -> Result<Image> {
    let init = mlx_rs::random::normal::<f32>(
        &[1, 128, 1, latent_h as i32, latent_w as i32],
        None,
        None,
        Some(&mlx_rs::random::key(seed)?),
    )?
    .as_dtype(dtype)?;
    let latents = denoise(
        dit,
        &init,
        context,
        positions,
        &STAGE1_SIGMAS,
        None,
        &CancelFlag::default(),
        &mut |_| {},
    )?;
    let frames = decode_to_frames(vae, &latents, &CancelFlag::default())?; // (F, H, W, 3) uint8
    frame0_to_image(&frames)
}

/// First frame of a decoded `(F, H, W, 3)` uint8 tensor → an RGB8 [`Image`] (a video LoRA's preview
/// is a still thumbnail, sc-5637).
fn frame0_to_image(frames: &Array) -> Result<Image> {
    let sh = frames.shape(); // (F, H, W, 3)
    if sh[0] == 0 {
        // Shape dims are non-negative, so "no frames decoded" is exactly `F == 0` (clearer than `< 1`).
        return Err(Error::Msg("ltx render_sample: no frames decoded".into()));
    }
    let (h, w, c) = (sh[1] as usize, sh[2] as usize, sh[3] as usize);
    let n = h * w * c;
    // sc-12748: reshape to the frame-major `[F, H·W·C]` (int64-safe; forces the contiguous copy
    // `as_slice` needs) rather than `reshape(-1)`, which would raise once F·H·W·3 crosses i32::MAX.
    // Frame 0 is the first `n` elements of the C-order buffer either way.
    let flat = frames.reshape(&[sh[0], (h * w * c) as i32])?;
    let pixels = flat.as_slice::<u8>()[..n].to_vec();
    Ok(Image {
        width: w as u32,
        height: h as u32,
        pixels,
    })
}

/// Prepare an I2V conditioning image for VAE encoding (reference `prepare_image_for_encoding` ∘
/// `load_image`): PIL-LANCZOS scale the RGB8 image to the stage pixel resolution `(target_height,
/// target_width)` (a no-op when already sized), normalize `[0,255] → [-1,1]`, and lay out as **NCFHW**
/// `[1, 3, 1, H, W]` f32 — the single-frame video the [`LtxVideoVae::encode`](crate::vae::LtxVideoVae)
/// expects. The reference resizes the *original* image directly to each stage's pixel resolution, so
/// the caller passes `height/2 × width/2` for stage 1 and `height × width` for stage 2.
pub fn preprocess_conditioning_image(
    image: &Image,
    target_width: u32,
    target_height: u32,
) -> Result<Array> {
    let (iw, ih) = (image.width as usize, image.height as usize);
    let (tw, th) = (target_width as usize, target_height as usize);
    if image.pixels.len()
        != mlx_gen::gen_core::imageops::checked_image_buffer_len(iw, ih, 3).unwrap_or(usize::MAX)
    {
        return Err(Error::Msg(format!(
            "I2V conditioning image pixel buffer {} != {iw}x{ih}x3",
            image.pixels.len()
        )));
    }
    // PIL LANCZOS on the uint8 image (no-op when already at target size), matching `load_image`.
    let resized: Vec<f32> = if (ih, iw) == (th, tw) {
        image.pixels.iter().map(|&p| p as f32).collect()
    } else {
        resize_lanczos_u8(&image.pixels, ih, iw, th, tw)?
    };
    // /255 then [-1,1], as NHWC.
    let norm: Vec<f32> = resized.iter().map(|&v| 2.0 * (v / 255.0) - 1.0).collect();
    let nhwc = Array::from_slice(&norm, &[1, th as i32, tw as i32, 3]);
    // NHWC → NCHW → insert the singleton temporal axis → (1, 3, 1, H, W).
    let nchw = nhwc.transpose_axes(&[0, 3, 1, 2])?; // (1, 3, H, W)
    Ok(nchw.reshape(&[1, 3, 1, th as i32, tw as i32])?)
}

/// Prepare a multi-frame conditioning **clip** for VAE encoding (the in-context extend/bridge source):
/// each frame is PIL-LANCZOS resized to `(target_height, target_width)`, normalized `[0,255] → [-1,1]`,
/// and stacked along the temporal axis as **NCFHW** `[1, 3, F, H, W]` f32 — the multi-frame analogue of
/// [`preprocess_conditioning_image`] that [`LtxVideoVae::encode`](crate::vae::LtxVideoVae) compresses to
/// `[1, 128, cf, H/32, W/32]`. `frames` must be non-empty and all the same source size.
pub fn preprocess_conditioning_clip(
    frames: &[Image],
    target_width: u32,
    target_height: u32,
) -> Result<Array> {
    if frames.is_empty() {
        return Err(Error::Msg("conditioning clip must have ≥1 frame".into()));
    }
    let (tw, th) = (target_width as usize, target_height as usize);
    // Each frame → NCFHW (1,3,1,th,tw); concat along the temporal axis (axis 2).
    let per_frame: Vec<Array> = frames
        .iter()
        .map(|f| preprocess_conditioning_image(f, target_width, target_height))
        .collect::<Result<_>>()?;
    let refs: Vec<&Array> = per_frame.iter().collect();
    let clip = mlx_rs::ops::concatenate_axis(&refs, 2)?;
    debug_assert_eq!(
        clip.shape(),
        &[1, 3, frames.len() as i32, th as i32, tw as i32]
    );
    Ok(clip)
}

/// The full 2-stage distilled T2V latent pipeline: stage-1 denoise → 2× upsample → re-noise →
/// stage-2 denoise. `stage1_noise`/`stage2_noise` are the (injected) initial + re-noise samples,
/// `context` the shared text embeddings, `*_positions` each stage's grid, `latent_{mean,std}` the VAE
/// `per_channel_statistics`. Returns the final full-res latents `(B, 128, F, H, W)`.
#[allow(clippy::too_many_arguments)]
pub fn generate_t2v_latents(
    dit: &LtxDiT,
    upsampler: &LatentUpsampler,
    stage1_noise: &Array,
    stage1_positions: &Array,
    stage2_noise: &Array,
    stage2_positions: &Array,
    context: &Array,
    latent_mean: &Array,
    latent_std: &Array,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
) -> Result<Array> {
    // sc-2963 (rollout of sc-2957): run the AvDiT's fusable elementwise glue (adaLN affine, gated
    // residuals, tanh-GELU FFN, split-RoPE rotation) through `mx.compile` — bit-exact and the biggest
    // per-step win of the rollout at video sequence (the FFN GELU dominates). Enabled here at the
    // production boundary (not inside the shared `denoise`, which the parity tests reuse eager).
    // sc-4045/F-049: an RAII guard restores this thread's prior setting on return, so the eager
    // parity gates aren't left running compiled after a generate.
    let _compile_glue = crate::CompileGlueGuard::enable();
    // Select the per-pass LoRA strength for stage 1 (a no-op without adapters; sc-2687).
    let stage_one_scales = ScaleContext::new().with_pass(0);
    // Stage 1 -> Learned spatial upsampler -> Stage 2 transition guarded against double-noising (PIPE-4).
    let lat = denoise_with_scales(
        dit,
        stage1_noise,
        context,
        stage1_positions,
        &STAGE1_SIGMAS,
        None,
        cancel,
        on_step,
        Some(&stage_one_scales),
    )?;
    let v_tr = stage2_video_transition(384 * 1024 * 1024)?;
    let BoundaryState::XSigma(lat) = apply_mlx_stream_transition(
        StreamId::Video,
        &v_tr,
        BoundaryState::CleanEstimate {
            latent: lat,
            source: EstimateSource::EndpointEvaluation,
        },
        |clean| {
            let up = upsample_latents(&clean, upsampler, latent_mean, latent_std)?;
            renoise(&up, stage2_noise, STAGE2_SIGMAS[0])
        },
    )?
    else {
        unreachable!("video stage transition yields BoundaryState::XSigma");
    };
    let stage_two_scales = ScaleContext::new().with_pass(1);
    denoise_with_scales(
        dit,
        &lat,
        context,
        stage2_positions,
        &STAGE2_SIGMAS,
        None,
        cancel,
        on_step,
        Some(&stage_two_scales),
    )
}

/// The full 2-stage distilled **I2V** latent pipeline (reference `generate.py` / `generate_av.py`
/// video path with `state`): stage-1 condition + noise + conditioned denoise → 2× upsample → stage-2
/// condition + re-noise + conditioned denoise. Differs from [`generate_t2v_latents`] only in the
/// conditioning state: each stage injects its VAE-encoded image latent at `frame_idx` (clean latent +
/// per-frame `1 − strength` mask), seeds the loop via the [`I2vConditioning::noised`] noiser (so the
/// conditioned frame is pinned and the rest gets the stage's noise), and runs the conditioned denoise.
///
/// * `stage1_image_latent` `(B, 128, 1, h1, w1)` / `stage2_image_latent` `(B, 128, 1, h2, w2)` — the
///   conditioning image VAE-encoded at each stage's latent resolution.
/// * `stage1_noise` / `stage2_noise` — the stage noise (the reference draws fresh `normal`; the
///   parity seam injects the reference samples). The conditioned frame ignores it (mask).
/// * `frame_idx` / `strength` — single-image I2V uses `frame_idx = 0`; `strength = 1.0` fully pins
///   the conditioned frame.
///
/// Returns the final full-res latents `(B, 128, F, h2, w2)`.
#[allow(clippy::too_many_arguments)]
pub fn generate_i2v_latents(
    dit: &LtxDiT,
    upsampler: &LatentUpsampler,
    stage1_image_latent: &Array,
    stage1_noise: &Array,
    stage1_positions: &Array,
    stage2_image_latent: &Array,
    stage2_noise: &Array,
    stage2_positions: &Array,
    context: &Array,
    latent_mean: &Array,
    latent_std: &Array,
    frame_idx: i32,
    strength: f32,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
) -> Result<Array> {
    // Stage 1: condition over a zero base, noise (σ₀ = 1.0), conditioned denoise. The image latent is
    // cast to the base/noise dtype (the f32 VAE encoder feeds a bf16 path with a sub-ULP cast — the
    // same post-encode quality island as the VAE decode; a no-op when both are already f32/bf16).
    let zeros1 = Array::zeros::<f32>(stage1_noise.shape())?.as_dtype(stage1_noise.dtype())?;
    let cond1 = stage1_image_latent.as_dtype(zeros1.dtype())?;
    let st1 = apply_conditioning(&zeros1, &cond1, frame_idx, strength)?;
    let st1 = st1.noised(stage1_noise, STAGE1_SIGMAS[0])?;
    let lat = denoise(
        dit,
        &st1.latent,
        context,
        stage1_positions,
        &STAGE1_SIGMAS,
        Some(&st1),
        cancel,
        on_step,
    )?;

    // Upsample 2× and re-noise stage-2 through the typed transition guard (PIPE-4).
    let v_tr = stage2_video_transition(384 * 1024 * 1024)?;
    let st2 = match TransitionBoundaryGuard::new(
        StreamId::Video,
        BoundaryState::CleanEstimate {
            latent: lat,
            source: EstimateSource::EndpointEvaluation,
        },
    )
    .apply(&v_tr, |state| match state {
        BoundaryState::CleanEstimate { latent: clean, .. } => {
            let up = upsample_latents(&clean, upsampler, latent_mean, latent_std)
                .map_err(mlx_gen::gen_core::Error::from)?;
            let cond2 = stage2_image_latent
                .as_dtype(up.dtype())
                .map_err(|e| mlx_gen::gen_core::Error::from(Error::from(e)))?;
            let st2 = apply_conditioning(&up, &cond2, frame_idx, strength)
                .map_err(mlx_gen::gen_core::Error::from)?;
            let st2 = st2
                .noised(stage2_noise, STAGE2_SIGMAS[0])
                .map_err(mlx_gen::gen_core::Error::from)?;
            Ok(BoundaryState::XSigma(st2))
        }
        _ => unreachable!(),
    }) {
        Ok(BoundaryState::XSigma(st2)) => st2,
        Err(err) => return Err(err.into()),
        _ => unreachable!(),
    };

    // Stage 2: conditioned denoise from transitioned XSigma state.
    denoise(
        dit,
        &st2.latent,
        context,
        stage2_positions,
        &STAGE2_SIGMAS,
        Some(&st2),
        cancel,
        on_step,
    )
}

/// [`generate_t2v_latents`] + VAE decode → uint8 frames `(F, H, W, 3)`.
#[allow(clippy::too_many_arguments)]
pub fn generate_t2v(
    dit: &LtxDiT,
    upsampler: &LatentUpsampler,
    vae: &LtxVideoVae,
    stage1_noise: &Array,
    stage1_positions: &Array,
    stage2_noise: &Array,
    stage2_positions: &Array,
    context: &Array,
    latent_mean: &Array,
    latent_std: &Array,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
) -> Result<Array> {
    let latents = generate_t2v_latents(
        dit,
        upsampler,
        stage1_noise,
        stage1_positions,
        stage2_noise,
        stage2_positions,
        context,
        latent_mean,
        latent_std,
        cancel,
        on_step,
    )?;
    decode_to_frames(vae, &latents, cancel)
}

// ===================================================================================================
// AudioVideo pipeline (sc-2684) — the joint `denoise_av` loop + audio decode → waveform.
// ===================================================================================================

/// One stage's **joint** video+audio denoise loop (`denoise_av`). Distilled T2V+A / I2V+A: no CFG,
/// legacy Euler, audio always enabled (the cross-modal attention couples the streams every step).
/// Audio init is pure noise (no audio I2V — the reference's `video_state` conditions only the video).
///
/// * `video` — `(B, 128, F, H, W)` NCFHW; `audio` — `(B, 8, T, 16)` NCTF.
/// * `*_ctx` — the video (4096) / audio (2048) text embeddings.
/// * `*_pos` — the video `(B,3,Sv,2)` / audio `(B,1,Ta,2)` position grids.
/// * `video_state` — `None` for T2V (uniform per-token σ); `Some` for I2V (the video stream gets
///   per-token `σ·mask` + `apply_denoise_mask` each step, pinning the conditioned frame). The audio
///   stream is unaffected, matching `generate_av.py` (`video_state` is video-only).
#[allow(clippy::too_many_arguments)]
pub fn denoise_av(
    dit: &AvDiT,
    video: &Array,
    audio: &Array,
    video_ctx: &Array,
    audio_ctx: &Array,
    video_pos: &Array,
    audio_pos: &Array,
    sigmas: &[f32],
    video_state: Option<&I2vConditioning>,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
) -> Result<(Array, Array)> {
    denoise_av_with_scales(
        dit,
        video,
        audio,
        video_ctx,
        audio_ctx,
        video_pos,
        audio_pos,
        sigmas,
        video_state,
        cancel,
        on_step,
        None,
        None,
    )
}

/// [`denoise_av`] with adapter scales and optional NAG on the video text cross-attention: only
/// the generated grid rows are guided, an in-place keyframe / first frame and the audio stream are
/// not (see [`gen_core_ltx::nag`]).
#[allow(clippy::too_many_arguments)]
fn denoise_av_with_scales(
    dit: &AvDiT,
    video: &Array,
    audio: &Array,
    video_ctx: &Array,
    audio_ctx: &Array,
    video_pos: &Array,
    audio_pos: &Array,
    sigmas: &[f32],
    video_state: Option<&I2vConditioning>,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
    adapter_scales: Option<&ScaleContext<'_>>,
    nag: Option<&LtxNagText>,
) -> Result<(Array, Array)> {
    denoise_av_with_carry(
        dit,
        video,
        audio,
        video_ctx,
        audio_ctx,
        video_pos,
        audio_pos,
        sigmas,
        video_state,
        cancel,
        on_step,
        adapter_scales,
        false,
        None,
        nag,
    )
}

/// Inputs for one native distilled joint predictor call. The ordinary driver and the
/// continuous window solver share the exact forward path and its adapter pass routing.
pub(crate) struct DistilledAvConditioning<'a> {
    pub(crate) video_ctx: &'a Array,
    pub(crate) audio_ctx: &'a Array,
    pub(crate) video_pos: &'a Array,
    pub(crate) audio_pos: &'a Array,
    pub(crate) generated_slots: Option<&'a Array>,
    pub(crate) rope_epoch: Option<u64>,
}

impl DistilledAvConditioning<'_> {
    pub(crate) fn predict(
        &self,
        dit: &AvDiT,
        video: (&Array, &Array),
        audio: (&Array, &Array),
        scales: Option<&ScaleContext<'_>>,
        video_nag: Option<LtxVideoNag<'_>>,
    ) -> Result<(Array, Array)> {
        dit.forward_controlled_with_scales(
            video.0,
            video.1,
            self.video_ctx,
            None,
            self.video_pos,
            audio.0,
            audio.1,
            self.audio_ctx,
            None,
            self.audio_pos,
            self.generated_slots,
            self.rope_epoch,
            AvPerturbation::NONE,
            scales,
            video_nag,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn denoise_av_with_carry(
    dit: &AvDiT,
    video: &Array,
    audio: &Array,
    video_ctx: &Array,
    audio_ctx: &Array,
    video_pos: &Array,
    audio_pos: &Array,
    sigmas: &[f32],
    video_state: Option<&I2vConditioning>,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
    adapter_scales: Option<&ScaleContext<'_>>,
    exact_video: bool,
    audio_hold: Option<&AudioHold>,
    nag: Option<&LtxNagText>,
) -> Result<(Array, Array)> {
    let nag_rows = nag
        .map(|_| video_nag_rows_for_grid(video.shape(), video_state))
        .transpose()?;
    let video_nag = nag
        .zip(nag_rows.as_deref())
        .map(|(text, rows)| LtxVideoNag { text, rows });
    mlx_gen::video_execution::sampling(
        "ltx_denoise_av",
        "distilled_euler",
        "denoised_x0",
        serde_json::json!({}),
    );
    mlx_gen::video_execution::schedule("ltx_denoise_av", sigmas);
    let v = video.shape();
    let vshape = [v[0], v[1], v[2], v[3], v[4]];
    let audio_layout = MlxAudioLayout::from_array(audio);
    let schedule = resolve_mlx_schedule("ltx_denoise_av", sigmas)?;
    let total_steps = schedule.num_steps();
    // One fresh RoPE epoch for this stage: both position grids are constant across the loop (sc-7141).
    let rope_epoch = Some(dit.next_rope_epoch());
    let conditioning = DistilledAvConditioning {
        video_ctx,
        audio_ctx,
        video_pos,
        audio_pos,
        generated_slots: None,
        rope_epoch,
    };
    let driver = LtxMlxAvDistilledDriver::new(
        "mlx_ltx_denoise_av",
        schedule,
        MlxVideoLayout::Grid {
            shape: vshape,
            i2v: video_state,
        },
        Some(audio_layout),
        |vflat: &Array,
         vts: &Array,
         audio_in: Option<(&Array, &Array)>,
         _sigma: f32,
         _kind: DriverEvaluationKind| {
            let audio = audio_in.expect("audio stream active on the distilled A/V path");
            let (vvel, avel) =
                conditioning.predict(dit, (vflat, vts), audio, adapter_scales, video_nag)?;
            Ok((vvel, Some(avel)))
        },
    )
    .with_carry(exact_video, audio_hold)?;
    let mut run_state = DriverRunState::new();
    let mut on_progress = |event: Progress| {
        if let Progress::Step { current, .. } = event {
            on_step(current as usize);
        }
    };
    let mut hooks = StepHooks::new(&mut on_progress);
    let out = mlx_gen::run_mlx_driver_slices(
        &driver,
        [SliceSpec::full(total_steps)],
        BoundaryState::XSigma(MlxAvState::av(video.clone(), audio.clone())),
        total_steps,
        0,
        cancel,
        None,
        &mut run_state,
        &mut hooks,
        |_, s, _| Ok(s),
    )?;
    let (vlat, alat) = unwrap_xsigma_av(out);
    if let Some(text) = nag {
        text.record_steps(total_steps as usize);
    }
    Ok((vlat, alat.expect("audio stream preserved in denoise_av")))
}

/// The non-distilled LTX-2.5 stage-1 loop.  Each of the thirty transitions executes the four
/// official multimodal-guidance evaluations: positive, negative-text, STG-perturbed (self-attention
/// skipped only at block 28), and modality-isolated (A2V/V2A skipped at every block).  Guidance is
/// combined on denoised predictions in f32 and rescaled independently for video and audio.
#[allow(clippy::too_many_arguments)]
pub fn denoise_av_dev(
    dit: &AvDiT,
    video: &Array,
    audio: &Array,
    video_ctx: &Array,
    audio_ctx: &Array,
    negative_video_ctx: &Array,
    negative_audio_ctx: &Array,
    video_pos: &Array,
    audio_pos: &Array,
    sigmas: &[f32],
    video_state: Option<&I2vConditioning>,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
) -> Result<(Array, Array)> {
    denoise_av_dev_with_scales(
        dit,
        video,
        audio,
        video_ctx,
        audio_ctx,
        negative_video_ctx,
        negative_audio_ctx,
        video_pos,
        audio_pos,
        sigmas,
        video_state,
        cancel,
        on_step,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn denoise_av_dev_with_scales(
    dit: &AvDiT,
    video: &Array,
    audio: &Array,
    video_ctx: &Array,
    audio_ctx: &Array,
    negative_video_ctx: &Array,
    negative_audio_ctx: &Array,
    video_pos: &Array,
    audio_pos: &Array,
    sigmas: &[f32],
    video_state: Option<&I2vConditioning>,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
    adapter_scales: Option<&ScaleContext<'_>>,
) -> Result<(Array, Array)> {
    mlx_gen::video_execution::sampling(
        "ltx_denoise_av_dev",
        "distilled_euler",
        "denoised_x0",
        serde_json::json!({}),
    );
    mlx_gen::video_execution::schedule("ltx_denoise_av_dev", sigmas);
    let v = video.shape();
    let vshape = [v[0], v[1], v[2], v[3], v[4]];
    let [vb, vc, vf, vh, vw] = vshape;
    let audio_layout = MlxAudioLayout::from_array(audio);
    let [ab, ac, at, af] = audio_layout.shape;
    let schedule = resolve_mlx_schedule("ltx_denoise_av_dev", sigmas)?;
    let total_steps = schedule.num_steps();
    let rope_epoch = Some(dit.next_rope_epoch());

    let driver = LtxMlxDevGuidedDriver::new(
        "mlx_ltx_denoise_av_dev",
        schedule,
        MlxVideoLayout::Grid {
            shape: vshape,
            i2v: video_state,
        },
        Some(audio_layout),
        |cur: &MlxAvState,
         vflat: &Array,
         vts: &Array,
         audio_in: Option<(&Array, &Array)>,
         sigma: f32,
         _kind: DriverEvaluationKind| {
            let alat = cur.audio.as_ref().expect("audio stream active");
            let (aflat, ats) = audio_in.expect("audio flattened");
            let dt = cur.video.dtype();
            let forward = |vctx: &Array, actx: &Array, perturbation: AvPerturbation| {
                dit.forward_controlled_with_scales(
                    vflat,
                    vts,
                    vctx,
                    None,
                    video_pos,
                    aflat,
                    ats,
                    actx,
                    None,
                    audio_pos,
                    None,
                    rope_epoch,
                    perturbation,
                    adapter_scales,
                    None,
                )
            };
            let (cond_v, cond_a) = forward(video_ctx, audio_ctx, AvPerturbation::NONE)?;
            let (uncond_v, uncond_a) =
                forward(negative_video_ctx, negative_audio_ctx, AvPerturbation::NONE)?;
            let (perturbed_v, perturbed_a) = forward(
                video_ctx,
                audio_ctx,
                AvPerturbation::stg(crate::dev_sampler::MLX_STG_BLOCKS),
            )?;
            let (isolated_v, isolated_a) =
                forward(video_ctx, audio_ctx, AvPerturbation::modality_isolated())?;
            let sig = scalar(sigma).as_dtype(dt)?;
            let to_stream_denoised = |vvel: Array, avel: Array| -> Result<(Array, Array)> {
                let vvel = vvel
                    .transpose_axes(&[0, 2, 1])?
                    .reshape(&[vb, vc, vf, vh, vw])?;
                let avel = avel
                    .reshape(&[ab, at, ac, af])?
                    .transpose_axes(&[0, 2, 1, 3])?;
                Ok((
                    to_denoised(&cur.video, &vvel, &sig)?,
                    to_denoised(alat, &avel, &sig)?,
                ))
            };
            let (cond_v, cond_a) = to_stream_denoised(cond_v, cond_a)?;
            let (uncond_v, uncond_a) = to_stream_denoised(uncond_v, uncond_a)?;
            let (perturbed_v, perturbed_a) = to_stream_denoised(perturbed_v, perturbed_a)?;
            let (isolated_v, isolated_a) = to_stream_denoised(isolated_v, isolated_a)?;
            let vden = crate::dev_sampler::combine_guidance(
                &cond_v,
                &uncond_v,
                &perturbed_v,
                &isolated_v,
                crate::params::LTX_2_5_PARAMS.video_guider,
            )?;
            let aden = crate::dev_sampler::combine_guidance(
                &cond_a,
                &uncond_a,
                &perturbed_a,
                &isolated_a,
                crate::params::LTX_2_5_PARAMS.audio_guider,
            )?;
            Ok((vden, Some(aden), 4))
        },
    );
    let mut run_state = DriverRunState::new();
    let mut on_progress = |event: Progress| {
        if let Progress::Step { current, .. } = event {
            on_step(current as usize);
        }
    };
    let mut hooks = StepHooks::new(&mut on_progress);
    let out = mlx_gen::run_mlx_driver_slices(
        &driver,
        [SliceSpec::full(total_steps)],
        BoundaryState::XSigma(MlxAvState::av(video.clone(), audio.clone())),
        total_steps,
        0,
        cancel,
        None,
        &mut run_state,
        &mut hooks,
        |_, s, _| Ok(s),
    )?;
    let (vlat, alat) = unwrap_xsigma_av(out);
    Ok((
        vlat,
        alat.expect("audio stream preserved in denoise_av_dev"),
    ))
}

/// One stage's joint video+audio denoise driven by a **curated unified solver** (epic 7114, sc-7122) —
/// the additive alternative to the native [`denoise_av`] EDM-free legacy Euler, for the **T2V+A** path
/// (uniform per-token σ). Routes any curated [`mlx_gen::Solver`] through
/// [`mlx_gen::run_av_curated_sampler`], whose two-stream [`mlx_gen::MlxAvLatentOps`] integrates the
/// video + audio latents together over LTX's baked distilled σ schedule (no scheduler axis).
///
/// LTX is **distilled** (the baked 8+3-step schedule) — `euler` is the trained/recommended integrator
/// and stays the byte-exact default (N1, via [`denoise_av`]); the other curated solvers are exposed for
/// parity with ComfyUI's sampler menu. The **I2V** path (per-token `σ·mask` + the post-step
/// `apply_denoise_mask` blend) has no single-eval curated-sampler hook, so it stays on [`denoise_av`].
#[allow(clippy::too_many_arguments)]
pub fn denoise_av_curated(
    dit: &AvDiT,
    sampler_name: &str,
    video: &Array,
    audio: &Array,
    video_ctx: &Array,
    audio_ctx: &Array,
    video_pos: &Array,
    audio_pos: &Array,
    sigmas: &[f32],
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<(Array, Array)> {
    denoise_av_curated_with_scales(
        dit,
        sampler_name,
        video,
        audio,
        video_ctx,
        audio_ctx,
        video_pos,
        audio_pos,
        sigmas,
        seed,
        cancel,
        on_progress,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn denoise_av_curated_with_scales(
    dit: &AvDiT,
    sampler_name: &str,
    video: &Array,
    audio: &Array,
    video_ctx: &Array,
    audio_ctx: &Array,
    video_pos: &Array,
    audio_pos: &Array,
    sigmas: &[f32],
    seed: u64,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    adapter_scales: Option<&ScaleContext<'_>>,
    nag: Option<&LtxNagText>,
) -> Result<(Array, Array)> {
    // Curated samplers run pure text-to-video: every video row is generated.
    let nag_rows = nag
        .map(|_| video_nag_rows_for_grid(video.shape(), None))
        .transpose()?;
    let video_nag = nag
        .zip(nag_rows.as_deref())
        .map(|(text, rows)| LtxVideoNag { text, rows });
    mlx_gen::video_execution::curated_sampling(
        "ltx_denoise_av_curated",
        sampler_name,
        "flow_velocity",
        serde_json::json!({}),
    );
    mlx_gen::video_execution::schedule("ltx_denoise_av_curated", sigmas);
    let dt = video.dtype();
    let v = video.shape();
    let (vb, vc, vf, vh, vw) = (v[0], v[1], v[2], v[3], v[4]);
    let v_tokens = vf * vh * vw;
    let a = audio.shape();
    let (ab, ac, at, af) = (a[0], a[1], a[2], a[3]);
    // One fresh RoPE epoch for this stage (both position grids are constant across the loop, sc-7141).
    let rope_epoch = Some(dit.next_rope_epoch());
    let init = AvLatents {
        video: video.clone(),
        audio: audio.clone(),
    };
    let out = mlx_gen::run_av_curated_sampler(
        mlx_gen::SamplerRun {
            sampler_name: Some(sampler_name),
            sigmas,
            seed,
            cancel,
            on_progress,
        },
        init,
        |x, sigma| {
            // Flatten: video (B,C,F,H,W)→(B,Sv,C); audio (B,C,T,F)→(B,T,C·F). Uniform per-token σ.
            let vflat = x.video.reshape(&[vb, vc, -1])?.transpose_axes(&[0, 2, 1])?;
            let aflat = x
                .audio
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[ab, at, ac * af])?;
            let vts = broadcast_to(&scalar(sigma).as_dtype(dt)?, &[vb, v_tokens])?;
            let ats = broadcast_to(&scalar(sigma).as_dtype(dt)?, &[ab, at])?;
            let (vvel, avel) = dit.forward_controlled_with_scales(
                &vflat,
                &vts,
                video_ctx,
                None,
                video_pos,
                &aflat,
                &ats,
                audio_ctx,
                None,
                audio_pos,
                None,
                rope_epoch,
                AvPerturbation::NONE,
                adapter_scales,
                video_nag,
            )?;
            let vvel = vvel
                .transpose_axes(&[0, 2, 1])?
                .reshape(&[vb, vc, vf, vh, vw])?;
            let avel = avel
                .reshape(&[ab, at, ac, af])?
                .transpose_axes(&[0, 2, 1, 3])?;
            // run_av_curated_sampler integrates the velocity over the FLOW convention (x0 = x − σ·v per
            // stream), reproducing the native `to_denoised` + `euler_step` at first order.
            Ok(AvLatents {
                video: vvel,
                audio: avel,
            })
        },
    )?;
    if let Some(text) = nag {
        text.record_steps(sigmas.len().saturating_sub(1));
    }
    Ok((out.video, out.audio))
}

/// A replace-latent keyframe at both pipeline stages: the conditioning latent VAE-encoded at stage-1
/// (half-res) and stage-2 (full-res) resolution, the **latent** frame index it pins, and its strength
/// (mask `1 − strength`). Single-image I2V = one keyframe at frame 0; **first_last_frame** = two
/// (frame 0 and the last latent frame). The replace-latent mechanism rewrites grid frames in place, so
/// it drives the existing [`denoise_av`] loop unchanged (no token-native loop).
#[derive(Clone, Copy)]
pub struct StageKeyframe<'a> {
    pub stage1: &'a Array,
    pub stage2: &'a Array,
    pub frame_idx: i32,
    pub strength: f32,
}

/// Build the per-stage [`I2vConditioning`] for a stage's `keyframes` over `base` (zeros for stage 1,
/// the upscaled latent for stage 2), casting each conditioning latent to the base dtype. Empty → T2V.
pub(crate) fn stage_keyframe_state(
    base: &Array,
    keyframes: &[StageKeyframe],
    stage1: bool,
) -> Result<Option<I2vConditioning>> {
    if keyframes.is_empty() {
        return Ok(None);
    }
    let dt = base.dtype();
    let cast: Vec<Array> = keyframes
        .iter()
        .map(|k| Ok((if stage1 { k.stage1 } else { k.stage2 }).as_dtype(dt)?))
        .collect::<Result<_>>()?;
    let kfs: Vec<Keyframe> = keyframes
        .iter()
        .zip(&cast)
        .map(|(k, l)| Keyframe {
            latent: l,
            frame_idx: k.frame_idx,
            strength: k.strength,
        })
        .collect();
    Ok(Some(apply_keyframes(base, &kfs)?))
}

/// Stage-1 **token-native** joint video+audio denoise for the keyframe-append (IC-LoRA) path. The
/// video stream is a [`VideoTokenState`] whose token sequence already includes the appended
/// conditioning clips (so it is **not** a grid); the audio stream is the usual `(B, 8, T, 16)` grid.
/// Mirrors [`denoise_av`] but takes the video as tokens + per-token `positions`/`denoise_mask`/`clean`
/// (so the appended tokens carry their own RoPE positions) and pins the conditioning tokens each step.
/// Returns `(video_token_state_after, audio_grid)`; the caller reads back the generated grid via
/// [`VideoTokenState::target_tokens`] + `unpatchify_grid`.
#[allow(clippy::too_many_arguments)]
pub fn denoise_av_tokens(
    dit: &AvDiT,
    video: &VideoTokenState,
    audio: &Array,
    video_ctx: &Array,
    audio_ctx: &Array,
    audio_pos: &Array,
    sigmas: &[f32],
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
) -> Result<(VideoTokenState, Array)> {
    denoise_av_tokens_with_scales(
        dit, video, audio, video_ctx, audio_ctx, audio_pos, sigmas, cancel, on_step, None, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_av_tokens_with_scales(
    dit: &AvDiT,
    video: &VideoTokenState,
    audio: &Array,
    video_ctx: &Array,
    audio_ctx: &Array,
    audio_pos: &Array,
    sigmas: &[f32],
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
    adapter_scales: Option<&ScaleContext<'_>>,
    nag: Option<&LtxNagText>,
) -> Result<(VideoTokenState, Array)> {
    denoise_av_tokens_with_carry(
        dit,
        video,
        audio,
        video_ctx,
        audio_ctx,
        audio_pos,
        sigmas,
        cancel,
        on_step,
        adapter_scales,
        false,
        None,
        nag,
    )
}

#[allow(clippy::too_many_arguments)]
fn denoise_av_tokens_with_carry(
    dit: &AvDiT,
    video: &VideoTokenState,
    audio: &Array,
    video_ctx: &Array,
    audio_ctx: &Array,
    audio_pos: &Array,
    sigmas: &[f32],
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
    adapter_scales: Option<&ScaleContext<'_>>,
    exact_video: bool,
    audio_hold: Option<&AudioHold>,
    nag: Option<&LtxNagText>,
) -> Result<(VideoTokenState, Array)> {
    // The roles of the video rows are fixed for the whole stage by its token state.
    let nag_rows = nag.map(|_| video_nag_rows_for_state(video)).transpose()?;
    let video_nag = nag
        .zip(nag_rows.as_deref())
        .map(|(text, rows)| LtxVideoNag { text, rows });
    mlx_gen::video_execution::sampling(
        "ltx_denoise_av_tokens",
        "distilled_euler",
        "denoised_x0",
        serde_json::json!({}),
    );
    mlx_gen::video_execution::schedule("ltx_denoise_av_tokens", sigmas);
    let audio_layout = MlxAudioLayout::from_array(audio);
    let schedule = resolve_mlx_schedule("ltx_denoise_av_tokens", sigmas)?;
    let total_steps = schedule.num_steps();
    let rope_epoch = Some(dit.next_rope_epoch());

    let conditioning = DistilledAvConditioning {
        video_ctx,
        audio_ctx,
        video_pos: &video.positions,
        audio_pos,
        generated_slots: video.keyframes_mask.as_ref(),
        rope_epoch,
    };
    let driver = LtxMlxAvDistilledDriver::new(
        "mlx_ltx_denoise_av_tokens",
        schedule,
        MlxVideoLayout::Tokens {
            clean_latent: &video.clean_latent,
            denoise_mask: &video.denoise_mask,
        },
        Some(audio_layout),
        |vtok: &Array,
         vts: &Array,
         audio_in: Option<(&Array, &Array)>,
         _sigma: f32,
         _kind: DriverEvaluationKind| {
            let audio = audio_in.expect("audio stream active on the distilled A/V path");
            let (vvel, avel) =
                conditioning.predict(dit, (vtok, vts), audio, adapter_scales, video_nag)?;
            Ok((vvel, Some(avel)))
        },
    )
    .with_carry(exact_video, audio_hold)?;
    let mut run_state = DriverRunState::new();
    let mut on_progress = |event: Progress| {
        if let Progress::Step { current, .. } = event {
            on_step(current as usize);
        }
    };
    let mut hooks = StepHooks::new(&mut on_progress);
    let out = mlx_gen::run_mlx_driver_slices(
        &driver,
        [SliceSpec::full(total_steps)],
        BoundaryState::XSigma(MlxAvState::av(video.latent.clone(), audio.clone())),
        total_steps,
        0,
        cancel,
        None,
        &mut run_state,
        &mut hooks,
        |_, s, _| Ok(s),
    )?;
    let (vtok, alat) = unwrap_xsigma_av(out);
    if let Some(text) = nag {
        text.record_steps(total_steps as usize);
    }
    Ok((
        VideoTokenState {
            latent: vtok,
            clean_latent: video.clean_latent.clone(),
            denoise_mask: video.denoise_mask.clone(),
            positions: video.positions.clone(),
            target_tokens: video.target_tokens,
            keyframes_mask: video.keyframes_mask.clone(),
            generated_keyframe_layout: video.generated_keyframe_layout.clone(),
        },
        alat.expect("audio stream preserved in denoise_av_tokens"),
    ))
}

/// The non-distilled LTX-2.5 counterpart to [`denoise_av_tokens`]. This keeps the IC-LoRA and DFR
/// token-native stage-one paths on the same thirty-transition four-pass choreography as the plain
/// grid path: positive, negative-text, STG self-attention perturbation, and modality isolation.
/// Appended conditioning tokens remain pinned after the denoised predictions are guided, exactly as
/// they are in the distilled token loop.
#[allow(clippy::too_many_arguments)]
pub fn denoise_av_tokens_dev(
    dit: &AvDiT,
    video: &VideoTokenState,
    audio: &Array,
    video_ctx: &Array,
    audio_ctx: &Array,
    negative_video_ctx: &Array,
    negative_audio_ctx: &Array,
    audio_pos: &Array,
    sigmas: &[f32],
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
) -> Result<(VideoTokenState, Array)> {
    denoise_av_tokens_dev_with_scales(
        dit,
        video,
        audio,
        video_ctx,
        audio_ctx,
        negative_video_ctx,
        negative_audio_ctx,
        audio_pos,
        sigmas,
        cancel,
        on_step,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_av_tokens_dev_with_scales(
    dit: &AvDiT,
    video: &VideoTokenState,
    audio: &Array,
    video_ctx: &Array,
    audio_ctx: &Array,
    negative_video_ctx: &Array,
    negative_audio_ctx: &Array,
    audio_pos: &Array,
    sigmas: &[f32],
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
    adapter_scales: Option<&ScaleContext<'_>>,
) -> Result<(VideoTokenState, Array)> {
    mlx_gen::video_execution::sampling(
        "ltx_denoise_av_tokens_dev",
        "distilled_euler",
        "denoised_x0",
        serde_json::json!({}),
    );
    mlx_gen::video_execution::schedule("ltx_denoise_av_tokens_dev", sigmas);
    let audio_layout = MlxAudioLayout::from_array(audio);
    let [ab, ac, at, af] = audio_layout.shape;
    let schedule = resolve_mlx_schedule("ltx_denoise_av_tokens_dev", sigmas)?;
    let total_steps = schedule.num_steps();
    let rope_epoch = Some(dit.next_rope_epoch());

    let driver = LtxMlxDevGuidedDriver::new(
        "mlx_ltx_denoise_av_tokens_dev",
        schedule,
        MlxVideoLayout::Tokens {
            clean_latent: &video.clean_latent,
            denoise_mask: &video.denoise_mask,
        },
        Some(audio_layout),
        |cur: &MlxAvState,
         vtok: &Array,
         vts: &Array,
         audio_in: Option<(&Array, &Array)>,
         sigma: f32,
         _kind: DriverEvaluationKind| {
            let alat = cur.audio.as_ref().expect("audio stream active");
            let (aflat, ats) = audio_in.expect("audio flattened");
            let dt = cur.video.dtype();
            let forward = |vctx: &Array, actx: &Array, perturbation: AvPerturbation| {
                dit.forward_controlled_with_scales(
                    vtok,
                    vts,
                    vctx,
                    None,
                    &video.positions,
                    aflat,
                    ats,
                    actx,
                    None,
                    audio_pos,
                    video.keyframes_mask.as_ref(),
                    rope_epoch,
                    perturbation,
                    adapter_scales,
                    None,
                )
            };
            let (cond_v, cond_a) = forward(video_ctx, audio_ctx, AvPerturbation::NONE)?;
            let (uncond_v, uncond_a) =
                forward(negative_video_ctx, negative_audio_ctx, AvPerturbation::NONE)?;
            let (perturbed_v, perturbed_a) = forward(
                video_ctx,
                audio_ctx,
                AvPerturbation::stg(crate::dev_sampler::MLX_STG_BLOCKS),
            )?;
            let (isolated_v, isolated_a) =
                forward(video_ctx, audio_ctx, AvPerturbation::modality_isolated())?;
            let sig = scalar(sigma).as_dtype(dt)?;
            let to_stream_denoised = |vvel: Array, avel: Array| -> Result<(Array, Array)> {
                let avel = avel
                    .reshape(&[ab, at, ac, af])?
                    .transpose_axes(&[0, 2, 1, 3])?;
                Ok((
                    to_denoised(&cur.video, &vvel, &sig)?,
                    to_denoised(alat, &avel, &sig)?,
                ))
            };
            let (cond_v, cond_a) = to_stream_denoised(cond_v, cond_a)?;
            let (uncond_v, uncond_a) = to_stream_denoised(uncond_v, uncond_a)?;
            let (perturbed_v, perturbed_a) = to_stream_denoised(perturbed_v, perturbed_a)?;
            let (isolated_v, isolated_a) = to_stream_denoised(isolated_v, isolated_a)?;
            let vden = crate::dev_sampler::combine_guidance(
                &cond_v,
                &uncond_v,
                &perturbed_v,
                &isolated_v,
                crate::params::LTX_2_5_PARAMS.video_guider,
            )?;
            let aden = crate::dev_sampler::combine_guidance(
                &cond_a,
                &uncond_a,
                &perturbed_a,
                &isolated_a,
                crate::params::LTX_2_5_PARAMS.audio_guider,
            )?;
            Ok((vden, Some(aden), 4))
        },
    );
    let mut run_state = DriverRunState::new();
    let mut on_progress = |event: Progress| {
        if let Progress::Step { current, .. } = event {
            on_step(current as usize);
        }
    };
    let mut hooks = StepHooks::new(&mut on_progress);
    let out = mlx_gen::run_mlx_driver_slices(
        &driver,
        [SliceSpec::full(total_steps)],
        BoundaryState::XSigma(MlxAvState::av(video.latent.clone(), audio.clone())),
        total_steps,
        0,
        cancel,
        None,
        &mut run_state,
        &mut hooks,
        |_, s, _| Ok(s),
    )?;
    let (vtok, alat) = unwrap_xsigma_av(out);
    Ok((
        VideoTokenState {
            latent: vtok,
            clean_latent: video.clean_latent.clone(),
            denoise_mask: video.denoise_mask.clone(),
            positions: video.positions.clone(),
            target_tokens: video.target_tokens,
            keyframes_mask: video.keyframes_mask.clone(),
            generated_keyframe_layout: video.generated_keyframe_layout.clone(),
        },
        alat.expect("audio stream preserved in denoise_av_tokens_dev"),
    ))
}

/// The audio side of an ancestral token denoise, when the audio modality is present.
///
/// Deliberately mask-free: the reference loop post-processes BOTH modalities after noise
/// injection, but the audio `LatentState` it does that with always carries an all-ones
/// `denoise_mask` (audio is never conditioned on this engine's surface), so its re-pin is the
/// identity `x·1 + clean·0`. Carrying no mask here is that identity by construction — if audio
/// conditioning ever lands, this struct must grow the `clean`/`mask` pair and the loop must
/// re-pin audio exactly like video (sc-18789 review note).
pub struct AncestralAudio<'a> {
    /// `(B, 8, T, 16)` audio latent grid.
    pub latent: &'a Array,
    pub ctx: &'a Array,
    pub positions: &'a Array,
}

/// Token-native **rectified-flow ancestral** joint denoise (sc-18789) — the reference
/// `euler_ancestral_denoising_loop` + `EulerAncestralDiffusionStep` over a [`VideoTokenState`]:
///
/// * per step, the x0 prediction is mask-corrected (`post_process_latent`) exactly like the
///   deterministic loop;
/// * a terminal `σ_next = 0` short-circuits to the corrected x0;
/// * otherwise the RF-ancestral update runs — interpolate to `σ_down`, variance-preserving rescale,
///   inject `renoise_coeff · s_noise` of fresh seeded Gaussian noise — and, because injected noise
///   lands on conditioning tokens too, the conditioning mask is re-applied to the *stepped* latent
///   (the reference re-pins after noise injection, `draw_noise` branch only);
/// * `audio: None` runs the video-only AV forward (the DFR temporal-tile configuration —
///   cross-modal attention skipped, matching the reference `audio=None` stage call);
/// * noise draws are keyed on `(noise_seed, step, modality)` — deterministic per seed, distinct per
///   step, video before audio. Bit-parity with torch's generator stream is not a goal (the noise
///   *distribution* and its seed-determinism are the contract).
///
/// At `eta = 0` the update is algebraically the deterministic Euler interpolation and no noise is
/// drawn. Returns the final state (and the audio latent when the modality was present).
#[allow(clippy::too_many_arguments)]
pub fn denoise_tokens_rf_ancestral(
    dit: &AvDiT,
    video: &VideoTokenState,
    video_ctx: &Array,
    audio: Option<AncestralAudio<'_>>,
    sigmas: &[f32],
    eta: f32,
    s_noise: f32,
    noise_seed: u64,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
) -> Result<(VideoTokenState, Option<Array>)> {
    denoise_tokens_rf_ancestral_with_scales(
        dit, video, video_ctx, audio, sigmas, eta, s_noise, noise_seed, cancel, on_step, None, None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_tokens_rf_ancestral_with_scales(
    dit: &AvDiT,
    video: &VideoTokenState,
    video_ctx: &Array,
    audio: Option<AncestralAudio<'_>>,
    sigmas: &[f32],
    eta: f32,
    s_noise: f32,
    noise_seed: u64,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
    adapter_scales: Option<&ScaleContext<'_>>,
    nag: Option<&LtxNagText>,
) -> Result<(VideoTokenState, Option<Array>)> {
    let nag_rows = nag.map(|_| video_nag_rows_for_state(video)).transpose()?;
    let video_nag = nag
        .zip(nag_rows.as_deref())
        .map(|(text, rows)| LtxVideoNag { text, rows });
    mlx_gen::video_execution::sampling(
        "ltx_denoise_tokens_rf_ancestral",
        "rf_ancestral",
        "denoised_x0",
        serde_json::json!({}),
    );
    mlx_gen::video_execution::schedule("ltx_denoise_tokens_rf_ancestral", sigmas);
    let audio_layout = audio.as_ref().map(|a| MlxAudioLayout::from_array(a.latent));
    let schedule = resolve_mlx_schedule("ltx_denoise_tokens_rf_ancestral", sigmas)?;
    let total_steps = schedule.num_steps();
    let rope_epoch = Some(dit.next_rope_epoch());

    let driver = LtxMlxRfAncestralDriver::new(
        "mlx_ltx_denoise_tokens_rf_ancestral",
        schedule,
        &video.clean_latent,
        &video.denoise_mask,
        audio_layout,
        eta,
        s_noise,
        |vtok: &Array,
         vts: &Array,
         audio_in: Option<(&Array, &Array)>,
         _sigma: f32,
         _kind: DriverEvaluationKind| match (audio_in, &audio) {
            (Some((aflat, ats)), Some(a)) => {
                let (vv, av) = dit.forward_controlled_with_scales(
                    vtok,
                    vts,
                    video_ctx,
                    None,
                    &video.positions,
                    aflat,
                    ats,
                    a.ctx,
                    None,
                    a.positions,
                    video.keyframes_mask.as_ref(),
                    rope_epoch,
                    AvPerturbation::NONE,
                    adapter_scales,
                    video_nag,
                )?;
                Ok((vv, Some(av)))
            }
            _ => {
                let vv = dit.forward_video_only_controlled_with_scales(
                    vtok,
                    vts,
                    video_ctx,
                    None,
                    &video.positions,
                    video.keyframes_mask.as_ref(),
                    rope_epoch,
                    AvPerturbation::NONE,
                    adapter_scales,
                    video_nag,
                )?;
                Ok((vv, None))
            }
        },
        MlxSeededKeyNoise { noise_seed },
    );
    let initial = match &audio {
        Some(a) => MlxAvState::av(video.latent.clone(), a.latent.clone()),
        None => MlxAvState::video_only(video.latent.clone()),
    };
    let mut run_state = DriverRunState::new();
    let mut on_progress = |event: Progress| {
        if let Progress::Step { current, .. } = event {
            on_step(current as usize);
        }
    };
    let mut hooks = StepHooks::new(&mut on_progress);
    let out = mlx_gen::run_mlx_driver_slices(
        &driver,
        [SliceSpec::full(total_steps)],
        BoundaryState::XSigma(initial),
        total_steps,
        noise_seed,
        cancel,
        None,
        &mut run_state,
        &mut hooks,
        |_, s, _| Ok(s),
    )?;
    let (vtok, alat) = unwrap_xsigma_av(out);
    if let Some(text) = nag {
        text.record_steps(total_steps as usize);
    }

    Ok((
        VideoTokenState {
            latent: vtok,
            clean_latent: video.clean_latent.clone(),
            denoise_mask: video.denoise_mask.clone(),
            positions: video.positions.clone(),
            target_tokens: video.target_tokens,
            keyframes_mask: video.keyframes_mask.clone(),
            generated_keyframe_layout: video.generated_keyframe_layout.clone(),
        },
        alat,
    ))
}

/// The full 2-stage **AudioVideo** latent pipeline: joint stage-1 denoise → 2× upsample the **video**
/// (audio is not upsampled) → re-noise both → joint stage-2 denoise. Returns `(video_latents (B,128,
/// F,H,W), audio_latents (B,8,T,16))`.
///
/// A non-empty `video_keyframes` switches the **video** stream to replace-latent conditioning (I2V /
/// first_last_frame / multi-keyframe; the audio is always pure-noise, matching `generate_av.py`'s
/// I2V+Audio): each stage injects the VAE-encoded keyframe latents at their frame indices (clean
/// latent plus a `1 − strength` mask), seeds the loop via the [`I2vConditioning::noised`] noiser, and
/// runs the conditioned `denoise_av`.
#[allow(clippy::too_many_arguments)]
pub fn generate_av_latents(
    dit: &AvDiT,
    upsampler: &LatentUpsampler,
    video_s1_noise: &Array,
    video_pos1: &Array,
    video_s2_noise: &Array,
    video_pos2: &Array,
    audio_s1_noise: &Array,
    audio_s2_noise: &Array,
    audio_pos: &Array,
    video_ctx: &Array,
    audio_ctx: &Array,
    latent_mean: &Array,
    latent_std: &Array,
    video_keyframes: &[StageKeyframe],
    sampler: Option<&str>,
    seed: u64,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
) -> Result<(Array, Array)> {
    generate_av_latents_for_variant(
        dit,
        upsampler,
        video_s1_noise,
        video_pos1,
        video_s2_noise,
        video_pos2,
        audio_s1_noise,
        audio_s2_noise,
        audio_pos,
        video_ctx,
        audio_ctx,
        None,
        None,
        crate::dev_sampler::TransformerVariant::Distilled,
        latent_mean,
        latent_std,
        video_keyframes,
        sampler,
        seed,
        cancel,
        on_step,
        None,
    )
}

/// Variant-aware production entry. Distilled calls remain byte-for-byte on [`generate_av_latents`]'s
/// historical path; a dev checkpoint substitutes the guided 30-transition stage 1 and keeps the
/// official simple distilled stage-2 refinement.
#[allow(clippy::too_many_arguments)]
pub fn generate_av_latents_for_variant(
    dit: &AvDiT,
    upsampler: &LatentUpsampler,
    video_s1_noise: &Array,
    video_pos1: &Array,
    video_s2_noise: &Array,
    video_pos2: &Array,
    audio_s1_noise: &Array,
    audio_s2_noise: &Array,
    audio_pos: &Array,
    video_ctx: &Array,
    audio_ctx: &Array,
    negative_video_ctx: Option<&Array>,
    negative_audio_ctx: Option<&Array>,
    variant: crate::dev_sampler::TransformerVariant,
    latent_mean: &Array,
    latent_std: &Array,
    video_keyframes: &[StageKeyframe],
    sampler: Option<&str>,
    seed: u64,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
    nag: Option<&LtxNagText>,
) -> Result<(Array, Array)> {
    generate_av_latents_with_carry(
        dit,
        upsampler,
        video_s1_noise,
        video_pos1,
        video_s2_noise,
        video_pos2,
        audio_s1_noise,
        audio_s2_noise,
        audio_pos,
        video_ctx,
        audio_ctx,
        negative_video_ctx,
        negative_audio_ctx,
        variant,
        latent_mean,
        latent_std,
        video_keyframes,
        sampler,
        seed,
        cancel,
        on_step,
        None,
        nag,
    )
}

pub(crate) struct CarrySampling<'a> {
    pub(crate) plan: &'a LtxCarryPlan,
    pub(crate) clips: &'a [StageClip<'a>],
    pub(crate) stages: Option<[LtxCarryStageBuffers; 2]>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_av_latents_with_carry(
    dit: &AvDiT,
    upsampler: &LatentUpsampler,
    video_s1_noise: &Array,
    video_pos1: &Array,
    video_s2_noise: &Array,
    video_pos2: &Array,
    audio_s1_noise: &Array,
    audio_s2_noise: &Array,
    audio_pos: &Array,
    video_ctx: &Array,
    audio_ctx: &Array,
    negative_video_ctx: Option<&Array>,
    negative_audio_ctx: Option<&Array>,
    variant: crate::dev_sampler::TransformerVariant,
    latent_mean: &Array,
    latent_std: &Array,
    video_keyframes: &[StageKeyframe],
    sampler: Option<&str>,
    seed: u64,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
    mut carry: Option<&mut CarrySampling<'_>>,
    nag: Option<&LtxNagText>,
) -> Result<(Array, Array)> {
    // sc-2963 (rollout of sc-2957): compiled elementwise glue across the joint video/audio/cross-modal
    // AvDiT forward — see `generate_t2v_latents`. Bit-exact, dtype-preserving, enabled at the
    // production boundary (the shared `denoise_av` stays eager for the parity tests). sc-4045/F-049:
    // an RAII guard restores the render thread's prior setting on return.
    let _compile_glue = crate::CompileGlueGuard::enable();
    let execution_plan = crate::dev_sampler::ExecutionPlan::for_variant(variant);
    mlx_gen::video_execution::policy(
        "ltx_execution_plan",
        serde_json::json!({"plan":format!("{execution_plan:?}")}),
    );
    let stage1_sigmas = execution_plan.sigmas.as_slice();
    let plan = carry.as_ref().map(|carry| carry.plan);
    let needs_exact_video =
        plan.is_some_and(|plan| plan.video_hold().is_some() || plan.end_video_hold().is_some());
    let video_state = |base: &Array, stage| match plan {
        Some(plan) => continuity::video_state(base, video_keyframes, plan, stage),
        None => stage_keyframe_state(base, video_keyframes, stage == LtxCarryStage::Stage1),
    };
    let audio_hold = |base: &Array, noise: &Array, sigma, stage| match plan {
        Some(plan) if plan.audio_hold().is_some() || plan.end_audio_hold().is_some() => {
            AudioHold::new(base, noise, sigma, plan, stage)
        }
        _ => Ok(None),
    };
    let audio_hold1 = audio_hold(
        audio_s1_noise,
        audio_s1_noise,
        stage1_sigmas[0],
        LtxCarryStage::Stage1,
    )?;
    let audio_start1 = audio_hold1
        .as_ref()
        .map_or(audio_s1_noise, |hold| &hold.latent);
    // Stage 1: video init = conditioned+noised (replace-latent) or pure noise (T2V); audio = noise.
    let (vlat1, vstate1): (Array, Option<I2vConditioning>) = {
        let zeros =
            Array::zeros::<f32>(video_s1_noise.shape())?.as_dtype(video_s1_noise.dtype())?;
        match video_state(&zeros, LtxCarryStage::Stage1)? {
            Some(st) => {
                let st = st.noised(video_s1_noise, stage1_sigmas[0])?;
                (st.latent.clone(), Some(st))
            }
            None => (video_s1_noise.clone(), None),
        }
    };
    // Select the per-pass LoRA strength for stage 1 (a no-op without adapters; sc-2687).
    let stage_one_scales = ScaleContext::new().with_pass(0);
    // Curated unified solver (epic 7114, sc-7122): the gen-core-only solvers route through the
    // two-stream `denoise_av_curated`; the native distilled Euler default stays on `denoise_av` (N1).
    // Curated only reaches here for pure T2V (`vstate = None`) — the keyframe/I2V per-token-σ path is
    // rejected upstream and falls to the native arm here too as a belt-and-suspenders.
    let clips = carry.as_ref().map_or(&[][..], |carry| carry.clips);
    #[cfg(feature = "model-inference-proof")]
    let native_history = crate::carry_proof::native_history_active();
    #[cfg(not(feature = "model-inference-proof"))]
    let native_history = false;
    let (v, a) = match variant {
        crate::dev_sampler::TransformerVariant::Dev => {
            if nag.is_some() {
                return Err(Error::Unsupported(
                    gen_core_ltx::nag::LTX_DEV_NAG_REFUSAL.into(),
                ));
            }
            if sampler.is_some() {
                return Err(Error::Unsupported(
                    "ltx_2_5: the dev transformer executes its native 30-step guided Euler path; \
                     curated distilled samplers are not applicable"
                        .into(),
                ));
            }
            let negative_video_ctx = negative_video_ctx.ok_or_else(|| {
                Error::Msg(
                    "ltx_2_5: dev sampling requires staged negative video conditioning".into(),
                )
            })?;
            let negative_audio_ctx = negative_audio_ctx.ok_or_else(|| {
                Error::Msg(
                    "ltx_2_5: dev sampling requires staged negative audio conditioning".into(),
                )
            })?;
            denoise_av_dev_with_scales(
                dit,
                &vlat1,
                audio_s1_noise,
                video_ctx,
                audio_ctx,
                negative_video_ctx,
                negative_audio_ctx,
                video_pos1,
                audio_pos,
                stage1_sigmas,
                vstate1.as_ref(),
                cancel,
                on_step,
                Some(&stage_one_scales),
            )?
        }
        crate::dev_sampler::TransformerVariant::Distilled
            if !clips.is_empty() || native_history =>
        {
            let plan = plan.expect("appended conditioning enters this path only for native carry");
            let base = match vstate1.as_ref() {
                Some(state) => VideoTokenState::from_i2v(state, video_pos1)?,
                None => VideoTokenState::base(&vlat1, video_pos1)?,
            };
            #[cfg(feature = "model-inference-proof")]
            let tokens = if native_history {
                assert!(clips.is_empty());
                crate::carry_proof::append_native_history(base, plan)?
            } else {
                append_iclora_clips(base, clips, plan.geometry().fps as f32, plan.start_frame())?
            };
            #[cfg(not(feature = "model-inference-proof"))]
            let tokens =
                append_iclora_clips(base, clips, plan.geometry().fps as f32, plan.start_frame())?;
            let (output, audio) = denoise_av_tokens_with_carry(
                dit,
                &tokens,
                audio_start1,
                video_ctx,
                audio_ctx,
                audio_pos,
                stage1_sigmas,
                cancel,
                on_step,
                Some(&stage_one_scales),
                needs_exact_video,
                audio_hold1.as_ref(),
                nag,
            )?;
            let video = generated_grid(&output, &vlat1)?;
            #[cfg(feature = "model-inference-proof")]
            if native_history {
                crate::carry_proof::observe_native_history_output(&output, &video, plan)?;
            }
            (video, audio)
        }
        crate::dev_sampler::TransformerVariant::Distilled => match (sampler, vstate1.as_ref()) {
            (Some(name), None) => denoise_av_curated_with_scales(
                dit,
                name,
                &vlat1,
                audio_s1_noise,
                video_ctx,
                audio_ctx,
                video_pos1,
                audio_pos,
                stage1_sigmas,
                seed,
                cancel,
                &mut |p| {
                    if let Progress::Step { current, .. } = p {
                        on_step(current as usize)
                    }
                },
                Some(&stage_one_scales),
                nag,
            )?,
            _ => denoise_av_with_carry(
                dit,
                &vlat1,
                audio_start1,
                video_ctx,
                audio_ctx,
                video_pos1,
                audio_pos,
                stage1_sigmas,
                vstate1.as_ref(),
                cancel,
                on_step,
                Some(&stage_one_scales),
                needs_exact_video,
                audio_hold1.as_ref(),
                nag,
            )?,
        },
    };
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    let layout = plan.and_then(LtxCarryPlan::capture_layout);
    let first_capture = layout
        .map(|layout| continuity::capture_stage(layout, &v, &a))
        .transpose()?;
    drop(vstate1);
    drop(audio_hold1);
    // Guard stage transitions per stream: video spatially upsamples + renoises; audio renoises only (PIPE-4).
    let v_tr = stage2_video_transition(384 * 1024 * 1024)?;
    let a_tr = stage2_audio_transition()?;
    let (vlat2, vstate2): (Array, Option<I2vConditioning>) = match TransitionBoundaryGuard::new(
        StreamId::Video,
        BoundaryState::CleanEstimate {
            latent: v,
            source: EstimateSource::EndpointEvaluation,
        },
    )
    .apply(&v_tr, |state| match state {
        BoundaryState::CleanEstimate { latent: clean, .. } => {
            let v = upsample_latents(&clean, upsampler, latent_mean, latent_std)
                .map_err(mlx_gen::gen_core::Error::from)?;
            let out = match video_state(&v, LtxCarryStage::Stage2)
                .map_err(mlx_gen::gen_core::Error::from)?
            {
                Some(st) => {
                    let st = st
                        .noised(video_s2_noise, STAGE2_SIGMAS[0])
                        .map_err(mlx_gen::gen_core::Error::from)?;
                    (st.latent.clone(), Some(st))
                }
                None => (
                    renoise(&v, video_s2_noise, STAGE2_SIGMAS[0])
                        .map_err(mlx_gen::gen_core::Error::from)?,
                    None,
                ),
            };
            Ok(BoundaryState::XSigma(out))
        }
        _ => unreachable!(),
    }) {
        Ok(BoundaryState::XSigma(out)) => out,
        Err(err) => return Err(err.into()),
        _ => unreachable!(),
    };
    let mut audio_hold2 = None;
    let BoundaryState::XSigma(a) = apply_mlx_stream_transition(
        StreamId::Audio,
        &a_tr,
        BoundaryState::CleanEstimate {
            latent: a,
            source: EstimateSource::EndpointEvaluation,
        },
        |clean_a| {
            audio_hold2 = audio_hold(
                &clean_a,
                audio_s2_noise,
                STAGE2_SIGMAS[0],
                LtxCarryStage::Stage2,
            )?;
            match audio_hold2.as_ref() {
                Some(hold) => Ok(hold.latent.clone()),
                None => renoise(&clean_a, audio_s2_noise, STAGE2_SIGMAS[0]),
            }
        },
    )?
    else {
        unreachable!();
    };
    let stage_two_scales = ScaleContext::new().with_pass(1);
    let (video, audio) = match (sampler, vstate2.as_ref()) {
        (Some(name), None) => denoise_av_curated_with_scales(
            dit,
            name,
            &vlat2,
            &a,
            video_ctx,
            audio_ctx,
            video_pos2,
            audio_pos,
            &STAGE2_SIGMAS,
            // Distinct subkey from stage 1 so a stochastic curated solver's per-step noise is
            // decorrelated across stages (a no-op for the deterministic distilled-Euler default).
            seed.wrapping_add(0x5DEE_CE66),
            cancel,
            &mut |p| {
                if let Progress::Step { current, .. } = p {
                    on_step(current as usize)
                }
            },
            Some(&stage_two_scales),
            nag,
        ),
        _ => denoise_av_with_carry(
            dit,
            &vlat2,
            &a,
            video_ctx,
            audio_ctx,
            video_pos2,
            audio_pos,
            &STAGE2_SIGMAS,
            vstate2.as_ref(),
            cancel,
            on_step,
            Some(&stage_two_scales),
            needs_exact_video,
            audio_hold2.as_ref(),
            nag,
        ),
    }?;
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    if let (Some(carry), Some(layout), Some(first)) = (carry.as_mut(), layout, first_capture) {
        carry.stages = Some([first, continuity::capture_stage(layout, &video, &audio)?]);
    }
    Ok((video, audio))
}

/// A stage-1 in-context conditioning clip (extend_clip / video_bridge): the source clip VAE-encoded at
/// **stage-1** (half-res) resolution `(B, 128, cf, h1, w1)`, the **latent** frame index it is appended
/// at (extend = 0; bridge left = 0, right = tail), and its strength (mask `1 − strength`). Per the
/// reference `ICLoraPipeline`, video conditioning is applied in **stage 1 only** (stage 2 re-applies
/// only image/replace-latent conditioning).
#[derive(Clone, Copy)]
pub struct StageClip<'a> {
    pub stage1: &'a Array,
    /// Output-frame coordinate consumed by the appended-token RoPE path. The legacy field name is
    /// retained for source compatibility; request latent indices are converted before construction.
    pub frame_idx: i32,
    pub strength: f32,
}

/// Append all IC-LoRA clips using the request's output cadence. The appended-token grid is a
/// secondary video position grid, so it must share the main video grid's `frames / fps` clock.
pub(crate) fn append_iclora_clips(
    mut state: VideoTokenState,
    clips: &[StageClip<'_>],
    fps: f32,
    start_frame: u64,
) -> Result<VideoTokenState> {
    for clip in clips {
        state = append_keyframe_clip_at(
            &state,
            clip.stage1,
            clip.frame_idx,
            clip.strength,
            TEMPORAL_SCALE,
            SPATIAL_SCALE,
            fps,
            start_frame,
        )?;
    }
    #[cfg(feature = "model-inference-proof")]
    crate::carry_proof::observe_appended_guide(&state)?;
    Ok(state)
}

fn generated_grid(state: &VideoTokenState, grid: &Array) -> Result<Array> {
    let [_, channels, frames, height, width] =
        <[i32; 5]>::try_from(grid.shape()).expect("video grid");
    let indices: Vec<i32> = (0..state.target_tokens).collect();
    let generated = state
        .latent
        .take_axis(Array::from_slice(&indices, &[state.target_tokens]), 1)?;
    unpatchify_grid(&generated, channels, frames, height, width)
}

/// The full 2-stage **IC-LoRA** (keyframe-append) A/V pipeline for extend_clip / video_bridge: stage-1
/// **token-native** denoise with the conditioning clips appended as in-context tokens → read back the
/// generated grid → 2× upsample → stage-2 plain grid denoise (clips are stage-1 only). Audio is
/// pure-noise both stages. `grid_dims = (channels, latent_frames, h1, w1)` describes the stage-1 grid
/// for `unpatchify`. Requires an IC-LoRA adapter installed on `dit` (the appended tokens are inert
/// without it); the mechanism + token layout are weight-independent. Returns `(video_latents (B,128,
/// F,h2,w2), audio_latents)`.
#[allow(clippy::too_many_arguments)]
pub fn generate_av_latents_iclora(
    dit: &AvDiT,
    upsampler: &LatentUpsampler,
    video_s1_noise: &Array,
    video_pos1: &Array,
    video_s2_noise: &Array,
    video_pos2: &Array,
    audio_s1_noise: &Array,
    audio_s2_noise: &Array,
    audio_pos: &Array,
    video_ctx: &Array,
    audio_ctx: &Array,
    negative_video_ctx: Option<&Array>,
    negative_audio_ctx: Option<&Array>,
    variant: crate::dev_sampler::TransformerVariant,
    latent_mean: &Array,
    latent_std: &Array,
    clips: &[StageClip],
    grid_dims: (i32, i32, i32, i32),
    fps: f32,
    cancel: &CancelFlag,
    on_step: &mut dyn FnMut(usize),
    nag: Option<&LtxNagText>,
) -> Result<(Array, Array)> {
    // sc-2963 compiled elementwise glue at the production boundary; sc-4045/F-049 RAII guard restores
    // the render thread's prior setting on return (the shared joint denoise stays eager for parity).
    let _compile_glue = crate::CompileGlueGuard::enable();
    let (c, f, h1, w1) = grid_dims;
    let execution_plan = crate::dev_sampler::ExecutionPlan::for_variant(variant);
    mlx_gen::video_execution::policy(
        "ltx_execution_plan",
        serde_json::json!({"plan":format!("{execution_plan:?}")}),
    );
    let stage1_sigmas = execution_plan.sigmas.as_slice();

    // Stage 1: build the base token state from the noise grid + main positions, append each clip as
    // in-context conditioning tokens, then run the token-native joint denoise.
    let vstate = append_iclora_clips(
        VideoTokenState::base(video_s1_noise, video_pos1)?,
        clips,
        fps,
        0,
    )?;
    let stage_one_scales = ScaleContext::new().with_pass(0);
    let (vstate, a) = match variant {
        crate::dev_sampler::TransformerVariant::Dev => {
            if nag.is_some() {
                return Err(Error::Unsupported(
                    gen_core_ltx::nag::LTX_DEV_NAG_REFUSAL.into(),
                ));
            }
            let negative_video_ctx = negative_video_ctx.ok_or_else(|| {
                Error::Msg(
                    "ltx_2_5: dev IC-LoRA sampling requires staged negative video conditioning"
                        .into(),
                )
            })?;
            let negative_audio_ctx = negative_audio_ctx.ok_or_else(|| {
                Error::Msg(
                    "ltx_2_5: dev IC-LoRA sampling requires staged negative audio conditioning"
                        .into(),
                )
            })?;
            denoise_av_tokens_dev_with_scales(
                dit,
                &vstate,
                audio_s1_noise,
                video_ctx,
                audio_ctx,
                negative_video_ctx,
                negative_audio_ctx,
                audio_pos,
                stage1_sigmas,
                cancel,
                on_step,
                Some(&stage_one_scales),
            )?
        }
        crate::dev_sampler::TransformerVariant::Distilled => denoise_av_tokens_with_scales(
            dit,
            &vstate,
            audio_s1_noise,
            video_ctx,
            audio_ctx,
            audio_pos,
            stage1_sigmas,
            cancel,
            on_step,
            Some(&stage_one_scales),
            nag,
        )?,
    };
    // Read back the generated grid (the first `target_tokens` tokens) → (B, 128, f, h1, w1).
    let tgt_idx: Vec<i32> = (0..vstate.target_tokens).collect();
    let gen_tokens = vstate
        .latent
        .take_axis(Array::from_slice(&tgt_idx, &[vstate.target_tokens]), 1)?;
    let v = unpatchify_grid(&gen_tokens, c, f, h1, w1)?;

    // Stage 2: plain grid denoise through stream-targeted transitions (no clips; audio renoises only).
    let v_tr = stage2_video_transition(384 * 1024 * 1024)?;
    let a_tr = stage2_audio_transition()?;
    let BoundaryState::XSigma(vlat2) = apply_mlx_stream_transition(
        StreamId::Video,
        &v_tr,
        BoundaryState::CleanEstimate {
            latent: v,
            source: EstimateSource::EndpointEvaluation,
        },
        |clean| {
            let v = upsample_latents(&clean, upsampler, latent_mean, latent_std)?;
            renoise(&v, video_s2_noise, STAGE2_SIGMAS[0])
        },
    )?
    else {
        unreachable!();
    };
    let BoundaryState::XSigma(a) = apply_mlx_stream_transition(
        StreamId::Audio,
        &a_tr,
        BoundaryState::CleanEstimate {
            latent: a,
            source: EstimateSource::EndpointEvaluation,
        },
        |clean_a| renoise(&clean_a, audio_s2_noise, STAGE2_SIGMAS[0]),
    )?
    else {
        unreachable!();
    };
    let stage_two_scales = ScaleContext::new().with_pass(1);
    denoise_av_with_scales(
        dit,
        &vlat2,
        &a,
        video_ctx,
        audio_ctx,
        video_pos2,
        audio_pos,
        &STAGE2_SIGMAS,
        None,
        cancel,
        on_step,
        Some(&stage_two_scales),
        nag,
    )
}

/// Decode audio latents → an interleaved-PCM [`AudioTrack`]: `audio_decoder` → mel `(B,2,T',64)` →
/// `vocoder` → waveform `(B,2,samples)` → interleaved `f32`. `decode_audio = audio_decoder → vocoder`.
pub fn decode_audio_track(
    decoder: &AudioDecoder,
    vocoder: &LtxVocoder,
    audio_latents: &Array,
    sample_rate: u32,
    cancel: &CancelFlag,
) -> Result<AudioTrack> {
    // F-051: the audio decode is one monolithic graph (mel decode → vocoder → host readback), so the
    // only meaningful seam is its entry — honor a cancel issued after the (long) video decode but
    // before the audio decode begins.
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    let mel = decoder.decode(audio_latents)?;
    let wav = vocoder.forward(&mel)?; // (B, channels, samples)
    interleave_audio_waveform(wav, sample_rate)
}

/// Continuous windows can carry hundreds of frames of audio. Finish the native mel before
/// evaluating the staged vocoder so its scratch does not share a graph with the audio VAE.
pub(crate) fn decode_window_audio_track(
    decoder: &AudioDecoder,
    vocoder: &LtxVocoder,
    audio_latents: &Array,
    sample_rate: u32,
    cancel: &CancelFlag,
) -> Result<AudioTrack> {
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    let mel = decoder.decode(audio_latents)?;
    mlx_gen::exec_policy::materialize(&mel)?;
    mlx_rs::memory::clear_cache();
    interleave_audio_waveform(vocoder.forward_window(&mel, cancel)?, sample_rate)
}

fn interleave_audio_waveform(wav: Array, sample_rate: u32) -> Result<AudioTrack> {
    let sh = wav.shape();
    // F-113: the reshape below drops the batch axis (`(B,C,S) → (C,S)`), which only holds for B==1.
    // A B>1 waveform would silently fold extra batches into the channel/sample layout — reject it.
    if sh[0] != 1 {
        return Err(Error::Msg(format!(
            "decode_audio_track: expected batch size 1, got {}",
            sh[0]
        )));
    }
    let (channels, samples) = (sh[1] as usize, sh[2]);
    // (1, C, S) → (S, C) → interleaved.
    let interleaved = contiguous(
        &wav.reshape(&[channels as i32, samples])?
            .transpose_axes(&[1, 0])?,
    )?
    .as_dtype(Dtype::Float32)?;
    Ok(AudioTrack {
        samples: interleaved.as_slice::<f32>().to_vec(),
        sample_rate,
        channels: channels as u16,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arr(v: &[f32], shape: &[i32]) -> Array {
        Array::from_slice(v, shape)
    }

    /// This file's own source, for the route guards below.
    const PIPELINE_SRC: &str = include_str!("pipeline.rs");

    /// The body of one `fn` in [`PIPELINE_SRC`], from its signature to the next top-level `}`.
    fn fn_body(name: &str) -> &'static str {
        let start = PIPELINE_SRC
            .find(&format!("fn {name}("))
            .unwrap_or_else(|| panic!("pipeline.rs no longer defines `fn {name}`"));
        let open = PIPELINE_SRC[start..]
            .find('{')
            .expect("a fn signature is followed by its body");
        let rest = &PIPELINE_SRC[start + open..];
        let mut depth = 0usize;
        for (i, c) in rest.char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return &rest[..=i];
                    }
                }
                _ => {}
            }
        }
        panic!("unbalanced braces while slicing `fn {name}`");
    }

    /// sc-18799 AC1 — the **conv** decode must still route through [`auto_tiling_budgeted_ltx`],
    /// unchanged by the DiffVAE getting a budgeted selector of its own.
    ///
    /// Asserted on the ROUTE, not on an output: an output-level check would look identical whether
    /// the tiling came from the conv selector or from a "unified" one, because on a machine with
    /// headroom both would answer `None` and both decodes would be the same picture. What must not
    /// change is *which selector the call site names* — so this reads the call site.
    #[test]
    fn conv_decode_still_selects_its_tiling_through_auto_tiling_budgeted_ltx() {
        let body = fn_body("decode_to_frames_with_tiling");
        assert!(
            body.contains("None => auto_tiling_budgeted_ltx(out_h, out_w, out_f)?"),
            "the conv decode's auto-tiling arm no longer calls `auto_tiling_budgeted_ltx` with the \
             conv output dims — sc-18799 budgets the DiffVAE, it does not re-route the conv \
             decoder:\n{body}"
        );
        for foreign in ["diff_vae", "DiffVae", "budget::", "auto_diffvae"] {
            assert!(
                !body.contains(foreign),
                "the conv decode route now mentions `{foreign}` — the DiffVAE selector must not \
                 reach the conv decoder:\n{body}"
            );
        }
        // ...and `decode_to_frames` must still be the wrapper that reaches it, rather than having
        // grown a selector of its own.
        assert!(
            fn_body("decode_to_frames")
                .contains("decode_to_frames_with_tiling(vae, latents, cancel, None)"),
            "`decode_to_frames` no longer delegates to `decode_to_frames_with_tiling`"
        );
    }

    /// The other half of the same guard: the conv selector still answers with the **conv** candidate
    /// grid. A rewrite that pointed it at the DiffVAE's three-axis stage-4 grid would keep the call
    /// site's name and still be the regression this AC is about.
    #[test]
    fn the_conv_selector_still_answers_from_the_conv_candidate_grid() {
        // 1920x1080x121 at 24 GiB: the accumulators fit but the single-pass decode does not, so a
        // tiling is definitely required and definitely findable.
        let plan = plan_ltx_tiling(1080, 1920, 121, 24.0)
            .expect("1920x1080x121 must still be plannable at 24 GiB")
            .expect("1920x1080x121 must not fit single-pass at 24 GiB");
        let spatial = plan.spatial.expect("the conv plan tiles spatially");
        assert!(
            LTX_VAE_SPATIAL_PX.contains(&spatial.tile_px),
            "conv spatial edge {} is not one of the conv candidates {LTX_VAE_SPATIAL_PX:?}",
            spatial.tile_px
        );
        assert_eq!(
            spatial.overlap_px, 64,
            "the conv selector's spatial overlap is 64 px"
        );
        let temporal = plan.temporal.expect("241 frames must tile temporally");
        assert!(
            LTX_VAE_TEMPORAL_FR
                .iter()
                .any(|&(tile, _)| tile == temporal.tile_frames),
            "conv temporal tile {} is not one of the conv candidates {LTX_VAE_TEMPORAL_FR:?}",
            temporal.tile_frames
        );
    }

    #[test]
    fn preprocess_conditioning_image_layout_and_norm() {
        // 1×2 RGB image, white pixel then black pixel (HWC). No-op resize (target == source).
        let image = Image {
            width: 2,
            height: 1,
            pixels: vec![255, 255, 255, 0, 0, 0],
        };
        let got = preprocess_conditioning_image(&image, 2, 1).unwrap();
        // NCFHW (1, 3, 1, 1, 2): 255 → 1.0, 0 → -1.0; each channel holds [w0=1, w1=-1].
        assert_eq!(got.shape(), &[1, 3, 1, 1, 2]);
        let c = mlx_rs::ops::reshape(&got, &[-1]).unwrap();
        assert_eq!(c.as_slice::<f32>(), &[1.0, -1.0, 1.0, -1.0, 1.0, -1.0]);
    }

    #[test]
    fn preprocess_conditioning_image_resizes_to_target() {
        // 4×4 → 2×2: LANCZOS path (values gated by core image tests); just check the output layout.
        let image = Image {
            width: 4,
            height: 4,
            pixels: vec![128u8; 4 * 4 * 3],
        };
        let got = preprocess_conditioning_image(&image, 2, 2).unwrap();
        assert_eq!(got.shape(), &[1, 3, 1, 2, 2]);
    }

    #[test]
    fn stage_sigmas_are_exact() {
        // F-046: lock the production distilled sigma lists (single source of truth now schedule.rs
        // is gone). These are chaos-sensitive — a silent edit would drift the render.
        assert_eq!(STAGE1_SIGMAS.len(), 9); // 8 steps
        assert_eq!(STAGE2_SIGMAS.len(), 4); // 3 steps
        assert_eq!(STAGE1_SIGMAS[0], 1.0);
        assert_eq!(*STAGE1_SIGMAS.last().unwrap(), 0.0);
        assert_eq!(STAGE2_SIGMAS[0], 0.909_375);
        assert_eq!(*STAGE2_SIGMAS.last().unwrap(), 0.0);
        // The stage boundary: stage 2 starts at stage 1's σ index 5 (the 0.909375 re-noise anchor).
        assert_eq!(STAGE1_SIGMAS[5], STAGE2_SIGMAS[0]);
    }

    #[test]
    fn native_and_curated_denoisers_receive_the_stage_adapter_scales() {
        let body = fn_body("generate_av_latents_with_carry");
        let (first, second) = body
            .split_once("let stage_two_scales = ScaleContext::new().with_pass(1)")
            .expect("AV stage two must select adapter pass 1");
        assert!(first.contains("let stage_one_scales = ScaleContext::new().with_pass(0)"));
        assert!(first.contains("denoise_av_dev_with_scales("));
        assert!(first.contains("denoise_av_curated_with_scales("));
        assert!(first.contains("denoise_av_with_carry("));
        assert!(first.contains("denoise_av_tokens_with_carry("));
        assert_eq!(first.matches("Some(&stage_one_scales)").count(), 4);
        assert!(second.contains("denoise_av_curated_with_scales("));
        assert!(second.contains("denoise_av_with_carry("));
        assert_eq!(second.matches("Some(&stage_two_scales)").count(), 2);
        assert!(!body.contains("set_lora_pass("));
    }

    /// IC-LoRA does not get to borrow the distilled stage-one token loop when the loaded transformer
    /// declares `dev`: this pins the actual production branch, its negative-conditioning inputs, and
    /// the pass-1 distilled refinement. A default-only test would miss all of those seams.
    #[test]
    fn iclora_dev_stage_one_routes_through_four_pass_guidance_before_distilled_stage_two() {
        let body = fn_body("generate_av_latents_iclora");
        assert!(
            body.contains("ExecutionPlan::for_variant(variant)"),
            "IC-LoRA must select the loaded transformer's stage-one schedule:\n{body}"
        );
        let dev = body
            .find("TransformerVariant::Dev =>")
            .expect("IC-LoRA must branch for the dev transformer");
        let guided = body[dev..]
            .find("denoise_av_tokens_dev_with_scales(")
            .map(|offset| dev + offset)
            .expect("dev IC-LoRA must execute the token-native four-pass denoiser");
        assert!(
            body[dev..guided].contains("negative_video_ctx")
                && body[dev..guided].contains("negative_audio_ctx"),
            "the dev IC-LoRA branch must consume both negative contexts"
        );
        let stage_one_pass = body
            .find("let stage_one_scales = ScaleContext::new().with_pass(0)")
            .expect("stage one must select adapter pass 0");
        let stage_two_pass = body
            .find("let stage_two_scales = ScaleContext::new().with_pass(1)")
            .expect("IC-LoRA must select the shipped stage-two adapter pass");
        assert!(
            stage_one_pass < guided
                && guided < stage_two_pass
                && body[guided..stage_two_pass].contains("Some(&stage_one_scales)"),
            "the guided dev loop must be stage one, after pass 0 and before pass 1"
        );
        assert!(
            body[stage_two_pass..].contains("denoise_av_with_scales(")
                && body[stage_two_pass..].contains("Some(&stage_two_scales)")
                && body[stage_two_pass..].contains("&STAGE2_SIGMAS"),
            "stage two must remain the simple distilled refinement on pass 1"
        );
        assert_eq!(
            crate::dev_sampler::ExecutionPlan::for_variant(
                crate::dev_sampler::TransformerVariant::Dev
            )
            .transitions(),
            30,
            "the selected dev plan must execute all thirty transitions"
        );
    }

    /// The alternate token-native executor has to carry the same guidance semantics as the grid
    /// executor; merely selecting its name in IC-LoRA/DFR is not enough. These are the four concrete
    /// controlled forwards whose removal would otherwise leave a structurally valid single-pass loop.
    #[test]
    fn token_native_dev_denoiser_executes_negative_stg_and_modality_guidance() {
        let body = fn_body("denoise_av_tokens_dev_with_scales");
        for required in [
            "forward(negative_video_ctx, negative_audio_ctx, AvPerturbation::NONE)",
            "AvPerturbation::stg(crate::dev_sampler::MLX_STG_BLOCKS)",
            "AvPerturbation::modality_isolated()",
            "crate::dev_sampler::combine_guidance(",
            "crate::params::LTX_2_5_PARAMS.video_guider",
            "crate::params::LTX_2_5_PARAMS.audio_guider",
        ] {
            assert!(
                body.contains(required),
                "token-native dev denoiser no longer executes `{required}`:\n{body}"
            );
        }
    }

    #[test]
    fn euler_step_matches_reference_formula() {
        // x' = denoised + σ_next·(x − denoised)/σ.
        let x = arr(&[1.0, 2.0, 3.0, 4.0], &[4]);
        let den = arr(&[0.5, 1.0, 1.5, 2.0], &[4]);
        let (sigma, sigma_next) = (0.5_f32, 0.25_f32);
        let got = euler_step(&x, &den, sigma, sigma_next).unwrap();
        let want: Vec<f32> = (0..4)
            .map(|i| {
                let (xv, dv) = (x.as_slice::<f32>()[i], den.as_slice::<f32>()[i]);
                dv + sigma_next * (xv - dv) / sigma
            })
            .collect();
        for (g, w) in got.as_slice::<f32>().iter().zip(&want) {
            assert!((g - w).abs() < 1e-6, "euler {g} vs {w}");
        }
    }

    #[test]
    fn euler_step_final_is_denoised() {
        let x = arr(&[1.0, 2.0], &[2]);
        let den = arr(&[9.0, 8.0], &[2]);
        let got = euler_step(&x, &den, 0.42, 0.0).unwrap();
        assert_eq!(got.as_slice::<f32>(), den.as_slice::<f32>());
    }

    #[test]
    fn renoise_matches_reference_formula() {
        // noise·scale + latent·(1−scale).
        let lat = arr(&[1.0, 2.0, 3.0], &[3]);
        let noise = arr(&[0.0, 1.0, -1.0], &[3]);
        let scale = 0.909_375_f32;
        let got = renoise(&lat, &noise, scale).unwrap();
        let want: Vec<f32> = (0..3)
            .map(|i| {
                let (nv, lv) = (noise.as_slice::<f32>()[i], lat.as_slice::<f32>()[i]);
                nv * scale + lv * (1.0 - scale)
            })
            .collect();
        for (g, w) in got.as_slice::<f32>().iter().zip(&want) {
            assert!((g - w).abs() < 1e-6, "renoise {g} vs {w}");
        }
    }

    #[test]
    fn to_uint8_frames_clips_and_scales() {
        // (1,3,1,1,2): values spanning below/within/above [-1,1]. Channel values chosen so
        // (x+1)/2·255 lands on exact integers (no trunc-vs-round ambiguity).
        let video = arr(&[-2.0, -1.0, 0.2, 1.0, 0.6, 2.0], &[1, 3, 1, 1, 2]);
        let frames = to_uint8_frames(&video).unwrap();
        assert_eq!(frames.shape(), &[1, 1, 2, 3]); // (F,H,W,3)
        assert_eq!(frames.dtype(), Dtype::Uint8);
        // Layout (F,H,W,C): channels at w=0 are x=[-2,0.2,0.6]; at w=1 x=[-1,1,2].
        // (x+1)/2 clip[0,1] ·255: -2→0, 0.2→153, 0.6→204, -1→0, 1→255, 2→255.
        let got = frames.as_slice::<u8>();
        assert_eq!(got, &[0, 153, 204, 0, 255, 255]);
    }

    // --- sc-6894 F-004: LTX VAE decode budgeting ------------------------------------------------

    /// Re-derive an LTX plan's peak the way the selector sizes its largest tile.
    fn ltx_chosen_peak(cfg: &TilingConfig, h: i64, w: i64, f: i64) -> f64 {
        let tile_h = cfg.spatial.map(|s| (s.tile_px as i64).min(h)).unwrap_or(h);
        let tile_w = cfg.spatial.map(|s| (s.tile_px as i64).min(w)).unwrap_or(w);
        let tile_f = cfg
            .temporal
            .map(|t| (t.tile_frames as i64).min(f))
            .unwrap_or(f);
        estimated_ltx_decode_peak_gib(f, h, w, tile_f, tile_h, tile_w)
    }

    #[test]
    fn ltx_decode_peak_matches_sweep_anchors() {
        // Real-weight anchors from `vae_decode_sweep.rs` (q8 decoder, 128 GB M-series). The model must
        // be CONSERVATIVE (never below the measured peak — an under-shoot is an OOM) and within ~25 %.
        // (out_f, out_h, out_w, tile_f, tile_h, tile_w, measured_gib)
        let anchors = [
            (25, 512, 512, 25, 512, 512, 4.7561),      // single-pass
            (25, 768, 768, 25, 768, 768, 6.8314),      // single-pass
            (49, 512, 512, 49, 512, 512, 6.1914),      // single-pass (temporal scaling)
            (25, 1024, 1024, 25, 1024, 1024, 10.3689), // single-pass
            (25, 1280, 1280, 25, 1280, 1280, 14.9152), // single-pass (asymptotic slope)
            (25, 1024, 1024, 25, 512, 512, 5.1525),    // tiled @512 px
        ];
        for (of, oh, ow, tf, th, tw, measured) in anchors {
            let est = estimated_ltx_decode_peak_gib(of, oh, ow, tf, th, tw);
            assert!(
                est >= measured,
                "ltx model {est:.2} GiB UNDER-shoots measured {measured} (OOM risk) for tile \
                 [{tf},{th},{tw}] of [{of},{oh},{ow}]"
            );
            assert!(
                est <= measured * 1.25,
                "ltx model {est:.2} GiB over-conservative vs measured {measured} (>25 %)"
            );
        }
    }

    #[test]
    fn ltx_tiling_single_pass_when_small() {
        // A short, low-res LTX clip fits a single-pass decode → no tiling.
        let plan = plan_ltx_tiling(256, 256, 25, 60.0).unwrap();
        assert!(plan.is_none(), "small LTX clip should not tile: {plan:?}");
    }

    #[test]
    fn continuous_decode_bounds_long_graphs_even_when_the_single_pass_estimate_fits() {
        let budget = 64 * (1u64 << 30);
        assert!(plan_ltx_tiling(192, 256, 361, 64.0).unwrap().is_none());
        assert!(window_decode_tiling(192, 256, 89, None, budget)
            .unwrap()
            .is_none());
        let spatial = SpatialTiling {
            tile_px: 192,
            overlap_px: 64,
        };
        for selected in [None, Some(spatial)] {
            let plan = window_decode_tiling(192, 256, 361, selected, budget)
                .unwrap()
                .expect("the continuous decoder must bound a long physical window");
            let spatial_params = |tile: SpatialTiling| (tile.tile_px, tile.overlap_px);
            assert_eq!(
                plan.spatial.map(spatial_params),
                selected.map(spatial_params)
            );
            assert_eq!(plan.temporal.unwrap().tile_frames, LTX_VAE_TEMPORAL_FR[0].0);
            assert!(plan.needs_tiling(LtxVideoVae::VAE_TILING, 46, 6, 8));
        }
    }

    #[test]
    fn ltx_tiling_bounds_moderate_res_peak() {
        // 1280×1280×121: single-pass LTX would peak ~66 GB. On a 48 GiB machine the budgeted plan must
        // tile and keep the recomputed peak under the safe budget (the bounded/catchable guarantee).
        let safe = 48.0 * 0.85; // 40.8 GiB
        let cfg = plan_ltx_tiling(1280, 1280, 121, safe)
            .unwrap()
            .expect("moderate-res LTX must tile");
        let peak = ltx_chosen_peak(&cfg, 1280, 1280, 121);
        assert!(
            peak <= safe,
            "ltx chosen peak {peak:.1} GiB over safe {safe:.1}"
        );
    }

    #[test]
    fn selected_spatial_tile_keeps_the_budgeted_temporal_bound_for_long_clips() {
        let safe = 25.0;
        let cfg = plan_ltx_tiling_for_selected_spatial(512, 768, 1025, safe, 512, 64)
            .expect("the admitted spatial edge plus a production temporal tile must fit");
        let spatial = cfg
            .spatial
            .expect("selected spatial edge must remain explicit");
        assert_eq!((spatial.tile_px, spatial.overlap_px), (512, 64));
        assert!(
            cfg.temporal.is_some(),
            "the long clip must retain a temporal bound: {cfg:?}"
        );
        assert!(ltx_chosen_peak(&cfg, 512, 768, 1025) <= safe);
    }

    /// **sc-15325 — the LTX temporal candidate grid can no longer starve the decoder.**
    ///
    /// `LTX_VAE_TEMPORAL_FR` holds `(48, 16)` and `(24, 8)`, which at the LTX VAE's `temporal_scale`
    /// of 8 are latent tiles of **6** and **3**. gen-core's `MIN_TEMPORAL_TILE_LATENT_FRAMES` floor
    /// removes both from the selectable set; this pins that across a budget sweep rather than at one
    /// point, and pins that the decode stays *feasible* afterwards (the savings move to the spatial
    /// axis) — removing candidates must not turn a working decode into an over-budget error.
    ///
    /// ⚠️ **This is a quality improvement on LTX, not a defect fix.** The z16 VAE collapses at a
    /// starved temporal tile (24.4/255 vs single-pass, 30.8 % of a worst frame blown to white); LTX was
    /// measured the same way (`tests/vae_decode_tiling_parity.rs`) and **did not reproduce that** — its
    /// worst candidate read 1.73/255 with 0.00 % clipping. The floor is applied here because latent
    /// 3 → 8 buys 6.6× less error for 17 % more decode peak, which is worth having and not worth a
    /// second policy.
    ///
    /// ⚠️ **Scope of that clearing.** The numbers above are a **dated snapshot** (2026-07, one host,
    /// q8, one source clip); the *asserted* contract is the **ratio**, gated in
    /// `tests/vae_decode_tiling_parity.rs`. And the clearing is **empirical, at one bucket, with the
    /// mechanism unexplained**: 640×384 × 89 frames never tiles in production (single-pass peaks
    /// ~10.7 GiB, so this planner returns `Ok(None)` there and the test forces the config by hand),
    /// and that test's source amplitudes never approach the clip threshold, so its 0.00 % clipping is
    /// partly structural. The causal-tiling explanation originally offered does **not** hold —
    /// `causal_temporal` is also true for Wan z48, and z16 at matched effective context is still 3.7×
    /// worse than LTX. Do not generalise "LTX was fine" to any other VAE, causal or not.
    ///
    /// Red before the fix: at the tighter budgets the selector reached straight for `(24, 8)`.
    #[test]
    fn ltx_tiling_never_selects_a_starved_temporal_tile() {
        use mlx_gen::tiling::{MIN_TEMPORAL_TILE_LATENT_FRAMES, MIN_TEMPORAL_TILE_LATENT_OVERLAP};
        let scale = LtxVideoVae::VAE_TILING.temporal_scale;
        for (w, h, f) in [
            (1280, 704, 121),
            (1280, 720, 121),
            (768, 512, 241),
            (1920, 1088, 121),
        ] {
            for safe in [12.0f64, 20.0, 32.0, 48.0, 96.0] {
                let Ok(Some(cfg)) = plan_ltx_tiling(h, w, f, safe) else {
                    continue; // infeasible or single-pass — neither can starve a tile.
                };
                let Some(t) = cfg.temporal else { continue };
                let lat = t.tile_frames / scale;
                assert!(
                    lat >= MIN_TEMPORAL_TILE_LATENT_FRAMES,
                    "{w}x{h}x{f} @ {safe} GiB: selected a {lat}-latent-frame LTX temporal tile \
                     ({} output frames) — sc-15325's receptive-field floor",
                    t.tile_frames
                );
                assert!(
                    (t.overlap_frames / scale).min(lat - 1) >= MIN_TEMPORAL_TILE_LATENT_OVERLAP,
                    "{w}x{h}x{f} @ {safe} GiB: latent overlap under the blend floor"
                );
            }
        }
        // ...and the shipped envelope is still plannable at a small-Mac budget: removing candidates
        // must not turn a working decode into an over-budget error.
        for (w, h, f) in [(1280, 704, 121), (768, 512, 241)] {
            plan_ltx_tiling(h, w, f, 12.0)
                .unwrap_or_else(|e| panic!("{w}x{h}x{f} became infeasible at 12 GiB: {e}"));
        }
    }

    #[test]
    fn public_decode_peak_is_the_planners_full_output_case() {
        let profile = conservative_video_decode_memory_profile(64, 64, 9).unwrap();
        assert_eq!(profile.working_set_bytes(), 3_312_533_760);
        assert_eq!(profile.resident_decoder_bytes_included(), 0);
        assert_eq!(conservative_video_decode_peak_bytes(0, 64, 9), None);
        assert_eq!(
            conservative_video_decode_peak_bytes(u32::MAX, u32::MAX, u32::MAX),
            None
        );
    }

    #[test]
    fn ltx_tiling_errors_when_unfittable() {
        // 4K × 257 frames under an 8 GiB budget: the output accumulators (+ fixed floor) alone blow it
        // → a catchable error before the decode, not a SIGKILL.
        let err = plan_ltx_tiling(2160, 3840, 257, 8.0);
        assert!(
            err.is_err(),
            "over-budget LTX decode must error, got {err:?}"
        );
    }
}
