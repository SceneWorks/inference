//! SANA text-to-image sampling pipeline (epic 8485, story sc-8489 — **Phase A: the mlx-gen side**).
//!
//! Composes the three already-merged native SANA components into one end-to-end prompt→image path:
//!
//! ```text
//!  prompt ─▶ SanaTextEncoder (sc-8488: CHI → gemma-2-2b-it last-hidden) ─▶ [1, 300, 2304]
//!         ─▶ SanaTransformer  (sc-8487: Linear-DiT trunk, velocity prediction) ─▶ [1, 32, h, w]
//!         ─▶ DcAeDecoder      (sc-8486: DC-AE f32c32 decode)                   ─▶ [1, 1024, 1024, 3]
//! ```
//!
//! driven by the **unified flow-matching scheduler** (epic 7114): the schedule is built by
//! [`mlx_gen::FlowMatchEuler`] and integrated by [`mlx_gen::run_flow_sampler`] — the SAME machinery
//! the sibling flow-match families use (`mlx-gen-sd3`, `mlx-gen-z-image`). No bespoke scheduler.
//!
//! ## Sampler / shift / timestep convention
//!
//! * **Flow-match Euler, static shift 3.0 (a deliberate divergence from the repo default).**
//!   `Sana_1600M_1024px_diffusers` actually ships a `DPMSolverMultistepScheduler` (`solver_order = 2`,
//!   `prediction_type = flow_prediction`, `use_flow_sigmas = true`, `flow_shift = 3.0`) — NOT a
//!   `FlowMatchEulerDiscreteScheduler`. We deliberately run flow-match Euler instead: on the good
//!   `_BF16` checkpoint the 2nd-order DPM solver produces a garish / over-saturated /
//!   chromatic-aberration artifact, while Euler renders clean (verified in sc-11760). Do NOT "restore"
//!   a DPM-Solver default to "match the reference" — that reintroduces the artifact. Only `flow_shift`
//!   carries over: the native schedule is [`FlowMatchEuler::for_static_shift(steps, 3.0)`]
//!   (resolution-independent, `exp(mu) = shift`). An unset `scheduler` keeps that byte-exact; a curated
//!   epic-7114 name re-shapes σ over the same `mu = ln(3)` via [`mlx_gen::resolve_flow_schedule`].
//! * **Timestep convention.** The unified sampler hands the predict closure `ms.timestep(σ) = σ`
//!   ([`TimestepConvention::Sigma`]); the SANA trunk embeds the diffusers-scale timestep `σ · 1000`
//!   (`num_train_timesteps`), so the closure scales it before the forward (identical to SD3's MMDiT).
//!   The Euler update itself stays in σ-space (`x += (σ_{t+1} − σ_t) · v`).
//!
//! ## CFG
//!
//! Base SANA is a **true-CFG** model (the Sprint CFG-free distilled variant is the LATER story
//! sc-8490). Each step runs the trunk TWICE — cond (prompt) + uncond (negative/empty prompt) — and
//! combines `pred = uncond + scale · (cond − uncond)` (diffusers `SanaPipeline.__call__` default
//! `guidance_scale = 4.5`). When `guidance_scale <= 1.0` the uncond forward is skipped (CFG off),
//! matching diffusers' `do_classifier_free_guidance = guidance_scale > 1.0`.
//!
//! ## DC-AE latent scaling
//!
//! diffusers `SanaPipeline` decodes `latents / vae.config.scaling_factor` (the DC-AE
//! `scaling_factor = 0.41407`, [`DcAeConfig::scaling_factor`]); [`DcAeDecoder::decode`] expects the
//! **already-unscaled** latent, so the division is applied here before decode. The decoder emits NHWC
//! `[1, H, W, 3]`; [`mlx_gen::image::decoded_to_image`] expects NCHW, so the output is transposed back
//! to NCHW before the `clip(x·0.5 + 0.5)` → RGB8 conversion.

use mlx_gen::attention::AttentionBudget;
use mlx_gen::block_residency::BlockPlan;
use mlx_gen::driver::{
    run_mlx_driver_slices, DriverEvaluationKind, DriverRefusalReasons, DriverRunState,
    DriverStepInfo, DriverSupport, FamilyDriver, SliceInput, SliceSpec, StepHooks,
};
use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::gen_core::{BoundaryState, EstimateSource, GenerationMemory};
use mlx_gen::image::decoded_to_image;
use mlx_gen::img2img::{add_noise_by_interpolation, init_time_step, preprocess_init_image};
use mlx_gen::tiling::TilingConfig;
#[cfg(test)]
use mlx_gen::tiling::VaeTiling;
use mlx_gen::{
    run_flow_sampler_with_latent_hook, CancelFlag, Error, FlowMatchEuler, Image, PreviewSink,
    Progress, Result, SamplerRun, StagedHeavy, TimestepConvention,
};
use mlx_rs::ops::{add, divide, multiply, subtract};
use mlx_rs::{random, Array};

use crate::config::DcAeConfig;
use crate::dc_ae::{DcAeDecoder, DcAeEncoder};
use crate::scm::ScmScheduler;
use crate::text_encoder::SanaTextEncoder;
use crate::transformer::{SanaNagCaption, SanaTransformer};

/// DC-AE f32c32 latent channel count (the SANA trunk's `out_channels`).
pub const LATENT_CHANNELS: i32 = 32;
/// DC-AE deep-compression spatial downsample (latent edge is image/32).
pub const SPATIAL_SCALE: u32 = 32;
/// diffusers `num_train_timesteps` — the SANA trunk embeds `sigma * 1000`.
pub const NUM_TRAIN_TIMESTEPS: f32 = 1000.0;
/// SANA-1.6B static flow-match shift (`scheduler_config.json` `flow_shift = 3.0`, no dynamic
/// shifting). The repo default solver is DPM-Solver; we run flow-match Euler over this shift by
/// design — see the module doc's Sampler/shift section for why (sc-11760).
pub const SCHEDULE_SHIFT: f32 = 3.0;
/// diffusers `SanaPipeline` default `num_inference_steps`.
pub const DEFAULT_STEPS: usize = 20;
/// diffusers `SanaPipeline` default `guidance_scale`.
pub const DEFAULT_GUIDANCE: f32 = 4.5;

/// Seeded txt2img latent noise — shape `[1, 32, height/32, width/32]`, f32. diffusers
/// `randn_tensor([B, 32, H/32, W/32])`; we draw f32 via `mx.random.normal` keyed on `seed`.
/// (`init_noise_sigma = 1.0` for flow-match, so the latent is the raw normal draw.)
pub fn create_noise(seed: u64, width: u32, height: u32) -> Result<Array> {
    let key = random::key(seed)?;
    let shape = [
        1,
        LATENT_CHANNELS,
        (height / SPATIAL_SCALE) as i32,
        (width / SPATIAL_SCALE) as i32,
    ];
    Ok(random::normal::<f32>(&shape[..], None, None, Some(&key))?)
}

/// One flow-match Euler denoise with **true CFG** + progress + cooperative cancellation. Each step
/// runs the SANA trunk twice (cond + uncond) and combines `uncond + scale·(cond − uncond)`; the Euler
/// step then advances the latents in σ-space. The trunk timestep is `σ·1000`. When `guidance_scale`
/// is `<= 1.0` the uncond branch is skipped (CFG off, one forward per step; diffusers parity).
#[allow(clippy::too_many_arguments)]
pub fn denoise_cfg(
    transformer: &SanaTransformer,
    scheduler: &FlowMatchEuler,
    sampler_name: Option<&str>,
    start_step: usize,
    seed: u64,
    latents: Array,
    cond: &Array,
    cond_mask: Option<&Array>,
    uncond: Option<&Array>,
    uncond_mask: Option<&Array>,
    guidance_scale: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_cfg_with_preview(
        transformer,
        scheduler,
        sampler_name,
        start_step,
        seed,
        latents,
        cond,
        cond_mask,
        uncond,
        uncond_mask,
        guidance_scale,
        cancel,
        on_progress,
        &PreviewSink::default(),
    )
}

/// [`denoise_cfg`] with an optional best-effort preview of each actual outer solver step.
#[allow(clippy::too_many_arguments)]
pub fn denoise_cfg_with_preview(
    transformer: &SanaTransformer,
    scheduler: &FlowMatchEuler,
    sampler_name: Option<&str>,
    start_step: usize,
    seed: u64,
    latents: Array,
    cond: &Array,
    cond_mask: Option<&Array>,
    uncond: Option<&Array>,
    uncond_mask: Option<&Array>,
    guidance_scale: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &PreviewSink,
) -> Result<Array> {
    denoise_cfg_with_memory(
        transformer,
        scheduler,
        sampler_name,
        start_step,
        seed,
        latents,
        cond,
        cond_mask,
        uncond,
        uncond_mask,
        guidance_scale,
        cancel,
        on_progress,
        preview,
        crate::transformer::SanaForwardPlan::RESIDENT,
        None,
    )
}

/// NAG replaces classifier-free guidance: a request reaching the denoise with both is refused.
fn nag_with_cfg() -> Error {
    Error::Unsupported(
        "SANA: NAG and classifier-free guidance cannot run together; set guidance to 1.0".into(),
    )
}

/// Encode the NAG negative prompt with its caption pad mask. `None` without NAG.
pub(crate) fn encode_nag_caption(
    text_encoder: &SanaTextEncoder,
    nag: Option<&mlx_gen::gen_core::NagConfig>,
    cfg_on: bool,
    cancel: Option<&mlx_gen::CancelFlag>,
) -> Result<Option<SanaNagCaption>> {
    let Some(config) = nag else {
        return Ok(None);
    };
    if cfg_on {
        return Err(nag_with_cfg());
    }
    let (caption, mask) =
        text_encoder.encode_with_mask_cancelable(&config.negative_prompt, cancel)?;
    Ok(Some(SanaNagCaption::new(
        caption,
        Some(mask),
        config.clone(),
    )))
}

/// [`denoise_cfg_with_preview`] under an explicit memory plan (SC-15523 rungs 3 and 4).
#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_cfg_with_memory(
    transformer: &SanaTransformer,
    scheduler: &FlowMatchEuler,
    sampler_name: Option<&str>,
    start_step: usize,
    seed: u64,
    latents: Array,
    cond: &Array,
    cond_mask: Option<&Array>,
    uncond: Option<&Array>,
    uncond_mask: Option<&Array>,
    guidance_scale: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &PreviewSink,
    plan: crate::transformer::SanaForwardPlan,
    nag: Option<&SanaNagCaption>,
) -> Result<Array> {
    if nag.is_some() && uncond.is_some() && guidance_scale > 1.0 {
        return Err(nag_with_cfg());
    }
    let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
    let mut forwards = 0u64;
    let predict = |x: &Array, timestep: f32| -> Result<Array> {
        forwards += 1;
        let rows = x.shape().first().copied().unwrap_or(0) as u64;
        mlx_gen::sampler::diagnostic_sampling_tensor(
            crate::model::MODEL_ID,
            "forward_argument",
            forwards,
            rows,
            x,
        );
        mlx_gen::ios_quantum::diagnostic_metadata(
            crate::model::MODEL_ID,
            "forward",
            &[
                ("evaluation", forwards),
                ("rows", rows),
                ("conditioned", 1),
                (
                    "guided",
                    u64::from(uncond.is_some() && guidance_scale > 1.0),
                ),
            ],
        );
        // The unified flow sampler hands `timestep = σ`; the SANA trunk embeds `σ·1000`.
        let t = Array::from_slice(&[timestep * NUM_TRAIN_TIMESTEPS], &[1]);
        let pred_cond =
            transformer.forward_with_memory(x, cond, &t, None, cond_mask, plan, cancel, nag)?;
        match uncond {
            Some(uc) if guidance_scale > 1.0 => {
                forwards += 1;
                mlx_gen::ios_quantum::diagnostic_metadata(
                    crate::model::MODEL_ID,
                    "forward",
                    &[
                        ("evaluation", forwards),
                        ("rows", rows),
                        ("conditioned", 0),
                        ("guided", 1),
                        (
                            "held_cond_prediction_dtype",
                            mlx_gen::sampler::sampling_dtype_code(pred_cond.dtype()),
                        ),
                        (
                            "held_cond_prediction_logical_bytes",
                            mlx_gen::ios_quantum::bytes(&pred_cond),
                        ),
                    ],
                );
                let pred_uncond = transformer.forward_with_memory(
                    x,
                    uc,
                    &t,
                    None,
                    uncond_mask,
                    plan,
                    cancel,
                    None,
                )?;
                // pred = uncond + scale·(cond − uncond).
                let delta = subtract(&pred_cond, &pred_uncond)?;
                Ok(add(
                    &pred_uncond,
                    &multiply(&delta, Array::from_slice(&[guidance_scale], &[1]))?,
                )?)
            }
            _ => Ok(pred_cond),
        }
    };
    // img2img runs the tail of the schedule (`sigmas[start_step..]`); txt2img passes `start_step = 0`
    // → the full schedule, byte-identical to the pre-img2img path. The pre-noised init latent (blended
    // at `sigmas[start_step]` by the caller) is the loop's starting point.
    let sigmas = &scheduler.sigmas[start_step.min(scheduler.sigmas.len().saturating_sub(1))..];
    let previews = mlx_gen::preview::PreviewCounter::new(sigmas);
    run_flow_sampler_with_latent_hook(
        SamplerRun {
            sampler_name,
            sigmas,
            seed,
            cancel,
            on_progress,
        },
        TimestepConvention::Sigma,
        latents,
        |latents, sigma| {
            crate::preview::emit_base_preview(preview, &previews, sigmas, sigma, latents);
        },
        predict,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_cfg_planned_with_memory(
    transformer: &SanaTransformer,
    run: &mlx_gen::gen_core::RenderRun<'_, '_>,
    seed: u64,
    latents: Array,
    conditioning: &SanaConditioning,
    guidance_scale: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &PreviewSink,
    plan: crate::transformer::SanaForwardPlan,
) -> Result<Array> {
    let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
    let cond = &conditioning.cond;
    let cond_mask = Some(&conditioning.cond_mask);
    let uncond = conditioning.uncond.as_ref().map(|(u, _)| u);
    let uncond_mask = conditioning.uncond.as_ref().map(|(_, um)| um);
    let nag = conditioning.nag.as_ref();
    if nag.is_some() && uncond.is_some() && guidance_scale > 1.0 {
        return Err(nag_with_cfg());
    }
    let mut forwards = 0u64;
    let predict = |x: &Array, timestep: f32| -> Result<Array> {
        forwards += 1;
        let rows = x.shape().first().copied().unwrap_or(0) as u64;
        mlx_gen::sampler::diagnostic_sampling_tensor(
            crate::model::MODEL_ID,
            "forward_argument",
            forwards,
            rows,
            x,
        );
        mlx_gen::ios_quantum::diagnostic_metadata(
            crate::model::MODEL_ID,
            "forward",
            &[
                ("evaluation", forwards),
                ("rows", rows),
                ("conditioned", 1),
                (
                    "guided",
                    u64::from(uncond.is_some() && guidance_scale > 1.0),
                ),
            ],
        );
        let t = Array::from_slice(&[timestep * NUM_TRAIN_TIMESTEPS], &[1]);
        let pred_cond =
            transformer.forward_with_memory(x, cond, &t, None, cond_mask, plan, cancel, nag)?;
        match uncond {
            Some(uc) if guidance_scale > 1.0 => {
                forwards += 1;
                mlx_gen::ios_quantum::diagnostic_metadata(
                    crate::model::MODEL_ID,
                    "forward",
                    &[
                        ("evaluation", forwards),
                        ("rows", rows),
                        ("conditioned", 0),
                        ("guided", 1),
                        (
                            "held_cond_prediction_dtype",
                            mlx_gen::sampler::sampling_dtype_code(pred_cond.dtype()),
                        ),
                        (
                            "held_cond_prediction_logical_bytes",
                            mlx_gen::ios_quantum::bytes(&pred_cond),
                        ),
                    ],
                );
                let pred_uncond = transformer.forward_with_memory(
                    x,
                    uc,
                    &t,
                    None,
                    uncond_mask,
                    plan,
                    cancel,
                    None,
                )?;
                let delta = subtract(&pred_cond, &pred_uncond)?;
                Ok(add(
                    &pred_uncond,
                    &multiply(&delta, Array::from_slice(&[guidance_scale], &[1]))?,
                )?)
            }
            _ => Ok(pred_cond),
        }
    };
    let sigmas = run.plan().denoise_sigmas();
    let spans = run.plan().denoise_spans();
    let previews = mlx_gen::preview::PreviewCounter::new(sigmas);
    mlx_gen::sampler::run_flow_sampler_with_phase_transition_spans(
        SamplerRun {
            sampler_name: Some(run.plan().sampler()),
            sigmas,
            seed,
            cancel,
            on_progress,
        },
        TimestepConvention::Sigma,
        latents,
        &spans,
        Some(run),
        |latents, sigma| {
            crate::preview::emit_base_preview(preview, &previews, sigmas, sigma, latents);
        },
        predict,
        None,
    )
}

/// DC-AE-decode the final `[1, 32, H/32, W/32]` latent → an RGB8 [`Image`]. diffusers
/// `SanaPipeline` divides by `vae.config.scaling_factor` before decode; the decoder emits NHWC and
/// [`decoded_to_image`] expects NCHW, so the result is transposed back before the RGB8 conversion.
pub fn decode_to_image(
    decoder: &DcAeDecoder,
    cfg: &DcAeConfig,
    latents: &Array,
    cancel: &CancelFlag,
) -> Result<Image> {
    decode_to_image_with_tiling(decoder, cfg, latents, cancel, None)
}

pub(crate) fn decode_to_image_with_tiling(
    decoder: &DcAeDecoder,
    cfg: &DcAeConfig,
    latents: &Array,
    cancel: &CancelFlag,
    tiling: Option<&TilingConfig>,
) -> Result<Image> {
    let scale = Array::from_slice(&[cfg.scaling_factor], &[1]);
    let unscaled = divide(latents, &scale)?; // diffusers: latents / scaling_factor
    let decoded_nhwc = match tiling {
        Some(tiling) => decode_tiled(decoder, &unscaled, tiling, cancel)?,
        None => decoder.decode(&unscaled, cancel)?,
    }; // [1, H, W, 3] NHWC, f32
    let decoded_nchw = decoded_nhwc.transpose_axes(&[0, 3, 1, 2])?; // → NCHW for decoded_to_image
    let _quantum_scope = mlx_gen::ios_quantum::Scope::try_new()?;
    let shape = decoded_nchw.shape();
    mlx_gen::ios_quantum::diagnostic_metadata(
        "sana",
        "native-pixels",
        &[
            ("schema", 1),
            ("batch", shape[0] as u64),
            ("channels", shape[1] as u64),
            ("height", shape[2] as u64),
            ("width", shape[3] as u64),
            (
                "dtype",
                mlx_gen::sampler::sampling_dtype_code(decoded_nchw.dtype()),
            ),
            // Transpose is a native view: these handles share ONE decoded input owner.
            ("nchw_view_of_decoder", 1),
            ("held_unscaled_elements", unscaled.size() as u64),
        ],
    );
    convert_decoded_pixels_with(
        decoded_nchw.size() as u64,
        |scratch| mlx_gen::ios_quantum::before(crate::quantum::labels::DECODED_PIXELS, scratch),
        || decoded_to_image(&decoded_nchw),
        || mlx_gen::ios_quantum::finish(crate::quantum::labels::DECODED_PIXELS, &[]),
    )
}

// The actual conversion is a lazy builder: rejection cannot construct/execute
// scale/clamp/round/readback work, and a failed final barrier remains a failure.
fn convert_decoded_pixels_with<T>(
    elements: u64,
    before: impl FnOnce(u64) -> Result<()>,
    convert: impl FnOnce() -> Result<T>,
    finish: impl FnOnce() -> Result<()>,
) -> Result<T> {
    before(mlx_gen::ios_quantum::decoded_to_image_bytes_from_metadata(
        elements,
    ))?;
    let image = convert()?;
    finish()?;
    Ok(image)
}

/// Measured production DC-AE tile domain. All edges use one fixed 48-pixel overlap; edges below
/// 192 reached the same 3294-MiB request floor while degrading output and remain a rejection set.
///
/// The overlap is quantized by the 32x DC-AE scale — the shared tiling plan computes
/// `overlap_px / 32` **latent cells**, so 48 px is ONE blended latent cell and anything below
/// 32 px is no blend at all. Both ends of that lever are measured (sc-17863, `sana_1600m` q4 at
/// 1024², tiled vs whole-image decode): dropping the blend (24 px = 0 cells) produces visible
/// blocky patches and meanD 6.31..6.43 — past the declared 6.0 ceiling — while widening it to
/// 96 px (3 cells) cuts meanD to 3.04..3.28 at a request peak IDENTICAL to four decimals
/// (3.2172 GiB; overlap adds tiles, not bigger tiles) but costs +1..4 s of decode wall per
/// render, which Sprint's 2-step schedule cannot absorb. 48 px is the adjudicated shipping
/// point: no visible artifact at 1:1, the memory floor intact, and the sweep table at
/// `DECODE_TILING_MEAN_ABS_U8` (tests/memory_ladder_real_weights.rs) records the measured menu
/// for any future quality-first move.
///
/// **sc-19753 — that sweep measured a superseded mechanism.** Every row above was captured while
/// `decode_tiled` tiled the *whole* decoder, so each tile's nine `EfficientVit` blocks aggregated
/// their ReLU-linear attention over that tile's tokens instead of the image. That is why widening
/// the overlap to 96 px only floored at meanD ~3.0 instead of converging: overlap width cannot fix
/// a per-tile global reduction. The attention now runs once in the dense head and only the
/// attention-free tail tiles, so the residual these numbers describe is expected to be
/// substantially smaller. **The recorded values are accepted ceilings, not targets** — they are
/// left untouched here (a better result still passes) and re-capturing them is a measurement
/// campaign, not part of this fix.
pub const DECODE_TILE_EDGE: i32 = 192;
pub const DECODE_OVERLAP: i32 = 48;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeTilingSource {
    EnvOverride,
    Request,
    SequentialDefault,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodeTilingPlan {
    pub edge: i32,
    pub overlap: i32,
    pub source: DecodeTilingSource,
}

/// Resolve the actual DC-AE geometry with total precedence: request-scoped shared-contract signal,
/// admitted measurement override, then the Sequential shipping default. The calibration harness
/// cannot supersede an admitted request or run unpublished geometry. Resident stays whole-image
/// unless the caller explicitly selects bounded decode.
pub fn resolved_decode_plan(
    memory: Option<GenerationMemory>,
    is_sequential: bool,
) -> Option<DecodeTilingPlan> {
    if let Some(memory) = memory {
        if !memory.tile_vae_decode {
            return None;
        }
        return Some(DecodeTilingPlan {
            edge: memory
                .decode_tile_edge
                .map_or(DECODE_TILE_EDGE, |edge| edge as i32),
            overlap: memory
                .decode_overlap
                .map_or(DECODE_OVERLAP, |overlap| overlap as i32),
            source: DecodeTilingSource::Request,
        });
    }
    if let Some(edge) = std::env::var("MLX_GEN_SANA_DECODE_TILE")
        .ok()
        .and_then(|value| value.parse::<i32>().ok())
    {
        if edge == 0 {
            mlx_gen::gen_core::report_env_override("MLX_GEN_SANA_DECODE_TILE", edge);
            return None;
        }
        if edge > 0 && crate::memory_strategy::DECODE_TILE_EDGES.contains(&(edge as u32)) {
            mlx_gen::gen_core::report_env_override("MLX_GEN_SANA_DECODE_TILE", edge);
            return Some(DecodeTilingPlan {
                edge,
                overlap: DECODE_OVERLAP,
                source: DecodeTilingSource::EnvOverride,
            });
        }
    }
    is_sequential.then_some(DecodeTilingPlan {
        edge: DECODE_TILE_EDGE,
        overlap: DECODE_OVERLAP,
        source: DecodeTilingSource::SequentialDefault,
    })
}

/// The img2img DC-AE **encode** tile core edge (image pixels), or `None` for the historical
/// whole-image encode. A request that selects the bounded-VAE rung (`tile_vae_decode`) tiles its
/// encode at the same image-pixel edge it decodes at; an iOS device quantum scope always tiles
/// (at the request's edge, else [`DECODE_TILE_EDGE`]). Nothing else does — in particular a Mac
/// request with no memory selection (Resident or Sequential) keeps the whole-image encode.
pub fn resolved_encode_tile(memory: Option<GenerationMemory>) -> Option<i32> {
    resolved_encode_tile_on(memory, mlx_gen::ios_quantum::enabled())
}

/// [`resolved_encode_tile`] with the iOS quantum scope's state given explicitly (`ios`): what a
/// request resolves to on a device, priced off it by [`crate::quantum_pricing`].
pub fn resolved_encode_tile_on(memory: Option<GenerationMemory>, ios: bool) -> Option<i32> {
    let requested = memory
        .filter(|memory| memory.tile_vae_decode)
        .map(|memory| {
            memory
                .decode_tile_edge
                .map_or(DECODE_TILE_EDGE, |edge| edge as i32)
        });
    requested.or_else(|| ios.then_some(DECODE_TILE_EDGE))
}

pub fn resolve_decode_tiling(
    memory: Option<GenerationMemory>,
    is_sequential: bool,
) -> Option<TilingConfig> {
    resolved_decode_plan(memory, is_sequential)
        .map(|plan| TilingConfig::spatial_only(plan.edge, plan.overlap))
}

/// Resolve the two **denoise-phase** constrained rungs from the request-scoped shared-contract
/// signal (SC-15523). Rung 2 has its own resolver above; this is rungs 3 and 4.
///
/// Nothing is selected by default: a request that sets neither flag gets
/// [`SanaForwardPlan::RESIDENT`], which is byte-for-byte the pre-SC-15523 trunk forward. `n_blocks`
/// comes from the loaded trunk rather than from the config constant, so a plan can never describe a
/// different stack than the one that will run it.
///
/// Parameter *values* are validated against the published domain before this runs — see
/// [`crate::memory_strategy::validate_request_memory`], which the production `generate` path calls
/// and which refuses an out-of-domain selection rather than silently executing an unmeasured one.
pub(crate) fn resolved_rung_plan(
    memory: Option<GenerationMemory>,
    n_blocks: usize,
) -> Result<crate::transformer::SanaForwardPlan> {
    let Some(memory) = memory else {
        return Ok(crate::transformer::SanaForwardPlan::RESIDENT);
    };
    let attention = if memory.chunk_attention {
        AttentionBudget::from_score_elements(
            u64::from(
                memory
                    .attention_chunk_size
                    .unwrap_or(crate::memory_strategy::ATTENTION_CHUNK_SIZE),
            ),
            // The per-chunk graph cut is where MLX's saving comes from; a lazily-chunked budget
            // measured as no better than unbounded on the sibling families (SC-15615).
            true,
        )
    } else {
        AttentionBudget::UNBOUNDED
    };
    let window = (memory.stream_transformer_blocks
        && memory
            .transformer_window_component
            .unwrap_or(crate::memory_strategy::TRANSFORMER_WINDOW_COMPONENT)
            .includes_dit())
    .then(|| {
        BlockPlan::new(
            n_blocks,
            memory
                .transformer_window_size
                .unwrap_or(crate::memory_strategy::TRANSFORMER_WINDOW_SIZE) as usize,
        )
    })
    .transpose()?;
    Ok(crate::transformer::SanaForwardPlan { attention, window })
}

/// Decode one NCHW DC-AE latent through the shared 5-D tiled-VAE seam. SANA's decoder emits NHWC,
/// so a dummy temporal axis keeps the head-feature and decoded tile spatial axes aligned.
///
/// **Normalization semantics (sc-19753).** Only the decoder's shallow, attention-free
/// [`DcAeDecoder::decode_tail`] is tiled. The deep `EfficientVit` stages run once on the whole
/// latent via [`DcAeDecoder::decode_head`], because their ReLU-linear attention contracts over
/// **every** `H·W` token — evaluating one on a crop aggregates over that crop instead of the image,
/// the same defect class as a per-tile GroupNorm. This route previously tiled the *entire* decoder,
/// putting nine such attention blocks inside the per-tile closure.
///
/// The tile plan is therefore keyed on the **tail's** ×8 upsample rather than the whole decoder's
/// ×32: the tiles now partition the head feature map, which is already ×4 the latent.
///
/// The candle sibling (`candle_gen_sana::DcAeDecoder::decode_with`) has had this split since
/// sc-11804; the MLX lane is the one that had not been converted.
pub(crate) fn decode_tiled(
    decoder: &DcAeDecoder,
    latent: &Array,
    tiling: &TilingConfig,
    cancel: &CancelFlag,
) -> Result<Array> {
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    // A config with no attention-free shallow run has no tileable tail at all.
    if decoder.num_tail_stages() == 0 {
        return decoder.decode(latent, cancel);
    }
    let head = decoder.decode_head_cancellable(latent, cancel)?; // NHWC, tail input resolution
    let shape = head.shape();
    let (height, width, channels) = (shape[1], shape[2], shape[3]);
    let vae = mlx_gen::codecs::singletons::dcae_tail_vae_tiling(decoder.tail_scale(), 3);
    if !tiling.needs_tiling(vae, 1, height, width) {
        return decoder.decode_tail_cancellable(&head, cancel);
    }
    let plan = tiling.plan(vae, 1, height, width);
    let lifted = head.reshape(&[1, 1, height, width, channels])?;
    let _quantum_scope = mlx_gen::ios_quantum::Scope::try_new()?;
    let (out_h, out_w) = (
        (height as u64).saturating_mul(decoder.tail_scale() as u64),
        (width as u64).saturating_mul(decoder.tail_scale() as u64),
    );
    let out = mlx_gen::vae_tiling::tiled_decode_with_finalizer(
        &lifted,
        &plan,
        [1, 2, 3],
        Some(cancel),
        |tile| {
            let shape = tile.shape();
            let tile = tile.reshape(&[1, shape[2], shape[3], shape[4]])?;
            let decoded = decoder.decode_tail_cancellable(&tile, cancel)?;
            let shape = decoded.shape();
            mlx_gen::ios_quantum::before(
                crate::quantum::labels::TILE_FOLD,
                crate::quantum::tile_fold_bytes(
                    shape[1] as u64,
                    shape[2] as u64,
                    out_h,
                    out_w,
                    shape[3] as u64,
                ),
            )?;
            Ok(decoded.reshape(&[1, 1, shape[1], shape[2], shape[3]])?)
        },
        |accumulators| {
            if mlx_gen::ios_quantum::enabled() {
                mlx_gen::ios_quantum::finish(crate::quantum::labels::TILE_FOLD, accumulators)
            } else {
                for accumulator in accumulators {
                    MlxExecPolicy::new().materialize(accumulator)?;
                }
                Ok(())
            }
        },
        || {
            if mlx_gen::ios_quantum::enabled() {
                mlx_gen::residency::drain_allocator_cache();
            }
        },
        |_| {
            mlx_gen::ios_quantum::before(
                crate::quantum::labels::TILE_FINALIZE,
                crate::quantum::tile_finalize_bytes(out_h, out_w),
            )
        },
    )?;
    mlx_gen::ios_quantum::finish(crate::quantum::labels::TILE_FINALIZE, &[&out])?;
    let shape = out.shape();
    Ok(out.reshape(&[1, shape[2], shape[3], shape[4]])?)
}

// =================================================================================================
// SANA-Sprint: continuous-time-consistency (SCM/TrigFlow), CFG-free, 1–4 step (sc-8490).
// =================================================================================================

/// diffusers `SanaSprintPipeline` default `num_inference_steps`.
pub const SPRINT_DEFAULT_STEPS: usize = 2;
/// diffusers `SanaSprintPipeline` default `guidance_scale` (embedded, NOT classifier-free).
pub const SPRINT_DEFAULT_GUIDANCE: f32 = 4.5;

fn arr1(v: f32) -> Array {
    Array::from_slice(&[v], &[1])
}

/// One SCM (TrigFlow continuous-time consistency) denoise — the **CFG-free, few-step** SANA-Sprint
/// loop. A faithful port of the diffusers `SanaSprintPipeline` denoise + `SCMScheduler.step`:
///
/// 1. seed the latent and pre-scale by `sigma_data` (the diffusers `latents = latents * sigma_data`);
/// 2. per step `i` over the angle schedule `t = scheduler.timesteps[i]`:
///    * `scm_t = sin(t)/(cos(t)+sin(t))`; model input = `(latents / sigma_data) · sqrt(scm_t² + (1−scm_t)²)`;
///    * ONE trunk forward with the **embedded guidance scalar** (`guidance · guidance_embeds_scale`)
///      and `timestep = scm_t` (no uncond branch — Sprint is CFG-free);
///    * recombine the raw output trigonometrically, `· sigma_data`;
///    * `SCMScheduler.step`: `x0 = cos(s)·x − sin(s)·output`; renoise `x = cos(t')·x0 + sin(t')·noise·sigma_data`
///      (skipped on the final step / single-step schedule);
/// 3. return `denoised / sigma_data` (the diffusers `latents = denoised / sigma_data`).
///
/// The per-step `eval` boundary + cooperative cancel + monotone progress mirror the unified
/// [`mlx_gen::run_flow_sampler`] run-loop contract (the epic-7114 seam SCM reuses; its trigflow step
/// is the consistency parameterization the flow-match `Solver` menu cannot represent).
#[allow(clippy::too_many_arguments)]
pub fn denoise_sprint(
    transformer: &SanaTransformer,
    scheduler: &ScmScheduler,
    seed: u64,
    latents: Array,
    cond: &Array,
    cond_mask: Option<&Array>,
    guidance_scale: f32,
    guidance_embeds_scale: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_sprint_with_preview(
        transformer,
        scheduler,
        seed,
        latents,
        cond,
        cond_mask,
        guidance_scale,
        guidance_embeds_scale,
        cancel,
        on_progress,
        &PreviewSink::default(),
    )
}

/// [`denoise_sprint`] with an optional best-effort preview of each SCM step.
#[allow(clippy::too_many_arguments)]
pub fn denoise_sprint_with_preview(
    transformer: &SanaTransformer,
    scheduler: &ScmScheduler,
    seed: u64,
    latents: Array,
    cond: &Array,
    cond_mask: Option<&Array>,
    guidance_scale: f32,
    guidance_embeds_scale: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &PreviewSink,
) -> Result<Array> {
    // txt2img: seed the SCM prior (`latents * sigma_data`) and run the whole angle schedule (start 0).
    let latents = multiply(&latents, arr1(scheduler.sigma_data))?;
    denoise_sprint_from_with_preview(
        transformer,
        scheduler,
        0,
        seed,
        latents,
        cond,
        cond_mask,
        guidance_scale,
        guidance_embeds_scale,
        cancel,
        on_progress,
        preview,
    )
}

/// The SCM (TrigFlow) few-step denoise loop starting at angle index `start_step`, over an **already
/// `sigma_data`-scaled** `latents` (the caller seeds it: txt2img = `noise · σ_data`; img2img =
/// `cos(t)·x0 + sin(t)·noise·σ_data` renoised to `t = timesteps[start_step]`). `start_step = 0` runs
/// the full schedule (the txt2img path, via [`denoise_sprint`]). Progress is reported over the steps
/// actually run (`n - start_step`).
#[allow(clippy::too_many_arguments)]
pub fn denoise_sprint_from(
    transformer: &SanaTransformer,
    scheduler: &ScmScheduler,
    start_step: usize,
    seed: u64,
    latents: Array,
    cond: &Array,
    cond_mask: Option<&Array>,
    guidance_scale: f32,
    guidance_embeds_scale: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Array> {
    denoise_sprint_from_with_preview(
        transformer,
        scheduler,
        start_step,
        seed,
        latents,
        cond,
        cond_mask,
        guidance_scale,
        guidance_embeds_scale,
        cancel,
        on_progress,
        &PreviewSink::default(),
    )
}

/// [`denoise_sprint_from`] with an optional best-effort preview of each SCM step.
#[allow(clippy::too_many_arguments)]
pub fn denoise_sprint_from_with_preview(
    transformer: &SanaTransformer,
    scheduler: &ScmScheduler,
    start_step: usize,
    seed: u64,
    latents: Array,
    cond: &Array,
    cond_mask: Option<&Array>,
    guidance_scale: f32,
    guidance_embeds_scale: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &PreviewSink,
) -> Result<Array> {
    denoise_sprint_from_with_memory(
        transformer,
        scheduler,
        start_step,
        seed,
        latents,
        cond,
        cond_mask,
        guidance_scale,
        guidance_embeds_scale,
        cancel,
        on_progress,
        preview,
        crate::transformer::SanaForwardPlan::RESIDENT,
        None,
    )
}

/// Typed `FamilyDriver` for SANA-Sprint's TrigFlow / SCM continuous-time consistency loop (`SW-6969`).
///
/// Operates in `sigma_data`-scaled SCM latent space across slices `[start, end)` and divides by
/// `sigma_data` on reaching the clean endpoint (`span.end == total_steps`), preserving bit-exact
/// TrigFlow recombination, keyed renoise, and iOS `SCM_STEP` materialization via
/// [`StepHooks::on_materialize`].
pub struct SanaScmDriver<F> {
    support: DriverSupport,
    scheduler: ScmScheduler,
    start_step: usize,
    emit_ios_diagnostics: bool,
    forward: F,
}

impl<F> SanaScmDriver<F>
where
    F: Fn(&Array, f32, usize) -> Result<Array>,
{
    /// Construct a SANA-Sprint SCM driver over `scheduler` starting at `start_step`.
    pub fn new(scheduler: ScmScheduler, start_step: usize, forward: F) -> Self {
        Self::with_diagnostics(scheduler, start_step, false, forward)
    }

    pub(crate) fn with_diagnostics(
        scheduler: ScmScheduler,
        start_step: usize,
        emit_ios_diagnostics: bool,
        forward: F,
    ) -> Self {
        Self {
            support: DriverSupport {
                driver_id: "sana_sprint_scm",
                arbitrary_slice: true,
                carry_history: true,
                reset_history: true,
                renoise_from_clean: false,
                geometry_change: false,
                read_only_boundary_estimate: true,
                previous_estimate_capture: false,
                uses_global_rng: false,
                refusal_reasons: DriverRefusalReasons {
                    renoise_from_clean: "SANA-Sprint SCM owns its TrigFlow angle renoise and refuses external Renoise transitions",
                    geometry_change: "SANA-Sprint SCM does not support mid-trajectory spatial resampling",
                    ..DriverRefusalReasons::default()
                },
            },
            scheduler,
            start_step,
            emit_ios_diagnostics,
            forward,
        }
    }

    fn step_key(seed: u64, abs_step: usize) -> mlx_gen::gen_core::Result<Array> {
        let sub = seed.wrapping_add(0x9E37_79B9_7F4A_7C15_u64.wrapping_mul(abs_step as u64 + 1));
        random::key(sub).map_err(|e| mlx_gen::gen_core::Error::Msg(e.to_string()))
    }
}

impl<F> FamilyDriver<Array> for SanaScmDriver<F>
where
    F: Fn(&Array, f32, usize) -> Result<Array>,
{
    fn support(&self) -> &DriverSupport {
        &self.support
    }

    fn run_slice(
        &self,
        input: SliceInput<'_, Array>,
        state: &mut DriverRunState,
        hooks: &mut StepHooks<'_, Array>,
    ) -> mlx_gen::gen_core::Result<BoundaryState<Array>> {
        self.support.validate_slice(&input, state)?;
        let n = self.scheduler.num_steps();
        let start = self.start_step.min(n);
        let active_steps = n - start;
        if input.total_steps != active_steps {
            return Err(mlx_gen::gen_core::Error::Unsupported(format!(
                "{}: total_steps={} does not match active SCM step count={active_steps}",
                self.support.driver_id, input.total_steps
            )));
        }
        state.enter_slice(&input)?;

        let sd = self.scheduler.sigma_data;
        let mut latents = match input.state {
            BoundaryState::XSigma(x)
            | BoundaryState::CleanEstimate { latent: x, .. }
            | BoundaryState::RouteSpecific { state: x, .. } => x,
        };
        let mut denoised = latents.clone();
        let mut previous_renoise = false;

        for step in input.span.clone() {
            if input.cancel.is_cancelled() {
                return Err(mlx_gen::gen_core::Error::Canceled);
            }
            let abs_step = start + step;
            let s = self.scheduler.timesteps[abs_step];
            let t_next = self.scheduler.timesteps[abs_step + 1];
            let scm_t = self.scheduler.scm_timestep(abs_step);
            let in_scale = self.scheduler.input_scale(abs_step);
            let info = DriverStepInfo {
                pass: input.pass,
                phase: input.phase,
                outer_step: step,
                total_outer_steps: input.total_steps,
                eval_in_step: 0,
                kind: DriverEvaluationKind::Trajectory,
                sigma: s,
                next_sigma: t_next,
            };

            // Per-eval compute boundary (MLX is lazy): force the prior step's graph so cancel/progress
            // and iOS SCM_STEP quanta are responsive before the trunk forward.
            hooks.materialize(&info, &latents)?;
            let completed_before = state.completed_outer_steps as u64;
            if self.emit_ios_diagnostics {
                mlx_gen::ios_quantum::diagnostic_metadata(
                    crate::model::SPRINT_MODEL_ID,
                    "scm_callback_evaluated",
                    &[
                        ("schema", 1),
                        ("step", abs_step as u64),
                        ("start", start as u64),
                        ("declared_steps", n as u64),
                        ("completed_steps", completed_before),
                        ("history_present", u64::from(completed_before > 0)),
                        ("previous_renoise", u64::from(previous_renoise)),
                        (
                            "state_dtype",
                            mlx_gen::sampler::sampling_dtype_code(latents.dtype()),
                        ),
                        ("state_logical_bytes", mlx_gen::ios_quantum::bytes(&latents)),
                        (
                            "denoised_owner_logical_bytes",
                            mlx_gen::ios_quantum::bytes(&denoised),
                        ),
                    ],
                );
            }
            hooks.observe(&info, &latents)?;

            // model input = (latents / sigma_data) * sqrt(scm_t² + (1-scm_t)²).
            let lat_in = multiply(
                divide(&latents, arr1(sd))
                    .map_err(|e| mlx_gen::gen_core::Error::Msg(e.to_string()))?,
                arr1(in_scale),
            )
            .map_err(|e| mlx_gen::gen_core::Error::Msg(e.to_string()))?;
            if self.emit_ios_diagnostics {
                mlx_gen::sampler::diagnostic_sampling_tensor(
                    crate::model::SPRINT_MODEL_ID,
                    "forward_argument",
                    completed_before + 1,
                    lat_in.shape().first().copied().unwrap_or(0) as u64,
                    &lat_in,
                );
            }
            let raw = (self.forward)(&lat_in, scm_t, abs_step)?;
            state.record_evaluation(DriverEvaluationKind::Trajectory);
            if self.emit_ios_diagnostics {
                mlx_gen::sampler::diagnostic_sampling_tensor(
                    crate::model::SPRINT_MODEL_ID,
                    "forward_return",
                    completed_before + 1,
                    raw.shape().first().copied().unwrap_or(0) as u64,
                    &raw,
                );
            }

            // Renoise to the next angle (skipped on the final / single-step transition, matching
            // diffusers `if len(self.timesteps) > 1`).
            let renoise_key = if self.scheduler.is_single_step() || abs_step + 1 >= n {
                None
            } else {
                let _draw = state.next_draw_index();
                Some(Self::step_key(input.seed, abs_step)?)
            };
            let (pred_x0, next) = scm_step(
                &latents,
                &lat_in,
                &raw,
                ScmStepAngles {
                    scm_t,
                    in_scale,
                    sigma_data: sd,
                    s,
                    t_next,
                },
                renoise_key.as_ref(),
            )?;
            latents = hooks.post_step(&info, next)?;
            denoised = if renoise_key.is_none() {
                latents.clone()
            } else {
                pred_x0
            };
            previous_renoise = renoise_key.is_some();
            state.record_outer_step(step);
            if self.emit_ios_diagnostics {
                mlx_gen::ios_quantum::diagnostic_metadata(
                    crate::model::SPRINT_MODEL_ID,
                    "scm_update",
                    &[
                        ("schema", 1),
                        ("step", abs_step as u64),
                        ("completed_steps", state.completed_outer_steps as u64),
                        ("noise", u64::from(previous_renoise)),
                        ("terminal_alias", u64::from(renoise_key.is_none())),
                        ("next_angle_bits", t_next.to_bits() as u64),
                        (
                            "state_dtype",
                            mlx_gen::sampler::sampling_dtype_code(latents.dtype()),
                        ),
                    ],
                );
            }
            hooks.emit_progress(&info);
        }
        state.finish_slice(input.span.end);

        if input.request_boundary_estimate {
            if input.cancel.is_cancelled() {
                return Err(mlx_gen::gen_core::Error::Canceled);
            }
            let est = if input.span.end < input.total_steps {
                let abs_step = start + input.span.end;
                let s = self.scheduler.timesteps[abs_step];
                let t_next = self.scheduler.timesteps[abs_step + 1];
                let scm_t = self.scheduler.scm_timestep(abs_step);
                let in_scale = self.scheduler.input_scale(abs_step);
                let lat_in = multiply(
                    divide(&latents, arr1(sd))
                        .map_err(|e| mlx_gen::gen_core::Error::Msg(e.to_string()))?,
                    arr1(in_scale),
                )
                .map_err(|e| mlx_gen::gen_core::Error::Msg(e.to_string()))?;
                let raw = (self.forward)(&lat_in, scm_t, abs_step)?;
                state.record_evaluation(DriverEvaluationKind::BoundaryEstimate);
                let (pred_x0, _) = scm_step(
                    &latents,
                    &lat_in,
                    &raw,
                    ScmStepAngles {
                        scm_t,
                        in_scale,
                        sigma_data: sd,
                        s,
                        t_next,
                    },
                    None,
                )?;
                divide(&pred_x0, arr1(sd))
                    .map_err(|e| mlx_gen::gen_core::Error::Msg(e.to_string()))?
            } else {
                state.record_evaluation(DriverEvaluationKind::BoundaryEstimate);
                divide(&denoised, arr1(sd))
                    .map_err(|e| mlx_gen::gen_core::Error::Msg(e.to_string()))?
            };
            return Ok(BoundaryState::CleanEstimate {
                latent: est,
                source: EstimateSource::EndpointEvaluation,
            });
        }

        if input.span.end == input.total_steps {
            let out = divide(&denoised, arr1(sd))
                .map_err(|e| mlx_gen::gen_core::Error::Msg(e.to_string()))?;
            Ok(BoundaryState::CleanEstimate {
                latent: out,
                source: EstimateSource::EndpointEvaluation,
            })
        } else {
            Ok(BoundaryState::XSigma(latents))
        }
    }
}

/// [`denoise_sprint_from_with_preview`] under an explicit memory plan (SC-15523 rungs 3 and 4).
#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_sprint_from_with_memory(
    transformer: &SanaTransformer,
    scheduler: &ScmScheduler,
    start_step: usize,
    seed: u64,
    latents: Array,
    cond: &Array,
    cond_mask: Option<&Array>,
    guidance_scale: f32,
    guidance_embeds_scale: f32,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    preview: &PreviewSink,
    plan: crate::transformer::SanaForwardPlan,
    nag: Option<&SanaNagCaption>,
) -> Result<Array> {
    let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
    let sd = scheduler.sigma_data;

    // The embedded guidance scalar (CFG-free): guidance_scale * guidance_embeds_scale, a [1] tensor
    // fed to the trunk's guidance embedder. Constant across steps.
    let guidance = arr1(guidance_scale * guidance_embeds_scale);

    let n = scheduler.num_steps();
    let start = start_step.min(n);
    let active_steps = n - start;
    let preview_schedule = &scheduler.timesteps[start..];
    let previews = mlx_gen::preview::PreviewCounter::new(preview_schedule);

    let predict = |lat_in: &Array, scm_t: f32, _abs_step: usize| -> Result<Array> {
        let scm_t_arr = arr1(scm_t);
        transformer.forward_with_memory(
            lat_in,
            cond,
            &scm_t_arr,
            Some(&guidance),
            cond_mask,
            plan,
            cancel,
            nag,
        )
    };
    let driver = SanaScmDriver::with_diagnostics(scheduler.clone(), start, true, predict);
    let mut run_state = DriverRunState::new();
    let mut on_materialize = |_info: &DriverStepInfo, latents: &Array| {
        materialize_latents(
            crate::quantum::labels::SCM_STEP,
            &[latents],
            crate::quantum::scm_step_bytes(latents.size() as u64),
        )
        .map_err(Into::into)
    };
    let mut on_observe = |info: &DriverStepInfo, latents: &Array| {
        crate::preview::emit_sprint_preview(
            preview,
            &previews,
            preview_schedule,
            info.sigma,
            latents,
            1.0 / sd,
        );
        Ok(())
    };
    let mut hooks = StepHooks::new(on_progress);
    hooks.on_materialize = Some(&mut on_materialize);
    hooks.on_observe = Some(&mut on_observe);
    let out = match run_mlx_driver_slices(
        &driver,
        [SliceSpec::full(active_steps)],
        BoundaryState::XSigma(latents),
        active_steps,
        seed,
        cancel,
        None,
        &mut run_state,
        &mut hooks,
        |_, state, _| Ok(state),
    )? {
        BoundaryState::XSigma(x)
        | BoundaryState::CleanEstimate { latent: x, .. }
        | BoundaryState::RouteSpecific { state: x, .. } => x,
    };

    // diffusers: latents = denoised / sigma_data (the decode input). The last step's update is
    // still lazy here and materializes with the division.
    materialize_latents(
        crate::quantum::labels::SCM_FINAL,
        &[&out],
        crate::quantum::scm_step_bytes(out.size() as u64).saturating_add(
            mlx_gen::ios_quantum::elementwise_bytes(out.size() as u64, 1),
        ),
    )?;
    let completed_steps = run_state.completed_outer_steps as u64;
    mlx_gen::ios_quantum::diagnostic_metadata(
        crate::model::SPRINT_MODEL_ID,
        "solve_complete",
        &[
            ("schema", 1),
            ("evaluations", completed_steps),
            ("steps", completed_steps),
            (
                "final_dtype",
                mlx_gen::sampler::sampling_dtype_code(out.dtype()),
            ),
            ("final_scaling", 1),
        ],
    );
    mlx_gen::image_execution::scalar("guidance_embeds_scale", guidance_embeds_scale);
    mlx_gen::image_execution::scalar("scm_sigma_data", sd);
    mlx_gen::image_execution::policy_debug("scm_start_step", &start);
    mlx_gen::image_execution::sampled_native(
        "scm",
        "trigflow_angle",
        out.dtype(),
        preview_schedule,
        seed,
    );
    Ok(out)
}

/// The SCM angles of one step (see [`scm_step`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScmStepAngles {
    pub(crate) scm_t: f32,
    pub(crate) in_scale: f32,
    pub(crate) sigma_data: f32,
    pub(crate) s: f32,
    pub(crate) t_next: f32,
}

/// One SCM (TrigFlow) update after the trunk forward: the diffusers trigflow recombination of
/// `raw` (with the SCALED model input `lat_in`), `SCMScheduler.step`'s x0 prediction, and — when a
/// renoise key is given — the renoise to the next angle. Returns `(pred_x0, next_latents)`; with no
/// key the next latents ARE `pred_x0` (the final / single-step transition).
pub(crate) fn scm_step(
    latents: &Array,
    lat_in: &Array,
    raw: &Array,
    angles: ScmStepAngles,
    renoise_key: Option<&Array>,
) -> Result<(Array, Array)> {
    let ScmStepAngles {
        scm_t,
        in_scale,
        sigma_data: sd,
        s,
        t_next,
    } = angles;
    // diffusers trigflow recombination of the raw output (uses `latent_model_input` = the SCALED
    // `lat_in`, NOT the un-scaled latent):
    //   noise_pred = ((1-2·scm_t)·lat_in + (1-2·scm_t+2·scm_t²)·raw) / sqrt(scm_t²+(1-scm_t)²)
    //   noise_pred = noise_pred * sigma_data
    let (a, b) = ScmScheduler::trigflow_recombine_weights(scm_t);
    let model_output = multiply(
        &divide(
            &add(&multiply(lat_in, arr1(a))?, &multiply(raw, arr1(b))?)?,
            arr1(in_scale),
        )?,
        arr1(sd),
    )?;

    // SCMScheduler.step (trigflow x0-pred + renoise). `s` = current angle, `t_next` = next angle.
    // pred_x0 = cos(s)·latents − sin(s)·model_output.
    let pred_x0 = subtract(
        &multiply(latents, arr1(s.cos()))?,
        &multiply(&model_output, arr1(s.sin()))?,
    )?;
    let next = match renoise_key {
        None => pred_x0.clone(),
        Some(key) => {
            let noise = multiply(
                &random::normal::<f32>(latents.shape(), None, None, Some(key))?,
                arr1(sd),
            )?;
            add(
                &multiply(&pred_x0, arr1(t_next.cos()))?,
                &multiply(&noise, arr1(t_next.sin()))?,
            )?
        }
    };
    Ok((pred_x0, next))
}

/// Materialize latent-sized sampler work (an SCM update, a final scaling) inside a guarded quantum
/// priced at `scratch` — on iOS a check before the graph is built and a synchronize after; off
/// device exactly the plain `eval` it replaces.
pub(crate) fn materialize_latents(label: &str, latents: &[&Array], scratch: u64) -> Result<()> {
    mlx_gen::ios_quantum::before(label, scratch)?;
    if mlx_gen::ios_quantum::enabled() {
        mlx_gen::ios_quantum::finish(label, latents)
    } else {
        MlxExecPolicy::new().materialize_all(latents.iter().copied())
    }
}

/// SANA prompt conditioning materialized by [`encode_conditioning`] — the Gemma-2 CHI last-hidden
/// caption embedding + its pad mask, plus the optional uncond twin (base SANA true-CFG only; `None`
/// for Sprint / CFG-off). The phase-A output of the shared [`mlx_gen::Residency`] seam: it is
/// `eval`ed and the text encoder dropped before the trunk/VAE load under `Sequential`.
pub struct SanaConditioning {
    /// Positive-prompt CHI embedding `[1, 300, 2304]`.
    pub cond: Array,
    /// Positive-prompt caption pad mask (`attn2` cross-attention key mask).
    pub cond_mask: Array,
    /// `(uncond, uncond_mask)` — Some only for base SANA with CFG active (`guidance > 1.0`); `None`
    /// for Sprint (CFG-free) and for a CFG-off base request.
    pub uncond: Option<(Array, Array)>,
    /// The NAG negative caption — Some only for a request with NAG active (classifier-free
    /// guidance off), read by the caption cross-attention alone.
    pub nag: Option<SanaNagCaption>,
}

/// Real selected-output boundary for the joined program. Ordinary callers retain
/// the historical lazy/residency cadence. This executes before text can be shed.
pub(crate) fn materialize_conditioning_if_retired(conditioning: &SanaConditioning) -> Result<()> {
    if !crate::quantum::retired_lifecycle()? {
        return Ok(());
    }
    let nag_arrays = conditioning
        .nag
        .as_ref()
        .map_or_else(Vec::new, SanaNagCaption::arrays);
    let captions = conditioning.cond.size() as u64
        + conditioning
            .uncond
            .as_ref()
            .map_or(0, |(u, _)| u.size() as u64)
        + nag_arrays.first().map_or(0, |c| c.size() as u64);
    let masks = conditioning.cond_mask.size() as u64
        + conditioning
            .uncond
            .as_ref()
            .map_or(0, |(_, m)| m.size() as u64)
        + nag_arrays
            .iter()
            .skip(1)
            .map(|m| m.size() as u64)
            .sum::<u64>();
    mlx_gen::ios_quantum::diagnostic_metadata(
        "sana",
        "native-selected",
        &[
            ("schema", 1),
            (
                "branches",
                1 + u64::from(conditioning.uncond.is_some())
                    + u64::from(conditioning.nag.is_some()),
            ),
            ("caption_elements", captions),
            ("mask_elements", masks),
        ],
    );
    mlx_gen::ios_quantum::before(
        crate::quantum::labels::TEXT_SELECTED,
        crate::quantum::selected_caption_bytes(captions, masks),
    )?;
    let mut arrays = vec![&conditioning.cond, &conditioning.cond_mask];
    if let Some((u, m)) = &conditioning.uncond {
        arrays.extend([u, m]);
    }
    arrays.extend(nag_arrays);
    mlx_gen::ios_quantum::finish(crate::quantum::labels::TEXT_SELECTED, &arrays)
}

/// Close queued load/encode captures while the UNIQUE staged reference encoder
/// is still owned by its caller. The caller drops it immediately after this
/// return; the receipt itself grants no external-alias/cache/process credit.
/// Required even when strength zero skips encode and only the load ran.
pub(crate) fn retire_staged_reference_encoder() -> Result<()> {
    if !crate::quantum::retired_lifecycle()? {
        return Ok(());
    }
    mlx_gen::ios_quantum::drain_native_retirement()?;
    let epoch = mlx_gen::ios_quantum::native_retirement_epoch()?
        .ok_or_else(|| Error::Unsupported("SANA reference phase lost native invocation".into()))?;
    mlx_gen::ios_quantum::diagnostic_metadata(
        "sana",
        "native-owned-phase-retired",
        &[
            ("schema", 1),
            ("invocation", epoch.invocation),
            ("after_epoch", epoch.epoch),
            ("component", 1),
            ("prefix_complete", 1),
            ("rust_drop_pending", 1),
            ("external_alias_release_credit", 0),
            ("host_reserve_declared", 0),
        ],
    );
    Ok(())
}

/// Encode the prompt (and, for base SANA with CFG active, the negative prompt) into [`SanaConditioning`]
/// — the phase-A step of the shared residency seam. Encodes WITH the caption pad mask (SANA's `attn2`
/// masks PAD keys; dropping it lets padding swamp short-prompt conditioning). `sprint` and the resolved
/// `guidance` gate the uncond forward: `!sprint && guidance > 1.0` (diffusers'
/// `do_classifier_free_guidance = guidance_scale > 1.0`); Sprint is CFG-free (embedded scalar), so it
/// never encodes an uncond. Seed-independent and RNG-free, so hoisting it above the per-image render
/// loop is byte-identical to the pre-seam per-image encode.
pub fn encode_conditioning(
    text_encoder: &SanaTextEncoder,
    sprint: bool,
    prompt: &str,
    negative_prompt: Option<&str>,
    guidance: f32,
) -> Result<SanaConditioning> {
    encode_conditioning_with_nag(
        text_encoder,
        sprint,
        prompt,
        negative_prompt,
        guidance,
        None,
        None,
    )
}

/// [`encode_conditioning`] plus the NAG negative caption ([`encode_nag_caption`]), encoded BEFORE
/// the single selected-output boundary so every caption of the request — positive, CFG uncond and
/// NAG negative — is materialized by one text quantum.
pub(crate) fn encode_conditioning_with_nag(
    text_encoder: &SanaTextEncoder,
    sprint: bool,
    prompt: &str,
    negative_prompt: Option<&str>,
    guidance: f32,
    nag: Option<&mlx_gen::gen_core::NagConfig>,
    cancel: Option<&mlx_gen::CancelFlag>,
) -> Result<SanaConditioning> {
    let cfg_on = !sprint && guidance > 1.0;
    let (cond, cond_mask) = text_encoder.encode_with_mask_cancelable(prompt, cancel)?;
    let uncond = if cfg_on {
        let (u, um) =
            text_encoder.encode_with_mask_cancelable(negative_prompt.unwrap_or(""), cancel)?;
        Some((u, um))
    } else {
        None
    };
    let nag = encode_nag_caption(text_encoder, nag, cfg_on, cancel)?;
    let conditioning = SanaConditioning {
        cond,
        cond_mask,
        uncond,
        nag,
    };
    materialize_conditioning_if_retired(&conditioning)?;
    Ok(conditioning)
}

/// The heavy render-phase components (everything but the Gemma text encoder): the Linear-DiT trunk, the
/// DC-AE encoder (img2img) + decoder, the DC-AE config, and the variant flags. Owned by the `Resident`
/// components (held for the whole job) or by a `Sequential` generate (loaded after the text encoder is
/// dropped, freed when the job ends). `sprint` selects the denoise path: `false` = base SANA-1.6B
/// (true-CFG flow-match Euler); `true` = SANA-Sprint (CFG-free SCM/TrigFlow few-step, sc-8490). SANA has
/// no PiD/control overlay, so the heavy bundle is just trunk + VAE.
pub struct SanaHeavy {
    transformer: SanaTransformer,
    /// DC-AE **encoder** — the img2img reference→latent path (sc-10190). Loaded from the SAME
    /// `vae/` snapshot as the decoder (the checkpoint ships both `encoder.*` and `decoder.*` keys).
    encoder: Option<DcAeEncoder>,
    decoder: DcAeDecoder,
    dc_ae_cfg: DcAeConfig,
    sprint: bool,
    guidance_embeds_scale: f32,
}

/// The composed SANA text-to-image pipeline: text encoder + heavy render bundle (trunk + DC-AE), with
/// the DC-AE config (for the latent `scaling_factor`). A clean `generate` entrypoint mirroring the
/// sibling flow-match pipelines (`mlx-gen-sd3`). The gen-core `Generator` adapter drives the
/// component-split ([`SanaTextEncoder`] + [`SanaHeavy`]) directly through the shared
/// [`mlx_gen::Residency`] seam; this composed type is the standalone / real-weight-contract entrypoint
/// and shares the exact [`encode_conditioning`] + [`SanaHeavy::render_one`] bodies, so both are
/// byte-identical.
///
/// `sprint` selects the variant: `false` = base SANA-1.6B (true-CFG flow-match Euler); `true` =
/// SANA-Sprint (CFG-free SCM/TrigFlow few-step, sc-8490). The trunk must be loaded with the matching
/// config (`SanaTransformerConfig::sana_sprint_1600m()` for Sprint — its guidance embedder +
/// rms-norm-across-heads are config-gated).
pub struct SanaPipeline {
    text_encoder: SanaTextEncoder,
    heavy: SanaHeavy,
}

/// One text-to-image request for [`SanaPipeline::generate`]. `None` fields fall back to the diffusers
/// `SanaPipeline` defaults (`steps = 20`, `guidance = 4.5`, `seed = 0`, empty negative prompt).
#[derive(Clone, Debug)]
pub struct SanaGenerateRequest<'a> {
    pub prompt: &'a str,
    pub negative_prompt: Option<&'a str>,
    pub height: u32,
    pub width: u32,
    pub steps: Option<usize>,
    pub guidance_scale: Option<f32>,
    pub seed: Option<u64>,
    /// Optional curated epic-7114 sampler name (e.g. `"euler"`, `"dpmpp_2m"`); `None` = native Euler.
    pub sampler: Option<&'a str>,
    /// Optional curated epic-7114 scheduler name re-shaping σ over the same `mu = ln(shift)`.
    pub scheduler: Option<&'a str>,
    pub scheduler_shift: Option<f32>,
    /// **img2img** reference image (sc-10190): when present with a positive [`Self::strength`], the
    /// DC-AE-encoded init latent seeds the denoise instead of pure noise. `None` = plain txt2img.
    pub init_image: Option<&'a Image>,
    /// img2img strength ∈ `(0, 1]` (the fork's `init_time_step` convention: higher → start later →
    /// output stays closer to the init image). `None` (or with no `init_image`) = txt2img.
    pub strength: Option<f32>,
    /// Optional phase-0 output geometry `(width, height)` for two-phase `low_res_start` init encoding.
    pub phase0_size: Option<(u32, u32)>,
}

impl<'a> SanaGenerateRequest<'a> {
    /// A 1024px request for `prompt` with all diffusers defaults.
    pub fn new(prompt: &'a str) -> Self {
        Self {
            prompt,
            negative_prompt: None,
            height: 1024,
            width: 1024,
            steps: None,
            guidance_scale: None,
            seed: None,
            sampler: None,
            scheduler: None,
            scheduler_shift: None,
            init_image: None,
            strength: None,
            phase0_size: None,
        }
    }
}

/// VAE-encode an img2img reference image into a **denoise-space** DC-AE latent
/// `[1, latent_channels, H/32, W/32]` (sc-10190): LANCZOS-resize + `[-1,1]` NCHW preprocess →
/// [`DcAeEncoder::encode`] → multiply by the DC-AE `scaling_factor`. The `scaling_factor` places the
/// latent in the same space the denoise loop + [`decode_to_image`] (which divides it back) operate in.
pub fn encode_init_latents(
    encoder: &DcAeEncoder,
    cfg: &DcAeConfig,
    image: &Image,
    width: u32,
    height: u32,
    cancel: &CancelFlag,
) -> Result<Array> {
    encode_init_latents_with_tiling(encoder, cfg, image, width, height, cancel, None)
}

/// [`encode_init_latents`] with an optional bounded encode ([`DcAeEncoder::encode_tiled`] at
/// `tile` image pixels); `None` is the whole-image encode.
pub fn encode_init_latents_with_tiling(
    encoder: &DcAeEncoder,
    cfg: &DcAeConfig,
    image: &Image,
    width: u32,
    height: u32,
    cancel: &CancelFlag,
    tile: Option<i32>,
) -> Result<Array> {
    let image_nchw = preprocess_init_image(image, width, height)?;
    // [1, 32, H/32, W/32], raw (pre-scale)
    let raw = match tile {
        Some(core) => encoder.encode_tiled(&image_nchw, core, cancel)?,
        None => encoder.encode(&image_nchw, cancel)?,
    };
    Ok(multiply(&raw, arr1(cfg.scaling_factor))?)
}

/// The seed-independent img2img reference latent for `req` — `None` for txt2img or a zero-strength
/// start — from a DC-AE `encoder` that need NOT belong to a loaded heavy bundle: the Sequential
/// img2img schedule encodes with only the VAE encoder resident, before the trunk loads
/// ([`crate::model`]). `sprint` selects the variant's default step count. The result is
/// materialized inside its own guarded quantum (so the encoder can be dropped right after).
pub fn prepare_reference_latent(
    encoder: Option<&DcAeEncoder>,
    dc_ae_cfg: &DcAeConfig,
    sprint: bool,
    req: &SanaGenerateRequest<'_>,
    cancel: &CancelFlag,
    encode_tile: Option<i32>,
) -> Result<Option<Array>> {
    let steps = req.steps.unwrap_or(if sprint {
        SPRINT_DEFAULT_STEPS
    } else {
        DEFAULT_STEPS
    });
    let start_step = match req.init_image {
        Some(_) => init_time_step(steps, req.strength),
        None => 0,
    };
    if start_step == 0 {
        return Ok(None);
    }

    let image = req
        .init_image
        .ok_or_else(|| Error::Msg("SANA positive img2img start requires an init image".into()))?;
    let encoder = encoder.ok_or_else(|| {
        Error::Msg("SANA text-to-image bundle cannot encode an init image".into())
    })?;
    let (encode_w, encode_h) = req.phase0_size.unwrap_or((req.width, req.height));
    let latent = encode_init_latents_with_tiling(
        encoder,
        dc_ae_cfg,
        image,
        encode_w,
        encode_h,
        cancel,
        encode_tile,
    )?;
    // The scaling multiply is the only pending work over the encoder output: one latent-sized
    // f32 output plus its f32 scale operand.
    materialize_latents(
        crate::quantum::labels::REFERENCE_LATENT,
        &[&latent],
        mlx_gen::ios_quantum::elementwise_bytes(latent.size() as u64 + 1, 1),
    )?;
    Ok(Some(latent))
}

impl SanaHeavy {
    /// Inspect actual endpoint ownership, not the requested selection name.
    #[cfg(test)]
    pub(crate) fn endpoint_inventory(&self) -> (usize, bool, bool) {
        (
            self.transformer.n_blocks(),
            self.encoder.is_some(),
            self.transformer.has_block_stream(),
        )
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn endpoint_storage_witnesses(&self) -> Vec<&Array> {
        self.transformer.endpoint_storage_witnesses()
    }

    /// Compose the **base SANA-1.6B** heavy bundle (true-CFG flow-match) from its render-phase
    /// components plus the DC-AE config (used for the latent `scaling_factor`).
    pub fn new(
        transformer: SanaTransformer,
        encoder: DcAeEncoder,
        decoder: DcAeDecoder,
        dc_ae_cfg: DcAeConfig,
    ) -> Self {
        Self {
            transformer,
            encoder: Some(encoder),
            decoder,
            dc_ae_cfg,
            sprint: false,
            guidance_embeds_scale: 0.0,
        }
    }

    pub fn new_text_to_image(
        transformer: SanaTransformer,
        decoder: DcAeDecoder,
        dc_ae_cfg: DcAeConfig,
    ) -> Self {
        Self {
            transformer,
            encoder: None,
            decoder,
            dc_ae_cfg,
            sprint: false,
            guidance_embeds_scale: 0.0,
        }
    }

    /// Compose the **SANA-Sprint** heavy bundle (CFG-free SCM/TrigFlow few-step, sc-8490). The
    /// `transformer` MUST be loaded with [`crate::SanaTransformerConfig::sana_sprint_1600m`] (its
    /// guidance embedder + rms-norm-across-heads are required for the embedded-guidance forward).
    /// `guidance_embeds_scale` is the trunk config's `guidance_embeds_scale` (`0.1`), pre-multiplied
    /// into the guidance scalar before the embedder.
    pub fn new_sprint(
        transformer: SanaTransformer,
        encoder: DcAeEncoder,
        decoder: DcAeDecoder,
        dc_ae_cfg: DcAeConfig,
        guidance_embeds_scale: f32,
    ) -> Self {
        Self {
            transformer,
            encoder: Some(encoder),
            decoder,
            dc_ae_cfg,
            sprint: true,
            guidance_embeds_scale,
        }
    }

    pub fn new_sprint_text_to_image(
        transformer: SanaTransformer,
        decoder: DcAeDecoder,
        dc_ae_cfg: DcAeConfig,
        guidance_embeds_scale: f32,
    ) -> Self {
        Self {
            transformer,
            encoder: None,
            decoder,
            dc_ae_cfg,
            sprint: true,
            guidance_embeds_scale,
        }
    }

    /// Whether this heavy bundle drives the SANA-Sprint (CFG-free few-step) path.
    pub fn is_sprint(&self) -> bool {
        self.sprint
    }

    /// The resolved default guidance for this variant (base 4.5, Sprint's embedded 4.5) — used by the
    /// caller to resolve `req.guidance_scale` consistently for BOTH the encode's uncond decision and
    /// the render's denoise, so the two never disagree.
    pub fn default_guidance(&self) -> f32 {
        if self.sprint {
            SPRINT_DEFAULT_GUIDANCE
        } else {
            DEFAULT_GUIDANCE
        }
    }

    /// Encode the request's seed-independent img2img reference once. The returned denoise-space
    /// latent is reusable for every seed in a `count` batch; `None` is the exact txt2img / explicit
    /// zero-strength path. Both base flow-match and Sprint SCM use this same preparation boundary.
    pub(crate) fn prepare_reference(
        &self,
        req: &SanaGenerateRequest<'_>,
        cancel: &CancelFlag,
    ) -> Result<Option<Array>> {
        self.prepare_reference_with_tiling(req, cancel, resolved_encode_tile(None))
    }

    /// [`Self::prepare_reference`] with an optional bounded DC-AE encode (see
    /// [`resolved_encode_tile`]).
    pub(crate) fn prepare_reference_with_tiling(
        &self,
        req: &SanaGenerateRequest<'_>,
        cancel: &CancelFlag,
        encode_tile: Option<i32>,
    ) -> Result<Option<Array>> {
        prepare_reference_latent(
            self.encoder.as_ref(),
            &self.dc_ae_cfg,
            self.sprint,
            req,
            cancel,
            encode_tile,
        )
    }

    /// Render ONE image from pre-encoded [`SanaConditioning`] + a per-image request. `guidance` is the
    /// already-resolved guidance scale (the caller resolved it against [`Self::default_guidance`] so the
    /// encode's uncond decision and this render agree). Branches on `sprint`. Byte-identical to the tail
    /// of the pre-seam `generate_with` / `generate_sprint` (the encode is hoisted out; everything below
    /// is unchanged). Seed-carrying via `req.seed`.
    pub fn render_one(
        &self,
        cond: &SanaConditioning,
        req: &SanaGenerateRequest<'_>,
        guidance: f32,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        self.render_one_with_preview(
            cond,
            req,
            guidance,
            cancel,
            on_progress,
            &PreviewSink::default(),
        )
    }

    /// [`Self::render_one`] with an optional best-effort native-latent preview sink.
    pub fn render_one_with_preview(
        &self,
        cond: &SanaConditioning,
        req: &SanaGenerateRequest<'_>,
        guidance: f32,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewSink,
    ) -> Result<Image> {
        self.render_one_with_preview_and_tiling(
            cond,
            req,
            guidance,
            cancel,
            on_progress,
            preview,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_one_with_preview_and_tiling(
        &self,
        cond: &SanaConditioning,
        req: &SanaGenerateRequest<'_>,
        guidance: f32,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewSink,
        tiling: Option<&TilingConfig>,
    ) -> Result<Image> {
        let latents = self.denoise_one_with_preview(
            cond,
            req,
            guidance,
            cancel,
            on_progress,
            preview,
            crate::transformer::SanaForwardPlan::RESIDENT,
        )?;
        materialize_latents(
            crate::quantum::labels::LATENT,
            &[&latents],
            crate::quantum::scm_step_bytes(latents.size() as u64),
        )?;
        on_progress(Progress::Decoding);
        self.decode_view().decode_one(&latents, cancel, tiling)
    }

    /// The trunk's block count — the rung-4 plan's `n_blocks`, read from the loaded trunk rather
    /// than from a config constant.
    pub(crate) fn transformer_blocks(&self) -> usize {
        self.transformer.n_blocks()
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn denoise_one_with_preview(
        &self,
        cond: &SanaConditioning,
        req: &SanaGenerateRequest<'_>,
        guidance: f32,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewSink,
        plan: crate::transformer::SanaForwardPlan,
    ) -> Result<Array> {
        let prepared_reference = self.prepare_reference(req, cancel)?;
        self.denoise_one_with_prepared_reference(
            cond,
            req,
            guidance,
            prepared_reference.as_ref(),
            cancel,
            on_progress,
            preview,
            plan,
        )
    }

    /// Seed-dependent denoise tail over a reference latent prepared once at request scope.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn denoise_one_with_prepared_reference(
        &self,
        cond: &SanaConditioning,
        req: &SanaGenerateRequest<'_>,
        guidance: f32,
        prepared_reference: Option<&Array>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewSink,
        plan: crate::transformer::SanaForwardPlan,
    ) -> Result<Array> {
        self.denoise_one_with_prepared_reference_and_run(
            cond,
            req,
            guidance,
            prepared_reference,
            cancel,
            on_progress,
            preview,
            plan,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn denoise_one_with_prepared_reference_and_run(
        &self,
        cond: &SanaConditioning,
        req: &SanaGenerateRequest<'_>,
        guidance: f32,
        prepared_reference: Option<&Array>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewSink,
        plan: crate::transformer::SanaForwardPlan,
        run: Option<&mlx_gen::gen_core::RenderRun<'_, '_>>,
    ) -> Result<Array> {
        if self.sprint {
            self.denoise_sprint(
                cond,
                req,
                guidance,
                prepared_reference,
                cancel,
                on_progress,
                preview,
                plan,
            )
        } else {
            self.denoise_cfg(
                cond,
                req,
                guidance,
                prepared_reference,
                cancel,
                on_progress,
                preview,
                plan,
                run,
            )
        }
    }

    /// The base SANA-1.6B true-CFG flow-match denoise for one image.
    #[allow(clippy::too_many_arguments)]
    fn denoise_cfg(
        &self,
        cond: &SanaConditioning,
        req: &SanaGenerateRequest<'_>,
        guidance: f32,
        prepared_reference: Option<&Array>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewSink,
        plan: crate::transformer::SanaForwardPlan,
        run: Option<&mlx_gen::gen_core::RenderRun<'_, '_>>,
    ) -> Result<Array> {
        let steps = req.steps.unwrap_or(DEFAULT_STEPS);
        let seed = req.seed.unwrap_or(0);

        // Static shift=3.0 schedule (scheduler_config.json), resolution-independent — build once. An
        // unset scheduler keeps it byte-exact; a curated name re-shapes σ over the same mu=ln(3).
        let sampling_request = mlx_gen::GenerationRequest {
            // Low-level pipeline parity hooks retain legacy unknown/default fallbacks. Actual
            // generation requests crossed the descriptor floor before reaching this projection.
            sampler: Some(
                mlx_gen::sampler::canonical_solver(req.sampler, mlx_gen::Solver::Euler)
                    .name()
                    .into(),
            ),
            scheduler: req
                .scheduler
                .filter(|name| mlx_gen::Scheduler::from_name(name).is_some())
                .map(Into::into),
            scheduler_shift: req.scheduler_shift,
            steps: Some(steps.max(1) as u32),
            guidance: Some(guidance),
            ..Default::default()
        };
        let sampling = crate::sampling::resolve_base_full(&sampling_request)?;
        let scheduler = FlowMatchEuler::from_sigmas(sampling.sigmas().to_vec())?;

        // img2img (sc-10190): a reference image + positive strength starts the denoise at
        // `sigmas[start_step]` over the DC-AE-encoded init latent blended with noise; else start 0
        // (pure-noise txt2img). `init_time_step` returns 0 when strength is None/≤0 (→ txt2img).
        let start_step = match req.init_image {
            Some(_) => init_time_step(steps, req.strength),
            None => 0,
        };
        let (init_w, init_h) = match run {
            Some(run) => run.plan().phase_output_size(0),
            None => req.phase0_size.unwrap_or((req.width, req.height)),
        };
        let noise = create_noise(seed, init_w, init_h)?;
        let latents = if start_step > 0 {
            let clean = prepared_reference.ok_or_else(|| {
                Error::Msg("SANA img2img denoise requires a prepared reference latent".into())
            })?;
            let sigma = match run {
                Some(run) => *run.plan().denoise_sigmas().first().ok_or_else(|| {
                    Error::Msg("sana img2img: planned denoise schedule is empty".into())
                })?,
                None => *scheduler.sigmas.get(start_step).ok_or_else(|| {
                    Error::Msg(format!(
                        "sana img2img: start step {start_step} out of range for {}-element schedule",
                        scheduler.sigmas.len()
                    ))
                })?,
            };
            add_noise_by_interpolation(clean, &noise, sigma)?
        } else {
            noise
        };
        // The uncond twin is present only for base SANA with CFG active (`encode_conditioning`).
        let uncond = cond.uncond.as_ref().map(|(u, _)| u);
        let uncond_mask = cond.uncond.as_ref().map(|(_, um)| um);
        if let Some(run) = run {
            return denoise_cfg_planned_with_memory(
                &self.transformer,
                run,
                seed,
                latents,
                cond,
                guidance,
                cancel,
                on_progress,
                preview,
                plan,
            );
        }
        let latents = denoise_cfg_with_memory(
            &self.transformer,
            &scheduler,
            Some(sampling.solver().name()),
            start_step,
            seed,
            latents,
            &cond.cond,
            Some(&cond.cond_mask),
            uncond,
            uncond_mask,
            guidance,
            cancel,
            on_progress,
            preview,
            plan,
            cond.nag.as_ref(),
        )?;
        Ok(latents)
    }

    /// The **SANA-Sprint** (CFG-free SCM/TrigFlow few-step) render for one image (the pre-seam
    /// `generate_sprint` tail). The negative prompt / curated sampler+scheduler knobs are inapplicable
    /// to the SCM loop and ignored; `cond.uncond` is always `None` for Sprint.
    ///
    /// **img2img (sc-10190):** a reference image + positive strength starts the SCM loop at angle
    /// index `start = init_time_step(n, strength)`, seeding `latents` by TrigFlow-renoising the
    /// DC-AE-encoded init to that angle: `x_t = cos(t)·x0 + sin(t)·noise·σ_data` with `x0 =
    /// encode·scaling_factor·σ_data` and `t = timesteps[start]`. Distilled/consistency, so the strength
    /// window is narrow — validate the band on-device. `start = 0` is the byte-identical txt2img path.
    #[allow(clippy::too_many_arguments)]
    fn denoise_sprint(
        &self,
        cond: &SanaConditioning,
        req: &SanaGenerateRequest<'_>,
        guidance: f32,
        prepared_reference: Option<&Array>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
        preview: &PreviewSink,
        plan: crate::transformer::SanaForwardPlan,
    ) -> Result<Array> {
        let steps = req.steps.unwrap_or(SPRINT_DEFAULT_STEPS);
        let seed = req.seed.unwrap_or(0);

        let scheduler = crate::sampling::sprint_scheduler(steps);
        let n = scheduler.num_steps();
        let sd = scheduler.sigma_data;

        let start_step = match req.init_image {
            Some(_) => init_time_step(n, req.strength),
            None => 0,
        };
        let noise = create_noise(seed, req.width, req.height)?;
        let latents = if start_step > 0 {
            // img2img: renoise the encoded init to the start angle `timesteps[start_step]`.
            let clean = prepared_reference.ok_or_else(|| {
                Error::Msg(
                    "SANA-Sprint img2img denoise requires a prepared reference latent".into(),
                )
            })?;
            // x0 in the SCM prior space (σ_data-scaled); noise likewise. TrigFlow renoise to angle t.
            let x0 = multiply(clean, arr1(sd))?;
            let noise_sd = multiply(&noise, arr1(sd))?;
            let t = scheduler.timesteps[start_step];
            add(
                &multiply(&x0, arr1(t.cos()))?,
                &multiply(&noise_sd, arr1(t.sin()))?,
            )?
        } else {
            // txt2img: the SCM prior is `noise · σ_data`.
            multiply(&noise, arr1(sd))?
        };
        let latents = denoise_sprint_from_with_memory(
            &self.transformer,
            &scheduler,
            start_step,
            seed,
            latents,
            &cond.cond,
            Some(&cond.cond_mask),
            guidance,
            self.guidance_embeds_scale,
            cancel,
            on_progress,
            preview,
            plan,
            cond.nag.as_ref(),
        )?;
        Ok(latents)
    }
}

pub struct SanaLight {
    decoder: DcAeDecoder,
    dc_ae_cfg: DcAeConfig,
}

pub struct SanaDecodeView<'a> {
    decoder: &'a DcAeDecoder,
    dc_ae_cfg: &'a DcAeConfig,
}

impl SanaDecodeView<'_> {
    pub fn decode_one(
        &self,
        latents: &Array,
        cancel: &CancelFlag,
        tiling: Option<&TilingConfig>,
    ) -> Result<Image> {
        decode_to_image_with_tiling(self.decoder, self.dc_ae_cfg, latents, cancel, tiling)
    }
}

impl mlx_gen::StagedHeavy for SanaHeavy {
    type Light = SanaLight;
    type DecodeView<'a> = SanaDecodeView<'a>;

    fn shed_dit(self) -> SanaLight {
        SanaLight {
            decoder: self.decoder,
            dc_ae_cfg: self.dc_ae_cfg,
        }
    }

    fn decode_view(&self) -> SanaDecodeView<'_> {
        SanaDecodeView {
            decoder: &self.decoder,
            dc_ae_cfg: &self.dc_ae_cfg,
        }
    }

    fn light_view(light: &SanaLight) -> SanaDecodeView<'_> {
        SanaDecodeView {
            decoder: &light.decoder,
            dc_ae_cfg: &light.dc_ae_cfg,
        }
    }
}

impl SanaPipeline {
    /// Compose the **base SANA-1.6B** pipeline (true-CFG flow-match) from its four already-constructed
    /// components plus the DC-AE config (used for the latent `scaling_factor`).
    pub fn new(
        text_encoder: SanaTextEncoder,
        transformer: SanaTransformer,
        encoder: DcAeEncoder,
        decoder: DcAeDecoder,
        dc_ae_cfg: DcAeConfig,
    ) -> Self {
        Self {
            text_encoder,
            heavy: SanaHeavy::new(transformer, encoder, decoder, dc_ae_cfg),
        }
    }

    /// Compose the **SANA-Sprint** pipeline (CFG-free SCM/TrigFlow few-step, sc-8490). The
    /// `transformer` MUST be loaded with [`crate::SanaTransformerConfig::sana_sprint_1600m`] (its
    /// guidance embedder + rms-norm-across-heads are required for the embedded-guidance forward).
    /// `guidance_embeds_scale` is the trunk config's `guidance_embeds_scale` (`0.1`), pre-multiplied
    /// into the guidance scalar before the embedder.
    pub fn new_sprint(
        text_encoder: SanaTextEncoder,
        transformer: SanaTransformer,
        encoder: DcAeEncoder,
        decoder: DcAeDecoder,
        dc_ae_cfg: DcAeConfig,
        guidance_embeds_scale: f32,
    ) -> Self {
        Self {
            text_encoder,
            heavy: SanaHeavy::new_sprint(
                transformer,
                encoder,
                decoder,
                dc_ae_cfg,
                guidance_embeds_scale,
            ),
        }
    }

    /// Whether this is a SANA-Sprint (CFG-free few-step) pipeline.
    pub fn is_sprint(&self) -> bool {
        self.heavy.is_sprint()
    }

    /// Run the full prompt→image pipeline. Encodes the prompt (and the negative prompt when CFG is
    /// active) ONCE, seeds the DC-AE latent, runs the flow-match Euler denoise over the SANA trunk
    /// with true CFG, then DC-AE-decodes to an RGB8 [`Image`].
    pub fn generate(&self, req: &SanaGenerateRequest<'_>) -> Result<Image> {
        let cancel = CancelFlag::default();
        let mut noop = |_: Progress| {};
        self.generate_with(req, &cancel, &mut noop)
    }

    /// [`SanaPipeline::generate`] with caller-supplied cancellation + progress (the seam Phase B's
    /// worker `Generator` adapter wires into the gen-core contract). Shares the exact
    /// [`encode_conditioning`] + [`SanaHeavy::render_one`] bodies the gen-core adapter's residency seam
    /// uses, so the composed and split paths are byte-identical.
    pub fn generate_with(
        &self,
        req: &SanaGenerateRequest<'_>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        // F-091: `create_noise` derives the latent grid via `dim / SPATIAL_SCALE` integer division, so
        // a width/height not a multiple of 32 silently truncates the latent (and the output image) to
        // the floor multiple instead of honoring the request. Reject it up front (both the CFG and the
        // Sprint path funnel through here) rather than returning a quietly-smaller image.
        if !req.width.is_multiple_of(SPATIAL_SCALE) || !req.height.is_multiple_of(SPATIAL_SCALE) {
            return Err(Error::Msg(format!(
                "sana: width and height must be multiples of {SPATIAL_SCALE}, got {}x{}",
                req.width, req.height
            )));
        }
        // Resolve guidance against the variant default ONCE so the encode's uncond decision and the
        // render's denoise agree.
        let guidance = req.guidance_scale.unwrap_or(self.heavy.default_guidance());
        let cond = encode_conditioning(
            &self.text_encoder,
            self.heavy.is_sprint(),
            req.prompt,
            req.negative_prompt,
            guidance,
        )?;
        self.heavy
            .render_one(&cond, req, guidance, cancel, on_progress)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::transforms::eval;
    use std::sync::{Mutex, OnceLock};

    fn env_lock() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
        LOCK.get_or_init(|| Mutex::new(())).lock().unwrap()
    }

    fn braced_item<'a>(source: &'a str, marker: &str) -> &'a str {
        let start = source
            .find(marker)
            .unwrap_or_else(|| panic!("missing production item {marker}"));
        let open = source[start..]
            .find('{')
            .map(|offset| start + offset)
            .unwrap_or_else(|| panic!("production item {marker} has no body"));
        let mut depth = 0usize;
        for (offset, byte) in source[open..].bytes().enumerate() {
            match byte {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return &source[start..open + offset + 1];
                    }
                }
                _ => {}
            }
        }
        panic!("production item {marker} has unbalanced braces")
    }

    fn replace_in_item(source: &str, marker: &str, from: &str, to: &str) -> String {
        let start = source.find(marker).unwrap();
        let item = braced_item(source, marker);
        let replaced = item.replacen(from, to, 1);
        assert_ne!(item, replaced, "mutation target must exist in {marker}");
        format!(
            "{}{}{}",
            &source[..start],
            replaced,
            &source[start + item.len()..]
        )
    }

    fn call_arguments(source: &str, marker: &str) -> Vec<String> {
        call_arguments_nth(source, marker, 0)
    }

    fn call_arguments_nth(source: &str, marker: &str, nth: usize) -> Vec<String> {
        let start = source
            .match_indices(marker)
            .nth(nth)
            .map(|(offset, _)| offset)
            .map(|offset| offset + marker.len())
            .unwrap_or_else(|| panic!("missing production call {marker} occurrence {nth}"));
        let mut depth = 0usize;
        let mut current = String::new();
        let mut arguments = Vec::new();
        for ch in source[start..].chars() {
            match ch {
                '(' | '[' | '{' => {
                    depth += 1;
                    current.push(ch);
                }
                ')' if depth == 0 => {
                    if !current.trim().is_empty() {
                        arguments.push(current.trim().to_owned());
                    }
                    return arguments;
                }
                ')' | ']' | '}' => {
                    depth -= 1;
                    current.push(ch);
                }
                ',' if depth == 0 => {
                    arguments.push(current.trim().to_owned());
                    current.clear();
                }
                _ => current.push(ch),
            }
        }
        panic!("production call {marker} has no closing parenthesis")
    }

    fn compact(item: &str) -> String {
        item.split_whitespace().collect()
    }

    fn check_registered_mask_routes(source: &str) -> Result<()> {
        let encode = braced_item(source, "pub(crate) fn encode_conditioning_with_nag(");
        if encode
            .matches("text_encoder.encode_with_mask_cancelable(prompt, cancel)?")
            .count()
            != 1
            || encode
                .matches("text_encoder.encode_with_mask_cancelable(negative_prompt.unwrap_or(\"\"), cancel)?")
                .count()
                != 1
        {
            return Err(Error::Msg(
                "SANA conditioning must obtain positive and CFG-negative masks beside their selected embeddings"
                    .into(),
            ));
        }

        let base = braced_item(source, "    fn denoise_cfg(\n        &self,");
        let base_args = call_arguments(base, "denoise_cfg_with_memory(");
        if base_args.len() != 16
            || base_args[6] != "&cond.cond"
            || base_args[7] != "Some(&cond.cond_mask)"
            || base_args[8] != "uncond"
            || base_args[9] != "uncond_mask"
        {
            return Err(Error::Msg(
                "Base CFG-on/off must route each selected embedding with its own gathered mask"
                    .into(),
            ));
        }

        let sprint = braced_item(source, "    fn denoise_sprint(\n        &self,");
        let sprint_args = call_arguments(sprint, "denoise_sprint_from_with_memory(");
        if sprint_args.len() != 14
            || sprint_args[5] != "&cond.cond"
            || sprint_args[6] != "Some(&cond.cond_mask)"
        {
            return Err(Error::Msg(
                "Sprint must route the selected positive embedding with its gathered mask".into(),
            ));
        }

        let base_impl = braced_item(source, "pub(crate) fn denoise_cfg_with_memory(");
        let cond_call = call_arguments_nth(base_impl, "transformer.forward_with_memory(", 0);
        let uncond_call = call_arguments_nth(base_impl, "transformer.forward_with_memory(", 1);
        if cond_call.len() != 8
            || cond_call[1] != "cond"
            || cond_call[4] != "cond_mask"
            || cond_call[7] != "nag"
            || uncond_call.len() != 8
            || uncond_call[1] != "uc"
            || uncond_call[4] != "uncond_mask"
        {
            return Err(Error::Msg(
                "Base's actual cond/uncond transformer calls must receive their matching masks"
                    .into(),
            ));
        }

        let sprint_impl = braced_item(source, "pub(crate) fn denoise_sprint_from_with_memory(");
        let sprint_call = call_arguments(sprint_impl, "transformer.forward_with_memory(");
        if sprint_call.len() != 8
            || sprint_call[1] != "cond"
            || sprint_call[3] != "Some(&guidance)"
            || sprint_call[4] != "cond_mask"
        {
            return Err(Error::Msg(
                "Sprint's actual transformer call must receive its gathered positive mask".into(),
            ));
        }
        Ok(())
    }

    fn check_transformer_mask_propagation(source: &str) -> Result<()> {
        let forward = compact(braced_item(source, "pub(crate) fn forward_with_memory("));
        if !forward.contains(
            "block.forward_nag(&hidden,&caption,caption_mask,nag.as_ref(),&temb,ph,pw,plan.attention,)?",
        ) || !forward.contains(
            "self.run_windowed_blocks(hidden,&caption,caption_mask,nag.as_ref(),&temb,ph,pw,plan.attention,window,cancel,)?",
        ) {
            return Err(Error::Msg(
                "resident and windowed transformer routes must preserve caption_mask".into(),
            ));
        }

        let windowed = compact(braced_item(source, "fn run_windowed_blocks("));
        if !windowed.contains("block.forward_nag(&cur,caption,caption_mask,nag,temb,h,w,budget)?") {
            return Err(Error::Msg(
                "every materialized window block must receive caption_mask".into(),
            ));
        }
        Ok(())
    }

    #[test]
    fn registered_mask_route_table_is_positional_and_mutation_sensitive() {
        let shipped = include_str!("pipeline.rs");
        check_registered_mask_routes(shipped).unwrap();

        let base_marker = "    fn denoise_cfg(\n        &self,";
        let sprint_marker = "    fn denoise_sprint(\n        &self,";
        for mutated in [
            replace_in_item(shipped, base_marker, "Some(&cond.cond_mask),", "None,"),
            replace_in_item(shipped, base_marker, "uncond_mask,", "None,"),
            replace_in_item(
                shipped,
                base_marker,
                "Some(&cond.cond_mask),\n            uncond,\n            uncond_mask,",
                "uncond_mask,\n            uncond,\n            Some(&cond.cond_mask),",
            ),
            replace_in_item(shipped, sprint_marker, "Some(&cond.cond_mask),", "None,"),
        ] {
            assert!(
                check_registered_mask_routes(&mutated).is_err(),
                "dropping or swapping any Base/Sprint production mask must fail"
            );
        }

        for mutated in [
            replace_in_item(
                shipped,
                "pub(crate) fn denoise_cfg_with_memory(",
                "transformer.forward_with_memory(x, cond, &t, None, cond_mask, plan, cancel, nag)?",
                "transformer.forward_with_memory(x, cond, &t, None, None, plan, cancel, nag)?",
            ),
            replace_in_item(
                shipped,
                "pub(crate) fn denoise_cfg_with_memory(",
                "                    uncond_mask,\n                    plan,",
                "                    None,\n                    plan,",
            ),
            replace_in_item(
                shipped,
                "pub(crate) fn denoise_sprint_from_with_memory(",
                "            Some(&guidance),\n            cond_mask,\n            plan,",
                "            Some(&guidance),\n            None,\n            plan,",
            ),
        ] {
            assert!(
                check_registered_mask_routes(&mutated).is_err(),
                "dropping a mask at an actual Base/Sprint transformer call must fail"
            );
        }

        let transformer = include_str!("transformer.rs");
        check_transformer_mask_propagation(transformer).unwrap();
        for mutated in [
            replace_in_item(
                transformer,
                "pub(crate) fn forward_with_memory(",
                "                        caption_mask,\n                        nag.as_ref(),",
                "                        None,\n                        nag.as_ref(),",
            ),
            replace_in_item(
                transformer,
                "pub(crate) fn forward_with_memory(",
                "                caption_mask,\n                nag.as_ref(),",
                "                None,\n                nag.as_ref(),",
            ),
            replace_in_item(
                transformer,
                "fn run_windowed_blocks(",
                "block.forward_nag(&cur, caption, caption_mask, nag, temb, h, w, budget)?",
                "block.forward_nag(&cur, caption, None, nag, temb, h, w, budget)?",
            ),
        ] {
            assert!(
                check_transformer_mask_propagation(&mutated).is_err(),
                "dropping caption_mask from resident/windowed block propagation must fail"
            );
        }
    }

    #[test]
    fn decode_default_is_the_measured_192_at_fixed_48_overlap() {
        let _lock = env_lock();
        std::env::remove_var("MLX_GEN_SANA_DECODE_TILE");
        assert!(resolved_decode_plan(None, false).is_none());
        assert_eq!(
            resolved_decode_plan(None, true),
            Some(DecodeTilingPlan {
                edge: 192,
                overlap: 48,
                source: DecodeTilingSource::SequentialDefault,
            })
        );
        assert!(resolved_decode_plan(Some(GenerationMemory::default()), true).is_none());
    }

    #[test]
    fn request_geometry_uses_the_single_published_overlap() {
        let _lock = env_lock();
        std::env::remove_var("MLX_GEN_SANA_DECODE_TILE");
        let plan = resolved_decode_plan(
            Some(GenerationMemory {
                tile_vae_decode: true,
                decode_tile_edge: Some(512),
                ..Default::default()
            }),
            false,
        )
        .unwrap();
        assert_eq!((plan.edge, plan.overlap), (512, 48));
        assert_eq!(plan.source, DecodeTilingSource::Request);
    }

    #[test]
    fn admitted_measurement_override_never_supersedes_a_contract_request() {
        let _lock = env_lock();
        let request = Some(GenerationMemory {
            tile_vae_decode: true,
            decode_tile_edge: Some(256),
            ..Default::default()
        });
        std::env::set_var("MLX_GEN_SANA_DECODE_TILE", "512");
        let plan = resolved_decode_plan(request, true).unwrap();
        assert_eq!(plan.source, DecodeTilingSource::Request);
        assert_eq!((plan.edge, plan.overlap), (256, 48));
        std::env::set_var("MLX_GEN_SANA_DECODE_TILE", "0");
        assert_eq!(
            resolved_decode_plan(request, true).unwrap().source,
            DecodeTilingSource::Request
        );

        std::env::set_var("MLX_GEN_SANA_DECODE_TILE", "512");
        let plan = resolved_decode_plan(None, true).unwrap();
        assert_eq!(plan.source, DecodeTilingSource::EnvOverride);
        assert_eq!((plan.edge, plan.overlap), (512, 48));
        std::env::set_var("MLX_GEN_SANA_DECODE_TILE", "128");
        assert_eq!(
            resolved_decode_plan(None, true).unwrap().source,
            DecodeTilingSource::SequentialDefault
        );
        std::env::set_var("MLX_GEN_SANA_DECODE_TILE", "0");
        assert!(resolved_decode_plan(None, true).is_none());
        std::env::remove_var("MLX_GEN_SANA_DECODE_TILE");
    }

    #[test]
    fn noise_shape_is_batch1_32ch() {
        let n = create_noise(0, 1024, 1024).unwrap();
        assert_eq!(n.shape(), &[1, 32, 32, 32]);
        let n = create_noise(0, 512, 1024).unwrap();
        assert_eq!(n.shape(), &[1, 32, 32, 16]);
    }

    #[test]
    fn noise_is_seed_deterministic() {
        let a = create_noise(7, 256, 256).unwrap();
        let b = create_noise(7, 256, 256).unwrap();
        let c = create_noise(8, 256, 256).unwrap();
        eval([&a, &b, &c]).unwrap();
        assert_eq!(
            a.as_slice::<f32>(),
            b.as_slice::<f32>(),
            "same seed reproduces"
        );
        assert_ne!(
            a.as_slice::<f32>(),
            c.as_slice::<f32>(),
            "diff seed differs"
        );
    }

    #[test]
    fn static_shift_schedule_matches_diffusers() {
        // SANA-1.6B: flow-match Euler over flow_shift=3.0, no dynamic shifting (our deliberate
        // divergence from the repo's DPM-Solver default; see module doc).
        let s = FlowMatchEuler::for_static_shift(4, SCHEDULE_SHIFT);
        let expected = [1.0_f32, 0.9, 0.75, 0.5, 0.0];
        assert_eq!(s.sigmas.len(), 5);
        for (got, want) in s.sigmas.iter().zip(expected) {
            assert!((got - want).abs() < 1e-5, "got {got} want {want}");
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod quantum_tests {
    use super::*;

    #[test]
    fn decoded_pixels_refusal_precedes_builder_and_finish_errors_propagate() {
        let built = std::cell::Cell::new(false);
        let result = convert_decoded_pixels_with(
            3 * 4 * 8,
            |scratch| {
                assert_eq!(
                    scratch,
                    mlx_gen::ios_quantum::decoded_to_image_bytes_from_metadata(3 * 4 * 8)
                );
                Err(Error::Unsupported("pixel conversion refused".into()))
            },
            || {
                built.set(true);
                Ok(7u8)
            },
            || panic!("a refused pixel builder cannot reach its completion barrier"),
        );
        assert!(
            matches!(result, Err(Error::Unsupported(reason)) if reason == "pixel conversion refused")
        );
        assert!(!built.get(), "rejection must precede all conversion work");
        let result = convert_decoded_pixels_with(
            3 * 4 * 8,
            |_| Ok(()),
            || {
                built.set(true);
                Ok(7u8)
            },
            || Err(Error::Unsupported("pixel completion failed".into())),
        );
        assert!(built.get());
        assert!(
            matches!(result, Err(Error::Unsupported(reason)) if reason == "pixel completion failed")
        );
        assert_eq!(
            convert_decoded_pixels_with(3 * 4 * 8, |_| Ok(()), || Ok(7u8), || Ok(())).unwrap(),
            7
        );
    }

    use crate::config::BlockType;
    use mlx_gen::ios_quantum::{
        with_cpu_diagnostic_headroom, with_cpu_diagnostic_observer, QuantumEvent,
    };
    use mlx_gen::weights::Weights;

    fn rand(shape: &[i32], seed: u64) -> Array {
        random::normal::<f32>(shape, None, None, Some(&random::key(seed).unwrap())).unwrap()
    }

    fn tiny_all_res_decoder() -> DcAeDecoder {
        let cfg = DcAeConfig {
            in_channels: 3,
            latent_channels: 4,
            attention_head_dim: 4,
            block_out_channels: vec![6, 8],
            layers_per_block: vec![1, 1],
            encoder_layers_per_block: vec![1, 1],
            block_types: vec![BlockType::Res, BlockType::Res],
            qkv_multiscales: vec![5],
            upsample_interpolate: true,
            norm_eps: 1e-5,
            attn_eps: 1e-15,
            scaling_factor: 0.41407,
        };
        let mut w = Weights::empty();
        let mut seed = 31_000;
        let mut conv = |w: &mut Weights, prefix: &str, o: i32, i: i32, bias: bool| {
            w.insert(format!("{prefix}.weight"), rand(&[o, i, 3, 3], seed));
            seed += 1;
            if bias {
                w.insert(format!("{prefix}.bias"), rand(&[o], seed));
                seed += 1;
            }
        };
        conv(&mut w, "decoder.conv_in", 8, 4, true);
        conv(&mut w, "decoder.up_blocks.0.0.conv", 6, 8, true);
        for (prefix, ch) in [("decoder.up_blocks.0.1", 6), ("decoder.up_blocks.1.0", 8)] {
            conv(&mut w, &format!("{prefix}.conv1"), ch, ch, true);
            conv(&mut w, &format!("{prefix}.conv2"), ch, ch, false);
            w.insert(
                format!("{prefix}.norm.weight"),
                Array::ones::<f32>(&[ch]).unwrap(),
            );
            w.insert(
                format!("{prefix}.norm.bias"),
                Array::zeros::<f32>(&[ch]).unwrap(),
            );
        }
        w.insert("decoder.norm_out.weight", Array::ones::<f32>(&[6]).unwrap());
        w.insert("decoder.norm_out.bias", Array::zeros::<f32>(&[6]).unwrap());
        conv(&mut w, "decoder.conv_out", 3, 6, true);
        DcAeDecoder::from_weights(&w, cfg).unwrap()
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn tiled_sana_decode_checks_final_normalization_after_last_fold() {
        const CHILD: &str = "SANA_TILED_FINALIZER_CPU_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--include-ignored", "--exact", "pipeline::quantum_tests::tiled_sana_decode_checks_final_normalization_after_last_fold", "--nocapture"])
                .env(CHILD, "1").status().unwrap();
            assert!(status.success());
            return;
        }
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        assert!(crate::test_metal_guard::forbid_metal());
        let decoder = tiny_all_res_decoder();
        let latent = rand(&[1, 4, 6, 6], 77);
        let tiling = TilingConfig::spatial_only(4 * decoder.tail_scale(), decoder.tail_scale());
        let cancel = CancelFlag::new();
        let lazy = decode_tiled(&decoder, &latent, &tiling, &cancel).unwrap();
        lazy.eval().unwrap();
        let events = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let sink = events.clone();
        let bounded = with_cpu_diagnostic_headroom(1 << 30, || {
            with_cpu_diagnostic_observer(
                move |e| sink.borrow_mut().push(e.clone()),
                || decode_tiled(&decoder, &latent, &tiling, &cancel),
            )
        })
        .unwrap();
        assert_eq!(bounded.shape(), lazy.shape());
        let events = events.borrow();
        let final_check = events
            .iter()
            .position(|e| matches!(e, QuantumEvent::Checked { label, .. } if label == "DC-AE final normalize"))
            .expect("finalization must be checked before construction");
        let last_fold = events
            .iter()
            .rposition(|e| matches!(e, QuantumEvent::Synchronized { label, .. } if label == "DC-AE tile fold"))
            .unwrap();
        let final_sync = events
            .iter()
            .position(|e| matches!(e, QuantumEvent::Synchronized { label, .. } if label == "DC-AE final normalize"))
            .unwrap();
        assert!(
            last_fold < final_check && final_check < final_sync,
            "{events:?}"
        );
        let folds = events
            .iter()
            .filter(|e| matches!(e, QuantumEvent::Synchronized { label, .. } if label == "DC-AE tile fold"))
            .count();
        assert!(folds > 1, "fixture must genuinely tile: {events:?}");

        eprintln!("\nMODEL_INFERENCE_BODY_COMPLETED pipeline::quantum_tests::tiled_sana_decode_checks_final_normalization_after_last_fold");
    }

    /// The tiled decode's fold and finalization quanta, proven against MLX's measured peak for the
    /// SAME shared fold `decode_tiled` drives: each fold's allocations (measured from the decoded
    /// tile's materialization to the fold's) against [`crate::quantum::tile_fold_bytes`] at that
    /// tile, and the final normalization against [`crate::quantum::tile_finalize_bytes`].
    #[test]
    #[ignore = "expensive fixture capture; run through the selected iOS capture workflow"]
    fn tile_fold_and_finalize_track_their_measured_peaks() {
        const CHILD: &str = "SANA_TILE_FOLD_PROOF_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "pipeline::quantum_tests::tile_fold_and_finalize_track_their_measured_peaks",
                    "--include-ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD, "1")
                .env("IOS_CAPTURE_IN_CHILD", "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        assert!(crate::test_metal_guard::forbid_metal());
        use mlx_gen::ios_quantum::assert_tracks_measured;
        use mlx_rs::memory::{get_active_memory, get_peak_memory, reset_peak_memory};
        let decoder = tiny_all_res_decoder();
        let latent = rand(&[1, 4, 96, 96], 78);
        let head = decoder.decode_head(&latent).unwrap();
        head.eval().unwrap();
        let shape = head.shape();
        let (height, width, channels) = (shape[1], shape[2], shape[3]);
        let vae = VaeTiling {
            spatial_scale: decoder.tail_scale(),
            temporal_scale: 1,
            causal_temporal: false,
            full_res_channels: 3,
        };
        let plan = TilingConfig::spatial_only(64, 16).plan(vae, 1, height, width);
        assert!(plan.h.len() > 1 && plan.w.len() > 1);
        let lifted = head.reshape(&[1, 1, height, width, channels]).unwrap();
        let (out_h, out_w) = (
            (height * decoder.tail_scale()) as u64,
            (width * decoder.tail_scale()) as u64,
        );
        let cancel = CancelFlag::new();
        let start = std::cell::Cell::new(0u64);
        let tile = std::cell::Cell::new((0u64, 0u64));
        let folds = std::cell::RefCell::new(Vec::new());
        let out = mlx_gen::vae_tiling::tiled_decode_with_finalizer(
            &lifted,
            &plan,
            [1, 2, 3],
            Some(&cancel),
            |t| {
                let s = t.shape();
                let decoded = decoder.decode_tail(&t.reshape(&[1, s[2], s[3], s[4]])?)?;
                decoded.eval()?;
                let d = decoded.shape();
                tile.set((d[1] as u64, d[2] as u64));
                start.set(get_active_memory() as u64);
                reset_peak_memory();
                Ok(decoded.reshape(&[1, 1, d[1], d[2], d[3]])?)
            },
            |accumulators| {
                for accumulator in accumulators {
                    MlxExecPolicy::new().materialize(accumulator)?;
                }
                let (th, tw) = tile.get();
                folds.borrow_mut().push((
                    crate::quantum::tile_fold_bytes(th, tw, out_h, out_w, 3),
                    (get_peak_memory() as u64).saturating_sub(start.get()),
                ));
                Ok(())
            },
            || {},
            |folded| {
                folded.eval()?;
                start.set(get_active_memory() as u64);
                reset_peak_memory();
                Ok(())
            },
        )
        .unwrap();
        out.eval().unwrap();
        let finalize = (get_peak_memory() as u64).saturating_sub(start.get());
        let folds = folds.into_inner();
        assert!(folds.len() > 1);
        // The formula prices the worst (row-closing) fold; prove it against the LARGEST measured
        // fold of the largest tile, and as an upper bound of every fold.
        let (formula, measured) = folds.iter().copied().max_by_key(|(_, m)| *m).unwrap();
        println!(
            "[DC-AE tile fold] formula {formula} measured {measured} ratio {:.3}",
            formula as f64 / measured as f64
        );
        assert_tracks_measured(
            "DC-AE tile fold",
            formula,
            measured,
            crate::quantum::MAX_RATIO,
        );
        for (formula, measured) in &folds {
            assert!(formula >= measured, "a fold exceeded its price: {folds:?}");
        }
        let formula = crate::quantum::tile_finalize_bytes(out_h, out_w);
        println!(
            "[DC-AE final normalize] formula {formula} measured {finalize} ratio {:.3}",
            formula as f64 / finalize as f64
        );
        assert_tracks_measured(
            "DC-AE final normalize",
            formula,
            finalize,
            crate::quantum::MAX_RATIO,
        );
        if std::env::var_os("IOS_CAPTURE_IN_CHILD").is_some() {
            eprintln!("\nIOS_CAPTURE_BODY_COMPLETED pipeline::quantum_tests::tile_fold_and_finalize_track_their_measured_peaks");
        }
    }

    /// One SCM step (the Sprint sampler update the per-step latent quantum materializes) against
    /// [`crate::quantum::scm_step_bytes`], with and without the renoise draw.
    #[test]
    #[ignore = "expensive fixture capture; run through the selected iOS capture workflow"]
    fn scm_step_tracks_its_measured_peak() {
        const CHILD: &str = "SANA_SCM_STEP_PROOF_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "pipeline::quantum_tests::scm_step_tracks_its_measured_peak",
                    "--include-ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD, "1")
                .env("IOS_CAPTURE_IN_CHILD", "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        assert!(crate::test_metal_guard::forbid_metal());
        use mlx_gen::ios_quantum::{assert_tracks_measured, measured_peak_bytes};
        let shape = [1, 32, 64, 64];
        let latents = rand(&shape, 1);
        let raw = rand(&shape, 2);
        let lat_in = multiply(&latents, arr1(0.7)).unwrap();
        let key = random::key(9).unwrap();
        mlx_rs::transforms::eval([&latents, &raw, &lat_in, &key]).unwrap();
        let angles = ScmStepAngles {
            scm_t: 0.3,
            in_scale: 0.8,
            sigma_data: 0.5,
            s: 1.2,
            t_next: 0.6,
        };
        for renoise in [Some(&key), None] {
            let measured = measured_peak_bytes(|| {
                let (pred, next) = scm_step(&latents, &lat_in, &raw, angles, renoise)?;
                Ok(vec![pred, next])
            })
            .unwrap();
            let formula = crate::quantum::scm_step_bytes(latents.size() as u64);
            println!(
                "[SCM step renoise={}] formula {formula} measured {measured} ratio {:.3}",
                renoise.is_some(),
                formula as f64 / measured as f64
            );
            if renoise.is_some() {
                assert_tracks_measured("SCM step", formula, measured, crate::quantum::MAX_RATIO);
            } else {
                // The terminal step is a subset of the priced update.
                assert!(formula >= measured);
            }
        }
        if std::env::var_os("IOS_CAPTURE_IN_CHILD").is_some() {
            eprintln!("\nIOS_CAPTURE_BODY_COMPLETED pipeline::quantum_tests::scm_step_tracks_its_measured_peak");
        }
    }

    /// The bounded encode is selected exactly by a request's bounded-VAE rung or an iOS quantum
    /// scope; a Mac request with no memory selection keeps the whole-image encode.
    #[test]
    fn encode_tiling_is_request_or_device_selected_and_never_a_mac_default() {
        let bounded = GenerationMemory {
            tile_vae_decode: true,
            decode_tile_edge: Some(256),
            ..Default::default()
        };
        assert_eq!(resolved_encode_tile(None), None);
        assert_eq!(
            resolved_encode_tile(Some(GenerationMemory::default())),
            None
        );
        assert_eq!(resolved_encode_tile(Some(bounded)), Some(256));
        let default_edge = GenerationMemory {
            decode_tile_edge: None,
            ..bounded
        };
        assert_eq!(
            resolved_encode_tile(Some(default_edge)),
            Some(DECODE_TILE_EDGE)
        );
    }

    /// On an iOS quantum scope (the CPU diagnostic fixture stands in for the device) img2img's
    /// reference encode resolves the bounded encode at the iOS tile edge and runs it — its tiles'
    /// prefix quanta and the stitch quantum are checked — and the result is the whole-image encode
    /// within the tiled-encode parity standard (1e-5 of peak; see the body). Off device the same
    /// call resolves no tiling.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn ios_img2img_encode_is_tiled_and_matches_the_whole_image_encode() {
        const CHILD: &str = "SANA_IOS_TILED_ENCODE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--include-ignored", "--exact", "pipeline::quantum_tests::ios_img2img_encode_is_tiled_and_matches_the_whole_image_encode", "--nocapture"])
                .env(CHILD, "1").status().unwrap();
            assert!(
                status.success(),
                "CPU child failed ({status}); its panic is printed above"
            );
            return;
        }
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        assert!(crate::test_metal_guard::forbid_metal());
        // Tiled vs whole-image encode are DIFFERENT graphs (each tile's convolutions run at their
        // own shapes), so they agree to float reassociation, not bit for bit: this Mac's kernels
        // happen to give identical bits, the CI runner's differ by up to 5.5e-7 on a 1.57 peak.
        // Held to the tiled-encode parity standard of
        // `dc_ae::quantum_proofs::tiled_encode_matches_the_whole_image_encode_and_prices_its_stitch`
        // (1e-5 of max(1, peak)); a halo or stitch error moves the latent by O(1e-1).
        let assert_parity = |label: &str, got: &Array, want: &Array| {
            assert_eq!(got.shape(), want.shape(), "{label}: shape");
            let want = want.as_slice::<f32>();
            let peak = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let delta = got
                .as_slice::<f32>()
                .iter()
                .zip(want)
                .fold(0.0f32, |m, (g, w)| m.max((g - w).abs()));
            println!("[{label}] max|delta| {delta:.3e} (peak {peak:.3e})");
            assert!(
                delta <= 1e-5 * peak.max(1.0),
                "{label}: tiled encode diverged from the whole-image encode by {delta:.3e}"
            );
        };
        let cfg = crate::dc_ae::quantum_proofs::config();
        let encoder =
            DcAeEncoder::from_weights(&crate::dc_ae::quantum_proofs::weights(&cfg), cfg.clone())
                .unwrap();
        let (w, h) = (256u32, 224u32);
        let image = Image {
            width: w,
            height: h,
            pixels: (0..w * h * 3).map(|i| (i * 37 % 251) as u8).collect(),
        };
        let cancel = CancelFlag::new();
        assert_eq!(
            resolved_encode_tile(None),
            None,
            "the Mac default never tiles"
        );
        let whole = encode_init_latents(&encoder, &cfg, &image, w, h, &cancel).unwrap();
        whole.eval().unwrap();
        let events = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let sink = events.clone();
        let tiled = with_cpu_diagnostic_headroom(1 << 30, || {
            let tile = resolved_encode_tile(None);
            assert_eq!(tile, Some(DECODE_TILE_EDGE));
            with_cpu_diagnostic_observer(
                move |e| sink.borrow_mut().push(e.clone()),
                || encode_init_latents_with_tiling(&encoder, &cfg, &image, w, h, &cancel, tile),
            )
        })
        .unwrap();
        tiled.eval().unwrap();
        assert_parity("iOS tiled encode", &tiled, &whole);
        let events = events.borrow();
        let stitched = events
            .iter()
            .filter(|e| matches!(e, QuantumEvent::Synchronized { label, .. } if label == "DC-AE encode tile stitch"))
            .count();
        let inputs = events
            .iter()
            .filter(|e| matches!(e, QuantumEvent::Checked { label, .. } if label == "DC-AE encoder input"))
            .count();
        assert_eq!(stitched, 1, "{events:?}");
        assert!(inputs > 1, "the encode must genuinely tile: {events:?}");
        drop(events);

        // The reference latent's scaling materializes in its own guarded quantum (counted: one
        // latent-sized f32 output and the scale operand over the materialized encoder output —
        // proven below).
        let req = SanaGenerateRequest {
            height: h,
            width: w,
            steps: Some(4),
            init_image: Some(&image),
            strength: Some(0.6),
            ..SanaGenerateRequest::new("reference")
        };
        let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let sink = seen.clone();
        let prepared = with_cpu_diagnostic_headroom(1 << 30, || {
            with_cpu_diagnostic_observer(
                move |e| sink.borrow_mut().push(e.clone()),
                || {
                    prepare_reference_latent(
                        Some(&encoder),
                        &cfg,
                        false,
                        &req,
                        &cancel,
                        resolved_encode_tile(None),
                    )
                },
            )
        })
        .unwrap()
        .unwrap();
        assert_parity("iOS reference latent", &prepared, &whole);
        let latent_elements = prepared.size() as u64;
        assert!(seen.borrow().contains(&QuantumEvent::Checked {
            label: "SANA reference latent".into(),
            scratch: mlx_gen::ios_quantum::elementwise_bytes(latent_elements + 1, 1),
        }));
        // The stalled scaling allocation measurement is selected independently below.

        eprintln!("\nMODEL_INFERENCE_BODY_COMPLETED pipeline::quantum_tests::ios_img2img_encode_is_tiled_and_matches_the_whole_image_encode");
    }

    #[test]
    #[ignore = "expensive stalled fixture capture; run through the selected iOS capture workflow"]
    fn reference_latent_scale_tracks_its_measured_peak() {
        const CHILD: &str = "SANA_REFERENCE_SCALE_PROOF_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "pipeline::quantum_tests::reference_latent_scale_tracks_its_measured_peak",
                    "--include-ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD, "1")
                .env("IOS_CAPTURE_IN_CHILD", "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        assert!(crate::test_metal_guard::forbid_metal());
        assert!(crate::test_metal_guard::metal_forbidden());
        let cfg = crate::dc_ae::quantum_proofs::config();
        let raw = rand(&[1, 4, 256, 256], 3);
        raw.eval().unwrap();
        let measured = mlx_gen::ios_quantum::measured_peak_bytes(|| {
            Ok(vec![multiply(&raw, arr1(cfg.scaling_factor))?])
        })
        .unwrap();
        let formula = mlx_gen::ios_quantum::elementwise_bytes(raw.size() as u64 + 1, 1);
        println!(
            "[SANA reference latent] formula {formula} measured {measured} ratio {:.3}",
            formula as f64 / measured as f64
        );
        mlx_gen::ios_quantum::assert_tracks_measured(
            "SANA reference latent",
            formula,
            measured,
            crate::quantum::MAX_RATIO,
        );
        if std::env::var_os("IOS_CAPTURE_IN_CHILD").is_some() {
            eprintln!("\nIOS_CAPTURE_BODY_COMPLETED pipeline::quantum_tests::reference_latent_scale_tracks_its_measured_peak");
        }
    }

    /// The base-rev goldens: outputs of `91ffb4a81`'s default paths (`SanaHeavy::render_one`'s image
    /// and the latents it decodes, the whole-image `encode_init_latents`) on the tiny CPU fixture in
    /// `golden_fixture_items.rs`, generated by an integration test that `include!`s that same file
    /// at the base rev, CPU device (the latents read through a scratch-only `pub` wrapper over the
    /// base's own `denoise_one_with_preview`, the call `render_one` decodes).
    const BASE_GOLDEN: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/sana_base_91ffb4a81_golden.safetensors"
    );

    fn base_golden(key: &str) -> Array {
        let golden = Weights::from_file(BASE_GOLDEN)
            .unwrap()
            .require(key)
            .unwrap()
            .clone();
        golden.eval().unwrap();
        golden
    }

    /// Image-golden tolerance: at most ONE 8-bit level on any pixel, and on average at most 0.01
    /// levels (at most 1% of the samples off by one). The fixture runs the same pinned MLX CPU
    /// kernels at both revs, so on one machine the default paths reproduce the golden exactly;
    /// across machines the f32 GEMM/reduction order of the host BLAS may differ in the last ulps,
    /// which can move a value sitting on a quantization boundary by one level. A real change to a
    /// default path moves many pixels by many levels.
    fn assert_image_matches_golden(label: &str, got: &Image, key: &str) {
        let want = base_golden(key);
        assert_eq!(
            want.dtype(),
            mlx_rs::Dtype::Uint8,
            "{label}: golden storage"
        );
        let want = want.as_dtype(mlx_rs::Dtype::Float32).unwrap();
        let got = crate::golden_fixture::pixels_array(got)
            .as_dtype(mlx_rs::Dtype::Float32)
            .unwrap();
        assert_eq!(got.shape(), want.shape(), "{label}: geometry");
        let want = want.as_slice::<f32>();
        let (mut max, mut total) = (0f32, 0f64);
        for (g, w) in got.as_slice::<f32>().iter().zip(want) {
            let d = (g - w).abs();
            max = max.max(d);
            total += d as f64;
        }
        let mean = total / want.len() as f64;
        println!("[{label}] max |delta| {max} levels, mean {mean:.5}");
        assert!(
            max <= 1.0 && mean <= 0.01,
            "{label}: diverged from the base-rev golden {key} (max {max}, mean {mean})"
        );
    }

    /// Encode-golden tolerance: max |delta| <= 1e-5 x max(1, max |golden|) — the tiled-encode parity
    /// standard of `dc_ae::quantum_proofs::tiled_encode_matches_the_whole_image_encode_and_prices_its_stitch`
    /// (each tile carries the attention-free prefix's full receptive halo, so the bounded encode
    /// differs from the whole-image encode only by float reassociation).
    const ENCODE_GOLDEN_TOLERANCE: f32 = 1e-5;
    /// Denoised-latent tolerance: max |delta| <= 1e-4 x max(1, max |golden|). One machine
    /// reproduces the base rev bit for bit (same pinned MLX CPU kernels, same graph); across
    /// machines the host BLAS's f32 accumulation order may differ in the last ulps, and the 20
    /// Euler steps (2 SCM steps for Sprint) can carry that a few ulps further. The decoded image
    /// alone is a weak check on this fixture (its random DC-AE squashes trunk changes to ~1 level),
    /// so the latents carry the discrimination.
    const DENOISE_GOLDEN_TOLERANCE: f32 = 1e-4;

    fn assert_latent_matches_golden(label: &str, got: &Array, key: &str, tolerance: f32) {
        let want = base_golden(key);
        assert_eq!(got.shape(), want.shape(), "{label}: shape");
        // Row-major values: the encoder's NHWC→NCHW output is a strided view, and `as_slice`
        // reads the raw buffer (the golden was saved row-contiguous).
        let got = got.reshape(&[-1]).unwrap();
        got.eval().unwrap();
        let scale = want
            .as_slice::<f32>()
            .iter()
            .fold(0f32, |m, v| m.max(v.abs()));
        let delta = got
            .as_slice::<f32>()
            .iter()
            .zip(want.as_slice::<f32>())
            .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
        println!("[{label}] max |delta| {delta:.3e} (scale {scale:.3e})");
        assert!(
            delta <= tolerance * scale.max(1.0),
            "{label}: diverged from the base-rev golden {key}: {delta}"
        );
    }

    /// E2: the Mac DEFAULT paths reproduce the base rev (`91ffb4a81`) — txt2img and img2img, base
    /// and Sprint, Resident (the bundle owns the encoder and prepares the reference) and Sequential
    /// (the reference encoded by a standalone encoder before an encoder-free bundle denoises, the
    /// DiT shed before decode, the Sequential decode tiling) — each composed exactly as
    /// `model::Sana::generate` composes it with no memory selection. Goldens and tolerances:
    /// [`BASE_GOLDEN`], [`DENOISE_GOLDEN_TOLERANCE`] (the denoised latents),
    /// [`assert_image_matches_golden`] (the decoded image).
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn default_paths_match_the_base_rev_goldens() {
        const CHILD: &str = "SANA_BASE_GOLDEN_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--include-ignored",
                    "--exact",
                    "pipeline::quantum_tests::default_paths_match_the_base_rev_goldens",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        assert!(crate::test_metal_guard::forbid_metal());
        use crate::golden_fixture as fx;
        let dcfg = fx::dcae_config();
        let vae = Weights::from_map(fx::dcae_weights(&dcfg));
        let image = fx::image(fx::WIDTH, fx::HEIGHT);
        let cancel = CancelFlag::new();
        // No memory selection: the Mac default.
        let encode_tile = resolved_encode_tile(None);
        assert_eq!(encode_tile, None);
        for sprint in [false, true] {
            let cfg = fx::trunk_config(sprint);
            let trunk_w = Weights::from_map(fx::trunk_weights(&cfg));
            let trunk = || SanaTransformer::from_weights(&trunk_w, cfg.clone()).unwrap();
            let decoder = || DcAeDecoder::from_weights(&vae, dcfg.clone()).unwrap();
            let encoder = || DcAeEncoder::from_weights(&vae, dcfg.clone()).unwrap();
            let cond = fx::conditioning(&cfg, sprint);
            let variant = if sprint { "sprint" } else { "base" };
            let scale = fx::SPRINT_GUIDANCE_EMBEDS_SCALE;
            let resident = if sprint {
                SanaHeavy::new_sprint(trunk(), encoder(), decoder(), dcfg.clone(), scale)
            } else {
                SanaHeavy::new(trunk(), encoder(), decoder(), dcfg.clone())
            };
            // The Sequential heavy bundle never builds the encoder.
            let staged_bundle = || {
                if sprint {
                    SanaHeavy::new_sprint_text_to_image(trunk(), decoder(), dcfg.clone(), scale)
                } else {
                    SanaHeavy::new_text_to_image(trunk(), decoder(), dcfg.clone())
                }
            };
            let plan = resolved_rung_plan(None, resident.transformer_blocks()).unwrap();
            assert_eq!(plan, crate::transformer::SanaForwardPlan::RESIDENT);
            for (name, init) in [("txt2img", None), ("img2img", Some(&image))] {
                let key = format!("{variant}_{name}");
                let req = SanaGenerateRequest {
                    height: fx::HEIGHT,
                    width: fx::WIDTH,
                    steps: None,
                    seed: Some(fx::SEED),
                    init_image: init,
                    strength: init.map(|_| fx::STRENGTH),
                    ..SanaGenerateRequest::new("golden")
                };
                let denoise = |heavy: &SanaHeavy, reference: Option<&Array>| {
                    heavy
                        .denoise_one_with_prepared_reference(
                            &cond,
                            &req,
                            fx::GUIDANCE,
                            reference,
                            &cancel,
                            &mut |_| {},
                            &PreviewSink::default(),
                            plan,
                        )
                        .unwrap()
                };
                // Resident: the bundle prepares its own reference; decode untiled.
                let reference = resident
                    .prepare_reference_with_tiling(&req, &cancel, encode_tile)
                    .unwrap();
                assert_eq!(reference.is_some(), init.is_some(), "{key}");
                let latents = denoise(&resident, reference.as_ref());
                latents.eval().unwrap();
                assert_latent_matches_golden(
                    &format!("{key} Resident latents"),
                    &latents,
                    &format!("{key}_latents"),
                    DENOISE_GOLDEN_TOLERANCE,
                );
                let image_out = resident
                    .decode_view()
                    .decode_one(
                        &latents,
                        &cancel,
                        resolve_decode_tiling(None, false).as_ref(),
                    )
                    .unwrap();
                assert_image_matches_golden(&format!("{key} Resident"), &image_out, &key);

                // Sequential: txt2img through the encoder-free bundle; img2img's reference
                // encoded first by a standalone encoder; the DiT shed before the decode.
                let staged = staged_bundle();
                let reference = match init {
                    Some(_) => prepare_reference_latent(
                        Some(&encoder()),
                        &dcfg,
                        sprint,
                        &req,
                        &cancel,
                        encode_tile,
                    )
                    .unwrap(),
                    None => staged
                        .prepare_reference_with_tiling(&req, &cancel, encode_tile)
                        .unwrap(),
                };
                assert_eq!(reference.is_some(), init.is_some(), "{key}");
                let latents = denoise(&staged, reference.as_ref());
                latents.eval().unwrap();
                assert_latent_matches_golden(
                    &format!("{key} Sequential latents"),
                    &latents,
                    &format!("{key}_latents"),
                    DENOISE_GOLDEN_TOLERANCE,
                );
                let light = staged.shed_dit();
                let image_out = SanaHeavy::light_view(&light)
                    .decode_one(
                        &latents,
                        &cancel,
                        resolve_decode_tiling(None, true).as_ref(),
                    )
                    .unwrap();
                assert_image_matches_golden(&format!("{key} Sequential"), &image_out, &key);
            }
        }
        // Control: the comparison discriminates — a different seed misses the golden.
        let cfg = fx::trunk_config(false);
        let trunk_w = Weights::from_map(fx::trunk_weights(&cfg));
        let heavy = SanaHeavy::new_text_to_image(
            SanaTransformer::from_weights(&trunk_w, cfg.clone()).unwrap(),
            DcAeDecoder::from_weights(&vae, dcfg.clone()).unwrap(),
            dcfg.clone(),
        );
        let other = heavy
            .render_one(
                &fx::conditioning(&cfg, false),
                &SanaGenerateRequest {
                    height: fx::HEIGHT,
                    width: fx::WIDTH,
                    seed: Some(fx::SEED + 1),
                    ..SanaGenerateRequest::new("golden")
                },
                fx::GUIDANCE,
                &cancel,
                &mut |_| {},
            )
            .unwrap();
        let golden = base_golden("base_txt2img");
        let off = other
            .pixels
            .iter()
            .zip(golden.as_slice::<u8>())
            .filter(|(g, w)| g.abs_diff(**w) > 1)
            .count();
        assert!(
            off * 10 > other.pixels.len(),
            "the golden must discriminate: only {off} pixels moved under a different seed"
        );

        eprintln!("\nMODEL_INFERENCE_BODY_COMPLETED pipeline::quantum_tests::default_paths_match_the_base_rev_goldens");
    }

    /// The opt-in Mac bounded-VAE rung (`tile_vae_decode`, no iOS scope) tiles the img2img
    /// reference encode at [`DECODE_TILE_EDGE`]; the result stays within the tiled-encode tolerance
    /// ([`assert_latent_matches_golden`]) of the base rev's (`91ffb4a81`) whole-image
    /// `encode_init_latents`, as does the unchanged untiled default. The 448x384 fixture image
    /// genuinely tiles at that edge (more than one tile's input quantum is checked).
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn mac_bounded_rung_encode_matches_the_base_rev_whole_image_encode() {
        const CHILD: &str = "SANA_BOUNDED_ENCODE_GOLDEN_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--include-ignored", "--exact",
                    "pipeline::quantum_tests::mac_bounded_rung_encode_matches_the_base_rev_whole_image_encode",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        assert!(crate::test_metal_guard::forbid_metal());
        use crate::golden_fixture as fx;
        let dcfg = fx::dcae_config();
        let encoder =
            DcAeEncoder::from_weights(&Weights::from_map(fx::dcae_weights(&dcfg)), dcfg.clone())
                .unwrap();
        let image = fx::image(fx::ENCODE_WIDTH, fx::ENCODE_HEIGHT);
        let cancel = CancelFlag::new();
        let req = SanaGenerateRequest {
            height: fx::ENCODE_HEIGHT,
            width: fx::ENCODE_WIDTH,
            steps: Some(4),
            init_image: Some(&image),
            strength: Some(0.6),
            ..SanaGenerateRequest::new("golden")
        };
        let bounded = Some(GenerationMemory {
            tile_vae_decode: true,
            ..Default::default()
        });
        let tile = resolved_encode_tile(bounded);
        assert_eq!(tile, Some(DECODE_TILE_EDGE));
        let tiled = prepare_reference_latent(Some(&encoder), &dcfg, false, &req, &cancel, tile)
            .unwrap()
            .unwrap();
        tiled.eval().unwrap();
        assert_latent_matches_golden(
            "Mac bounded-rung encode",
            &tiled,
            "encode_whole",
            ENCODE_GOLDEN_TOLERANCE,
        );
        let untiled = prepare_reference_latent(
            Some(&encoder),
            &dcfg,
            false,
            &req,
            &cancel,
            resolved_encode_tile(None),
        )
        .unwrap()
        .unwrap();
        untiled.eval().unwrap();
        assert_latent_matches_golden(
            "Mac default untiled encode",
            &untiled,
            "encode_whole",
            ENCODE_GOLDEN_TOLERANCE,
        );

        // The same tile at this image genuinely splits: under the CPU diagnostic scope the bounded
        // encode checks more than one tile's input quantum.
        let events = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let sink = events.clone();
        with_cpu_diagnostic_headroom(1 << 30, || {
            with_cpu_diagnostic_observer(
                move |e| sink.borrow_mut().push(e.clone()),
                || {
                    encode_init_latents_with_tiling(
                        &encoder,
                        &dcfg,
                        &image,
                        fx::ENCODE_WIDTH,
                        fx::ENCODE_HEIGHT,
                        &cancel,
                        tile,
                    )
                },
            )
        })
        .unwrap();
        let inputs = events
            .borrow()
            .iter()
            .filter(|e| matches!(e, QuantumEvent::Checked { label, .. } if label == "DC-AE encoder input"))
            .count();
        assert!(
            inputs > 1,
            "the bounded encode must genuinely tile ({inputs} tiles)"
        );

        eprintln!("\nMODEL_INFERENCE_BODY_COMPLETED pipeline::quantum_tests::mac_bounded_rung_encode_matches_the_base_rev_whole_image_encode");
    }

    /// The Sequential img2img reorder changes no value: the reference encoded by a standalone
    /// encoder BEFORE the trunk exists (then denoised by a text-to-image bundle) yields the same
    /// image bytes as the historical bundle that owns the encoder and prepares the reference itself
    /// — base and Sprint, on the CPU at a tiny 6-stage DC-AE (x32) and a one-block trunk.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn sequential_reference_reorder_is_byte_identical() {
        const CHILD: &str = "SANA_SEQUENTIAL_REORDER_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--include-ignored",
                    "--exact",
                    "pipeline::quantum_tests::sequential_reference_reorder_is_byte_identical",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        assert!(crate::test_metal_guard::forbid_metal());
        use crate::config::BlockType::{EfficientVit as E, Res as R};
        let dcfg = DcAeConfig {
            in_channels: 3,
            latent_channels: LATENT_CHANNELS,
            attention_head_dim: 8,
            block_out_channels: vec![8, 8, 8, 16, 32, 32],
            layers_per_block: vec![1; 6],
            encoder_layers_per_block: vec![1; 6],
            block_types: vec![R, R, R, E, E, E],
            qkv_multiscales: vec![5],
            upsample_interpolate: true,
            norm_eps: 1e-5,
            attn_eps: 1e-15,
            scaling_factor: 0.41407,
        };
        let vae = crate::dc_ae::quantum_proofs::weights(&dcfg);
        let (w, h) = (128u32, 96u32);
        let image = Image {
            width: w,
            height: h,
            pixels: (0..w * h * 3).map(|i| (i * 53 % 241) as u8).collect(),
        };
        let cancel = CancelFlag::new();
        for sprint in [false, true] {
            let cfg = crate::transformer::quantum_proofs::cfg(4, 16, 2.5, sprint);
            let cfg = crate::config::SanaTransformerConfig {
                num_layers: 1,
                ..cfg
            };
            let mut b = crate::transformer::quantum_proofs::Builder {
                map: std::collections::HashMap::new(),
                seed: 7000,
                dtype: mlx_rs::Dtype::Float16,
            };
            b.trunk(&cfg);
            b.block("transformer_blocks.0", &cfg);
            let trunk_w = b.weights();
            let trunk = || SanaTransformer::from_weights(&trunk_w, cfg.clone()).unwrap();
            let decoder = || DcAeDecoder::from_weights(&vae, dcfg.clone()).unwrap();
            let encoder = || DcAeEncoder::from_weights(&vae, dcfg.clone()).unwrap();
            let cond = SanaConditioning {
                cond: rand(&[1, 300, cfg.caption_channels], 11),
                cond_mask: Array::ones::<f32>(&[1, 300]).unwrap(),
                uncond: (!sprint).then(|| {
                    (
                        rand(&[1, 300, cfg.caption_channels], 12),
                        Array::ones::<f32>(&[1, 300]).unwrap(),
                    )
                }),
                nag: None,
            };
            let req = SanaGenerateRequest {
                height: h,
                width: w,
                // Variant default steps (20 base / 2 Sprint): the variant flag then decides the
                // img2img start step on both routes.
                steps: None,
                seed: Some(5),
                init_image: Some(&image),
                strength: Some(0.6),
                ..SanaGenerateRequest::new("reorder")
            };
            let guidance = 4.5;
            let (historical, staged) = if sprint {
                (
                    SanaHeavy::new_sprint(trunk(), encoder(), decoder(), dcfg.clone(), 0.1),
                    SanaHeavy::new_sprint_text_to_image(trunk(), decoder(), dcfg.clone(), 0.1),
                )
            } else {
                (
                    SanaHeavy::new(trunk(), encoder(), decoder(), dcfg.clone()),
                    SanaHeavy::new_text_to_image(trunk(), decoder(), dcfg.clone()),
                )
            };
            // Historical: the bundle owns the encoder and prepares the reference itself.
            let before = historical
                .render_one(&cond, &req, guidance, &cancel, &mut |_| {})
                .unwrap();
            // Reordered: a standalone encoder prepares it first, the encoder-free bundle renders.
            let reference = {
                let encoder = encoder();
                prepare_reference_latent(Some(&encoder), &dcfg, sprint, &req, &cancel, None)
                    .unwrap()
            };
            assert!(
                reference.is_some(),
                "the fixture must run a genuine img2img start"
            );
            let latents = staged
                .denoise_one_with_prepared_reference(
                    &cond,
                    &req,
                    guidance,
                    reference.as_ref(),
                    &cancel,
                    &mut |_| {},
                    &PreviewSink::default(),
                    crate::transformer::SanaForwardPlan::RESIDENT,
                )
                .unwrap();
            let after = staged
                .decode_view()
                .decode_one(&latents, &cancel, None)
                .unwrap();
            assert_eq!((after.width, after.height), (before.width, before.height));
            assert_eq!(
                after.pixels, before.pixels,
                "sprint={sprint}: reorder changed the image"
            );
            // Control: a different reference genuinely changes the output, so equality is not
            // vacuous.
            let other = Image {
                pixels: image.pixels.iter().map(|p| 255 - p).collect(),
                ..image.clone()
            };
            let other_req = SanaGenerateRequest {
                init_image: Some(&other),
                ..req.clone()
            };
            let changed = historical
                .render_one(&cond, &other_req, guidance, &cancel, &mut |_| {})
                .unwrap();
            assert_ne!(
                changed.pixels, before.pixels,
                "sprint={sprint}: reference is inert"
            );
        }

        eprintln!("\nMODEL_INFERENCE_BODY_COMPLETED pipeline::quantum_tests::sequential_reference_reorder_is_byte_identical");
    }

    #[test]
    fn sana_scm_driver_passes_tier0_conformance() {
        use mlx_gen::driver::conformance::{verify_driver_conformance, ConformanceCase};

        let report = verify_driver_conformance(ConformanceCase {
            total_steps: 4,
            split_at: 2,
            seed: 19,
            base_geometry: (512, 512),
            alt_geometry: (1024, 1024),
            make_driver: || {
                Box::new(SanaScmDriver::new(
                    ScmScheduler::new(4),
                    0,
                    |lat_in, scm_t, step| {
                        let scale = arr1(0.15 * scm_t + 0.05 * step as f32 + 0.1);
                        Ok(multiply(lat_in, &scale)?)
                    },
                ))
            },
            make_initial: || {
                multiply(
                    Array::from_slice(&[0.3f32, -1.1, 2.0, 0.05], &[1, 1, 2, 2]),
                    arr1(crate::scm::SIGMA_DATA),
                )
                .unwrap()
            },
            latents_equal: |a, b| {
                a.eval().unwrap();
                b.eval().unwrap();
                a.as_slice::<f32>()
                    .iter()
                    .zip(b.as_slice::<f32>().iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits())
            },
        })
        .expect("SanaScmDriver must pass Tier 0 conformance");
        assert!(report.verified_inert_split);
        assert!(report.verified_carry_refusal_or_support);
        assert!(report.verified_reset_preserves_draws);
        assert!(report.verified_boundary_estimate_readonly_or_refusal);
        assert!(report.verified_renoise_and_resample_guards);
        assert!(report.verified_cancellation);
        assert_eq!(report.unsplit_evaluations, 4);
        assert_eq!(report.unsplit_draws, 3);
    }

    #[test]
    fn sana_scm_driver_preserves_terminal_post_step_hook() {
        use mlx_gen::driver::{
            DriverHistoryPolicy, DriverRunState, DriverStepInfo, FamilyDriver, SliceInput,
            SliceTransition, StepHooks,
        };
        use mlx_gen::gen_core::BoundaryState;

        let sched = ScmScheduler::new(1);
        let sd = crate::scm::SIGMA_DATA;
        let init = multiply(
            Array::from_slice(&[0.4f32, -0.2, 0.8, 0.1], &[1, 1, 2, 2]),
            arr1(sd),
        )
        .unwrap();

        let run_case = |request_boundary_estimate: bool, apply_hook: bool| -> Vec<f32> {
            let driver = SanaScmDriver::new(sched.clone(), 0, |lat_in, scm_t, _step| {
                let scale = arr1(0.25 * scm_t + 0.1);
                Ok(multiply(lat_in, &scale)?)
            });
            let mut state = DriverRunState::new();
            let cancel = CancelFlag::new();
            let mut progress = |_| {};
            let mut hooks = StepHooks::new(&mut progress);
            let mut post_step =
                |_info: &DriverStepInfo, x: Array| -> mlx_gen::gen_core::Result<Array> {
                    add(
                        &multiply(&x, arr1(0.5))
                            .map_err(|e| mlx_gen::gen_core::Error::Msg(e.to_string()))?,
                        arr1(1.25f32),
                    )
                    .map_err(|e| mlx_gen::gen_core::Error::Msg(e.to_string()))
                };
            if apply_hook {
                hooks.on_post_step = Some(&mut post_step);
            }
            let out = driver
                .run_slice(
                    SliceInput {
                        pass: 0,
                        phase: 0,
                        span: 0..1,
                        total_steps: 1,
                        state: BoundaryState::XSigma(init.clone()),
                        transition: SliceTransition::Start,
                        history: DriverHistoryPolicy::Reset,
                        geometry: None,
                        seed: 7,
                        cancel: &cancel,
                        request_boundary_estimate,
                    },
                    &mut state,
                    &mut hooks,
                )
                .unwrap();
            let BoundaryState::CleanEstimate { latent, .. } = out else {
                panic!("terminal SCM slice must return CleanEstimate");
            };
            latent.eval().unwrap();
            latent.as_slice::<f32>().to_vec()
        };

        let baseline = run_case(false, false);
        let expected: Vec<f32> = baseline
            .iter()
            .map(|&v| ((v * sd) * 0.5 + 1.25) / sd)
            .collect();
        for request_boundary_estimate in [false, true] {
            let got = run_case(request_boundary_estimate, true);
            for (a, b) in got.iter().zip(expected.iter()) {
                assert!(
                    (a - b).abs() < 1e-5,
                    "terminal SCM post-step hook discarded (boundary={request_boundary_estimate}): got {got:?} vs expected {expected:?}"
                );
            }
        }
    }
}
