//! Z-Image **Fun-ControlNet (strict pose)** provider (sc-5489, epic 5480) — the candle (Windows/CUDA)
//! sibling of `mlx-gen-z-image`'s `ZImageControlTransformer` / `ZImageTurboControl`. The LAST family of
//! the sc-5489 3-family ControlNet port (after Qwen + Kolors). Unlike those (a separate ControlNet
//! model producing per-block residuals), Z-Image is a **VACE-style dual-injection** control:
//! `alibaba-pai/Z-Image-Turbo-Fun-Controlnet-Union-2.1` ships a parallel control stack (2 refiner + 15
//! main blocks) that threads a control state seeded from the VAE-encoded pose, each block emitting an
//! `after_proj(c)` hint added (scaled) into the base DiT at fixed places — refiner `[0,1]`, main
//! `[0,2,…,28]`.
//!
//! Built on the **vendored** `crate::dit::ZImageTransformer2DModel` (NOT the stock candle-transformers
//! DiT the txt2img pipeline uses): the vendored copy exposes the embed → refiner → main phases + the
//! `pub` block forward, so the wrapper can interleave the base loops with the control stack. With no
//! control context the base forward is bit-identical to stock (the `dit.rs` parity gate); with
//! `control_scale = 0` the hints contribute zero — both reproduce plain Z-Image.
//!
//! **Two modes (sc-8680):**
//!
//! * **Turbo** (`base = false`, the original path): distilled, **no CFG** (Z-Image-Turbo) — single
//!   forward per step, no negative prompt / guidance, the control branch runs once per step (NOT twice,
//!   unlike the Qwen/Kolors true-CFG paths), over the distilled 4-step shift-3.0 schedule. **Byte-unchanged**
//!   by sc-8680 — Z-Image-Turbo is guidance-distilled, so touching it would break the distillation.
//! * **Base** (`base = true`, sc-8680): the **undistilled** `Tongyi-MAI/Z-Image` + the base
//!   `alibaba-pai/Z-Image-Fun-Controlnet-Union-2.1` overlay — the candle sibling of the MLX base control
//!   variant (`mlx-gen-z-image::model_base_control`, sc-8251). It reuses the identical control transformer
//!   but drives it with the **base** treatment (mirroring `crate::pipeline::Pipeline::render_base`):
//!   the static **shift = 6.0** scheduler (`crate::pipeline::base_scheduler_config`), a ~**50-step**
//!   default, and **real classifier-free guidance** (`v = v_uncond + guidance·(v_cond − v_uncond)`,
//!   guidance 3–5 default 4, + a negative prompt). Following the MLX base control loop
//!   (`denoise_control_cfg_with_progress`), the constant control context threads through **both** the
//!   cond and uncond forward of the CFG combine — the control residuals inject identically on each pass.
//!
//! The whole control transformer + the control context run at **bf16** (the candle Z-Image native dtype,
//! matching the validated txt2img path): candle requires explicit dtype matching, so rather than the MLX
//! fork's mixed-precision (bf16 base + f32 control branch) the candle port runs uniform bf16 — coherence
//! over fork-bit-parity (the VAE-encode runs f32, then casts the control latents to bf16). The provider is
//! a plain struct driven **directly** by the worker (a bespoke pose stream, like the Qwen/Kolors control
//! providers), NOT gen-core-registered — the registered `z_image_turbo` descriptor stays txt2img-only.

use std::path::{Path, PathBuf};

use crate::common::{
    self, AutoEncoderKL, ResizePolicy, VaeConfig, VaeEncoder, ENC_DTYPE, PATCH_SIZE, SPATIAL_SCALE,
};
use crate::dit::{ZImageTransformer2DModel, ZImageTransformerBlock};
use crate::pipeline::{Pipeline, TextEnc};
use candle_gen::block_window::BlockPlan;
use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::{self as nn, Linear, Module, VarBuilder};
use candle_gen::gen_core::attention_budget::{AttentionBudget, AttentionPlan};
use candle_gen::gen_core::runtime::CancelFlag;
use candle_gen::gen_core::sampling::TimestepConvention;
use candle_gen::gen_core::{
    AdapterSpec, GenerationMemory, Image, LoadPhase, PidWeights, PreviewSink, Progress,
    WeightsSource,
};
use candle_gen::{CandleError, Result};
use candle_gen_pid::{PidDecoder, PidEngine};
use candle_transformers::models::z_image::preprocess::prepare_inputs;
use candle_transformers::models::z_image::scheduler::{
    calculate_shift, FlowMatchEulerDiscreteScheduler, SchedulerConfig, BASE_IMAGE_SEQ_LEN,
    BASE_SHIFT, MAX_IMAGE_SEQ_LEN, MAX_SHIFT,
};
use candle_transformers::models::z_image::transformer::{
    create_coordinate_grid, patchify, unpatchify, Config as DitConfig,
};

/// The control transformer + context run bf16 (Z-Image native, candle txt2img dtype); the VAE encoder
/// runs f32 (the encode path's dtype) and its output is cast to bf16 for the control context.
const DTYPE: DType = DType::BF16;

fn control_report_descriptor(base: bool) -> candle_gen::gen_core::ModelDescriptor {
    let mut descriptor = if base {
        crate::base::descriptor()
    } else {
        crate::descriptor()
    };
    descriptor.id = control_route_id(base);
    descriptor.capabilities.pag = Some(control_pag_capability(base));
    descriptor
}

/// The registered route this control mode answers to (`z_image_control` / `z_image_turbo_control`).
fn control_route_id(base: bool) -> &'static str {
    if base {
        "z_image_control"
    } else {
        "z_image_turbo_control"
    }
}

/// The PAG capability of a control mode — the same one its base route advertises, as in MLX
/// (`model_base_control` declares `base_pag_capability`, `model_control` `turbo_pag_capability`).
pub(crate) fn control_pag_capability(base: bool) -> candle_gen::gen_core::PagCapability {
    if base {
        crate::base::base_pag_capability()
    } else {
        crate::turbo_pag_capability()
    }
}

/// Resolve a control request's PAG settings with the shared policy against the mode's capability.
/// `Ok(None)` when PAG is unset or zero-scaled (no perturbed pass ever runs). An out-of-range or
/// non-finite setting is a typed refusal before any weight is touched.
pub(crate) fn resolve_control_pag(
    base: bool,
    pag: Option<&candle_gen::gen_core::PagConfig>,
) -> Result<Option<candle_gen::gen_core::PagResolved>> {
    let route_id = control_route_id(base);
    candle_gen::gen_core::resolve_pag(Some(&control_pag_capability(base)), route_id, pag).map_err(
        |error| {
            let err = match error.kind() {
                candle_gen::gen_core::PagPolicyErrorKind::Unsupported => {
                    candle_gen::gen_core::Error::Unsupported(error.to_string())
                }
                candle_gen::gen_core::PagPolicyErrorKind::Invalid => {
                    candle_gen::gen_core::Error::Msg(format!("{route_id}: {error}"))
                }
            };
            CandleError::from(err)
        },
    )
}

/// One control-denoise velocity with optional classifier-free guidance and Perturbed-Attention
/// Guidance, in the order of the base routes' `predict_cfg_and_pag` and MLX's control loop
/// (`denoise_control_cfg_planned_with_preview_and_pag` → `finalize_cfg_and_pag`):
///
/// * `v_cond` — the conditional control forward (control hints injected);
/// * `eps` — `v_uncond + guidance·(v_cond − v_uncond)` when `uncond` is set, else `v_cond`;
/// * when PAG is active at this step, one more conditional forward with the step's main layers
///   perturbed by the shared op (the control stack and its hints stay unperturbed, exactly as MLX's
///   `forward_with_control_rungs_with_pag` keeps the ControlNet layers unperturbed), combined as
///   `eps + scale·(v_cond − v_perturbed)`.
///
/// No PAG, a zero-scaled step, or a step outside the PAG window runs no extra pass and returns
/// `eps` unchanged. All velocities are negated DiT outputs (the Z-Image sign convention).
/// `control_scale` is read once per DiT forward (see [`ControlScalarObservation`]).
#[allow(clippy::too_many_arguments)]
fn predict_control_velocity(
    transformer: &ZImageControlTransformer,
    latents: &Tensor,
    t: &Tensor,
    cond: &PreparedControlConditioning,
    uncond: Option<(&PreparedControlConditioning, f32)>,
    control_scale: &dyn Fn() -> f64,
    pag: Option<&candle_gen::gen_core::PagResolved>,
    step_idx: usize,
    total_steps: usize,
    memory: GenerationMemory,
    cancel: &CancelFlag,
) -> Result<Tensor> {
    let evaluate = |prepared: &PreparedControlConditioning, pag| -> Result<Tensor> {
        Ok(transformer
            .forward_control_prepared_with_pag(
                latents,
                t,
                prepared,
                control_scale(),
                memory,
                cancel,
                pag,
            )?
            .neg()?)
    };
    let v_cond = evaluate(cond, None)?;
    let eps = match uncond {
        Some((uncond, guidance)) => {
            let v_uncond = evaluate(uncond, None)?;
            // v = v_uncond + guidance·(v_cond − v_uncond). Combining the negated velocities is
            // linear, so it equals combining-then-negating.
            let delta = (&v_cond - &v_uncond)?;
            (v_uncond + (delta * guidance as f64)?)?
        }
        None => v_cond.clone(),
    };
    let Some(resolved) = pag else {
        return Ok(eps);
    };
    let step_scale = resolved.step_scale(step_idx, total_steps);
    if step_scale <= 0.0 {
        return Ok(eps);
    }
    let v_perturbed = evaluate(
        cond,
        Some(common::PagStepContext {
            resolved,
            step_idx,
            total_steps,
        }),
    )?;
    Ok(candle_gen::gen_core::guidance::pag_apply(
        &candle_gen::CandleLatentOps,
        &eps,
        &v_cond,
        &v_perturbed,
        step_scale,
    )?)
}

/// How a control denoise reads its two scalar controls (`control_scale` and the CFG `guidance`).
/// The resident routes record both execution policies once, before the denoise; the staged route
/// records them where the loop consumes them (the control scale once per DiT forward, the guidance
/// once per denoise). Either way the value is the request's, bit for bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ControlScalarObservation {
    /// The caller already recorded both policies.
    Observed,
    /// Record each policy where the loop consumes it.
    AtUse,
}

impl ControlScalarObservation {
    fn control_scale(self, req: &ZImageControlRequest) -> f64 {
        let scale = req.control_scale as f64;
        match self {
            Self::Observed => scale,
            Self::AtUse => candle_gen::execution::f64_policy("z-image/control_scale", scale),
        }
    }

    fn guidance(self, req: &ZImageControlRequest) -> f32 {
        let guidance = req.guidance.unwrap_or(BASE_DEFAULT_GUIDANCE);
        match self {
            Self::Observed => guidance,
            Self::AtUse => candle_gen::execution::f32_policy("z-image/control_guidance", guidance),
        }
    }
}

/// The one control denoise every route runs: resident Turbo, resident base or experimental Turbo,
/// and the staged (phase-loaded) route.
///
/// * It resolves the request's PAG itself, against the mode's capability (`base_mode`: base
///   vs Turbo control), so the loop runs exactly the request's setting; the routes validate the same
///   request up front only to refuse before any weight is touched.
/// * It picks the loop the routes always picked: the distilled Turbo Euler loop, unless the mode is
///   base, the request carries CFG guidance, or the run is a chained plan (then the CFG-capable
///   sampler loop).
/// * It returns the final latent and the PAG receipt of the schedule that ran (`None` when PAG is
///   unset or zero-scaled).
///
/// `noise` is the initial latent noise `(1, 16, H/8, W/8)`; `neg_cap` is set only when CFG is on.
#[allow(clippy::too_many_arguments)]
fn denoise_control(
    transformer: &ZImageControlTransformer,
    req: &ZImageControlRequest,
    base_mode: bool,
    noise: &Tensor,
    cap: &Tensor,
    neg_cap: Option<&Tensor>,
    control_context: &Tensor,
    scalars: ControlScalarObservation,
    run: Option<&candle_gen::gen_core::RenderRun<'_, '_>>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<(Tensor, Option<candle_gen::gen_core::PagExecutionReport>)> {
    let pag = resolve_control_pag(base_mode, req.pag.as_ref())?;
    let sampler_loop = base_mode
        || req.guidance.is_some()
        || run.is_some_and(|run| run.plan().chained_denoise_passes().is_some());
    let (latents, executed_steps) = if sampler_loop {
        denoise_control_sampler(
            transformer,
            req,
            noise,
            cap,
            neg_cap,
            control_context,
            pag.as_ref(),
            scalars,
            run,
            on_progress,
        )?
    } else {
        denoise_control_turbo(
            transformer,
            req,
            noise,
            cap,
            control_context,
            pag.as_ref(),
            scalars,
            run,
            on_progress,
        )?
    };
    let receipt = pag.map(|resolved| resolved.execution_report(executed_steps as u32));
    Ok((latents, receipt))
}

/// The distilled Turbo control denoise: the 4-step shift-3.0 flow-match Euler schedule (the txt2img
/// construction, `Some(mu)`), one conditional forward per step plus the PAG pass on active steps.
/// Returns the final latent and the number of steps it ran.
#[allow(clippy::too_many_arguments)]
fn denoise_control_turbo(
    transformer: &ZImageControlTransformer,
    req: &ZImageControlRequest,
    noise: &Tensor,
    cap: &Tensor,
    control_context: &Tensor,
    pag: Option<&candle_gen::gen_core::PagResolved>,
    scalars: ControlScalarObservation,
    run: Option<&candle_gen::gen_core::RenderRun<'_, '_>>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<(Tensor, usize)> {
    if let Some(run) = run {
        run.begin_denoise_phase(0).map_err(CandleError::from)?;
    }
    // Turbo (distilled) semantics: honor `req.steps` verbatim, only clamping the degenerate 0 up to
    // a single step. This intentionally differs from the sampler loop, where `steps == 0` means "use
    // the 50-step default": the distilled schedule expects a caller-chosen small count (about 4), so
    // an unset value here is a floor, not a request for the default.
    let steps = req.steps.max(1);
    let total = steps as u32;
    let device = noise.device();
    let lat_h = (req.height / SPATIAL_SCALE) as usize;
    let lat_w = (req.width / SPATIAL_SCALE) as usize;
    let image_seq_len = ((lat_h as u32 / PATCH_SIZE) * (lat_w as u32 / PATCH_SIZE)) as usize;
    let mu = calculate_shift(
        image_seq_len,
        BASE_IMAGE_SEQ_LEN,
        MAX_IMAGE_SEQ_LEN,
        BASE_SHIFT,
        MAX_SHIFT,
    );
    let mut scheduler = FlowMatchEulerDiscreteScheduler::new(SchedulerConfig::z_image_turbo());
    scheduler.set_timesteps(steps, Some(mu));
    // prepare_inputs pads cap_feats (+ mask) and adds the frame axis → latents (1,16,1,lat_h,lat_w).
    let prepared = prepare_inputs(noise, std::slice::from_ref(cap), device)?;
    let mut latents = prepared.latents;
    let dit_prepared = transformer.prepare_control_conditioning(
        &latents,
        &prepared.cap_feats,
        &prepared.cap_mask,
        control_context,
        req.memory,
        &req.cancel,
    )?;
    let control_scale = || scalars.control_scale(req);
    // Per-step latent preview (epic 16948, sc-16957). A bespoke loop, so it numbers its own frames
    // against the shared step-keyed counter — over the same `steps` it reports as `Progress::Step
    // { total }`, so the preview and the progress bar cannot disagree. Emitted at the TOP of the
    // iteration, on the latent ENTERING step `step_i`, which is exactly where the shared drivers
    // emit (`candle-gen/src/sampler.rs`). The 33-channel control context is a capture of the
    // prepared conditioning, never part of `latents`.
    let preview_counter = crate::preview::bespoke_counter(steps);
    candle_gen::execution::schedule_f64("z-image-turbo-euler", &scheduler.sigmas, "flow-velocity");
    candle_gen::execution::runtime(latents.device(), latents.dtype());
    for step_i in 0..steps {
        candle_gen::check_cancel(&req.cancel)?;
        candle_gen::preview::emit_preview_at(&req.preview, &preview_counter, step_i, || {
            crate::preview::project_frame_latents(&latents)
        });
        let t = Tensor::from_vec(
            vec![scheduler.current_timestep_normalized() as f32],
            (1,),
            device,
        )?;
        // Dual-injection control forward (+ PAG); the velocity is negated (Z-Image sign convention).
        let velocity = predict_control_velocity(
            transformer,
            &latents,
            &t,
            &dit_prepared,
            None,
            &control_scale,
            pag,
            step_i,
            steps,
            req.memory,
            &req.cancel,
        )?;
        latents = scheduler.step(&velocity, &latents)?;
        on_progress(Progress::Step {
            current: step_i as u32 + 1,
            total,
        });
    }
    if let Some(run) = run {
        run.end_denoise_phase(0).map_err(CandleError::from)?;
    }
    Ok((latents, steps))
}

/// The CFG-capable control denoise (sc-8680): the base shift-6.0 schedule (default 50 steps)
/// through the shared flow sampler, `v = v_uncond + guidance·(v_cond − v_uncond)` when `neg_cap`
/// is set, then PAG on active steps. Multi-stage solvers share one outer step's PAG scale across
/// their evaluations. Returns the final latent and the steps of the schedule.
#[allow(clippy::too_many_arguments)]
fn denoise_control_sampler(
    transformer: &ZImageControlTransformer,
    req: &ZImageControlRequest,
    noise: &Tensor,
    cap: &Tensor,
    neg_cap: Option<&Tensor>,
    control_context: &Tensor,
    pag: Option<&candle_gen::gen_core::PagResolved>,
    scalars: ControlScalarObservation,
    run: Option<&candle_gen::gen_core::RenderRun<'_, '_>>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<(Tensor, usize)> {
    // Base (undistilled) semantics: `steps == 0` means "unset" → the 50-step default (the Turbo
    // loop instead clamps 0 up to 1).
    let steps = if req.steps == 0 {
        BASE_DEFAULT_STEPS
    } else {
        req.steps
    };
    let device = noise.device();
    // Static shift=6.0 schedule (the base model's scheduler_config.json). Unlike the Turbo loop's
    // `Some(mu)` no-op, `None` fires the static-shift branch; `run_flow_sampler`'s `OneMinusSigma`
    // reads t = 1−σ from these σ directly, so there is no timesteps desync to guard against.
    let mut scheduler =
        FlowMatchEulerDiscreteScheduler::new(crate::pipeline::base_scheduler_config());
    scheduler.set_timesteps(steps, None);
    let sigmas: Vec<f32> = scheduler.sigmas.iter().map(|&sigma| sigma as f32).collect();
    let sigmas = candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        6.0f32.ln(),
        steps,
        &sigmas,
    )
    .map_err(|error| CandleError::Msg(error.to_string()))?;
    // prepare_inputs pads cap_feats (+ mask) and adds the frame axis for the cond and (when CFG is
    // on) the uncond branch.
    let prepared = prepare_inputs(noise, std::slice::from_ref(cap), device)?;
    let uncond = match neg_cap {
        Some(negative) => {
            let prepared = prepare_inputs(noise, std::slice::from_ref(negative), device)?;
            Some((prepared.cap_feats, prepared.cap_mask))
        }
        None => None,
    };
    let dit_prepared = transformer.prepare_control_conditioning(
        &prepared.latents,
        &prepared.cap_feats,
        &prepared.cap_mask,
        control_context,
        req.memory,
        &req.cancel,
    )?;
    let uncond_prepared = match uncond.as_ref() {
        Some((features, mask)) => Some(transformer.prepare_control_conditioning(
            &prepared.latents,
            features,
            mask,
            control_context,
            req.memory,
            &req.cancel,
        )?),
        None => None,
    };
    // Real CFG: default 4.0 (the base card); the caller passes no `neg_cap` when it is 1.0.
    let guidance = scalars.guidance(req);
    let control_scale = || scalars.control_scale(req);
    // Per-step latent preview (epic 16948, sc-16957). The CFG blend and the constant control
    // context both live inside the predict closure below, so the hook only ever sees the single
    // conditional target trajectory.
    let preview = crate::preview::hook(&req.preview);
    let spans = run.map_or_else(
        || std::iter::once(0..sigmas.len().saturating_sub(1)).collect(),
        |run| run.plan().denoise_spans(),
    );
    let total_steps = sigmas.len().saturating_sub(1);
    let canonical_solver =
        candle_gen::gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());
    let mut eval_idx = 0usize;
    let latents = candle_gen::run_flow_sampler_spans(
        req.sampler.as_deref(),
        TimestepConvention::OneMinusSigma,
        &sigmas,
        &spans,
        run,
        false,
        prepared.latents,
        req.seed,
        &req.cancel,
        on_progress,
        Some(&preview),
        |latents, timestep| {
            let t = Tensor::from_vec(vec![timestep], (1,), device)?;
            // Multi-stage solvers evaluate an outer step more than once; every evaluation of step
            // `i` shares step `i`'s PAG scale and layers (the base routes' indexing).
            let step_idx = candle_gen::gen_core::sampling::step_index_for_eval(
                canonical_solver,
                eval_idx,
                total_steps,
            );
            eval_idx += 1;
            // The uncond branch threads the SAME constant control context + scale (residuals
            // inject identically on both passes — the MLX base control loop's behaviour).
            let uncond = match (uncond.as_ref(), uncond_prepared.as_ref()) {
                (Some(_), Some(uncond_prepared)) => Some((uncond_prepared, guidance)),
                (None, None) => None,
                _ => {
                    return Err(CandleError::Msg(
                        "z-image control: CFG conditioning preparation mismatch".into(),
                    ))
                }
            };
            predict_control_velocity(
                transformer,
                latents,
                &t,
                &dit_prepared,
                uncond,
                &control_scale,
                pag,
                step_idx,
                total_steps,
                req.memory,
                &req.cancel,
            )
        },
    )?;
    Ok((latents, total_steps))
}

/// The control route's report: its images and the PAG receipt of the denoise that produced them.
pub(crate) fn control_generation_report(
    images: Vec<Image>,
    pag: Option<candle_gen::gen_core::PagExecutionReport>,
) -> candle_gen::gen_core::GenerationReport {
    candle_gen::gen_core::GenerationReport {
        pag,
        ..candle_gen::gen_core::GenerationReport::from_output(
            candle_gen::gen_core::GenerationOutput::Images(images),
        )
    }
}

/// Channel count of the VAE-encoded control context: 16 control latent + 1 zero mask + 16 zero inpaint
/// (the Fun-Controlnet-Union `control_all_x_embedder`'s 33ch input). Pure-pose control zeroes the mask +
/// inpaint groups.
const CONTROL_IN_DIM: usize = 33;
/// Base `layers` indices the 15 control layers inject into (the fork's `CONTROL_LAYERS_PLACES`).
const CONTROL_LAYERS_PLACES: [usize; 15] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28];
/// Base `noise_refiner` indices the 2 control refiner blocks inject into.
const CONTROL_REFINER_PLACES: [usize; 2] = [0, 1];

/// Z-Image-Turbo is guidance-distilled to a fixed 4-step schedule (the txt2img default).
const DEFAULT_STEPS: usize = 4;
/// **Base** (non-Turbo) control default steps — the undistilled foundation model wants ~50 (sc-8680).
/// Mirrors [`crate::pipeline::BASE_DEFAULT_STEPS`] and `mlx-gen-z-image::model_base::DEFAULT_STEPS`
/// (sc-8251). Used when a base-mode request omits `steps`.
const BASE_DEFAULT_STEPS: usize = 50;
/// **Base** default classifier-free guidance scale — the card recommends 3.0–5.0; 4.0 matches the
/// reference `ZImagePipeline` example and `mlx-gen-z-image::model_base::DEFAULT_GUIDANCE` (sc-8251).
/// Used when a base-mode request omits `guidance`; ignored in Turbo mode (guidance-distilled).
const BASE_DEFAULT_GUIDANCE: f32 = 4.0;

/// Default ControlNet conditioning scale (the strict-pose tier — parity with the Qwen/Kolors slices).
pub const DEFAULT_CONTROL_SCALE: f32 = 1.0;

/// `x + hint·scale` (same dtype — the whole control branch runs bf16, see the module header).
fn add_hint(x: &Tensor, hint: &Tensor, scale: f64) -> Result<Tensor> {
    Ok((x + (hint * scale)?)?)
}

/// The control-stack hint index for base block `i`, or `None` when no control block injects there.
fn hint_index(places: &[usize], i: usize) -> Option<usize> {
    places.iter().position(|&p| p == i)
}

/// A VACE control block: a base [`ZImageTransformerBlock`] (its `forward` runs on the threaded control
/// state) + `after_proj` (every block, the per-block hint) + `before_proj` (block 0 only, the seed
/// projection `before_proj(c) + x_base`).
struct ZImageControlBlock {
    base: ZImageTransformerBlock,
    before_proj: Option<Linear>,
    after_proj: Linear,
}

impl ZImageControlBlock {
    /// Load a control block from the Fun-Controlnet-Union checkpoint under `prefix` (e.g.
    /// `"control_layers.0"`). The base-block keys (`attention.*`, `feed_forward.*`, the four norms,
    /// `adaLN_modulation.0`) map 1:1 onto [`ZImageTransformerBlock::new`] (modulation on); `after_proj`
    /// is on every block, `before_proj` only on block 0.
    fn from_weights(
        cfg: &DitConfig,
        vb: VarBuilder,
        dim: usize,
        has_before_proj: bool,
    ) -> Result<Self> {
        let base = ZImageTransformerBlock::new(cfg, true, vb.clone())?;
        let after_proj = nn::linear(dim, dim, vb.pp("after_proj"))?;
        let before_proj = if has_before_proj {
            Some(nn::linear(dim, dim, vb.pp("before_proj"))?)
        } else {
            None
        };
        Ok(Self {
            base,
            before_proj,
            after_proj,
        })
    }
}

/// Paths to the Z-Image control checkpoints.
pub struct ZImageControlPaths {
    /// The base snapshot dir (`tokenizer/`, `text_encoder/`, `transformer/`, `vae/`) — a
    /// `Tongyi-MAI/Z-Image-Turbo` (Turbo mode) or `Tongyi-MAI/Z-Image` (base mode) tree.
    pub snapshot: PathBuf,
    /// Explicit text-encoder substitution selected for this route. `None` preserves the bundled
    /// `<snapshot>/text_encoder` source byte-for-byte. Any override is exhaustively validated and
    /// pinned before either resident or staged component loading begins.
    pub text_encoder: Option<WeightsSource>,
    /// The Fun-Controlnet-Union checkpoint — a single `.safetensors` file or a dir containing it
    /// (`Z-Image-Turbo-Fun-Controlnet-Union-2.1` for Turbo, `Z-Image-Fun-Controlnet-Union-2.1` for base).
    pub control: PathBuf,
    /// User-selected LoRA/LoKr stack applied to the base Z-Image transformer before the VACE
    /// control branch is composed. The control checkpoint itself is never an adapter target.
    pub adapters: Vec<AdapterSpec>,
    /// Select the **base** (undistilled, full-CFG) treatment (sc-8680): shift-6.0 scheduler,
    /// ~50-step default, and real classifier-free guidance in the control denoise (the candle sibling of
    /// `mlx-gen-z-image::model_base_control`). `false` = the original distilled Turbo path (no CFG,
    /// 4-step shift-3.0), byte-unchanged. The control transformer architecture is identical either way.
    pub base: bool,
}

/// One Z-Image Fun-ControlNet generation request.
///
/// `guidance` + `negative_prompt` are consumed **only in base mode** (sc-8680): the undistilled base
/// runs real classifier-free guidance. In Turbo mode they are ignored (Z-Image-Turbo is
/// guidance-distilled — single cond forward, no negative prompt).
#[derive(Clone)]
pub struct ZImageControlRequest {
    pub prompt: String,
    pub width: u32,
    pub height: u32,
    pub steps: usize,
    /// ControlNet conditioning scale on the pose hints.
    pub control_scale: f32,
    /// **Base mode only** (sc-8680): the classifier-free guidance scale. `None` → the base default
    /// (4.0); `Some(1.0)` collapses CFG to a single cond forward (Turbo-equivalent cost). Ignored in
    /// Turbo mode.
    pub guidance: Option<f32>,
    pub scheduler_shift: Option<f32>,
    pub sampler: Option<String>,
    pub scheduler: Option<String>,
    /// **Base mode only** (sc-8680): the negative-prompt text for the uncond CFG branch. `None`/empty →
    /// the unconditional embedding (empty string, still wrapped by the Qwen chat template). Ignored in
    /// Turbo mode.
    pub negative_prompt: Option<String>,
    pub seed: u64,
    /// Opt into the PiD super-resolving decoder (epic 7840, sc-8044): when `true` **and** the model was
    /// loaded with [`with_pid`](ZImageControl::with_pid), the final latent is decoded by the `zimage-turbo`
    /// PiD student (the FLUX.1 latent space; 4× SR → 2K/4K) instead of the native Z-Image VAE. `false`
    /// (default) keeps the VAE decode.
    pub use_pid: bool,
    /// Request-scoped lifecycle controls selected from exact calibration evidence. The default keeps
    /// the historical resident, unbounded path byte-for-byte unchanged.
    pub memory: GenerationMemory,
    pub cancel: CancelFlag,
    /// Per-step latent-preview sink (epic 16948, sc-16957) — the bespoke-request twin of
    /// [`gen_core::GenerationRequest::preview`](candle_gen::gen_core::GenerationRequest::preview),
    /// which this provider cannot use because the worker drives it by name rather than through the
    /// registry. [`PreviewSink::default`] is inert and byte-identical to a render with no preview at
    /// all.
    ///
    /// Both control modes emit: the base lane hands this to
    /// [`run_flow_sampler`](candle_gen::run_flow_sampler) as a hook, the distilled Turbo lane's own
    /// Euler loop emits against it directly.
    pub preview: PreviewSink,
    /// Optional Perturbed-Attention Guidance, resolved against the mode's capability (the base
    /// route's for base control, Turbo's for Turbo control — the MLX control routes' contracts).
    /// It perturbs the base DiT's main layers on one extra conditional forward per active step;
    /// the control stack and its hints stay unperturbed. `None` (or a zero scale) runs no extra pass.
    pub pag: Option<candle_gen::gen_core::PagConfig>,
}

impl Default for ZImageControlRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            width: 1024,
            height: 1024,
            steps: DEFAULT_STEPS,
            control_scale: DEFAULT_CONTROL_SCALE,
            guidance: None,
            scheduler_shift: None,
            sampler: None,
            scheduler: None,
            negative_prompt: None,
            seed: 0,
            use_pid: false,
            memory: GenerationMemory::default(),
            cancel: CancelFlag::default(),
            preview: PreviewSink::default(),
            pag: None,
        }
    }
}

/// The VACE control transformer: the vendored base DiT + the Fun-Controlnet-Union control stack
/// (`control_all_x_embedder` + 15 `control_layers` + 2 `control_noise_refiner`).
struct ZImageControlTransformer {
    base: ZImageTransformer2DModel,
    control_x_embedder: Linear,
    control_layers: ControlLayers,
    control_noise_refiner: Vec<ZImageControlBlock>,
    #[cfg(test)]
    prepare_calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// Opt-in record of every control forward (`None` = off, so real-weight tests pay nothing).
    #[cfg(test)]
    forward_probe: std::sync::Arc<std::sync::Mutex<Option<Vec<ControlForwardRecord>>>>,
}

/// One control DiT forward as the test probe saw it.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ControlForwardRecord {
    /// `(step_idx, total_steps, perturbed leading-span length)` exactly as handed to the main
    /// layers, when the forward carried a PAG step context.
    pag: Option<(usize, usize, usize)>,
    /// Digest of the exact bits of every control-refiner and control-layer hint the forward
    /// injected (equal digests: the control stack computed the same hints).
    hints: u64,
}

struct PreparedControlConditioning {
    geometry: (usize, usize, usize, usize, usize),
    dtype: DType,
    device: candle_gen::candle_core::DeviceLocation,
    orig_size: (usize, usize, usize),
    img_seq_len: usize,
    x_cos: Tensor,
    x_sin: Tensor,
    /// `None`: the image stream is all-valid by construction.
    x_attn_mask: Option<Tensor>,
    control: Tensor,
    cap: Tensor,
    unified_cos: Tensor,
    unified_sin: Tensor,
    /// `None` when the caption padding was trimmed exactly ([`crate::dit::caption_padding_trim`]).
    unified_attn_mask: Option<Tensor>,
}

enum ControlLayers {
    Resident(Vec<ZImageControlBlock>),
    Streamed(VarBuilder<'static>),
}

impl ZImageControlTransformer {
    /// Build from an already-loaded base transformer + the Fun-Controlnet-Union checkpoint VarBuilder.
    fn from_weights(
        base: ZImageTransformer2DModel,
        cfg: &DitConfig,
        vb: VarBuilder<'static>,
        stream_layers: bool,
    ) -> Result<Self> {
        let dim = cfg.dim;
        let key = format!("{}-{}", cfg.all_patch_size[0], cfg.all_f_patch_size[0]);
        let control_in = cfg.all_f_patch_size[0]
            * cfg.all_patch_size[0]
            * cfg.all_patch_size[0]
            * CONTROL_IN_DIM;
        let control_x_embedder =
            nn::linear(control_in, dim, vb.pp("control_all_x_embedder").pp(key))?;

        let control_layers = if stream_layers {
            ControlLayers::Streamed(vb.clone())
        } else {
            ControlLayers::Resident(
                (0..CONTROL_LAYERS_PLACES.len())
                    .map(|i| {
                        ZImageControlBlock::from_weights(
                            cfg,
                            vb.pp("control_layers").pp(i),
                            dim,
                            i == 0,
                        )
                    })
                    .collect::<Result<Vec<_>>>()?,
            )
        };
        let control_noise_refiner = (0..CONTROL_REFINER_PLACES.len())
            .map(|i| {
                ZImageControlBlock::from_weights(
                    cfg,
                    vb.pp("control_noise_refiner").pp(i),
                    dim,
                    i == 0,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            base,
            control_x_embedder,
            control_layers,
            control_noise_refiner,
            #[cfg(test)]
            prepare_calls: Default::default(),
            #[cfg(test)]
            forward_probe: Default::default(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn run_control_main(
        &self,
        c: Tensor,
        x_base: &Tensor,
        attn_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        adaln: &Tensor,
        attention_plan: AttentionPlan<'_>,
        transformer_window: usize,
        cancel: &CancelFlag,
    ) -> Result<(Vec<Tensor>, Tensor)> {
        match &self.control_layers {
            ControlLayers::Resident(blocks) => self.run_control_blocks(
                blocks,
                c,
                x_base,
                attn_mask,
                cos,
                sin,
                adaln,
                attention_plan,
            ),
            ControlLayers::Streamed(weights) => {
                let plan = BlockPlan::new(CONTROL_LAYERS_PLACES.len(), transformer_window)?;
                let device = c.device().clone();
                let (state, hints) = candle_gen::block_window::run_windowed(
                    &device,
                    &plan,
                    cancel,
                    (c, Vec::with_capacity(CONTROL_LAYERS_PLACES.len())),
                    || Ok(weights.clone()),
                    |(mut state, mut hints), view, range| {
                        let blocks = range
                            .map(|index| {
                                ZImageControlBlock::from_weights(
                                    self.base.control_config(),
                                    view.pp("control_layers").pp(index),
                                    self.base.control_config().dim,
                                    index == 0,
                                )
                            })
                            .collect::<Result<Vec<_>>>()?;
                        for (index, block) in blocks.iter().enumerate() {
                            candle_gen::check_cancel(cancel)?;
                            if hints.is_empty() && index == 0 {
                                let before = block.before_proj.as_ref().ok_or_else(|| {
                                    CandleError::Msg(
                                        "z-image streamed control block 0 is missing before_proj"
                                            .into(),
                                    )
                                })?;
                                state = (before.forward(&state)? + x_base)?;
                            }
                            state = block.base.forward_with_attention_plan(
                                &state,
                                attn_mask,
                                cos,
                                sin,
                                Some(adaln),
                                attention_plan,
                            )?;
                            hints.push(block.after_proj.forward(&state)?);
                        }
                        Ok((state, hints))
                    },
                )?;
                Ok((hints, state))
            }
        }
    }

    /// Run a parallel control stack, returning `(per-block hints, threaded control state)`. Block 0
    /// seeds the branch via `before_proj(c) + x_base`; each block runs the base-block forward on the
    /// threaded state `c` and emits `after_proj(c)` as its hint.
    #[allow(clippy::too_many_arguments)]
    fn run_control_blocks(
        &self,
        blocks: &[ZImageControlBlock],
        c: Tensor,
        x_base: &Tensor,
        attn_mask: Option<&Tensor>,
        cos: &Tensor,
        sin: &Tensor,
        adaln: &Tensor,
        attention_plan: AttentionPlan<'_>,
    ) -> Result<(Vec<Tensor>, Tensor)> {
        let mut c = c;
        let mut hints = Vec::with_capacity(blocks.len());
        for (i, block) in blocks.iter().enumerate() {
            if i == 0 {
                let bp = block.before_proj.as_ref().ok_or_else(|| {
                    CandleError::Msg("z-image control block 0 is missing before_proj".into())
                })?;
                c = (bp.forward(&c)? + x_base)?;
            }
            c = block.base.forward_with_attention_plan(
                &c,
                attn_mask,
                cos,
                sin,
                Some(adaln),
                attention_plan,
            )?;
            hints.push(block.after_proj.forward(&c)?);
        }
        Ok((hints, c))
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_control_conditioning(
        &self,
        x: &Tensor,
        cap_feats: &Tensor,
        cap_mask: &Tensor,
        control_context: &Tensor,
        memory: GenerationMemory,
        cancel: &CancelFlag,
    ) -> Result<PreparedControlConditioning> {
        #[cfg(test)]
        self.prepare_calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        candle_gen::check_cancel(cancel)?;
        let cfg = self.base.control_config();
        let device = x.device();
        let (b, c, f, h, w) = x.dims5()?;
        let patch_size = cfg.all_patch_size[0];
        let f_patch_size = cfg.all_f_patch_size[0];
        let attention_budget = if memory.chunk_attention {
            crate::memory_strategy::ATTENTION_CHUNK_SIZE as u64
        } else {
            u64::MAX
        };
        let attention_plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(
            attention_budget,
            false,
        ))
        .with_cancel(cancel);
        let (_x_patches, orig_size) = patchify(x, patch_size, f_patch_size)?;
        let img_seq_len = (f / f_patch_size) * (h / patch_size) * (w / patch_size);
        let text_len = cap_feats.dim(1)?;
        let x_pos_ids = create_coordinate_grid(
            (f / f_patch_size, h / patch_size, w / patch_size),
            (text_len + 1, 0, 0),
            device,
        )?;
        let (x_cos, x_sin) = self.base.control_rope(&x_pos_ids)?;
        let x_attn_mask = Tensor::ones((b, img_seq_len), DType::U8, device)?;
        let (c_patches, _) = patchify(control_context, patch_size, f_patch_size)?;
        let control = __model_proof_output!(c_patches.apply(&self.control_x_embedder))?;
        let mut cap_attn_mask = cap_mask.to_dtype(DType::U8)?;
        // The base DiT's exact caption-padding trim (SW-6130): positions above use the padded
        // length; a trimmed caption keeps its leading grid rows and needs no attention mask.
        let trim = crate::dit::caption_padding_trim(&cap_attn_mask.to_vec2::<u8>()?);
        let mut cap_pos_ids = create_coordinate_grid((text_len, 1, 1), (1, 0, 0), device)?;
        let cap_feats = match trim {
            Some(valid) => {
                cap_pos_ids = cap_pos_ids.narrow(0, 0, valid)?;
                cap_attn_mask = cap_attn_mask.narrow(1, 0, valid)?;
                cap_feats.narrow(1, 0, valid)?
            }
            None => cap_feats.clone(),
        };
        let mut cap = self.base.embed_caption(&cap_feats)?;
        let (cap_cos, cap_sin) = self.base.control_rope(&cap_pos_ids)?;
        cap = self.base.refine_caption(
            cap,
            trim.is_none().then_some(&cap_attn_mask),
            &cap_cos,
            &cap_sin,
            attention_plan,
        )?;
        let unified_pos_ids = Tensor::cat(&[&x_pos_ids, &cap_pos_ids], 0)?;
        let (unified_cos, unified_sin) = self.base.control_rope(&unified_pos_ids)?;
        let unified_attn_mask = trim
            .is_none()
            .then(|| Tensor::cat(&[&x_attn_mask, &cap_attn_mask], 1))
            .transpose()?;
        let x_attn_mask: Option<Tensor> = None;
        Ok(PreparedControlConditioning {
            geometry: (b, c, f, h, w),
            dtype: x.dtype(),
            device: device.location(),
            orig_size,
            img_seq_len,
            x_cos,
            x_sin,
            x_attn_mask,
            control,
            cap,
            unified_cos,
            unified_sin,
            unified_attn_mask,
        })
    }

    /// The unperturbed control forward (no PAG step context).
    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    fn forward_control_prepared(
        &self,
        x: &Tensor,
        t: &Tensor,
        prepared: &PreparedControlConditioning,
        scale: f64,
        memory: GenerationMemory,
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        self.forward_control_prepared_with_pag(x, t, prepared, scale, memory, cancel, None)
    }

    /// Dual-injection control forward — re-walks the base DiT's embed → refiner → main phases (the
    /// vendored [`ZImageTransformer2DModel`] internals) while interleaving the parallel control stack
    /// and adding its scaled hints. Returns the **raw** velocity `(B, C, F, H, W)` (the caller negates,
    /// the Z-Image sign convention). `prepared` carries the `(B, 33, F, H/8, W/8)` VAE-encoded control
    /// already embedded; `scale`: `control_scale`.
    ///
    /// `pag`: an optional PAG step context. PAG reaches only the base DiT's main layers (through the
    /// shared op, the image rows as the leading span); the control refiner, the 15 control layers
    /// and the hints they inject are computed exactly as on the unperturbed pass — MLX's
    /// `forward_with_control_rungs_with_pag`.
    #[allow(clippy::too_many_arguments)]
    fn forward_control_prepared_with_pag(
        &self,
        x: &Tensor,
        t: &Tensor,
        prepared: &PreparedControlConditioning,
        scale: f64,
        memory: GenerationMemory,
        cancel: &CancelFlag,
        pag: Option<common::PagStepContext<'_>>,
    ) -> Result<Tensor> {
        let base = &self.base;
        let cfg = base.control_config();
        let geometry = x.dims5()?;
        if geometry != prepared.geometry
            || x.dtype() != prepared.dtype
            || x.device().location() != prepared.device
        {
            return Err(CandleError::Msg(
                "z-image control: prepared conditioning geometry, dtype, or device does not match latent"
                    .into(),
            ));
        }
        let patch_size = cfg.all_patch_size[0];
        let f_patch_size = cfg.all_f_patch_size[0];
        let attention_budget = if memory.chunk_attention {
            crate::memory_strategy::ATTENTION_CHUNK_SIZE as u64
        } else {
            u64::MAX
        };
        let attention_plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(
            attention_budget,
            false,
        ))
        .with_cancel(cancel);
        let transformer_window = memory
            .transformer_window_size
            .map(|value| value as usize)
            .unwrap_or(crate::memory_strategy::DEFAULT_TRANSFORMER_WINDOW);

        // 1. Timestep embedding.
        let t_scaled = (t * cfg.t_scale)?;
        let adaln = base.control_timestep_embedding(&t_scaled)?;

        // 2. Patchify + embed the image latent.
        let (x_patches, _) = patchify(x, patch_size, f_patch_size)?;
        let mut x_emb = base.control_embed_image(&x_patches)?;

        // 5. Control refiner: seed + thread through the 2 control refiner blocks (image-length stage).
        let (refiner_hints, threaded) = self.run_control_blocks(
            &self.control_noise_refiner,
            prepared.control.clone(),
            &x_emb,
            prepared.x_attn_mask.as_ref(),
            &prepared.x_cos,
            &prepared.x_sin,
            &adaln,
            attention_plan,
        )?;

        // 6. Base noise refiner, injecting the control refiner hints.
        x_emb = base.refine_image(
            x_emb,
            prepared.x_attn_mask.as_ref(),
            &prepared.x_cos,
            &prepared.x_sin,
            &adaln,
            attention_plan,
            |i, hidden| match hint_index(&CONTROL_REFINER_PLACES, i) {
                Some(n) => add_hint(&hidden, &refiner_hints[n], scale),
                None => Ok(hidden),
            },
        )?;

        // 8. Unify [image, caption].
        let mut unified = Tensor::cat(&[&x_emb, &prepared.cap], 1)?;

        // 9. Main control pass: thread the (refined) control state + caption through the 15 control
        // layers → the per-block hints for the unified main loop.
        let control_unified = Tensor::cat(&[&threaded, &prepared.cap], 1)?;
        let (main_hints, _) = self.run_control_main(
            control_unified,
            &unified,
            prepared.unified_attn_mask.as_ref(),
            &prepared.unified_cos,
            &prepared.unified_sin,
            &adaln,
            attention_plan,
            transformer_window,
            cancel,
        )?;

        // 10. Base main layers, injecting the control hints at CONTROL_LAYERS_PLACES. PAG perturbs
        // the image rows: the leading `img_seq_len` tokens of the `[image, caption]` sequence.
        let pag = pag.map(|ctx| (ctx, prepared.img_seq_len));
        #[cfg(test)]
        self.record_forward(&refiner_hints, &main_hints, pag)?;
        unified = base.control_run_layers(
            unified,
            prepared.unified_attn_mask.as_ref(),
            &prepared.unified_cos,
            &prepared.unified_sin,
            &adaln,
            attention_plan,
            transformer_window,
            pag,
            |i, hidden| match hint_index(&CONTROL_LAYERS_PLACES, i) {
                Some(n) => add_hint(&hidden, &main_hints[n], scale),
                None => Ok(hidden),
            },
        )?;

        // 11. Head: image tokens → final AdaLN layer → unpatchify to the raw velocity.
        let x_out = unified.narrow(1, 0, prepared.img_seq_len)?;
        let x_out = base.control_finish(&x_out, &adaln)?;
        let velocity = unpatchify(
            &x_out,
            prepared.orig_size,
            patch_size,
            f_patch_size,
            cfg.in_channels,
        )?;
        common::observe_component_output("dit", &velocity);
        Ok(velocity)
    }

    #[cfg(test)]
    fn prepare_calls(&self) -> usize {
        self.prepare_calls
            .load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Start (or restart) recording every control forward.
    #[cfg(test)]
    fn start_forward_probe(&self) {
        *self
            .forward_probe
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(Vec::new());
    }

    /// The forwards recorded since the probe (re)started; recording continues from empty.
    #[cfg(test)]
    fn take_forward_probe(&self) -> Vec<ControlForwardRecord> {
        self.forward_probe
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_mut()
            .map(std::mem::take)
            .unwrap_or_default()
    }

    #[cfg(test)]
    fn record_forward(
        &self,
        refiner_hints: &[Tensor],
        main_hints: &[Tensor],
        pag: Option<(common::PagStepContext<'_>, usize)>,
    ) -> Result<()> {
        use std::hash::{Hash, Hasher};

        let mut probe = self
            .forward_probe
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(records) = probe.as_mut() else {
            return Ok(());
        };
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        for hint in refiner_hints.iter().chain(main_hints) {
            hint.dims().hash(&mut hasher);
            for value in hint.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()? {
                value.to_bits().hash(&mut hasher);
            }
        }
        records.push(ControlForwardRecord {
            pag: pag.map(|(ctx, span)| (ctx.step_idx, ctx.total_steps, span)),
            hints: hasher.finish(),
        });
        Ok(())
    }
}

/// Loaded Z-Image Fun-ControlNet model: the Qwen3 tokenizer + text encoder, the VACE control
/// transformer (vendored base DiT + control stack), the decode VAE, and the VAE encoder (to encode the
/// pose skeleton into the control context).
pub struct ZImageControl {
    device: Device,
    pipeline: Pipeline,
    control_file: PathBuf,
    /// Base (undistilled, full-CFG) vs Turbo (distilled, no-CFG) treatment (sc-8680). Selected at load
    /// from [`ZImageControlPaths::base`]; drives the scheduler (shift 6.0 vs 3.0), the default step
    /// count, and whether the denoise runs real CFG.
    base: bool,
    text_encoder: Option<TextEnc>,
    /// Qwen tokenizer, loaded+parsed **once** at load and reused across encodes (sc-8991 / F-011)
    /// instead of re-parsing `tokenizer.json` per prompt/uncond branch.
    tokenizer: Option<gen_core_tokenizer::TextTokenizer>,
    transformer: Option<ZImageControlTransformer>,
    vae: Option<AutoEncoderKL>,
    vae_encoder: Option<VaeEncoder>,
    vae_shift: f64,
    vae_scale: f64,
    /// Optional PiD super-resolving decoder (epic 7840, sc-8044), attached via [`with_pid`](Self::with_pid).
    /// Z-Image's latent space is FLUX.1's; PiD's `zimage-turbo` tag aliases the `flux` checkpoint (same tag
    /// as the base Z-Image provider).
    pid: Option<PidEngine>,
    /// Complete caller-prepared identity retained through staged request materialization.
    prepared_spec: Option<candle_gen::gen_core::LoadSpec>,
}

impl ZImageControl {
    fn resident_missing(component: &str) -> CandleError {
        CandleError::Msg(format!(
            "z-image control {component} is phase-loaded; use the staged generation path"
        ))
    }

    fn resident_transformer(&self) -> Result<&ZImageControlTransformer> {
        self.transformer
            .as_ref()
            .ok_or_else(|| Self::resident_missing("transformer"))
    }

    /// Load the base Z-Image components (Qwen3 encoder + vendored DiT + VAE) + the Fun-Controlnet-Union
    /// control overlay + a VAE encoder for the pose. The control transformer runs bf16; the VAE encoder
    /// runs f32.
    pub fn load(paths: &ZImageControlPaths) -> Result<Self> {
        let device = candle_gen::default_device()?;
        let pipeline = control_pipeline(paths, &device)?;
        let text = pipeline.load_text_phase()?;
        let dit_cfg = DitConfig::z_image_turbo();
        let base = pipeline.load_transformer(false, false)?;
        let control_file = resolve_control_file(&paths.control)?;
        let control_vb =
            candle_gen::mmap_var_builder(std::slice::from_ref(&control_file), DTYPE, &device)?;
        let transformer =
            ZImageControlTransformer::from_weights(base, &dit_cfg, control_vb, false)?;

        let vae_cfg = VaeConfig::z_image();
        let vae = pipeline.load_vae()?;
        let vae_encoder = pipeline.load_vae_encoder()?;
        Ok(Self {
            device,
            pipeline,
            control_file,
            base: paths.base,
            text_encoder: Some(text.text_encoder),
            tokenizer: Some(text.tokenizer),
            transformer: Some(transformer),
            vae: Some(vae),
            vae_encoder: Some(vae_encoder),
            vae_shift: vae_cfg.shift_factor,
            vae_scale: vae_cfg.scaling_factor,
            pid: None,
            prepared_spec: None,
        })
    }

    /// Construct a lightweight phase loader for constrained-memory requests. Heavy components remain
    /// absent until their request phase and are synchronized before release.
    pub fn load_with_memory(paths: &ZImageControlPaths, memory: GenerationMemory) -> Result<Self> {
        if !memory.stage_residency {
            return Self::load(paths);
        }
        let device = candle_gen::default_device()?;
        let pipeline = control_pipeline(paths, &device)?;
        let control_file = resolve_control_file(&paths.control)?;
        let vae_cfg = VaeConfig::z_image();
        Ok(Self {
            device,
            pipeline,
            control_file,
            base: paths.base,
            text_encoder: None,
            tokenizer: None,
            transformer: None,
            vae: None,
            vae_encoder: None,
            vae_shift: vae_cfg.shift_factor,
            vae_scale: vae_cfg.scaling_factor,
            pid: None,
            prepared_spec: None,
        })
    }

    /// Load through the exact prepared encoder receipt retained by the caller.
    pub fn load_with_spec(
        paths: &ZImageControlPaths,
        spec: &candle_gen::gen_core::LoadSpec,
    ) -> Result<Self> {
        Self::load_with_memory_spec(paths, spec, GenerationMemory::default())
    }

    /// Memory-aware counterpart to [`Self::load_with_spec`].
    pub fn load_with_memory_spec(
        paths: &ZImageControlPaths,
        spec: &candle_gen::gen_core::LoadSpec,
        memory: GenerationMemory,
    ) -> Result<Self> {
        match &spec.weights {
            WeightsSource::Dir(admitted_root) if admitted_root == &paths.snapshot => {}
            WeightsSource::Dir(admitted_root) => {
                return Err(CandleError::Msg(format!(
                    "z-image control: runtime base {} differs from admitted base {}",
                    paths.snapshot.display(),
                    admitted_root.display()
                )));
            }
            WeightsSource::File(_) => {
                return Err(CandleError::Msg(
                    "z-image control: admitted base must be the runtime snapshot directory"
                        .to_owned(),
                ));
            }
        }
        if spec.quantize.is_some() {
            return Err(CandleError::Msg(
                "z-image control does not quantize dense weights at load time; select an already-packed artifact tier"
                    .to_owned(),
            ));
        }
        // NOTE: adapters are deliberately NOT rejected here. sc-18477 wired the ordered LoRA/LoKr
        // stack through `ZImageControlPaths::adapters` -> `control_pipeline` ->
        // `Pipeline::load_transformer`, which installs them additively over the base DiT before the
        // VACE branch composes. Rejecting them on this route while the direct `load` route applies
        // them would make the same request succeed or fail purely on which entry point was used.
        if !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() || spec.identity.is_some() {
            return Err(CandleError::Msg(
                "z-image control accepts exactly one control overlay and no IP-adapter or identity weights"
                    .to_owned(),
            ));
        }
        if !spec.components.is_empty() {
            return Err(CandleError::Msg(
                "z-image control does not accept named external components".to_owned(),
            ));
        }
        let mut model = spec.read_prepared_files_unchanged(|| {
            let control = match spec.control.as_ref() {
                Some(WeightsSource::Dir(path) | WeightsSource::File(path)) => path.clone(),
                None => {
                    return Err(CandleError::Msg(
                        "z-image control: prepared load spec has no control overlay".to_owned(),
                    ));
                }
            };
            Self::load_with_memory(
                &ZImageControlPaths {
                    snapshot: paths.snapshot.clone(),
                    text_encoder: spec.text_encoder.clone(),
                    control,
                    adapters: spec.adapters.clone(),
                    base: paths.base,
                },
                memory,
            )
        })?;
        model.prepared_spec = Some(spec.clone());
        Ok(model)
    }

    /// Attach the optional PiD super-resolving decoder (epic 7840, sc-8044). Same [`PidWeights`] load-spec
    /// as the registry Z-Image provider; Z-Image's latent space is FLUX.1's, so PiD's `zimage-turbo`
    /// backbone tag (aliasing the `flux` checkpoint) is used. A `use_pid = true` request then decodes
    /// through it (4× SR) instead of the native VAE; without it, `use_pid` errors loudly. Call after
    /// [`load`](Self::load).
    pub fn with_pid(mut self, pid: &PidWeights) -> Result<Self> {
        // Z-Image reuses the FLUX.1 latent space; `zimage-turbo` aliases the `flux` PiD checkpoint (the
        // base Z-Image provider's `pipeline::PID_BACKBONE`).
        validate_prepared_pid(self.prepared_spec.as_ref(), pid, "z-image control")?;
        self.pid = Some(read_with_prepared_spec(
            self.prepared_spec.as_ref(),
            || PidEngine::from_spec(pid, "zimage-turbo", &self.device),
        )?);
        Ok(self)
    }

    /// Mint the per-generation PiD decoder when the request opted in (`use_pid`) and a student is loaded;
    /// `None` keeps the native VAE decode. Errors loudly if `use_pid` is set without a prior
    /// [`with_pid`](Self::with_pid). A clean-latent (σ=0) decoder bound to the prompt + seed; the request
    /// cancel threads in for a cancellable SR decode.
    fn pid_decoder_for(&self, req: &ZImageControlRequest) -> Result<Option<PidDecoder>> {
        // Route through the shared guarded seam (sc-11242 / F-091) so the SR decode is budgeted
        // (F-013 sc-9095) and spatially tiled (sc-10087). Clean-latent σ=0 decode, single image.
        candle_gen_pid::resolve_pid_decoder_for_fields(
            self.pid.as_ref(),
            req.use_pid,
            &req.prompt,
            1,
            req.width,
            req.height,
            &req.cancel,
            req.seed,
            "z-image control",
            0.0,
        )
    }

    fn load_control_transformer(
        &self,
        stream_transformer_blocks: bool,
    ) -> Result<ZImageControlTransformer> {
        let base = self
            .pipeline
            .load_transformer(false, stream_transformer_blocks)?;
        let cfg = DitConfig::z_image_turbo();
        let control_vb = candle_gen::mmap_var_builder(
            std::slice::from_ref(&self.control_file),
            DTYPE,
            &self.device,
        )?;
        ZImageControlTransformer::from_weights(base, &cfg, control_vb, stream_transformer_blocks)
    }

    fn text_embeddings_with(
        &self,
        text_encoder: &TextEnc,
        tokenizer: &gen_core_tokenizer::TextTokenizer,
        prompt: &str,
    ) -> Result<Tensor> {
        let ids = common::prompt_ids(tokenizer, prompt, "z-image control")?;
        common::encode_ids(&ids, &self.device, DTYPE, |input_ids| {
            text_encoder.forward(input_ids)
        })
    }

    fn uncond_embeddings_with(
        &self,
        text_encoder: &TextEnc,
        tokenizer: &gen_core_tokenizer::TextTokenizer,
        negative_prompt: &str,
    ) -> Result<Tensor> {
        let ids = common::uncond_ids(tokenizer, negative_prompt, "z-image control")?;
        common::encode_ids(&ids, &self.device, DTYPE, |input_ids| {
            text_encoder.forward(input_ids)
        })
    }

    fn encode_control_context_with(
        &self,
        vae_encoder: &VaeEncoder,
        skeleton: &Image,
        width: u32,
        height: u32,
    ) -> Result<Tensor> {
        let img = common::preprocess_image(
            skeleton,
            width,
            height,
            ResizePolicy::RequireExact,
            &self.device,
            "z-image control",
        )?;
        let control_latents =
            common::encode_mean(vae_encoder, &img, self.vae_shift, self.vae_scale, ENC_DTYPE)?;
        let (b, c, lh, lw) = control_latents.dims4()?;
        let control_latents = control_latents.reshape((b, c, 1, lh, lw))?;
        let mask = Tensor::zeros((b, 1, 1, lh, lw), ENC_DTYPE, &self.device)?;
        let inpaint = Tensor::zeros((b, c, 1, lh, lw), ENC_DTYPE, &self.device)?;
        Ok(Tensor::cat(&[&control_latents, &mask, &inpaint], 1)?.to_dtype(DTYPE)?)
    }

    /// The phase-loaded route: VAE encoder, text encoder, control transformer and decode VAE are
    /// each loaded for their phase only. Returns the image and the denoise's PAG receipt.
    fn generate_staged(
        &self,
        req: &ZImageControlRequest,
        skeleton: &Image,
        run: Option<&candle_gen::gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Image, Option<candle_gen::gen_core::PagExecutionReport>)> {
        candle_gen::check_cancel(&req.cancel)?;
        on_progress(Progress::Loading(LoadPhase::Renderer));
        let encoder = self.pipeline.load_vae_encoder()?;
        let control = self.encode_control_context_with(&encoder, skeleton, req.width, req.height);
        let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
        );
        drop(encoder);
        let control = control?;
        sync?;

        candle_gen::check_cancel(&req.cancel)?;
        on_progress(Progress::Loading(LoadPhase::TextEncoder));
        let text = self.pipeline.load_text_phase()?;
        let encoded: Result<(Tensor, Option<Tensor>)> = (|| {
            let cap =
                self.text_embeddings_with(&text.text_encoder, &text.tokenizer, &req.prompt)?;
            let neg = if (self.base || req.guidance.is_some())
                && req.guidance.unwrap_or(BASE_DEFAULT_GUIDANCE) != 1.0
            {
                Some(self.uncond_embeddings_with(
                    &text.text_encoder,
                    &text.tokenizer,
                    req.negative_prompt.as_deref().unwrap_or(""),
                )?)
            } else {
                None
            };
            Ok((cap, neg))
        })();
        let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
        );
        drop(text);
        let (cap, neg) = encoded?;
        sync?;

        candle_gen::check_cancel(&req.cancel)?;
        on_progress(Progress::Loading(LoadPhase::Renderer));
        let transformer = self.load_control_transformer(req.memory.stream_transformer_blocks)?;
        let lat_h = (req.height / SPATIAL_SCALE) as usize;
        let lat_w = (req.width / SPATIAL_SCALE) as usize;
        let denoised = self.seed_noise(req.seed, lat_h, lat_w).and_then(|noise| {
            denoise_control(
                &transformer,
                req,
                self.base,
                &noise,
                &cap,
                neg.as_ref(),
                &control,
                ControlScalarObservation::AtUse,
                run,
                on_progress,
            )
        });
        let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
        );
        drop(transformer);
        let (latents, pag_receipt) = denoised?;
        sync?;

        candle_gen::check_cancel(&req.cancel)?;
        on_progress(Progress::Loading(LoadPhase::Renderer));
        let pid = self.pid_decoder_for(req)?;
        let bounded_decode = req.memory.tile_vae_decode && pid.is_none();
        let vae = if bounded_decode {
            self.pipeline.load_vae_cpu()?
        } else {
            self.pipeline.load_vae()?
        };
        on_progress(Progress::Decoding);
        let output = if bounded_decode {
            self.pipeline.decode_cpu(
                &vae,
                &latents,
                &req.cancel,
                req.memory
                    .decode_tile_edge
                    .unwrap_or(crate::memory_strategy::DECODE_TILE_EDGE),
                req.memory
                    .decode_overlap
                    .unwrap_or(crate::memory_strategy::DECODE_OVERLAP),
            )
        } else {
            common::decode(&vae, pid.as_ref(), &latents)
        };
        let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
        );
        drop(vae);
        let output = output?;
        sync?;
        Ok((output, pag_receipt))
    }

    /// Strict-pose generation: condition the Z-Image generation on `skeleton` (a rendered OpenPose /
    /// canny / depth image at the request size) via the Fun-ControlNet. The worker renders the control
    /// image; this VAE-encodes it into the 33ch control context once, then runs the dual-injection
    /// denoise. Dispatches on the load-time `base` flag (sc-8680):
    ///
    /// * **Turbo** (`generate_turbo`): distilled 4-step shift-3.0 schedule, no
    ///   CFG — byte-unchanged from the original path.
    /// * **Base** (`generate_base`): undistilled shift-6.0 ~50-step schedule with
    ///   real classifier-free guidance (the candle sibling of `mlx-gen-z-image::model_base_control`).
    ///
    /// Complete this standalone route with observations from this same attempt.
    pub fn generate_with_execution_report(
        &self,
        req: &ZImageControlRequest,
        skeleton: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let mut report_progress =
            |event| candle_gen::execution::outside_attempt(|| on_progress(event));
        candle_gen::execution::capture_direct_report(
            &control_report_descriptor(self.base),
            &req.cancel,
            || {
                self.pipeline.observe_adapter_provenance();
                candle_gen::execution::policy("direct_route", "z-image/control/generate".into());
                self.generate_with_report(req, skeleton, &mut report_progress)
                    .map_err(candle_gen::gen_core::Error::from)
            },
        )
    }

    pub fn generate(
        &self,
        req: &ZImageControlRequest,
        skeleton: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Image> {
        self.generate_with_run(req, skeleton, None, on_progress)
            .map(|(image, _)| image)
    }

    /// Execute one control render and return a [`candle_gen::gen_core::GenerationReport`] carrying
    /// the PAG receipt of the denoise that produced it (`None` when PAG is unset or zero-scaled).
    pub fn generate_with_report(
        &self,
        req: &ZImageControlRequest,
        skeleton: &Image,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<candle_gen::gen_core::GenerationReport> {
        let (image, pag) = self.generate_with_run(req, skeleton, None, on_progress)?;
        Ok(control_generation_report(vec![image], pag))
    }

    /// Validate and resolve a request's PAG settings against this model's mode (base or Turbo)
    /// before any work runs. See [`ZImageControlRequest::pag`].
    pub fn validate_pag(
        &self,
        req: &ZImageControlRequest,
    ) -> Result<Option<candle_gen::gen_core::PagResolved>> {
        resolve_control_pag(self.base, req.pag.as_ref())
    }

    /// One image plus the PAG receipt of the denoise that produced it (built by
    /// [`denoise_control`] from the resolved settings and the steps of the schedule that ran, the
    /// plan's on a planned run), so the registry wrapper's report carries the receipt on both its
    /// planned and unplanned paths. PAG is validated here, before any work, so an invalid setting
    /// refuses before a weight is touched.
    pub(crate) fn generate_with_run(
        &self,
        req: &ZImageControlRequest,
        skeleton: &Image,
        run: Option<&candle_gen::gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Image, Option<candle_gen::gen_core::PagExecutionReport>)> {
        let resolved_pag = self.validate_pag(req)?;
        let mut effective = req.clone();
        let experimental = !self.base
            && (req.guidance.unwrap_or(0.0) != 0.0
                || req.scheduler_shift.is_some()
                || req.sampler.is_some()
                || req.scheduler.is_some()
                || run.is_some_and(|r| r.plan().chained_denoise_passes().is_some()));
        if experimental {
            effective.guidance = Some(1.0 + req.guidance.unwrap_or(0.0));
            // Turbo's original native schedule is unshifted on this backend.
            effective.scheduler_shift = Some(req.scheduler_shift.unwrap_or(1.0));
        } else if !self.base {
            effective.guidance = None;
        }
        let req = &effective;
        read_with_prepared_spec(self.prepared_spec.as_ref(), || {
            if req.cancel.is_cancelled() {
                return Err(CandleError::Canceled);
            }
            common::observe_pag_policy(resolved_pag.as_ref());
            if self.transformer.is_none() {
                if !req.memory.stage_residency {
                    return Err(CandleError::Msg(
                        "z-image control was phase-loaded but the request did not select staged residency"
                            .into(),
                    ));
                }
                return self.generate_staged(req, skeleton, run, on_progress);
            }
            if self.base || experimental {
                self.generate_base(req, skeleton, run, on_progress)
            } else {
                self.generate_turbo(req, skeleton, run, on_progress)
            }
        })
    }

    /// The original **Turbo** (distilled, no-CFG) control render — condition Z-Image-Turbo on the
    /// control image via the Fun-ControlNet, denoising with the distilled flow-match Euler schedule
    /// (4-step shift-3.0, single cond forward per step; [`denoise_control`]). **Byte-unchanged by
    /// sc-8680** — Z-Image-Turbo is guidance-distilled, so this stays exactly as validated
    /// (`req.guidance`/`req.negative_prompt` are ignored here).
    ///
    /// With PAG, an active step runs one extra conditional forward with the step's main layers
    /// perturbed (`v + scale·(v − v_perturbed)`, MLX Turbo control's no-CFG combination).
    fn generate_turbo(
        &self,
        req: &ZImageControlRequest,
        skeleton: &Image,
        run: Option<&candle_gen::gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Image, Option<candle_gen::gen_core::PagExecutionReport>)> {
        let lat_h = (req.height / SPATIAL_SCALE) as usize;
        let lat_w = (req.width / SPATIAL_SCALE) as usize;

        // Text embeddings (bf16, like the txt2img path).
        let cap = self.text_embeddings(&req.prompt)?;

        // VAE-encode the pose → the 33ch control context, constant across steps. Built once.
        let control_context = self.encode_control_context(skeleton, req.width, req.height)?;

        // Deterministic, launch-portable initial noise (sc-3673), CPU RNG → device.
        let noise = self.seed_noise(req.seed, lat_h, lat_w)?;
        // The resident route records the control scale once, before the denoise.
        candle_gen::execution::f64_policy("z-image/control_scale", req.control_scale as f64);
        let transformer = self.resident_transformer()?;
        let (latents, pag_receipt) = denoise_control(
            transformer,
            req,
            self.base,
            &noise,
            &cap,
            None,
            &control_context,
            ControlScalarObservation::Observed,
            run,
            on_progress,
        )?;

        on_progress(Progress::Decoding);
        // Decode the final latent: native Z-Image VAE by default, or the `zimage-turbo` PiD student (4× SR)
        // when this generation opted in (`req.use_pid`) and `with_pid` loaded one (epic 7840, sc-8044).
        let pid_decoder = self.pid_decoder_for(req)?;
        Ok((self.decode(&latents, pid_decoder.as_ref())?, pag_receipt))
    }

    /// The **base** (undistilled, full-CFG) control render (sc-8680) — the candle sibling of
    /// `mlx-gen-z-image::model_base_control` / `pipeline::denoise_control_cfg_with_progress`. It reuses
    /// the identical dual-injection control transformer but mirrors the base txt2img render
    /// (`crate::pipeline::render_base`), through [`denoise_control`]'s sampler loop:
    ///
    /// * **Static shift = 6.0** schedule ([`crate::pipeline::base_scheduler_config`], `set_timesteps(N,
    ///   None)`), default ~**50 steps** ([`BASE_DEFAULT_STEPS`]). That σ table feeds
    ///   [`run_flow_sampler`](candle_gen::run_flow_sampler) with [`TimestepConvention::OneMinusSigma`],
    ///   which derives the DiT timestep `t = 1−σ` from the σ schedule itself — structurally free of the
    ///   Turbo `Some(mu)`-vs-`None` timesteps-desync speckle (it never reads `current_timestep_normalized`).
    /// * **Real CFG**: each step runs the control DiT **twice** — once on the prompt conditioning and
    ///   once on the negative/uncond conditioning — both threading the **same** constant control context +
    ///   scale (control residuals inject identically on each pass, per the MLX base control loop), and
    ///   combines `v = v_uncond + guidance·(v_cond − v_uncond)`. `guidance == 1.0` (or no CFG) collapses
    ///   to a single cond forward, byte-identical cost to a Turbo step.
    /// * **PAG** (optional): an active step adds one more conditional forward with the step's main
    ///   layers perturbed — `eps + scale·(v_cond − v_perturbed)` over the CFG result `eps`, the
    ///   uncond branch never perturbed (MLX `finalize_cfg_and_pag`).
    fn generate_base(
        &self,
        req: &ZImageControlRequest,
        skeleton: &Image,
        run: Option<&candle_gen::gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Image, Option<candle_gen::gen_core::PagExecutionReport>)> {
        let lat_h = (req.height / SPATIAL_SCALE) as usize;
        let lat_w = (req.width / SPATIAL_SCALE) as usize;
        // The resident route records the control scale and the guidance once, before the denoise.
        candle_gen::execution::f64_policy("z-image/control_scale", req.control_scale as f64);

        // Real CFG: default 4.0 (the base card); 1.0 turns CFG off (single cond forward).
        let guidance = candle_gen::execution::f32_policy(
            "z-image/control_guidance",
            req.guidance.unwrap_or(BASE_DEFAULT_GUIDANCE),
        );
        let cfg_on = guidance != 1.0;

        // Text embeddings (bf16). The uncond branch (negative prompt, empty when unset — the
        // unconditional embedding) is only encoded when CFG is active.
        let cap = self.text_embeddings(&req.prompt)?;
        let neg_cap = if cfg_on {
            let neg = req.negative_prompt.as_deref().unwrap_or("");
            Some(self.uncond_embeddings(neg)?)
        } else {
            None
        };

        // VAE-encode the control image → the constant 33ch control context (shared by BOTH CFG branches).
        let control_context = self.encode_control_context(skeleton, req.width, req.height)?;

        // Deterministic, launch-portable initial noise (sc-3673).
        let noise = self.seed_noise(req.seed, lat_h, lat_w)?;
        let transformer = self.resident_transformer()?;
        let (latents, pag_receipt) = denoise_control(
            transformer,
            req,
            self.base,
            &noise,
            &cap,
            neg_cap.as_ref(),
            &control_context,
            ControlScalarObservation::Observed,
            run,
            on_progress,
        )?;

        on_progress(Progress::Decoding);
        // Decode the final latent: native Z-Image VAE by default, or the `zimage-turbo` PiD student (4× SR)
        // when this generation opted in (`req.use_pid`) and `with_pid` loaded one (epic 7840, sc-8044).
        let pid_decoder = self.pid_decoder_for(req)?;
        Ok((self.decode(&latents, pid_decoder.as_ref())?, pag_receipt))
    }

    /// Deterministic, launch-portable initial latent noise (sc-3673, shared [`common::seed_noise`]).
    /// Used by the Turbo + base control loops so both are pure functions of `(seed, request)`.
    fn seed_noise(&self, seed: u64, lat_h: usize, lat_w: usize) -> Result<Tensor> {
        common::seed_noise(seed, lat_h, lat_w, &self.device, DTYPE)
    }

    /// Prompt → `cap_feats` `(seq, 2560)` at bf16 via the Qwen3 encoder + the shared Qwen chat template
    /// ([`common::prompt_ids`] + [`common::encode_ids`]).
    fn text_embeddings(&self, prompt: &str) -> Result<Tensor> {
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| Self::resident_missing("tokenizer"))?;
        let text_encoder = self
            .text_encoder
            .as_ref()
            .ok_or_else(|| Self::resident_missing("text encoder"))?;
        let ids = common::prompt_ids(tokenizer, prompt, "z-image control")?;
        common::encode_ids(&ids, &self.device, DTYPE, |input_ids| {
            text_encoder.forward(input_ids)
        })
    }

    /// Negative prompt → `cap_feats` for the **unconditional** CFG branch of the base control path
    /// (sc-8680). Delegates to the shared [`common::uncond_ids`], which routes the **empty string**
    /// through the QwenInstruct chat-template scaffolding rather than the empty-short-circuiting
    /// `tokenize` (the sc-8646 fix). Mirrors [`crate::pipeline::Pipeline::uncond_embeddings`].
    fn uncond_embeddings(&self, negative_prompt: &str) -> Result<Tensor> {
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| Self::resident_missing("tokenizer"))?;
        let text_encoder = self
            .text_encoder
            .as_ref()
            .ok_or_else(|| Self::resident_missing("text encoder"))?;
        let ids = common::uncond_ids(tokenizer, negative_prompt, "z-image control")?;
        common::encode_ids(&ids, &self.device, DTYPE, |input_ids| {
            text_encoder.forward(input_ids)
        })
    }

    /// Build the 33ch VAE-encoded control context `(1, 33, 1, H/8, W/8)` (bf16): the shared deterministic
    /// encode **mean** ([`common::encode_mean`]) of the pose → 16ch latents, then the control-specific
    /// channel-cat of a zero mask (1ch) + a zero inpaint latent (16ch) — the Fun-Controlnet-Union
    /// channel layout. Pure-pose control has no init/mask, so those groups are zeros.
    fn encode_control_context(&self, skeleton: &Image, width: u32, height: u32) -> Result<Tensor> {
        // `RequireExact`: the worker renders the skeleton at the target size; a silent stretch would
        // distort the pose.
        let img = common::preprocess_image(
            skeleton,
            width,
            height,
            ResizePolicy::RequireExact,
            &self.device,
            "z-image control",
        )?; // f32 (1,3,H,W) [-1,1]
            // Deterministic mean encode at f32 (the control context is assembled at ENC_DTYPE, then cast to
            // bf16 once at the end — matching the original per-channel-group dtype).
        let vae_encoder = self
            .vae_encoder
            .as_ref()
            .ok_or_else(|| Self::resident_missing("VAE encoder"))?;
        let control_latents =
            common::encode_mean(vae_encoder, &img, self.vae_shift, self.vae_scale, ENC_DTYPE)?;
        let (b, c, lh, lw) = control_latents.dims4()?;
        // Add the singleton frame axis → (1, 16, 1, H/8, W/8).
        let control_latents = control_latents.reshape((b, c, 1, lh, lw))?;
        let mask = Tensor::zeros((b, 1, 1, lh, lw), ENC_DTYPE, &self.device)?;
        let inpaint = Tensor::zeros((b, c, 1, lh, lw), ENC_DTYPE, &self.device)?;
        let context = Tensor::cat(&[&control_latents, &mask, &inpaint], 1)?; // (1, 33, 1, H/8, W/8)
        Ok(context.to_dtype(DTYPE)?)
    }

    /// VAE-decode the final latents `(1, 16, 1, h, w)` → an RGB8 [`Image`] (the shared txt2img decode),
    /// or — when a `pid` decoder is supplied (epic 7840, sc-8044) — the `zimage-turbo` PiD student (4× SR).
    fn decode(&self, latents: &Tensor, pid: Option<&PidDecoder>) -> Result<Image> {
        let vae = self
            .vae
            .as_ref()
            .ok_or_else(|| Self::resident_missing("VAE decoder"))?;
        common::decode(vae, pid, latents)
    }
}

fn read_with_prepared_spec<T>(
    spec: Option<&candle_gen::gen_core::LoadSpec>,
    read: impl FnOnce() -> Result<T>,
) -> Result<T> {
    match spec {
        Some(spec) => spec.read_prepared_files_unchanged(read),
        None => read(),
    }
}

fn validate_prepared_pid(
    spec: Option<&candle_gen::gen_core::LoadSpec>,
    requested: &PidWeights,
    label: &str,
) -> Result<()> {
    let Some(spec) = spec else {
        return Ok(());
    };
    let admitted = spec.pid.as_ref().ok_or_else(|| {
        CandleError::Msg(format!(
            "{label}: cannot attach PiD outside the prepared load specification"
        ))
    })?;
    if admitted.checkpoint != requested.checkpoint || admitted.gemma != requested.gemma {
        return Err(CandleError::Msg(format!(
            "{label}: requested PiD weights differ from the prepared load specification"
        )));
    }
    Ok(())
}

fn control_pipeline(paths: &ZImageControlPaths, device: &Device) -> Result<Pipeline> {
    let builtin = WeightsSource::Dir(paths.snapshot.join("text_encoder"));
    let source = paths.text_encoder.as_ref().unwrap_or(&builtin);
    let validated = crate::ENCODER_CONTRACT
        .validate_source_against_base(source, &paths.snapshot)
        .map_err(|error| CandleError::Msg(error.to_string()))?;
    Ok(Pipeline::load_with_text_encoder(
        &paths.snapshot,
        validated,
        device,
        DTYPE,
        &paths.adapters,
        None,
    ))
}

/// Deterministic overlay-file resolution (sc-8680): pick the intended Fun-Controlnet-**Union** weight
/// **file** from a dir-or-file path, and NOT a Tile / `-lite` sibling.
///
/// A direct `File` path is used verbatim. For a `Dir`, the base + Turbo Fun-Controlnet-Union repos each
/// ship **multiple** `.safetensors` in one snapshot (e.g. the base repo ships `…-Tile-2.1.safetensors`,
/// `…-Tile-2.1-lite.safetensors`, `…-Union-2.1-lite.safetensors`, `…-Union-2.1.safetensors`), so a plain
/// alphabetical "first file" grabs the wrong overlay (`Tile-…-lite` sorts first). We score candidates so
/// the **full Union** checkpoint wins deterministically:
///
/// * exact well-known names first (base/Turbo Union-2.1 + the diffusers default),
/// * else prefer files whose stem contains `union` over those that do not,
/// * penalise `tile` and `lite` variants,
/// * ties broken by the sorted path (stable/deterministic).
///
/// A dir with **no** Union-ish file still resolves the best-scoring `.safetensors` (a single-file control
/// checkpoint dir), so a hand-placed non-standard name is not rejected.
fn resolve_control_file(path: &Path) -> Result<PathBuf> {
    if path.is_file() {
        return Ok(path.to_path_buf());
    }
    // Exact well-known filenames (base + Turbo Union-2.1, then the diffusers default) — an unambiguous fast
    // path that also pins the base repo's `Z-Image-Fun-Controlnet-Union-2.1.safetensors` (sc-8680).
    for name in [
        "Z-Image-Fun-Controlnet-Union-2.1.safetensors",
        "Z-Image-Turbo-Fun-Controlnet-Union-2.1.safetensors",
        "diffusion_pytorch_model.safetensors",
    ] {
        let p = path.join(name);
        if p.is_file() {
            return Ok(p);
        }
    }
    if path.is_dir() {
        let mut files: Vec<PathBuf> = std::fs::read_dir(path)
            .map_err(|e| {
                CandleError::Msg(format!("z-image control: read {}: {e}", path.display()))
            })?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        files.sort(); // deterministic tie-break
                      // Prefer the full Union checkpoint over Tile / `-lite` siblings (sc-8680).
        if let Some(f) = files.iter().max_by_key(|p| control_file_score(p)).cloned() {
            return Ok(f);
        }
    }
    Err(CandleError::Msg(format!(
        "z-image control: Fun-Controlnet-Union weights not found under {} (expected a \
         .safetensors file or a dir containing one)",
        path.display()
    )))
}

/// Preference score for a candidate control `.safetensors` (sc-8680): higher = more preferred. Prefers a
/// `union` stem, penalises `tile` and `lite` variants, so the full Fun-Controlnet-Union checkpoint is
/// selected over the Tile-lite siblings the base repo ships alongside it. Pure (stem string only) so the
/// resolution policy is unit-testable without real files.
fn control_file_score(path: &Path) -> i32 {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut score = 0;
    if stem.contains("union") {
        score += 10;
    }
    if stem.contains("tile") {
        score -= 10;
    }
    if stem.contains("lite") {
        score -= 5;
    }
    score
}

/// mmap a [`VarBuilder`] over every `.safetensors` in `root/sub` at `dtype` (the txt2img loader).
/// Delegates to the shared [`candle_gen::component_vb`] (sc-8999 / F-019).
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_control_reports_name_base_and_turbo_engines() {
        for (base, expected) in [(true, "z_image_control"), (false, "z_image_turbo_control")] {
            let descriptor = control_report_descriptor(base);
            assert_eq!(descriptor.id, expected);
            assert_eq!(descriptor.backend, "candle");
        }
    }

    /// Each control mode advertises and resolves PAG with its base route's capability (MLX:
    /// `model_base_control` → `base_pag_capability`, `model_control` → `turbo_pag_capability`), on
    /// the registered route, the direct report descriptor and the bespoke request alike. Unset or
    /// zero-scaled PAG resolves to no pass; invalid settings are typed refusals.
    #[test]
    fn control_pag_resolves_with_each_mode_capability_and_refuses_invalid_settings() {
        use candle_gen::gen_core::PagConfig;

        assert_eq!(
            control_pag_capability(true),
            crate::base::base_pag_capability()
        );
        assert_eq!(control_pag_capability(false), crate::turbo_pag_capability());
        for (base, route) in [
            (true, crate::base_control_descriptor()),
            (false, crate::turbo_control_descriptor()),
        ] {
            let cap = control_pag_capability(base);
            assert_eq!(route.id, control_route_id(base));
            assert_eq!(route.capabilities.pag.as_ref(), Some(&cap));
            assert_eq!(
                control_report_descriptor(base).capabilities.pag.as_ref(),
                Some(&cap)
            );
            // Neither control route declares NAG (the control loop has no NAG branch).
            assert!(route.capabilities.nag.is_none());
            // The registered wrapper's `validate` refuses an out-of-range PAG block before load.
            let out_of_range = candle_gen::gen_core::GenerationRequest {
                prompt: "a pose".into(),
                width: 1024,
                height: 1024,
                conditioning: vec![candle_gen::gen_core::Conditioning::Control {
                    kind: candle_gen::gen_core::ControlKind::Pose,
                    image: Image {
                        width: 1024,
                        height: 1024,
                        pixels: vec![0; 1024 * 1024 * 3],
                    },
                    scale: None,
                }],
                features: candle_gen::gen_core::FeatureParams {
                    pag: Some(PagConfig {
                        scale: 1.2,
                        layers: Some(vec![30]),
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..Default::default()
            };
            match route.capabilities.validate_request(route.id, &out_of_range) {
                Err(candle_gen::gen_core::Error::Msg(message)) => {
                    assert!(message.contains("pag.layers"), "{message}")
                }
                other => panic!(
                    "{}: out-of-range PAG must refuse typed, got {other:?}",
                    route.id
                ),
            }
        }

        assert!(ZImageControlRequest::default().pag.is_none());
        for base in [true, false] {
            assert_eq!(resolve_control_pag(base, None).unwrap(), None);
            let noop = PagConfig {
                scale: 0.0,
                ..Default::default()
            };
            assert_eq!(resolve_control_pag(base, Some(&noop)).unwrap(), None);
        }

        let active = PagConfig {
            scale: 1.2,
            ..Default::default()
        };
        let turbo = resolve_control_pag(false, Some(&active))
            .unwrap()
            .expect("active Turbo control PAG resolves");
        assert_eq!(
            (turbo.layers.clone(), turbo.start, turbo.stop),
            (vec![15], 0.0, 0.75)
        );
        let base = resolve_control_pag(true, Some(&active))
            .unwrap()
            .expect("active base control PAG resolves");
        assert_eq!(
            (base.layers.clone(), base.start, base.stop),
            (vec![15], 0.0, 1.0)
        );

        for (bad, invalid) in [
            (
                PagConfig {
                    scale: 1.2,
                    layers: Some(vec![30]),
                    ..Default::default()
                },
                "block index outside 0..30",
            ),
            (
                PagConfig {
                    scale: f32::NAN,
                    ..Default::default()
                },
                "non-finite scale",
            ),
            (
                PagConfig {
                    scale: 1.2,
                    layers: Some(Vec::new()),
                    ..Default::default()
                },
                "empty layers",
            ),
            (
                PagConfig {
                    scale: 1.2,
                    start: Some(0.8),
                    stop: Some(0.2),
                    ..Default::default()
                },
                "inverted window",
            ),
            (
                PagConfig {
                    scale: candle_gen::gen_core::DEFAULT_PAG_MAX_SCALE + 0.5,
                    ..Default::default()
                },
                "scale above the capability maximum",
            ),
        ] {
            for base in [true, false] {
                match resolve_control_pag(base, Some(&bad)) {
                    Err(CandleError::Msg(message)) => assert!(
                        message.starts_with(control_route_id(base)),
                        "{invalid}: {message}"
                    ),
                    other => panic!("{invalid} must refuse typed, got {other:?}"),
                }
            }
        }
    }

    /// The control route's PAG receipt counts the steps of the schedule that ran and the steps
    /// whose PAG scale is positive — Turbo's 4-step default window `[0, 0.75)` is active on
    /// steps 0..=2, base's `[0, 1)` on every step, a decaying scale stops counting once it hits 0,
    /// and multi-evaluation solvers keep both evaluations of a step on that step.
    #[test]
    fn control_pag_receipt_counts_executed_and_active_steps() {
        use candle_gen::gen_core::sampling::{canonical_solver_or_euler, step_index_for_eval};
        use candle_gen::gen_core::PagConfig;

        let turbo = resolve_control_pag(
            false,
            Some(&PagConfig {
                scale: 1.2,
                ..Default::default()
            }),
        )
        .unwrap()
        .unwrap();
        let per_step: Vec<f32> = (0..4).map(|step| turbo.step_scale(step, 4)).collect();
        assert_eq!(per_step, vec![1.2, 1.2, 1.2, 0.0]);
        let receipt = turbo.execution_report(4);
        assert_eq!((receipt.total_steps, receipt.active_steps), (4, 3));
        assert_eq!(receipt.layers, vec![15]);

        let base = resolve_control_pag(
            true,
            Some(&PagConfig {
                scale: 1.5,
                ..Default::default()
            }),
        )
        .unwrap()
        .unwrap();
        let receipt = base.execution_report(50);
        assert_eq!((receipt.total_steps, receipt.active_steps), (50, 50));

        let decaying = resolve_control_pag(
            true,
            Some(&PagConfig {
                scale: 1.0,
                adaptive_scale: Some(2.0),
                ..Default::default()
            }),
        )
        .unwrap()
        .unwrap();
        // scale − 2·progress > 0 ⇔ progress < 0.5 ⇔ steps 0..=4 of 10.
        assert_eq!(decaying.execution_report(10).active_steps, 5);
        assert_eq!(decaying.step_scale(5, 10), 0.0);

        let heun = canonical_solver_or_euler(Some("heun"));
        let steps: Vec<usize> = (0..8)
            .map(|eval| step_index_for_eval(heun, eval, 4))
            .collect();
        assert_eq!(steps, vec![0, 0, 1, 1, 2, 2, 3, 3]);
        assert!(steps
            .iter()
            .all(|&step| (turbo.step_scale(step, 4) > 0.0) == (step < 3)));
    }

    /// The control report carries every image and exactly the receipt it was handed — the one
    /// assembly both the registered route (planned and unplanned) and `generate_with_report` use.
    #[test]
    fn control_generation_report_carries_images_and_the_pag_receipt() {
        let image = |value: u8| Image {
            width: 2,
            height: 1,
            pixels: vec![value; 6],
        };
        let receipt = candle_gen::gen_core::PagResolved {
            scale: 1.2,
            adaptive_scale: 0.0,
            layers: vec![15],
            start: 0.0,
            stop: 0.75,
        }
        .execution_report(4);
        let report = control_generation_report(vec![image(1), image(2)], Some(receipt.clone()));
        assert_eq!(report.pag, Some(receipt));
        match report.output {
            Some(candle_gen::gen_core::GenerationOutput::Images(images)) => {
                assert_eq!(images, vec![image(1), image(2)])
            }
            other => panic!("control report must carry its images, got {other:?}"),
        }
        assert_eq!(control_generation_report(vec![image(3)], None).pag, None);
    }

    /// PAG on the control route perturbs only the conditional pass's selected main layers: at an
    /// active step the velocity is `eps + scale·(v_cond − v_perturbed)` over the (CFG) `eps`, with the
    /// uncond branch and the control stack untouched; with no PAG, a step outside the window, or an
    /// in-window step whose (decayed) scale is zero, the velocity is bit-identical to the plain
    /// control forward and no perturbed pass runs.
    ///
    /// A test-only probe records every control forward: its PAG step context, the leading span it
    /// perturbed, and a digest of the exact hints the control stack injected. So this also shows the
    /// forward count of each case, that the perturbed span is the image prefix (not the whole
    /// `[image, caption]` sequence), and that the perturbed pass's control refiner and control
    /// layers computed the conditional pass's hints bit for bit.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn control_pag_perturbs_only_conditional_main_layers_and_scale_zero_is_bit_identical() {
        use candle_gen::candle_nn::VarMap;
        use candle_gen::gen_core::PagResolved;

        let dev = Device::Cpu;
        let mut cfg = DitConfig::z_image_turbo();
        cfg.dim = 128;
        cfg.n_heads = 1;
        cfg.n_kv_heads = 1;
        cfg.n_layers = 2;
        cfg.n_refiner_layers = 2;
        cfg.cap_feat_dim = 64;
        cfg.use_accelerated_attn = false;
        let base_vars = VarMap::new();
        let base = ZImageTransformer2DModel::new_inference(
            &cfg,
            VarBuilder::from_varmap(&base_vars, DType::F32, &dev),
        )
        .unwrap();
        let control_vars = VarMap::new();
        let transformer = ZImageControlTransformer::from_weights(
            base,
            &cfg,
            VarBuilder::from_varmap(&control_vars, DType::F32, &dev),
            false,
        )
        .unwrap();
        let latent = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 1, 4, 4), &dev).unwrap();
        let control = Tensor::randn(0f32, 1f32, (1, CONTROL_IN_DIM, 1, 4, 4), &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (1, 3, cfg.cap_feat_dim), &dev).unwrap();
        let neg_cap = Tensor::randn(0f32, 1f32, (1, 3, cfg.cap_feat_dim), &dev).unwrap();
        let mask = Tensor::ones((1, 3), DType::U8, &dev).unwrap();
        let t = Tensor::from_vec(vec![0.5f32], (1,), &dev).unwrap();
        let memory = GenerationMemory::default();
        let cancel = CancelFlag::default();
        let cond = transformer
            .prepare_control_conditioning(&latent, &cap, &mask, &control, memory, &cancel)
            .unwrap();
        let uncond = transformer
            .prepare_control_conditioning(&latent, &neg_cap, &mask, &control, memory, &cancel)
            .unwrap();
        // One frame of 4×4 latents in 2×2 patches: the image prefix is 4 tokens, ahead of the
        // caption tokens in the unified sequence.
        let image_tokens = 4usize;
        let control_scale = 0.7;
        let guidance = 4.0f32;
        let total_steps = 4;
        let bits = |t: &Tensor| -> Vec<u32> {
            t.flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        };
        let forward = |prepared: &PreparedControlConditioning,
                       pag: Option<common::PagStepContext<'_>>| {
            __model_proof_output!(transformer.forward_control_prepared_with_pag(
                &latent,
                &t,
                prepared,
                control_scale,
                memory,
                &cancel,
                pag,
            ))
            .unwrap()
            .neg()
            .unwrap()
        };
        // One prediction and the control forwards it ran.
        let predict = |cfg_on: bool, pag: Option<&PagResolved>, step_idx: usize| {
            transformer.start_forward_probe();
            let velocity = predict_control_velocity(
                &transformer,
                &latent,
                &t,
                &cond,
                cfg_on.then_some((&uncond, guidance)),
                &|| control_scale,
                pag,
                step_idx,
                total_steps,
                memory,
                &cancel,
            )
            .unwrap();
            (velocity, transformer.take_forward_probe())
        };

        transformer.start_forward_probe();
        let v_cond = forward(&cond, None);
        let v_uncond = forward(&uncond, None);
        let plain = transformer.take_forward_probe();
        assert_eq!(plain.len(), 2);
        assert!(plain.iter().all(|record| record.pag.is_none()));
        let (cond_pass, uncond_pass) = (plain[0], plain[1]);
        assert_ne!(
            cond_pass.hints, uncond_pass.hints,
            "the control-layer hints see the caption, so the two conditionings must differ"
        );
        let eps_cfg =
            (&v_uncond + ((&v_cond - &v_uncond).unwrap() * guidance as f64).unwrap()).unwrap();
        // The tiny DiT has two main layers; perturb the second on a Turbo-shaped window.
        let resolved = PagResolved {
            scale: 1.5,
            adaptive_scale: 0.0,
            layers: vec![1],
            start: 0.0,
            stop: 0.75,
        };
        // An in-window step whose decayed scale is exactly zero: 1 − 2·(2/4) = 0.
        let decayed = PagResolved {
            scale: 1.0,
            adaptive_scale: 2.0,
            layers: vec![1],
            start: 0.0,
            stop: 1.0,
        };
        assert!(decayed.step_scale(1, total_steps) > 0.0);
        assert_eq!(decayed.step_scale(2, total_steps), 0.0);
        assert_eq!(resolved.step_scale(3, total_steps), 0.0);

        transformer.start_forward_probe();
        let v_perturbed = forward(
            &cond,
            Some(common::PagStepContext {
                resolved: &resolved,
                step_idx: 0,
                total_steps,
            }),
        );
        let perturbed_pass = ControlForwardRecord {
            pag: Some((0, total_steps, image_tokens)),
            hints: cond_pass.hints,
        };
        assert_eq!(
            transformer.take_forward_probe(),
            vec![perturbed_pass],
            "the perturbed pass perturbs the image prefix and keeps the conditional hints"
        );
        assert_ne!(
            bits(&v_perturbed),
            bits(&v_cond),
            "perturbing main layer 1 must change the conditional velocity"
        );

        for cfg_on in [false, true] {
            let eps = if cfg_on { &eps_cfg } else { &v_cond };
            let unperturbed = if cfg_on {
                vec![cond_pass, uncond_pass]
            } else {
                vec![cond_pass]
            };
            // PAG off: no PAG, a step outside the window, and an in-window zero-scaled step each run
            // exactly the plain forwards (no perturbed pass) and are bit-identical to them.
            for (pag, step_idx) in [(None, 0), (Some(&resolved), 3), (Some(&decayed), 2)] {
                let (velocity, forwards) = predict(cfg_on, pag, step_idx);
                assert_eq!(bits(&velocity), bits(eps), "cfg {cfg_on}, step {step_idx}");
                assert_eq!(forwards, unperturbed, "cfg {cfg_on}, step {step_idx}");
            }

            // PAG on: eps + scale·(v_cond − v_perturbed), the one perturbed pass on the
            // conditional branch only (the uncond branch enters through eps unperturbed).
            let expected = candle_gen::gen_core::guidance::pag_apply(
                &candle_gen::CandleLatentOps,
                eps,
                &v_cond,
                &v_perturbed,
                resolved.scale,
            )
            .unwrap();
            let (actual, forwards) = predict(cfg_on, Some(&resolved), 0);
            assert_eq!(bits(&actual), bits(&expected));
            assert_ne!(bits(&actual), bits(eps));
            let mut with_perturbed = unperturbed.clone();
            with_perturbed.push(perturbed_pass);
            assert_eq!(forwards, with_perturbed, "cfg {cfg_on}");
        }

        // The hints enter the perturbed pass exactly as they enter the conditional one: with the
        // hints scaled to zero PAG still changes the output, and its change differs from the
        // hinted pass's.
        let unhinted = |pag| {
            transformer
                .forward_control_prepared_with_pag(&latent, &t, &cond, 0.0, memory, &cancel, pag)
                .unwrap()
                .neg()
                .unwrap()
        };
        let unhinted_cond = unhinted(None);
        let unhinted_perturbed = unhinted(Some(common::PagStepContext {
            resolved: &resolved,
            step_idx: 0,
            total_steps,
        }));
        assert_ne!(bits(&unhinted_perturbed), bits(&unhinted_cond));
        assert_ne!(bits(&unhinted_perturbed), bits(&v_perturbed));

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED control::tests::control_pag_perturbs_only_conditional_main_layers_and_scale_zero_is_bit_identical"
        );
    }

    /// Both control denoise loops — the distilled Turbo Euler loop and the CFG-capable sampler loop
    /// with a two-stage solver — run the request's PAG and report what ran, through
    /// [`denoise_control`], the function every route (resident Turbo, resident base, staged) calls.
    ///
    /// For every evaluation the probe shows the unperturbed conditional pass, the unperturbed uncond
    /// pass when CFG is on, and exactly one perturbed pass when that evaluation's outer step has a
    /// positive PAG scale: tagged with that step and the schedule length, perturbing the image
    /// prefix, with the conditional pass's hints. Inactive steps (outside the window, or decayed to
    /// zero) run no perturbed pass. The receipt names the steps of the schedule and the active ones;
    /// PAG unset or zero-scaled returns no receipt and a bit-identical latent.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn control_pag_denoise_loops_run_the_request_pag_and_report_its_steps() {
        use candle_gen::candle_nn::VarMap;
        use candle_gen::gen_core::sampling::{canonical_solver_or_euler, step_index_for_eval};
        use candle_gen::gen_core::PagConfig;

        let dev = Device::Cpu;
        let mut cfg = DitConfig::z_image_turbo();
        cfg.dim = 128;
        cfg.n_heads = 1;
        cfg.n_kv_heads = 1;
        cfg.n_layers = 2;
        cfg.n_refiner_layers = 2;
        cfg.cap_feat_dim = 64;
        cfg.use_accelerated_attn = false;
        let base_vars = VarMap::new();
        let base = ZImageTransformer2DModel::new_inference(
            &cfg,
            VarBuilder::from_varmap(&base_vars, DType::F32, &dev),
        )
        .unwrap();
        let control_vars = VarMap::new();
        let transformer = ZImageControlTransformer::from_weights(
            base,
            &cfg,
            VarBuilder::from_varmap(&control_vars, DType::F32, &dev),
            false,
        )
        .unwrap();
        // A 32×32 request: 4×4 latents, so the image prefix is 4 tokens.
        let image_tokens = 4usize;
        let noise = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 4, 4), &dev).unwrap();
        let control = Tensor::randn(0f32, 1f32, (1, CONTROL_IN_DIM, 1, 4, 4), &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (3, cfg.cap_feat_dim), &dev).unwrap();
        let neg_cap = Tensor::randn(0f32, 1f32, (5, cfg.cap_feat_dim), &dev).unwrap();
        let total_steps = 4usize;
        let request = |pag: Option<PagConfig>, guidance: Option<f32>, sampler: Option<&str>| {
            ZImageControlRequest {
                width: 32,
                height: 32,
                steps: total_steps,
                control_scale: 0.7,
                guidance,
                sampler: sampler.map(str::to_string),
                seed: 7,
                pag,
                ..Default::default()
            }
        };
        let bits = |t: &Tensor| -> Vec<u32> {
            t.flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .into_iter()
                .map(f32::to_bits)
                .collect()
        };
        // One full denoise through the routes' shared entry point, and the forwards it ran.
        let denoise = |base_mode: bool, req: &ZImageControlRequest, neg: Option<&Tensor>| {
            transformer.start_forward_probe();
            let (latents, receipt) = denoise_control(
                &transformer,
                req,
                base_mode,
                &noise,
                &cap,
                neg,
                &control,
                ControlScalarObservation::Observed,
                None,
                &mut |_: Progress| {},
            )
            .unwrap();
            (latents, receipt, transformer.take_forward_probe())
        };
        // Split a loop's forwards into evaluations: (conditional pass, perturbed pass if any).
        let evaluations = |forwards: &[ControlForwardRecord], cfg_on: bool| {
            let mut out: Vec<(ControlForwardRecord, Option<ControlForwardRecord>)> = Vec::new();
            let mut next = 0;
            while next < forwards.len() {
                let cond = forwards[next];
                assert!(
                    cond.pag.is_none(),
                    "evaluation {} must open unperturbed",
                    out.len()
                );
                next += 1;
                if cfg_on {
                    let uncond = forwards[next];
                    assert!(uncond.pag.is_none(), "the uncond pass is never perturbed");
                    assert_ne!(
                        uncond.hints, cond.hints,
                        "the uncond pass uses its own caption"
                    );
                    next += 1;
                }
                let perturbed = forwards.get(next).copied().filter(|r| r.pag.is_some());
                next += usize::from(perturbed.is_some());
                out.push((cond, perturbed));
            }
            out
        };

        for (mode, base_mode, guidance, sampler, neg, pag, expected_active) in [
            // Turbo control: Turbo's window [0, 0.75) is active on steps 0..=2 of 4.
            (
                "turbo euler",
                false,
                None,
                None,
                None,
                PagConfig {
                    scale: 1.5,
                    layers: Some(vec![1]),
                    ..Default::default()
                },
                3u32,
            ),
            // Base control with CFG and a two-stage solver: 1 − 2·progress is positive on steps
            // 0 and 1 of 4 and decays to zero, inside the window, from step 2.
            (
                "base cfg heun",
                true,
                Some(4.0),
                Some("heun"),
                Some(&neg_cap),
                PagConfig {
                    scale: 1.0,
                    adaptive_scale: Some(2.0),
                    layers: Some(vec![1]),
                    ..Default::default()
                },
                2u32,
            ),
        ] {
            let cfg_on = neg.is_some();
            let solver = canonical_solver_or_euler(sampler);
            let resolved = resolve_control_pag(base_mode, Some(&pag))
                .unwrap()
                .expect("an active PAG setting resolves");

            // PAG unset, and PAG at scale zero: no receipt, no perturbed pass, the same latent.
            let (off, off_receipt, off_forwards) =
                denoise(base_mode, &request(None, guidance, sampler), neg);
            assert_eq!(off_receipt, None, "{mode}");
            assert!(off_forwards.iter().all(|r| r.pag.is_none()), "{mode}");
            let zero = PagConfig {
                scale: 0.0,
                ..pag.clone()
            };
            let (zeroed, zero_receipt, zero_forwards) =
                denoise(base_mode, &request(Some(zero), guidance, sampler), neg);
            assert_eq!(zero_receipt, None, "{mode}");
            assert_eq!(bits(&zeroed), bits(&off), "{mode}");
            assert_eq!(zero_forwards, off_forwards, "{mode}");

            // PAG on.
            let (on, receipt, forwards) = denoise(
                base_mode,
                &request(Some(pag.clone()), guidance, sampler),
                neg,
            );
            assert_ne!(bits(&on), bits(&off), "{mode}: PAG must change the denoise");
            let evals = evaluations(&forwards, cfg_on);
            assert_eq!(
                evaluations(&off_forwards, cfg_on).len(),
                evals.len(),
                "{mode}: PAG adds passes, never evaluations"
            );
            if matches!(solver, candle_gen::gen_core::sampling::Solver::Euler) {
                assert_eq!(evals.len(), total_steps, "{mode}");
            } else {
                assert!(evals.len() > total_steps, "{mode}: a two-stage solver");
            }
            let mut evaluated_steps = std::collections::BTreeSet::new();
            let mut perturbed_steps = std::collections::BTreeSet::new();
            for (eval_idx, (cond, perturbed)) in evals.iter().enumerate() {
                let step = step_index_for_eval(solver, eval_idx, total_steps);
                evaluated_steps.insert(step);
                match perturbed {
                    Some(perturbed) => {
                        assert!(resolved.step_scale(step, total_steps) > 0.0, "{mode}");
                        assert_eq!(
                            perturbed.pag,
                            Some((step, total_steps, image_tokens)),
                            "{mode}: evaluation {eval_idx}"
                        );
                        assert_eq!(perturbed.hints, cond.hints, "{mode}: {eval_idx}");
                        perturbed_steps.insert(step);
                    }
                    None => assert_eq!(
                        resolved.step_scale(step, total_steps),
                        0.0,
                        "{mode}: evaluation {eval_idx} skipped an active step"
                    ),
                }
            }
            assert_eq!(
                evaluated_steps,
                (0..total_steps).collect(),
                "{mode}: every step evaluated"
            );
            assert_eq!(perturbed_steps.len() as u32, expected_active, "{mode}");
            let receipt = receipt.expect("an active PAG run returns its receipt");
            assert_eq!(
                receipt,
                resolved.execution_report(total_steps as u32),
                "{mode}"
            );
            assert_eq!(
                (
                    receipt.total_steps,
                    receipt.active_steps,
                    receipt.layers.clone()
                ),
                (total_steps as u32, expected_active, vec![1]),
                "{mode}"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED control::tests::control_pag_denoise_loops_run_the_request_pag_and_report_its_steps"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn prepared_control_conditioning_is_reused_by_actual_cfg_capable_forward() {
        use candle_gen::candle_nn::VarMap;

        let dev = Device::Cpu;
        let mut cfg = DitConfig::z_image_turbo();
        cfg.dim = 128;
        cfg.n_heads = 1;
        cfg.n_kv_heads = 1;
        cfg.n_layers = 2;
        cfg.n_refiner_layers = 2;
        cfg.cap_feat_dim = 64;
        cfg.use_accelerated_attn = false;
        let base_vars = VarMap::new();
        let base = ZImageTransformer2DModel::new_inference(
            &cfg,
            VarBuilder::from_varmap(&base_vars, DType::F32, &dev),
        )
        .unwrap();
        let control_vars = VarMap::new();
        let transformer = ZImageControlTransformer::from_weights(
            base,
            &cfg,
            VarBuilder::from_varmap(&control_vars, DType::F32, &dev),
            false,
        )
        .unwrap();
        let latent = Tensor::randn(0f32, 1f32, (1, cfg.in_channels, 1, 4, 4), &dev).unwrap();
        let control = Tensor::randn(0f32, 1f32, (1, CONTROL_IN_DIM, 1, 4, 4), &dev).unwrap();
        let cap = Tensor::randn(0f32, 1f32, (1, 3, cfg.cap_feat_dim), &dev).unwrap();
        let mask = Tensor::ones((1, 3), DType::U8, &dev).unwrap();
        let t = Tensor::from_vec(vec![0.5f32], (1,), &dev).unwrap();
        let memory = GenerationMemory::default();
        let cancel = CancelFlag::default();
        let mut prepared = transformer
            .prepare_control_conditioning(&latent, &cap, &mask, &control, memory, &cancel)
            .unwrap();
        assert_eq!(transformer.prepare_calls(), 1);
        let first = transformer
            .forward_control_prepared(&latent, &t, &prepared, 0.7, memory, &cancel)
            .unwrap();
        let second = transformer
            .forward_control_prepared(&latent, &t, &prepared, 0.7, memory, &cancel)
            .unwrap();
        assert_eq!(
            first.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            second.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        );
        assert_eq!(
            transformer.prepare_calls(),
            1,
            "control forwards must not reconstruct request conditioning"
        );
        let stale = Tensor::zeros((1, cfg.in_channels, 1, 6, 4), DType::F32, &dev).unwrap();
        assert!(transformer
            .forward_control_prepared(&stale, &t, &prepared, 0.7, memory, &cancel)
            .is_err());
        prepared.device = candle_gen::candle_core::DeviceLocation::Metal { gpu_id: 2 };
        assert!(transformer
            .forward_control_prepared(&latent, &t, &prepared, 0.7, memory, &cancel)
            .is_err());

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED control::tests::prepared_control_conditioning_is_reused_by_actual_cfg_capable_forward");
    }

    fn valid_encoder() -> tempfile::TempDir {
        let encoder = tempfile::tempdir().unwrap();
        gen_core_testkit::write_encoder_contract_fixture(encoder.path(), crate::ENCODER_CONTRACT)
            .unwrap();
        encoder
    }

    #[test]
    fn prepared_control_pid_binding_accepts_exact_and_rejects_missing_or_mismatch() {
        let admitted = PidWeights {
            checkpoint: WeightsSource::File(PathBuf::from("pid.safetensors")),
            gemma: WeightsSource::Dir(PathBuf::from("gemma")),
        };
        let mut spec =
            candle_gen::gen_core::LoadSpec::new(WeightsSource::Dir(PathBuf::from("/z-image")));
        spec.pid = Some(admitted.clone());
        assert!(validate_prepared_pid(Some(&spec), &admitted, "z-image control").is_ok());

        let mismatched = PidWeights {
            checkpoint: WeightsSource::File(PathBuf::from("other-pid.safetensors")),
            gemma: admitted.gemma.clone(),
        };
        assert!(validate_prepared_pid(Some(&spec), &mismatched, "z-image control").is_err());
        let no_pid =
            candle_gen::gen_core::LoadSpec::new(WeightsSource::Dir(PathBuf::from("/z-image")));
        assert!(validate_prepared_pid(Some(&no_pid), &admitted, "z-image control").is_err());
        assert!(validate_prepared_pid(None, &admitted, "z-image control").is_ok());
    }

    #[test]
    fn prepared_control_load_refuses_ignored_load_axes_before_materialization() {
        let paths = ZImageControlPaths {
            snapshot: "/z-image".into(),
            text_encoder: None,
            control: "/control.safetensors".into(),
            adapters: Vec::new(),
            base: false,
        };
        let base = || {
            candle_gen::gen_core::LoadSpec::new(WeightsSource::Dir("/z-image".into()))
                .with_control(WeightsSource::File("/control.safetensors".into()))
        };

        let mut identity = base();
        identity.identity = Some(candle_gen::gen_core::IdentityWeights::default());
        // `with_adapters` is deliberately absent from this list: sc-18477 implemented the additive
        // LoRA/LoKr stack on this provider, so an adapter-bearing spec is now a SUPPORTED axis and
        // is covered by `strict_control_pipeline_preserves_the_ordered_base_adapter_stack` below.
        let unsupported = [
            base().with_quant(candle_gen::gen_core::Quant::Q4),
            base().with_extra_control(WeightsSource::File("/extra.safetensors".into())),
            base().with_ip_adapter(WeightsSource::File("/ip.safetensors".into())),
            identity,
            base().with_component(
                "unknown",
                WeightsSource::File("/component.safetensors".into()),
            ),
        ];
        for spec in unsupported {
            assert!(
                ZImageControl::load_with_memory_spec(&paths, &spec, GenerationMemory::default())
                    .is_err(),
                "unsupported load axis must fail before any file is opened: {spec:?}"
            );
        }
    }

    #[test]
    fn post_construction_pid_mutation_fails_before_pid_materialization() {
        let fixture = tempfile::tempdir().unwrap();
        let root = fixture.path().join("base");
        let control = fixture.path().join("control.safetensors");
        let pid_checkpoint = fixture.path().join("pid.safetensors");
        let gemma = fixture.path().join("gemma");
        gen_core_testkit::write_encoder_contract_fixture(
            &root.join("text_encoder"),
            crate::ENCODER_CONTRACT,
        )
        .unwrap();
        std::fs::write(&control, b"control").unwrap();
        std::fs::write(&pid_checkpoint, b"before").unwrap();
        std::fs::create_dir_all(&gemma).unwrap();

        let selected = WeightsSource::Dir(root.join("text_encoder"));
        let validated = crate::ENCODER_CONTRACT
            .validate_source_against_base(&selected, &root)
            .unwrap();
        let admitted_pid = PidWeights {
            checkpoint: WeightsSource::File(pid_checkpoint.clone()),
            gemma: WeightsSource::Dir(gemma),
        };
        let mut spec = candle_gen::gen_core::LoadSpec::new(WeightsSource::Dir(root.clone()))
            .with_control(WeightsSource::File(control.clone()));
        spec.pid = Some(admitted_pid.clone());
        validated.prepare_load_spec(&mut spec).unwrap();
        let model = ZImageControl::load_with_memory_spec(
            &ZImageControlPaths {
                snapshot: root,
                text_encoder: None,
                control,
                adapters: Vec::new(),
                base: false,
            },
            &spec,
            GenerationMemory {
                stage_residency: true,
                ..Default::default()
            },
        )
        .expect("staged construction must retain the prepared PiD receipt");

        std::fs::write(&pid_checkpoint, b"after!").unwrap();
        let error = model
            .with_pid(&admitted_pid)
            .err()
            .expect("mutated PiD must fail before its materializer");
        assert!(
            matches!(
                error,
                CandleError::Unsupported(ref reason)
                    if reason.starts_with("artifact seal mismatch after load: ")
            ),
            "unexpected mutation error: {error:?}"
        );
    }

    #[test]
    fn strict_control_pipeline_preserves_the_ordered_base_adapter_stack() {
        use candle_gen::gen_core::AdapterKind;

        let adapters = vec![
            AdapterSpec::new(
                PathBuf::from("pose-style.safetensors"),
                0.4,
                AdapterKind::Lora,
            ),
            AdapterSpec::new(
                PathBuf::from("identity.safetensors"),
                0.9,
                AdapterKind::Lokr,
            ),
        ];
        // "Weight-free" no longer means "path-free": `control_pipeline` admits the bundled encoder
        // against `ENCODER_CONTRACT` before it builds the base, so the snapshot needs the same
        // `text_encoder` fixture the sibling construction tests use. The control overlay and the
        // adapter files stay unwritten, which is what keeps the assertion weight-free.
        let snapshot = tempfile::tempdir().unwrap();
        gen_core_testkit::write_encoder_contract_fixture(
            &snapshot.path().join("text_encoder"),
            crate::ENCODER_CONTRACT,
        )
        .unwrap();
        let paths = ZImageControlPaths {
            snapshot: snapshot.path().to_path_buf(),
            text_encoder: None,
            control: PathBuf::from("control.safetensors"),
            adapters: adapters.clone(),
            base: false,
        };

        // Both resident `load` and staged `load_with_memory` construct their base through this single
        // seam. Keeping the assertion weight-free catches either route regressing to an empty stack.
        let pipeline = control_pipeline(&paths, &Device::Cpu)
            .expect("a bundled encoder needs no override validation");
        assert_eq!(pipeline.adapter_specs().len(), 2);
        assert_eq!(pipeline.adapter_specs()[0].path, adapters[0].path);
        assert_eq!(pipeline.adapter_specs()[0].scale, 0.4);
        assert_eq!(pipeline.adapter_specs()[0].kind, AdapterKind::Lora);
        assert_eq!(pipeline.adapter_specs()[1].path, adapters[1].path);
        assert_eq!(pipeline.adapter_specs()[1].scale, 0.9);
        assert_eq!(pipeline.adapter_specs()[1].kind, AdapterKind::Lokr);
    }

    #[test]
    fn request_defaults() {
        let r = ZImageControlRequest::default();
        assert_eq!((r.width, r.height), (1024, 1024));
        assert_eq!(r.steps, 4);
        assert_eq!(r.control_scale, DEFAULT_CONTROL_SCALE);
        assert_eq!(DEFAULT_CONTROL_SCALE, 1.0);
        // Base-mode CFG fields default to None (unset → base default 4.0 / unconditional in base mode;
        // ignored in Turbo mode).
        assert!(r.guidance.is_none());
        assert!(r.negative_prompt.is_none());
        assert!(!r.cancel.is_cancelled());
    }

    #[test]
    fn control_pipeline_honors_and_pins_the_selected_encoder() {
        let snapshot = tempfile::tempdir().unwrap();
        gen_core_testkit::write_encoder_contract_tokenizer_fixture(
            snapshot.path(),
            crate::ENCODER_CONTRACT,
        )
        .unwrap();
        let encoder = valid_encoder();
        let paths = ZImageControlPaths {
            snapshot: snapshot.path().to_path_buf(),
            text_encoder: Some(WeightsSource::Dir(encoder.path().to_path_buf())),
            control: snapshot.path().join("control.safetensors"),
            adapters: Vec::new(),
            base: false,
        };
        let pipeline = control_pipeline(&paths, &Device::Cpu).expect("valid override");
        std::fs::write(encoder.path().join("config.json"), b"{}").unwrap();
        let error = match pipeline.load_text_phase() {
            Ok(_) => panic!("changed selected encoder must fail before tensor load"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("changed after load"), "{error}");
    }

    #[test]
    fn control_pipeline_rejects_wrong_encoder_geometry_before_control_load() {
        let snapshot = tempfile::tempdir().unwrap();
        let encoder = valid_encoder();
        let config_path = encoder.path().join("config.json");
        let mut config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&config_path).unwrap()).unwrap();
        config["hidden_size"] = serde_json::json!(crate::ENCODER_CONTRACT.hidden_size - 1);
        std::fs::write(&config_path, serde_json::to_vec(&config).unwrap()).unwrap();
        let paths = ZImageControlPaths {
            snapshot: snapshot.path().to_path_buf(),
            text_encoder: Some(WeightsSource::Dir(encoder.path().to_path_buf())),
            control: snapshot.path().join("control.safetensors"),
            adapters: Vec::new(),
            base: false,
        };
        let error = control_pipeline(&paths, &Device::Cpu)
            .err()
            .expect("wrong encoder must reject before control overlay loading")
            .to_string();
        assert!(error.contains("field hidden_size"), "{error}");
    }

    /// Base-mode constants (sc-8680) mirror the base txt2img pipeline + the mlx base control provider
    /// (sc-8251): ~50-step default + CFG default 4.0, distinct from the Turbo distilled 4-step CFG-free
    /// path. The base scheduler config lifts the static shift 3.0 → 6.0. GPU-free.
    #[test]
    fn base_mode_constants_and_scheduler() {
        // Base vs Turbo defaults.
        assert_eq!(BASE_DEFAULT_STEPS, 50);
        assert_eq!(BASE_DEFAULT_GUIDANCE, 4.0);
        assert_eq!(DEFAULT_STEPS, 4);
        // The base control path drives shift=6.0 (reused from the base txt2img pipeline), Turbo 3.0.
        let base_cfg = crate::pipeline::base_scheduler_config();
        let turbo_cfg = SchedulerConfig::z_image_turbo();
        assert_eq!(base_cfg.shift, 6.0);
        assert_eq!(turbo_cfg.shift, 3.0);
        assert!(!base_cfg.use_dynamic_shifting);

        // Base mode builds a shift-6.0 σ table (set_timesteps(N, None) → the static-shift branch fires):
        // N+1 sigmas, start 1.0, strictly decreasing to 0, and lifted above BOTH the linear ramp and the
        // Turbo shift-3.0 table. This is what feeds the OneMinusSigma DiT timestep in `generate_base`.
        let steps = BASE_DEFAULT_STEPS;
        let mut base = FlowMatchEulerDiscreteScheduler::new(base_cfg);
        base.set_timesteps(steps, None);
        let mut turbo = FlowMatchEulerDiscreteScheduler::new(turbo_cfg);
        turbo.set_timesteps(steps, None);
        assert_eq!(base.sigmas.len(), steps + 1);
        assert!((base.sigmas[0] - 1.0).abs() < 1e-9);
        assert!(base.sigmas[steps].abs() < 1e-9);
        for w in base.sigmas.windows(2) {
            assert!(w[0] > w[1], "base sigmas must strictly decrease");
        }
        for i in 1..steps {
            let linear = 1.0 - (i as f64) / (steps as f64);
            assert!(base.sigmas[i] > linear + 1e-9, "shift lifts σ above linear");
            assert!(
                base.sigmas[i] > turbo.sigmas[i] + 1e-9,
                "base shift 6.0 σ must exceed Turbo shift 3.0 σ at step {i}"
            );
        }
    }

    /// The base-mode step-count / guidance resolution logic (the head of `generate_base`, GPU-free):
    /// `steps == 0` → the 50-step default (else the explicit request); `guidance` unset → 4.0, `Some(1.0)`
    /// turns CFG off (single cond forward), any other value turns it on.
    #[test]
    fn base_mode_step_and_guidance_resolution() {
        // Step default: 0 → BASE_DEFAULT_STEPS; explicit honored.
        let resolve_steps = |s: usize| if s == 0 { BASE_DEFAULT_STEPS } else { s };
        assert_eq!(resolve_steps(0), 50);
        assert_eq!(resolve_steps(28), 28);
        // Guidance default + CFG-on gate.
        let resolve_g = |g: Option<f32>| g.unwrap_or(BASE_DEFAULT_GUIDANCE);
        assert_eq!(resolve_g(None), 4.0);
        assert_eq!(resolve_g(Some(3.5)), 3.5);
        assert!(resolve_g(None) != 1.0, "default CFG is on");
        assert!(resolve_g(Some(1.0)) == 1.0, "guidance 1.0 turns CFG off");
    }

    /// The VACE injection geometry: 15 main control layers at base places [0,2,…,28] + 2 refiner blocks
    /// at [0,1] (the Fun-Controlnet-Union-2.1 structure).
    #[test]
    fn vace_injection_places() {
        assert_eq!(CONTROL_LAYERS_PLACES.len(), 15);
        assert_eq!(CONTROL_REFINER_PLACES.len(), 2);
        assert_eq!(*CONTROL_LAYERS_PLACES.last().unwrap(), 28);
        assert_eq!(CONTROL_IN_DIM, 33);
        // control_x_embedder in-features = f_patch·patch²·33 = 1·4·33 = 132.
        let cfg = DitConfig::z_image_turbo();
        let control_in = cfg.all_f_patch_size[0]
            * cfg.all_patch_size[0]
            * cfg.all_patch_size[0]
            * CONTROL_IN_DIM;
        assert_eq!(control_in, 132);
        // The base must have enough main layers for the injection places.
        assert!(cfg.n_layers > *CONTROL_LAYERS_PLACES.last().unwrap());
        assert!(cfg.n_refiner_layers >= CONTROL_REFINER_PLACES.len());
    }

    /// The control preprocess (shared [`common::preprocess_image`] with `RequireExact`) maps
    /// `[0,255] → [-1,1]` at the exact request size and rejects an off-size control image (no silent
    /// stretch of the pose skeleton).
    #[test]
    fn control_preprocess_shape_and_range() {
        let img = Image {
            width: 16,
            height: 8,
            pixels: vec![255u8; 16 * 8 * 3],
        };
        let t = common::preprocess_image(
            &img,
            16,
            8,
            ResizePolicy::RequireExact,
            &Device::Cpu,
            "z-image control",
        )
        .unwrap();
        assert_eq!(t.dims(), &[1, 3, 8, 16]);
        let v = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(v.iter().all(|x| (x - 1.0).abs() < 1e-4)); // 255 → 1.0
        assert!(common::preprocess_image(
            &img,
            32,
            8,
            ResizePolicy::RequireExact,
            &Device::Cpu,
            "z-image control"
        )
        .is_err());
    }

    /// The exact-name fast path + `File` passthrough (Turbo repo's single-file layout).
    #[test]
    fn control_file_resolution() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        assert!(resolve_control_file(&dir).is_err());
        let f = dir.join("Z-Image-Turbo-Fun-Controlnet-Union-2.1.safetensors");
        std::fs::write(&f, b"x").unwrap();
        assert_eq!(resolve_control_file(&dir).unwrap(), f);
        assert_eq!(resolve_control_file(&f).unwrap(), f);
    }

    /// Deterministic overlay resolution (sc-8680): a **base** Fun-Controlnet-Union snapshot ships the full
    /// Union checkpoint alongside Tile / `-lite` siblings; resolution must pick the intended Union file,
    /// NOT a Tile-lite variant (which sorts first alphabetically → the pre-fix bug that forced a manual
    /// override during validation).
    #[test]
    fn control_file_resolution_prefers_union_over_tile_lite() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        // The four files the real base repo ships (alphabetical order: Tile-lite sorts FIRST).
        let tile_lite = dir.join("Z-Image-Fun-Controlnet-Tile-2.1-lite.safetensors");
        let tile = dir.join("Z-Image-Fun-Controlnet-Tile-2.1.safetensors");
        let union_lite = dir.join("Z-Image-Fun-Controlnet-Union-2.1-lite.safetensors");
        let union = dir.join("Z-Image-Fun-Controlnet-Union-2.1.safetensors");
        for p in [&tile_lite, &tile, &union_lite, &union] {
            std::fs::write(p, b"x").unwrap();
        }
        // Must select the full Union-2.1 file (the exact-name fast path), never a Tile/lite sibling.
        assert_eq!(resolve_control_file(&dir).unwrap(), union);

        // Even with the exact name removed, the scored fallback prefers Union-lite over the Tile files
        // (union stem beats tile, and lite penalty is smaller than the tile penalty).
        std::fs::remove_file(&union).unwrap();
        assert_eq!(resolve_control_file(&dir).unwrap(), union_lite);
    }

    /// The scoring policy directly (GPU-/fs-free): union > union-lite > (no keyword) > tile-lite > tile.
    #[test]
    fn control_file_score_orders_union_first() {
        let s = |n: &str| control_file_score(Path::new(n));
        assert!(s("Z-Image-Fun-Controlnet-Union-2.1.safetensors") > s("plain.safetensors"));
        assert!(
            s("Z-Image-Fun-Controlnet-Union-2.1.safetensors")
                > s("Z-Image-Fun-Controlnet-Union-2.1-lite.safetensors")
        );
        assert!(
            s("Z-Image-Fun-Controlnet-Union-2.1-lite.safetensors")
                > s("Z-Image-Fun-Controlnet-Tile-2.1.safetensors")
        );
        assert!(
            s("Z-Image-Fun-Controlnet-Tile-2.1.safetensors")
                > s("Z-Image-Fun-Controlnet-Tile-2.1-lite.safetensors"),
            "among Tile files, the full one beats the -lite (lite penalty)"
        );
    }
}
