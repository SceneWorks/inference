//! # candle-gen-boogu
//!
//! The **Boogu-Image-0.1** provider crate for [`candle-gen`](candle_gen) — the candle (Windows/CUDA)
//! sibling of `mlx-gen-boogu`. Registers three engine ids:
//!
//! * **`boogu_image`** — the Base variant: a 10.3B Lumina-Image-2.0 / OmniGen2-lineage hybrid MMDiT
//!   (8 double + 32 single + 2 refiner layers, GQA, 3-axis interleaved RoPE) with true-CFG, driven by
//!   a Qwen3-VL-8B condition encoder and a FLUX.1 16-channel VAE. 50-step rectified-flow Euler over a
//!   static-shift (`mu = 1.15`) schedule, routed through the unified curated-sampler framework.
//! * **`boogu_image_turbo`** — the same Base weights-arch + a DMD-distilled few-step (4) sampler loop,
//!   CFG-free (guidance inert). The default fast surface.
//! * **`boogu_image_edit`** — text+image-to-image with one or more reference images (sc-7523 single,
//!   sc-7645 multi up to 5): each source ([`ConditioningKind::Reference`] /
//!   [`ConditioningKind::MultiReference`]) is VAE-encoded into the DiT's spatial reference sequence
//!   (`forward_edit`) **and** read by the Qwen3-VL **vision tower** so the MLLM "sees" it
//!   (image-conditioned instruction features). Same true-CFG / static-shift schedule as Base.
//!
//! **Reuse:** the FLUX.1 VAE is `candle-transformers`' `z_image::vae::AutoEncoderKL` (the exact 16-ch
//! AutoencoderKL Z-Image ships, scaling 0.3611 / shift 0.1159) — reused verbatim, as `mlx-gen-boogu`
//! reuses `mlx-gen-z-image`'s `Vae`. The Qwen3-VL-8B condition encoder, its vision tower, and the
//! hybrid DiT are ported here.
//!
//! `backend = "candle"`, `mac_only = false`. Apache-2.0, ungated.

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_gen::candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_gen::candle_core::Tensor, ()>::Err(()));
};

pub mod config;
pub mod loader;
pub mod memory_strategy;
pub mod pipeline;
pub mod preview;
pub mod quant;
pub mod text_encoder;
pub mod tokenizer;
pub mod transformer;
pub mod vision;

// Boogu Base + Turbo img2img / `Reference` real-weight GPU validation (sc-11786) — env-driven,
// `#[ignore]`d integration tests driving the REGISTERED Base/Turbo generators through a
// `Conditioning::Reference` (strength ablation + monotone reference fidelity + prompt divergence),
// the candle mirror of `mlx-gen-boogu`'s sc-10191 validation.
#[cfg(test)]
mod img2img_validate;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::gen_core::{
    self, Conditioning, ConditioningKind, GenerationOutput, GenerationRequest, Generator, Image,
    LoadSpec, Modality, ModelDescriptor, PidWeights, Progress, Quant, WeightsSource,
};
use candle_transformers::models::z_image::vae::Encoder;

use pipeline::{Components, EditComponents};
use tokenizer::BooguTokenizer;

/// Registry id for the Base text-to-image variant (true-CFG).
pub const BOOGU_IMAGE_ID: &str = "boogu_image";
/// Registry id for the Turbo variant (DMD few-step, CFG-free).
pub const BOOGU_IMAGE_TURBO_ID: &str = "boogu_image_turbo";
/// Registry id for the instruction image-edit variant (single- or multi-reference TI2I).
pub const BOOGU_IMAGE_EDIT_ID: &str = "boogu_image_edit";

/// Patch(2)·ae_scale(8) = 16 — `patchify` requires latent dims divisible by this. Exposed as the
/// pinned-engine stride SceneWorks ties each advertised Boogu image bucket to (sc-12612), mirroring
/// `wan::config::SIZE_MULTIPLE_14B`. `validate` enforces exactly this value, so the const cannot
/// drift from the check.
pub const SIZE_MULTIPLE: u32 = 16;

/// Maximum width or height accepted for both output and raw Edit reference geometry.
const RES_MAX: u32 = 2048;

/// Maximum reference images the Edit lane accepts — the DiT's `image_index_embedding` row count (the
/// OmniGen2-lineage `[5, hidden]` parameter supports up to 5 distinct reference index slots).
const MAX_EDIT_REFERENCES: usize = 5;

/// The curated samplers the Turbo DMD student stays coherent under (the stochastic / re-noising
/// solvers — `lcm` most of all; real-weight survey sc-7491). The student was distilled against a
/// stochastic (re-noised) trajectory, so the curated stochastic solvers match its training regime;
/// the deterministic ODE solvers feed the few-step student out-of-regime latents, so they stay off
/// the menu. A selected name routes `render_turbo` through the unified `run_flow_sampler` over the
/// DMD σ grid (sc-9009); unset stays the byte-exact native DMD loop. Mirrors `mlx-gen-boogu`'s
/// `TURBO_SAMPLERS`.
const TURBO_SAMPLERS: &[&str] = &["lcm", "euler_ancestral", "dpmpp_sde"];

pub(crate) fn observe_component_precision(component: &str, device: &Device, dtype: DType) {
    candle_gen::execution::runtime(device, dtype);
    candle_gen::execution::policy(
        "boogu/component_precision",
        serde_json::json!({
            "component": component,
            "device": format!("{:?}", device.location()),
            "compute_dtype": format!("{dtype:?}"),
        }),
    );
}

/// Which Boogu sampler path a generator drives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Variant {
    /// Base — true-CFG text-to-image.
    Base,
    /// Turbo — CFG-free DMD few-step text-to-image.
    Turbo,
    /// Edit — TI2I (true-CFG) with one or more reference images VAE-encoded + vision-conditioned.
    Edit,
}

/// One fully admitted request conditioning contract. Constructed on the host before either resident
/// or staged component ownership is entered, then consumed by the matching route without re-tokenizing.
enum RequestPreflight {
    Base(pipeline::TextPreflight),
    Turbo(pipeline::TextPreflight),
    Edit(pipeline::EditPreflight),
}

/// A lazily-loaded Boogu generator. `Variant` selects the sampler path. The shared T2I components
/// load on the first `generate`; the Edit-only components (vision tower + VAE encoder) load lazily on
/// the first edit, so the T2I paths keep their footprint.
pub struct BooguGenerator {
    descriptor: ModelDescriptor,
    root: PathBuf,
    variant: Variant,
    device: Device,
    loaded_spec: LoadSpec,
    /// The `LoadSpec::pid` component captured at load (epic 7840 / sc-7853), threaded into the lazy
    /// component build so the PiD engine loads once alongside the base model. `None` when not opted in.
    pid_spec: Option<PidWeights>,
    components: Mutex<Option<Arc<Components>>>,
    edit_components: Mutex<Option<Arc<EditComponents>>>,
    /// Tiny host tokenizer used by every request admission before resident or staged component loads.
    /// The full component bundle retains its own device binding to materialize the admitted ids.
    preflight_tokenizer: Mutex<Option<Arc<BooguTokenizer>>>,
    /// Lazily-built, cached f32 VAE **encoder** for the Base/Turbo img2img latent-init path (sc-11786).
    /// Built on the **first img2img request only** — a pure txt2img (or Edit) workload never populates
    /// it. Distinct from [`EditComponents`]'s encoder so a plain img2img never loads the Edit vision
    /// tower. Accel-independent (no attention-dispatch toggle), so one cached instance serves every
    /// request. Mirrors Z-Image's `vae_encoder` cache.
    img2img_encoder: Mutex<Option<Arc<Encoder>>>,
    memory_strategy: Option<memory_strategy::PreparedMemory>,
    memory_admission: memory_strategy::AdmissionRegistry,
    /// Serializes warm and staged ownership. A staged request evicts all warm provider caches before
    /// loading its text phase and cannot race a resident request that would repopulate them.
    request_lock: Mutex<()>,
}

impl BooguGenerator {
    fn staged_boundary(
        &self,
        req: &GenerationRequest,
        phase: gen_core::MemoryPhase,
    ) -> gen_core::Result<()> {
        candle_gen::check_cancel(&req.cancel)?;
        if req
            .memory
            .is_some_and(|memory| memory.calibration_error_phase == Some(phase))
        {
            return Err(gen_core::Error::Msg(format!(
                "{}: injected memory-strategy calibration error at {phase:?}",
                self.descriptor.id
            )));
        }
        Ok(())
    }

    fn components(&self) -> gen_core::Result<Arc<Components>> {
        candle_gen::cached(&self.components, || {
            Ok(Arc::new(pipeline::load_components(
                &self.root,
                &self.device,
                self.pid_spec.as_ref(),
            )?))
        })
    }

    fn edit_components(&self) -> gen_core::Result<Arc<EditComponents>> {
        candle_gen::cached(&self.edit_components, || {
            Ok(Arc::new(pipeline::load_edit_components(
                &self.root,
                &self.device,
            )?))
        })
    }

    fn preflight_tokenizer(&self) -> gen_core::Result<Arc<BooguTokenizer>> {
        candle_gen::cached(&self.preflight_tokenizer, || {
            Ok(Arc::new(BooguTokenizer::from_snapshot(
                &self.root,
                &self.device,
                pipeline::MAX_TEXT_TOKENS,
            )?))
        })
    }

    /// The cached f32 VAE encoder for the img2img latent-init path (sc-11786), built on a miss. Only
    /// ever called when a Base/Turbo request carries a `Reference` at a strength yielding a non-empty
    /// denoise (`start_step > 0`), so a txt2img-only workload never builds it.
    fn img2img_encoder(&self) -> gen_core::Result<Arc<Encoder>> {
        candle_gen::cached(&self.img2img_encoder, || {
            Ok(Arc::new(pipeline::load_vae_encoder(
                &self.root,
                &self.device,
            )?))
        })
    }

    /// Resolve the Base/Turbo img2img latent-init (sc-11786): the single [`Conditioning::Reference`] +
    /// its strength-derived `start_step` (via [`pipeline::init_time_step`] over `default_steps`, which
    /// differs Base vs Turbo), VAE-encoding the reference to the clean init latent only when the strength
    /// yields a non-empty structure-preserving denoise (`start_step > 0`). Returns `(None, 0)` for a
    /// pure txt2img request — the render paths then stay byte-identical to the pre-sc-11786 path.
    fn img2img_init(
        &self,
        req: &GenerationRequest,
        default_steps: usize,
        run: Option<&gen_core::RenderRun<'_, '_>>,
    ) -> gen_core::Result<(Option<Tensor>, usize)> {
        let reference = pipeline::resolve_reference(req, self.descriptor.id)?;
        let steps = req.steps.map(|s| s as usize).unwrap_or(default_steps);
        let start_step = reference
            .map(|(_, strength)| pipeline::init_time_step(steps, Some(strength)))
            .unwrap_or(0);
        let (encode_w, encode_h) =
            run.map_or((req.width, req.height), |r| r.plan().phase_output_size(0));
        let clean = if start_step > 0 {
            let (image, _) = reference.expect("start_step > 0 implies a reference");
            let encoder = self.img2img_encoder()?;
            Some(pipeline::encode_reference(
                &encoder,
                image,
                encode_w,
                encode_h,
                &self.device,
            )?)
        } else {
            None
        };
        Ok((clean, start_step))
    }

    fn generate_staged(
        &self,
        req: &GenerationRequest,
        preflight: &RequestPreflight,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<Vec<Image>> {
        // Evict every reloadable warm cache before phase A. The request lock held by `generate`
        // makes this eviction and the subsequent staged body exclusive, so no concurrent resident
        // request can repopulate a cache between phases.
        *self
            .components
            .lock()
            .map_err(|_| gen_core::Error::Msg("boogu: poisoned warm component cache".into()))? =
            None;
        *self
            .edit_components
            .lock()
            .map_err(|_| gen_core::Error::Msg("boogu: poisoned warm edit cache".into()))? = None;
        *self
            .img2img_encoder
            .lock()
            .map_err(|_| gen_core::Error::Msg("boogu: poisoned warm reference cache".into()))? =
            None;

        let result = (|| {
            if req.cancel.is_cancelled() {
                return Err(gen_core::Error::Canceled);
            }
            on_progress(Progress::Loading(gen_core::LoadPhase::TextEncoder));
            self.staged_boundary(req, gen_core::MemoryPhase::Conditioning)?;
            let text = pipeline::load_staged_text(&self.root, &self.device)?;
            let encoded = match self.variant {
                Variant::Base | Variant::Turbo => {
                    let default_steps = if self.variant == Variant::Base {
                        pipeline::DEFAULT_STEPS
                    } else {
                        pipeline::DEFAULT_TURBO_STEPS
                    };
                    let active = pipeline::resolve_reference(req, self.descriptor.id)?.is_some_and(
                        |(_, strength)| {
                            pipeline::init_time_step(
                                req.steps.map(|s| s as usize).unwrap_or(default_steps),
                                Some(strength),
                            ) > 0
                        },
                    );
                    let encoder = active
                        .then(|| pipeline::load_vae_encoder(&self.root, &self.device))
                        .transpose()?;
                    if self.variant == Variant::Base {
                        let RequestPreflight::Base(preflight) = preflight else {
                            return Err(gen_core::Error::Msg(
                                "boogu base: crossed request preflight".into(),
                            ));
                        };
                        pipeline::stage_encode_base(
                            &text,
                            encoder.as_ref(),
                            req,
                            preflight,
                            pipeline::DEFAULT_STEPS,
                            &self.device,
                            on_progress,
                            run,
                        )?
                    } else {
                        let RequestPreflight::Turbo(preflight) = preflight else {
                            return Err(gen_core::Error::Msg(
                                "boogu turbo: crossed request preflight".into(),
                            ));
                        };
                        pipeline::stage_encode_turbo(
                            &text,
                            encoder.as_ref(),
                            req,
                            preflight,
                            &self.device,
                            on_progress,
                        )?
                    }
                }
                Variant::Edit => {
                    let references = resolve_edit_references(req)?;
                    let edit = pipeline::load_edit_components(&self.root, &self.device)?;
                    let RequestPreflight::Edit(preflight) = preflight else {
                        return Err(gen_core::Error::Msg(
                            "boogu edit: crossed request preflight".into(),
                        ));
                    };
                    pipeline::stage_encode_edit(
                        &text,
                        &edit,
                        req,
                        &references,
                        preflight,
                        &self.device,
                        on_progress,
                        run,
                    )?
                }
            };
            candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
            )
            .map_err(gen_core::Error::from)?;
            drop(text);
            if req.cancel.is_cancelled() {
                return Err(gen_core::Error::Canceled);
            }

            on_progress(Progress::Loading(gen_core::LoadPhase::Renderer));
            self.staged_boundary(req, gen_core::MemoryPhase::Denoise)?;
            let denoise = pipeline::load_staged_denoise(&self.root, &self.device)?;
            let latents = match self.variant {
                Variant::Base => pipeline::stage_denoise_base(
                    &denoise,
                    req,
                    encoded,
                    &self.device,
                    on_progress,
                    run,
                )?,
                Variant::Turbo => pipeline::stage_denoise_turbo(
                    &denoise,
                    req,
                    encoded,
                    &self.device,
                    on_progress,
                )?,
                Variant::Edit => pipeline::stage_denoise_edit(
                    &denoise,
                    req,
                    encoded,
                    &self.device,
                    on_progress,
                    run,
                )?,
            };
            candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
            )
            .map_err(gen_core::Error::from)?;
            drop(denoise);
            if req.cancel.is_cancelled() {
                return Err(gen_core::Error::Canceled);
            }
            self.staged_boundary(req, gen_core::MemoryPhase::Decode)?;
            let decode = pipeline::load_staged_decode(&self.root, &self.device, None)?;
            pipeline::stage_decode(&decode, req, self.descriptor.id, latents, on_progress, run)
                .map_err(gen_core::Error::backend)
        })();
        let cleanup = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
        )
        .map_err(gen_core::Error::from);
        match (result, cleanup) {
            (Err(error), _) => Err(error),
            (Ok(_), Err(error)) => Err(error),
            (Ok(images), Ok(())) => Ok(images),
        }
    }

    fn execute_generate(
        &self,
        req: &GenerationRequest,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        let _request = self.request_lock.lock().map_err(|_| {
            gen_core::Error::Msg(format!(
                "{}: poisoned request ownership lock",
                self.descriptor.id
            ))
        })?;
        self.validate(req)?;
        // Every token-bearing leg is admitted on the host before memory admission or any resident /
        // staged component load. Later phases consume the exact admitted ids rather than re-tokenizing.
        let tok = self.preflight_tokenizer()?;
        let preflight = match self.variant {
            Variant::Base => RequestPreflight::Base(
                pipeline::preflight_text(
                    &tok,
                    &req.prompt,
                    req.guidance.unwrap_or(pipeline::DEFAULT_GUIDANCE) != 1.0,
                )?
                .with_negative_prompt(&tok, req.negative_prompt.as_deref())?,
            ),
            Variant::Turbo => RequestPreflight::Turbo(
                pipeline::preflight_text(&tok, &req.prompt, req.guidance.unwrap_or(0.0) != 0.0)?
                    .with_negative_prompt(&tok, req.negative_prompt.as_deref())?,
            ),
            Variant::Edit => {
                let references = resolve_edit_references(req)?;
                RequestPreflight::Edit(
                    pipeline::preflight_edit(
                        &tok,
                        &references,
                        &req.prompt,
                        req.guidance.unwrap_or(pipeline::DEFAULT_GUIDANCE) != 1.0,
                    )?
                    .with_negative_prompt(&tok, req.negative_prompt.as_deref())?,
                )
            }
        };
        self.memory_admission.consume_for_generate(req)?;
        if let Some(memory) = &self.memory_strategy {
            memory.receipt.ensure_unchanged()?;
            if req.memory.is_some() {
                memory_strategy::validate_generation_request(self.descriptor.id, req)?;
            }
            if req.memory.is_some_and(|request| request.stage_residency)
                && !matches!(
                    memory
                        .contract
                        .capability(gen_core::MemoryStrategy::StagedResidency)
                        .map(|capability| &capability.support),
                    Some(gen_core::MemoryStrategySupport::Implemented)
                )
            {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: staged residency is outside this exact load receipt",
                    self.descriptor.id
                )));
            }
        } else if req.memory.is_some_and(|memory| {
            memory.stage_residency
                || memory.tile_vae_decode
                || memory.chunk_attention
                || memory.stream_transformer_blocks
        }) {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: optimized memory execution requires an exact artifact receipt",
                self.descriptor.id
            )));
        }
        if req.memory.is_some_and(|memory| memory.stage_residency) {
            return Ok(GenerationOutput::Images(self.generate_staged(
                req,
                &preflight,
                run,
                on_progress,
            )?));
        }
        let comps = self.components()?;
        let images = match self.variant {
            Variant::Turbo => {
                let RequestPreflight::Turbo(preflight) = &preflight else {
                    return Err(gen_core::Error::Msg(
                        "boogu turbo: crossed request preflight".into(),
                    ));
                };
                // img2img latent-init (sc-11786): a single `Reference` seeds the few-step DMD denoise
                // from the VAE-encoded reference; no reference (or strength→start 0) stays pure txt2img.
                let (clean, start_step) =
                    self.img2img_init(req, pipeline::DEFAULT_TURBO_STEPS, None)?;
                pipeline::render_turbo(
                    &comps,
                    req,
                    preflight,
                    clean.as_ref(),
                    start_step,
                    &self.device,
                    on_progress,
                )?
            }
            Variant::Base => {
                let RequestPreflight::Base(preflight) = &preflight else {
                    return Err(gen_core::Error::Msg(
                        "boogu base: crossed request preflight".into(),
                    ));
                };
                // img2img latent-init (sc-11786): a single `Reference` seeds the true-CFG denoise from
                // the VAE-encoded reference; no reference (or strength→start 0) stays pure txt2img.
                let (clean, start_step) = self.img2img_init(req, pipeline::DEFAULT_STEPS, run)?;
                pipeline::render_base(
                    &comps,
                    req,
                    preflight,
                    clean.as_ref(),
                    start_step,
                    &self.device,
                    on_progress,
                    run,
                )?
            }
            Variant::Edit => {
                let RequestPreflight::Edit(preflight) = &preflight else {
                    return Err(gen_core::Error::Msg(
                        "boogu edit: crossed request preflight".into(),
                    ));
                };
                let references = resolve_edit_references(req)?;
                let edit = self.edit_components()?;
                pipeline::render_edit(
                    &comps,
                    &edit,
                    req,
                    &references,
                    preflight,
                    &self.device,
                    on_progress,
                    run,
                )?
            }
        };
        Ok(GenerationOutput::Images(images))
    }
}

pub(crate) fn validate_request(
    desc: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<()> {
    let id = desc.id;
    desc.capabilities.validate_request(id, req)?;
    let (default, off) = if id == BOOGU_IMAGE_TURBO_ID {
        (0.0, 0.0)
    } else {
        (pipeline::DEFAULT_GUIDANCE, 1.0)
    };
    if req
        .negative_prompt
        .as_ref()
        .is_some_and(|prompt| !prompt.trim().is_empty())
        && req.guidance.unwrap_or(default) == off
    {
        return Err(gen_core::Error::Msg(format!(
            "{id}: a negative prompt requires CFG"
        )));
    }

    if req.prompt.trim().is_empty() {
        return Err(gen_core::Error::Msg(format!(
            "{id}: prompt must not be empty"
        )));
    }
    if req.steps == Some(0) {
        return Err(gen_core::Error::Msg(format!("{id}: steps must be >= 1")));
    }
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(gen_core::Error::Msg(format!(
            "{id}: width/height must be multiples of {SIZE_MULTIPLE} (got {}x{})",
            req.width, req.height
        )));
    }
    if id == BOOGU_IMAGE_EDIT_ID {
        resolve_edit_references(req)?;
    } else {
        pipeline::resolve_reference(req, id)?;
    }
    if let Some(low_res) = &req.features.low_res_start {
        if id == BOOGU_IMAGE_TURBO_ID {
            return Err(gen_core::Error::Unsupported(format!(
                "{id}: low_res_start is not supported on the Boogu Turbo DMD student path (ENG-5)"
            )));
        }
        if id == BOOGU_IMAGE_EDIT_ID {
            return Err(gen_core::Error::Unsupported(format!(
                "{id}: low_res_start conflicts with pass-0 edit conditioning"
            )));
        }
        let steps = req
            .steps
            .map(|s| s as usize)
            .unwrap_or(pipeline::DEFAULT_STEPS);
        let native = pipeline::base_native_sigmas(steps);
        let sigmas = candle_gen::resolve_flow_schedule_with_shift(
            req.scheduler.as_deref(),
            req.scheduler_shift,
            pipeline::base_shift_mu(),
            steps,
            &native,
        )?;
        let start_step = pipeline::resolve_reference(req, id)?
            .map(|(_, strength)| pipeline::init_time_step(steps, Some(strength)))
            .unwrap_or(0);
        let start = start_step.min(sigmas.len().saturating_sub(1));
        let executed_steps = sigmas[start..].len().saturating_sub(1);
        low_res.resolve_for_descriptor(desc, req, executed_steps, SIZE_MULTIPLE)?;
    }
    Ok(())
}

/// Compile a weights-free [`gen_core::RenderPlan`] for Candle Boogu Base (`boogu_image`) or Edit (`boogu_image_edit`).
pub fn compile_trajectory_for(
    desc: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<gen_core::RenderPlan> {
    if desc.id == BOOGU_IMAGE_TURBO_ID {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: RenderPlan compilation is not supported on the Boogu Turbo DMD student path (ENG-5)",
            desc.id
        )));
    }
    validate_request(desc, req)?;
    let steps = req
        .steps
        .map(|s| s as usize)
        .unwrap_or(pipeline::DEFAULT_STEPS);
    let guidance = req.guidance.unwrap_or(pipeline::DEFAULT_GUIDANCE);
    let solver = gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());
    let native = pipeline::base_native_sigmas(steps);
    let sigmas = candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        pipeline::base_shift_mu(),
        steps,
        &native,
    )?;
    let start_step = if desc.id == BOOGU_IMAGE_EDIT_ID {
        0
    } else {
        pipeline::resolve_reference(req, desc.id)?
            .map(|(_, strength)| pipeline::init_time_step(steps, Some(strength)))
            .unwrap_or(0)
    };
    let start = start_step.min(sigmas.len().saturating_sub(1));
    let denoise_sigmas = sigmas[start..].to_vec();
    let executed_steps = denoise_sigmas.len().saturating_sub(1);
    let pass = gen_core::render::PackedImagePass {
        pixel_stride: SIZE_MULTIPLE,
        token_width: 64,
        sampler: solver.name(),
        guidance,
        sigmas: denoise_sigmas,
        executed_steps,
        capture_sigma: 0.0,
    };
    if desc.id == BOOGU_IMAGE_ID && req.conditioning.is_empty() {
        gen_core::RenderPlan::base_image(desc, req, pass)
    } else {
        gen_core::RenderPlan::packed_image_trajectory(desc, req, pass)
    }
}

fn validate_plan_load_spec(spec: &LoadSpec, id: &str) -> gen_core::Result<()> {
    if matches!(spec.weights, WeightsSource::File(_)) {
        return Err(gen_core::Error::Msg(format!(
            "{id} expects a snapshot directory (mllm/ transformer/ vae/), not a single .safetensors file"
        )));
    }
    if !spec.adapters.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "candle {id} does not accept user LoRA/LoKr adapters"
        )));
    }
    if spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.ip_adapter.is_some()
        || spec.identity.is_some()
        || spec.text_encoder.is_some()
        || !spec.components.is_empty()
    {
        return Err(gen_core::Error::Unsupported(format!(
            "candle {id} does not support ControlNet / IP-Adapter overlays"
        )));
    }
    Ok(())
}

/// Pre-load [`gen_core::RenderPlanRegistration`] compiler for Candle `boogu_image`.
pub fn compile_render_plan(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    validate_plan_load_spec(spec, BOOGU_IMAGE_ID)?;
    compile_trajectory_for(&descriptor(), req).map(|plan| Some(plan.bind_load(spec)))
}

/// Pre-load [`gen_core::RenderPlanRegistration`] compiler for Candle `boogu_image_edit`.
pub fn compile_edit_render_plan(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    validate_plan_load_spec(spec, BOOGU_IMAGE_EDIT_ID)?;
    compile_trajectory_for(&descriptor_edit(), req).map(|plan| Some(plan.bind_load(spec)))
}

impl Generator for BooguGenerator {
    fn generate_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture(self, req, on_progress)
    }

    fn generate_planned_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        plan: &gen_core::RenderPlan,
        scope: Option<&mut dyn gen_core::MemoryRequestScope>,
        on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_planned_with(self, req, plan, scope, on_progress, || {})
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        self.memory_strategy.as_ref().map(|memory| &memory.contract)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        let Some(memory) = &self.memory_strategy else {
            return gen_core::MemorySafetyDecision::Reject {
                reason: format!("{} has no exact Boogu artifact receipt", self.descriptor.id),
            };
        };
        if let Err(error) = memory.receipt.ensure_unchanged() {
            self.memory_admission.clear_approval();
            return gen_core::MemorySafetyDecision::rejected(error);
        }
        match memory_strategy::safety_check(
            self.descriptor.id,
            &memory.contract,
            gen_core::MemoryNumericTier {
                precision: gen_core::Precision::Bf16,
                quant: memory.receipt.tier,
                component_precision_floors: &[],
            },
            context,
        ) {
            gen_core::MemorySafetyDecision::Accept => {
                gen_core::MemorySafetyDecision::from_validation(
                    self.memory_admission.approve(context),
                )
            }
            reject => {
                self.memory_admission.clear_approval();
                reject
            }
        }
    }

    fn begin_memory_strategy_request(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::Result<Option<Box<dyn gen_core::MemoryRequestScope + '_>>> {
        let memory = self.memory_strategy.as_ref().ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "{} has no exact Boogu artifact receipt",
                self.descriptor.id
            ))
        })?;
        memory.receipt.ensure_unchanged()?;
        memory_strategy::begin_request(
            self.descriptor.id,
            &memory.contract,
            gen_core::MemoryNumericTier {
                precision: gen_core::Precision::Bf16,
                quant: memory.receipt.tier,
                component_precision_floors: &[],
            },
            self.device.clone(),
            context,
            self.memory_admission.clone(),
        )
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        validate_request(&self.descriptor, req)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        if self.variant == Variant::Turbo {
            return self.execute_generate(req, None, on_progress);
        }
        self.generate_with_report(req, on_progress)?
            .output
            .ok_or_else(|| gen_core::Error::Msg("Boogu render produced no images".into()))
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        if self.variant == Variant::Turbo {
            let output = self.execute_generate(req, None, on_progress)?;
            return Ok(gen_core::GenerationReport::from_output(output));
        }
        let plan = compile_trajectory_for(&self.descriptor, req)?;
        self.generate_planned(req, &plan, None, on_progress)
    }

    fn generate_planned(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        scope: Option<&mut dyn gen_core::MemoryRequestScope>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        if self.variant == Variant::Turbo {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: planned execution is not supported on the Boogu Turbo DMD student path (ENG-5)",
                self.descriptor.id
            )));
        }
        self.validate(req)?;
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&gen_core::RenderLoadBinding::from_spec(&self.loaded_spec))?;
        let run = gen_core::RenderRun::new(plan, &req.cancel, scope);
        let output = self.execute_generate(req, Some(&run), on_progress)?;
        let mut report = gen_core::GenerationReport::from_output(output);
        report.low_res_start = plan.low_res_start_execution_report("bf16", 2, "base_dit")?;
        Ok(report)
    }
}

/// The img2img/instruction-edit source images, in order — collected from both
/// [`Conditioning::Reference`] (single) and [`Conditioning::MultiReference`] (multi). At least one and
/// at most [`MAX_EDIT_REFERENCES`] (the DiT's `image_index_embedding` row count) is required; zero or
/// more than the cap is an error.
fn resolve_edit_references(req: &GenerationRequest) -> gen_core::Result<Vec<&Image>> {
    // Preserve the typed strength failure independently of cardinality: scan the whole request for
    // the edit-inert field before performing the bounded count pass.
    for c in &req.conditioning {
        if let Conditioning::Reference {
            strength: Some(_), ..
        } = c
        {
            return Err(gen_core::Error::Unsupported(
                "boogu_image_edit: per-reference strength is not supported for instruction edit; \
                 omit conditioning.reference.strength"
                    .into(),
            ));
        }
    }

    // Count first, checking every cumulative MultiReference length before allocating/extending the
    // flattened vector. A pathological list can therefore never cause a large pointer allocation.
    let mut count = 0usize;
    for c in &req.conditioning {
        let add = match c {
            Conditioning::Reference { .. } => 1,
            Conditioning::MultiReference { images } => images.len(),
            _ => 0,
        };
        count = count.checked_add(add).ok_or_else(|| {
            gen_core::Error::Msg("boogu_image_edit: reference image count overflow".into())
        })?;
        if count > MAX_EDIT_REFERENCES {
            return Err(gen_core::Error::Msg(format!(
                "boogu_image_edit: at most {MAX_EDIT_REFERENCES} reference images are supported (got {count})"
            )));
        }
    }
    if count == 0 {
        return Err(gen_core::Error::Msg(
            "boogu_image_edit: an instruction edit requires at least one source reference image"
                .into(),
        ));
    }

    let mut refs: Vec<&Image> = Vec::with_capacity(count);
    for c in &req.conditioning {
        match c {
            Conditioning::Reference { image, .. } => refs.push(image),
            Conditioning::MultiReference { images } => refs.extend(images.iter()),
            _ => {}
        }
    }
    debug_assert_eq!(refs.len(), count);
    for (index, image) in refs.iter().enumerate() {
        validate_edit_reference(index, image)?;
    }
    Ok(refs)
}

/// Validate one Edit source at the public generator boundary, before the request can enter either
/// the vision encoder or the raw-resolution VAE/DiT spatial path. References retain their own
/// geometry but must fit the advertised Boogu envelope, the patch/VAE stride, and the RGB8 carrier
/// contract.
fn validate_edit_reference(index: usize, image: &Image) -> gen_core::Result<()> {
    if image.width == 0 || image.height == 0 {
        return Err(gen_core::Error::Msg(format!(
            "boogu_image_edit: reference {index} must have non-zero dimensions (got {}x{})",
            image.width, image.height
        )));
    }
    if image.width > RES_MAX || image.height > RES_MAX {
        return Err(gen_core::Error::Msg(format!(
            "boogu_image_edit: reference {index} {}x{} exceeds the {RES_MAX}x{RES_MAX} reference envelope",
            image.width, image.height
        )));
    }
    if !image.width.is_multiple_of(SIZE_MULTIPLE) || !image.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(gen_core::Error::Msg(format!(
            "boogu_image_edit: reference {index} dimensions must be multiples of {SIZE_MULTIPLE} (got {}x{})",
            image.width, image.height
        )));
    }
    let expected = gen_core::imageops::checked_image_buffer_len(
        image.width as usize,
        image.height as usize,
        3,
    )
    .ok_or_else(|| {
        gen_core::Error::Msg(format!(
            "boogu_image_edit: reference {index} RGB8 dimensions overflow host size"
        ))
    })?;
    if image.pixels.len() != expected {
        return Err(gen_core::Error::Msg(format!(
            "boogu_image_edit: reference {index} RGB8 buffer has {} bytes; expected {expected} for {}x{}x3",
            image.pixels.len(),
            image.width,
            image.height
        )));
    }
    Ok(())
}

/// Primary typed route declaration for Candle Boogu Base (`SW-6979`, `REG-1`).
pub(crate) fn route_base() -> gen_core::RouteRecord {
    gen_core::RouteRecord {
        route_id: BOOGU_IMAGE_ID,
        family: "boogu",
        backend: "candle",
        modality: Modality::Image,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new("qwen3_vl_8b", None)],
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                // Base/Turbo are text-to-image, and a single `Reference` opts them into img2img
                // latent-init (sc-11786): VAE-encode the reference + noise-blend at a
                // strength-derived start step. The multi-image instruction-edit path is the Edit
                // checkpoint's (`route_edit`).
                kinds: vec![ConditioningKind::Reference],
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: true,
                modules: vec![],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                // Base is rectified-flow Euler over the static-shift schedule, routed through the
                // unified curated-sampler framework (epic 7114).
                samplers: candle_gen::curated_sampler_names(),
                schedulers: candle_gen::curated_scheduler_names(),
                guidance_methods: vec![],
                supports_guidance: true,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                requires_sigma_shift: false,
                supports_h3_image_sampler: false,
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("boogu_mmdit").with_low_res_start(),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("flux1_ae"),
                output_latent_space: Some(&candle_gen::gen_core::FLUX1_LATENT_SPACE),
                pixel_stride: Some(SIZE_MULTIPLE),
                token_width: Some(64),
                supports_diffusion_decoder: false,
            },
            upsamplers: gen_core::UpsamplerSurface {
                components: vec!["pid_decoder"],
                max_temporal_upsample_rounds: 0,
            },
            adapters: gen_core::AdapterSurface::unsupported(),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["qwen3_vl_8b"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["boogu_mmdit"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["flux1_ae"],
                        false,
                    ),
                ],
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                // sc-9607: advertise the packed tiers so the worker's A-B quant toggle engages
                // off-Mac.
                supported_quants: &[Quant::Q4, Quant::Q8],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                ..Default::default()
            },
            output: gen_core::OutputSurface {
                // All three registered routes emit one latent preview per outer denoise step. Base
                // and Edit use the shared flow driver; Turbo additionally covers its default native
                // DMD loop.
                preview: gen_core::PreviewSupport::LatentProjection,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: 256,
            max_size: RES_MAX,
            size_floor: gen_core::SizeFloor::RangeChecked,
            supported_steps: gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: 8,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(pipeline::DEFAULT_STEPS as u32),
            guidance: Some(pipeline::DEFAULT_GUIDANCE),
            sampler: Some("euler"),
            schedule: None,
            shift: Some(pipeline::base_shift_mu()),
            strength: None,
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings: gen_core::RouteBindings::generator(descriptor, load)
            .with_render_plan(compile_render_plan)
            .with_memory_registration(BASE_MEMORY_REGISTRATION)
            .with_memory_fixture(
                gen_core::candle_memory_contract_surface_specs,
                memory_strategy::weights_free_base,
            )
            .with_memory_behavior_registration(BASE_MEMORY_BEHAVIOR),
    }
}

/// Primary typed route declaration for Candle Boogu Turbo (`SW-6979`, `REG-1`).
pub(crate) fn route_turbo() -> gen_core::RouteRecord {
    let mut route = route_base();
    route.route_id = BOOGU_IMAGE_TURBO_ID;
    route.structure.sampling.samplers = TURBO_SAMPLERS.to_vec();
    route.structure.denoiser = gen_core::ModelBinding::family_driver(
        gen_core::FamilyDriverSpec::new(pipeline::turbo_dmd_driver_support()),
    );
    route.defaults.steps = Some(pipeline::DEFAULT_TURBO_STEPS as u32);
    route.defaults.guidance = Some(0.0);
    route.defaults.sampler = None;
    route.bindings = gen_core::RouteBindings::generator(descriptor_turbo, load_turbo)
        .with_memory_registration(TURBO_MEMORY_REGISTRATION)
        .with_memory_fixture(
            gen_core::candle_memory_contract_surface_specs,
            memory_strategy::weights_free_turbo,
        )
        .with_memory_behavior_registration(TURBO_MEMORY_BEHAVIOR);
    route
}

/// Primary typed route declaration for Candle Boogu Edit (`SW-6979`, `REG-1`).
pub(crate) fn route_edit() -> gen_core::RouteRecord {
    let mut route = route_base();
    route.route_id = BOOGU_IMAGE_EDIT_ID;
    route.structure.conditioning.kinds = vec![
        ConditioningKind::Reference,
        ConditioningKind::MultiReference,
    ];
    route.structure.conditioning.pass0_requirement =
        gen_core::Pass0ConditioningRequirement::RequiresEdit;
    route.structure.conditioning.modules = vec!["qwen3_vl_vision"];
    route.structure.denoiser =
        gen_core::ModelBinding::family_model(gen_core::FamilyModelSpec::new("boogu_mmdit"));
    route.bindings = gen_core::RouteBindings::generator(descriptor_edit, load_edit)
        .with_render_plan(compile_edit_render_plan)
        .with_memory_registration(EDIT_MEMORY_REGISTRATION)
        .with_memory_fixture(
            gen_core::candle_memory_contract_surface_specs,
            memory_strategy::weights_free_edit,
        )
        .with_memory_behavior_registration(EDIT_MEMORY_BEHAVIOR);
    route
}

/// Boogu Base descriptor, computed from `route_base`.
pub fn descriptor() -> ModelDescriptor {
    route_base().compute_descriptor()
}

/// Boogu Turbo descriptor, computed from `route_turbo`.
pub fn descriptor_turbo() -> ModelDescriptor {
    route_turbo().compute_descriptor()
}

/// Boogu Edit descriptor, computed from `route_edit`.
pub fn descriptor_edit() -> ModelDescriptor {
    route_edit().compute_descriptor()
}

fn build(
    spec: &LoadSpec,
    descriptor: ModelDescriptor,
    variant: Variant,
) -> gen_core::Result<Box<dyn Generator>> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => {
            return Err(gen_core::Error::Msg(format!(
                "{} expects a snapshot directory (mllm/ transformer/ vae/), not a single \
                 .safetensors file",
                descriptor.id
            )));
        }
    };
    if !spec.adapters.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "candle {} does not accept user LoRA/LoKr adapters",
            descriptor.id
        )));
    }
    // sc-9607: `spec.quantize` (Q4/Q8) is ACCEPTED and no-ops — the resolved per-tier turnkey is
    // already MLX-packed and `loader::linear_detect` builds each `QLinear::Quantized` straight from the
    // packed parts (sc-9410, group-size-aware), so no on-the-fly quant pass runs. Advertising
    // `supported_quants` lets the worker's A-B tier toggle engage; the requested quant is recipe-only.
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "candle {} does not support ControlNet / IP-Adapter overlays",
            descriptor.id
        )));
    }
    let memory_strategy =
        if root.exists() && memory_strategy::canonical_load_identity(descriptor.id, spec) {
            Some(memory_strategy::PreparedMemory::prepare(
                descriptor.id,
                spec,
            )?)
        } else {
            // Imported/custom snapshots retain the historical resident loader without an eager digest
            // pass. They have no optimized contract, and a direct optimized request fails closed.
            None
        };
    let device = candle_gen::default_device()?;
    let memory_admission = memory_strategy::AdmissionRegistry::new(descriptor.id);
    Ok(Box::new(BooguGenerator {
        descriptor,
        root,
        variant,
        device,
        loaded_spec: spec.clone(),
        // PiD is an optional aux decoder (epic 7840 / sc-7853): capture the load-spec component (if
        // any) so the lazy component build loads the engine once. Unlike adapters/control above, it is
        // not rejected — `None` simply keeps the byte-exact native-VAE path.
        pid_spec: spec.pid.clone(),
        components: Mutex::new(None),
        edit_components: Mutex::new(None),
        preflight_tokenizer: Mutex::new(None),
        img2img_encoder: Mutex::new(None),
        memory_strategy,
        memory_admission,
        request_lock: Mutex::new(()),
    }))
}

/// Construct a lazy candle Boogu **Base** generator. `spec.weights` must be a [`WeightsSource::Dir`]
/// pointing at a candle-readable (bf16) Boogu snapshot (`mllm/ transformer/ vae/`).
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    build(spec, descriptor(), Variant::Base)
}

/// Construct a lazy candle Boogu **Turbo** generator (DMD few-step, CFG-free).
pub fn load_turbo(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    build(spec, descriptor_turbo(), Variant::Turbo)
}

/// Construct a lazy candle Boogu **Edit** generator (single-reference TI2I, true-CFG).
pub fn load_edit(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    build(spec, descriptor_edit(), Variant::Edit)
}

pub const BASE_RENDER_PLAN_REGISTRATION: gen_core::RenderPlanRegistration =
    gen_core::RenderPlanRegistration {
        provider_id: BOOGU_IMAGE_ID,
        compile: compile_render_plan,
    };

pub const EDIT_RENDER_PLAN_REGISTRATION: gen_core::RenderPlanRegistration =
    gen_core::RenderPlanRegistration {
        provider_id: BOOGU_IMAGE_EDIT_ID,
        compile: compile_edit_render_plan,
    };

/// Add all Candle Boogu providers to an explicit media registry builder via one-call
/// [`ProviderRegistryBuilder::register_route`](candle_gen::gen_core::ProviderRegistryBuilder::register_route)
/// (`SW-6979`, `REG-1`).
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_route(route_base())
        .register_route(route_turbo())
        .register_route(route_edit())
}

pub fn register_memory_contract_surfaces(
    registry: gen_core::ProviderRegistryBuilder,
) -> gen_core::ProviderRegistryBuilder {
    registry
        .register_memory_strategy(BASE_MEMORY_REGISTRATION)
        .register_memory_contract_fixture(gen_core::MemoryContractFixtureRegistration {
            surface_specs: gen_core::candle_memory_contract_surface_specs,
            provider_id: BOOGU_IMAGE_ID,
            contract: memory_strategy::weights_free_base,
        })
        .register_memory_strategy(TURBO_MEMORY_REGISTRATION)
        .register_memory_contract_fixture(gen_core::MemoryContractFixtureRegistration {
            surface_specs: gen_core::candle_memory_contract_surface_specs,
            provider_id: BOOGU_IMAGE_TURBO_ID,
            contract: memory_strategy::weights_free_turbo,
        })
        .register_memory_strategy(EDIT_MEMORY_REGISTRATION)
        .register_memory_contract_fixture(gen_core::MemoryContractFixtureRegistration {
            surface_specs: gen_core::candle_memory_contract_surface_specs,
            provider_id: BOOGU_IMAGE_EDIT_ID,
            contract: memory_strategy::weights_free_edit,
        })
}

const BASE_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: BOOGU_IMAGE_ID,
    contract: memory_strategy::registered_base,
    safety_check: memory_strategy::registered_safety_check,
};
const TURBO_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: BOOGU_IMAGE_TURBO_ID,
    contract: memory_strategy::registered_turbo,
    safety_check: memory_strategy::registered_safety_check,
};
const EDIT_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: BOOGU_IMAGE_EDIT_ID,
    contract: memory_strategy::registered_edit,
    safety_check: memory_strategy::registered_safety_check,
};

const BASE_MEMORY_BEHAVIOR: gen_core::MemoryBehaviorRegistration =
    gen_core::MemoryBehaviorRegistration {
        provider_id: BOOGU_IMAGE_ID,
        valid_fixtures: memory_strategy::valid_fixtures,
        begin_request: memory_strategy::registered_begin,
    };
const TURBO_MEMORY_BEHAVIOR: gen_core::MemoryBehaviorRegistration =
    gen_core::MemoryBehaviorRegistration {
        provider_id: BOOGU_IMAGE_TURBO_ID,
        valid_fixtures: memory_strategy::valid_fixtures,
        begin_request: memory_strategy::registered_begin,
    };
const EDIT_MEMORY_BEHAVIOR: gen_core::MemoryBehaviorRegistration =
    gen_core::MemoryBehaviorRegistration {
        provider_id: BOOGU_IMAGE_EDIT_ID,
        valid_fixtures: memory_strategy::valid_fixtures,
        begin_request: memory_strategy::registered_begin,
    };

/// Build the complete explicit Candle Boogu provider catalog.
pub fn provider_registry() -> candle_gen::gen_core::Result<candle_gen::gen_core::ProviderRegistry> {
    register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new()).build()
}

#[cfg(test)]
mod sw6979_route_conformance_tests {
    #[test]
    fn sw6979_route_records_pass_tier0_conformance() {
        let registry = super::provider_registry().unwrap();
        assert_eq!(registry.route_records().len(), 3);
        assert!(
            registry.route_conformance_errors().is_empty(),
            "route conformance errors: {:?}",
            registry.route_conformance_errors()
        );
        assert!(
            registry.descriptor_conformance_errors().is_empty(),
            "descriptor conformance errors: {:?}",
            registry.descriptor_conformance_errors()
        );
    }
}

#[cfg(test)]
mod explicit_registry_tests {
    #[test]
    fn explicit_catalog_has_stable_surface() {
        let registry = super::provider_registry().unwrap();
        let explicit: Vec<String> = registry
            .generators()
            .map(|registration| (registration.descriptor)().id.to_string())
            .collect();

        assert_eq!(
            explicit,
            ["boogu_image", "boogu_image_turbo", "boogu_image_edit"]
        );
    }

    /// The registry-level memory lifecycle seams must be reachable on a build with no CUDA
    /// feature: building the provider catalog is contract-only (no device, no weights), so
    /// `register_providers` publishes the memory-strategy, weights-free contract-fixture and
    /// memory-behavior rows on every platform. Gating these behind `cuda` left registry
    /// lifecycle conformance running on no CPU CI configuration at all.
    #[test]
    fn register_providers_publishes_memory_lifecycle_seams_without_cuda() {
        let registry = super::provider_registry().unwrap();

        let strategies: Vec<&str> = registry
            .memory_strategy_registrations()
            .map(|registration| registration.provider_id)
            .collect();
        let fixtures: Vec<&str> = registry
            .memory_contract_fixture_registrations()
            .map(|registration| registration.provider_id)
            .collect();
        let behaviors: Vec<&str> = registry
            .memory_behavior_registrations()
            .map(|registration| registration.provider_id)
            .collect();

        assert_eq!(
            strategies,
            ["boogu_image", "boogu_image_turbo", "boogu_image_edit"]
        );
        assert_eq!(
            fixtures,
            ["boogu_image", "boogu_image_turbo", "boogu_image_edit"]
        );
        assert_eq!(
            behaviors,
            ["boogu_image", "boogu_image_turbo", "boogu_image_edit"]
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consumed_component_precision_changes_completed_identity() {
        let report = |dit_dtype| {
            candle_gen::execution::capture_direct(
                &descriptor(),
                &gen_core::CancelFlag::default(),
                || {
                    candle_gen::execution::rng_scheme("precision-fixture");
                    candle_gen::execution::draw("initial_noise", 7, 0);
                    candle_gen::execution::without_schedule("fixture", "single-step", "flow");
                    candle_gen::execution::policy("decoder", serde_json::json!("fixture"));
                    observe_component_precision("text_encoder", &Device::Cpu, DType::F32);
                    observe_component_precision("dit", &Device::Cpu, dit_dtype);
                    observe_component_precision("vae", &Device::Cpu, DType::F32);
                    Ok(GenerationOutput::Images(vec![Image {
                        width: 1,
                        height: 1,
                        pixels: vec![0; 3],
                    }]))
                },
            )
            .unwrap()
            .execution
            .resolved()
            .unwrap()
            .quality_policy
            .clone()
        };
        let bf16 = report(DType::BF16);
        let f32 = report(DType::F32);
        assert_ne!(bf16, f32);
        let gen_core::generator::ExecutionFact::Resolved { value } = bf16 else {
            panic!("completed precision policy must resolve")
        };
        assert_eq!(
            value["operations"]["boogu/component_precision"][1]["value"]["component"],
            "dit"
        );
        assert_eq!(
            value["operations"]["boogu/component_precision"][1]["value"]["compute_dtype"],
            "BF16"
        );
        assert_eq!(
            value["operations"]["boogu/component_precision"][1]["value"]["device"],
            "Cpu"
        );
        assert_eq!(
            value["operations"]["boogu/component_precision"][0]["value"]["component"],
            "text_encoder"
        );
        assert_eq!(
            value["operations"]["boogu/component_precision"][2]["value"]["component"],
            "vae"
        );
    }

    fn write_tiny_tokenizer(root: &std::path::Path, overlong_negative: bool) {
        let mllm = root.join("mllm");
        std::fs::create_dir_all(&mllm).unwrap();
        let literals = [
            "<|im_start|>",
            "<|im_end|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|image_pad|>",
        ];
        let mut vocab = serde_json::Map::new();
        vocab.insert("<unk>".into(), serde_json::json!(0));
        let added = literals
            .iter()
            .enumerate()
            .map(|(index, literal)| {
                let id = index + 1;
                vocab.insert((*literal).into(), serde_json::json!(id));
                serde_json::json!({
                    "id": id,
                    "content": literal,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true
                })
            })
            .collect::<Vec<_>>();
        vocab.insert("burst".into(), serde_json::json!(literals.len() + 1));
        let normalizer = overlong_negative.then(|| {
            serde_json::json!({
                "type": "Replace",
                "pattern": { "String": "Describe" },
                "content": "burst ".repeat(pipeline::MAX_TEXT_TOKENS + 1)
            })
        });
        let fixture = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": normalizer,
            "pre_tokenizer": { "type": "Whitespace" },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "<unk>" }
        });
        std::fs::write(
            mllm.join("tokenizer.json"),
            serde_json::to_vec(&fixture).unwrap(),
        )
        .unwrap();
    }

    fn write_tiny_edit_tokenizer(root: &std::path::Path) {
        write_tiny_tokenizer(root, false);
    }

    fn weights_free_generator_for(variant: Variant) -> BooguGenerator {
        let descriptor = match variant {
            Variant::Base => descriptor(),
            Variant::Turbo => descriptor_turbo(),
            Variant::Edit => descriptor_edit(),
        };
        let provider_id = descriptor.id;
        BooguGenerator {
            descriptor,
            root: PathBuf::from("/nonexistent"),
            loaded_spec: LoadSpec::new(WeightsSource::Dir(PathBuf::from("/nonexistent"))),
            variant,
            device: Device::Cpu,
            pid_spec: None,
            components: Mutex::new(None),
            edit_components: Mutex::new(None),
            preflight_tokenizer: Mutex::new(None),
            img2img_encoder: Mutex::new(None),
            memory_strategy: None,
            memory_admission: memory_strategy::AdmissionRegistry::new(provider_id),
            request_lock: Mutex::new(()),
        }
    }

    fn weights_free_generator() -> BooguGenerator {
        weights_free_generator_for(Variant::Base)
    }

    fn boundary_image(width: u32, height: u32) -> Image {
        Image {
            width,
            height,
            pixels: vec![0; width as usize * height as usize * 3],
        }
    }

    fn boundary_request() -> GenerationRequest {
        GenerationRequest {
            prompt: "edit".into(),
            width: 512,
            height: 512,
            ..Default::default()
        }
    }

    fn assert_no_heavy_cache(generator: &BooguGenerator) {
        assert!(candle_gen::lock_recover(&generator.components).is_none());
        assert!(candle_gen::lock_recover(&generator.edit_components).is_none());
        assert!(candle_gen::lock_recover(&generator.img2img_encoder).is_none());
    }

    /// Mutation-sensitive production route table: ordinary positive and CFG-negative ids must be
    /// rejected by the registered generator before either resident or staged ownership can populate
    /// a text tower, DiT, VAE, or vision-tower cache. The synthetic tokenizer expands only the fixed
    /// negative system prompt, so the negative rows cannot accidentally pass by rechecking positive.
    #[test]
    fn ordinary_text_preflight_precedes_every_component_route() {
        for staged in [false, true] {
            let positive_root = tempfile::tempdir().unwrap();
            write_tiny_tokenizer(positive_root.path(), false);
            for variant in [Variant::Base, Variant::Turbo] {
                let mut generator = weights_free_generator_for(variant);
                generator.root = positive_root.path().to_path_buf();
                let request = GenerationRequest {
                    prompt: "<|image_pad|>".repeat(pipeline::MAX_TEXT_TOKENS + 1),
                    memory: staged.then(|| gen_core::GenerationMemory {
                        stage_residency: true,
                        ..Default::default()
                    }),
                    ..boundary_request()
                };
                let error = generator
                    .generate(&request, &mut |_| {})
                    .unwrap_err()
                    .to_string();
                assert!(
                    error.contains("max_text_tokens=1280"),
                    "{variant:?}: {error}"
                );
                assert_no_heavy_cache(&generator);
            }

            let negative_root = tempfile::tempdir().unwrap();
            write_tiny_tokenizer(negative_root.path(), true);
            for variant in [Variant::Base, Variant::Edit] {
                let mut generator = weights_free_generator_for(variant);
                generator.root = negative_root.path().to_path_buf();
                let conditioning = (variant == Variant::Edit).then(|| Conditioning::Reference {
                    image: boundary_image(512, 512),
                    strength: None,
                });
                let request = GenerationRequest {
                    prompt: "ordinary positive".into(),
                    guidance: Some(4.0),
                    conditioning: conditioning.into_iter().collect(),
                    memory: staged.then(|| gen_core::GenerationMemory {
                        stage_residency: true,
                        ..Default::default()
                    }),
                    ..boundary_request()
                };
                let error = generator
                    .generate(&request, &mut |_| {})
                    .unwrap_err()
                    .to_string();
                assert!(
                    error.contains("max_text_tokens=1280"),
                    "{variant:?}: {error}"
                );
                assert_no_heavy_cache(&generator);
            }
        }
    }

    /// Production-seam boundary guard for the inclusive comparison: construct a rendered Base/Turbo
    /// sequence of exactly 1280 ids and prove it advances past admission into the intentionally absent
    /// component loader. Changing `len > cap` to `len >= cap` turns this into the typed budget error.
    #[test]
    fn ordinary_text_preflight_admits_exactly_1280_on_every_positive_route() {
        let root = tempfile::tempdir().unwrap();
        write_tiny_tokenizer(root.path(), false);
        let tok =
            BooguTokenizer::from_snapshot(root.path(), &Device::Cpu, pipeline::MAX_TEXT_TOKENS)
                .unwrap();
        let template_len = tok.preflight_t2i("").unwrap().len();
        let prompt = "<|image_pad|>".repeat(pipeline::MAX_TEXT_TOKENS - template_len);
        assert_eq!(
            tok.preflight_t2i(&prompt).unwrap().len(),
            pipeline::MAX_TEXT_TOKENS
        );

        for variant in [Variant::Base, Variant::Turbo] {
            let mut generator = weights_free_generator_for(variant);
            generator.root = root.path().to_path_buf();
            let error = generator
                .generate(
                    &GenerationRequest {
                        prompt: prompt.clone(),
                        ..boundary_request()
                    },
                    &mut |_| {},
                )
                .unwrap_err()
                .to_string();
            assert!(
                !error.contains("max_text_tokens"),
                "{variant:?}: exactly 1280 must pass admission: {error}"
            );
        }
    }

    /// The registered generator itself must reject the combined budget before populating either
    /// heavy cache. Two max-geometry references are the load-bearing smart-resize mutation (4096
    /// pads each); the long-prompt case independently catches a reference-only budget check.
    #[test]
    fn edit_overbudget_preflight_leaves_vae_and_tower_caches_empty() {
        let root = tempfile::tempdir().unwrap();
        write_tiny_edit_tokenizer(root.path());
        let mut generator = weights_free_generator_for(Variant::Edit);
        generator.root = root.path().to_path_buf();

        let two_max = GenerationRequest {
            prompt: "edit".into(),
            conditioning: vec![Conditioning::MultiReference {
                images: vec![boundary_image(2048, 2048), boundary_image(2048, 2048)],
            }],
            ..boundary_request()
        };
        let error = generator
            .generate(&two_max, &mut |_| {})
            .unwrap_err()
            .to_string();
        assert!(error.contains("max_edit_tokens=8192"), "{error}");
        assert!(candle_gen::lock_recover(&generator.components).is_none());
        assert!(candle_gen::lock_recover(&generator.edit_components).is_none());

        let prompt_over = GenerationRequest {
            prompt: "<|image_pad|>".repeat(pipeline::MAX_EDIT_TOKENS),
            conditioning: vec![Conditioning::Reference {
                image: boundary_image(512, 512),
                strength: None,
            }],
            ..boundary_request()
        };
        let error = generator
            .generate(&prompt_over, &mut |_| {})
            .unwrap_err()
            .to_string();
        assert!(error.contains("max_edit_tokens=8192"), "{error}");
        assert!(candle_gen::lock_recover(&generator.components).is_none());
        assert!(candle_gen::lock_recover(&generator.edit_components).is_none());
    }

    #[test]
    fn staged_boundaries_honor_every_fault_and_cancellation_before_loading() {
        let generator = weights_free_generator();
        for phase in [
            gen_core::MemoryPhase::Conditioning,
            gen_core::MemoryPhase::Denoise,
            gen_core::MemoryPhase::Decode,
        ] {
            let mut memory = gen_core::GenerationMemory {
                stage_residency: true,
                ..Default::default()
            };
            memory.authorize_calibration_fault(phase);
            let request = GenerationRequest {
                memory: Some(memory),
                ..Default::default()
            };
            let error = generator.staged_boundary(&request, phase).unwrap_err();
            assert!(error.to_string().contains(&format!("{phase:?}")));

            let clean = GenerationRequest {
                memory: Some(gen_core::GenerationMemory {
                    stage_residency: true,
                    ..Default::default()
                }),
                ..Default::default()
            };
            generator.staged_boundary(&clean, phase).unwrap();
        }

        let canceled = GenerationRequest::default();
        canceled.cancel.cancel();
        assert!(matches!(
            generator.staged_boundary(&canceled, gen_core::MemoryPhase::Conditioning),
            Err(gen_core::Error::Canceled)
        ));
    }

    #[test]
    fn registers_all_three_ids_as_candle() {
        for id in [BOOGU_IMAGE_ID, BOOGU_IMAGE_TURBO_ID, BOOGU_IMAGE_EDIT_ID] {
            let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
            let g = crate::provider_registry()
                .unwrap()
                .load(id, &spec)
                .unwrap_or_else(|_| panic!("{id} is registered"));
            assert_eq!(g.descriptor().id, id);
            assert_eq!(g.descriptor().family, "boogu");
            assert_eq!(g.descriptor().backend, "candle");
            assert!(!g.descriptor().capabilities.mac_only);
        }
    }

    #[test]
    fn descriptor_surfaces() {
        let b = descriptor();
        assert!(b.capabilities.supports_guidance);
        assert!(b.capabilities.supports_negative_prompt);
        assert!(b.capabilities.supports_preview);
        // sc-11786: Base advertises a single-`Reference` img2img surface (no MultiReference).
        assert_eq!(
            b.capabilities.conditioning,
            vec![ConditioningKind::Reference]
        );
        // sc-9607: packed tiers advertised so the worker A-B toggle engages; turbo + edit inherit it.
        assert_eq!(b.capabilities.supported_quants, &[Quant::Q4, Quant::Q8]);
        let t = descriptor_turbo();
        assert_eq!(t.id, BOOGU_IMAGE_TURBO_ID);
        assert!(t.capabilities.supports_guidance);
        assert_eq!(t.capabilities.samplers, TURBO_SAMPLERS.to_vec());
        assert_eq!(t.capabilities.supported_quants, &[Quant::Q4, Quant::Q8]);
        assert!(t.capabilities.supports_preview);
        assert_eq!(
            descriptor_edit().capabilities.supported_quants,
            &[Quant::Q4, Quant::Q8]
        );
        assert!(descriptor_edit().capabilities.supports_preview);
    }

    #[test]
    fn turbo_advertised_menu_is_honored_curated_names() {
        // sc-9009: every advertised Turbo sampler must be a real curated solver name — the routing in
        // `render_turbo` hands `req.sampler` to `run_flow_sampler`, whose N3 fallback silently
        // substitutes Euler for an unknown name, which would resurrect the silent-ignore trap.
        let curated = candle_gen::curated_sampler_names();
        for s in TURBO_SAMPLERS {
            assert!(
                curated.contains(s),
                "advertised turbo sampler {s:?} is not a curated solver: {curated:?}"
            );
        }
        // The scheduler axis is advertised (inherited from Base) and honored by the same routing.
        let t = descriptor_turbo();
        assert_eq!(
            t.capabilities.schedulers,
            candle_gen::curated_scheduler_names()
        );
    }

    #[test]
    fn descriptor_edit_adds_reference() {
        let d = descriptor_edit();
        assert_eq!(d.id, BOOGU_IMAGE_EDIT_ID);
        assert!(d.capabilities.supports_guidance);
        // Edit advertises both single- and multi-reference conditioning.
        assert!(d
            .capabilities
            .conditioning
            .contains(&ConditioningKind::Reference));
        assert!(d
            .capabilities
            .conditioning
            .contains(&ConditioningKind::MultiReference));
        // Base/Turbo advertise the single-`Reference` img2img surface (sc-11786) but NOT the
        // multi-image edit path — that stays the Edit checkpoint's alone.
        for t2i in [descriptor(), descriptor_turbo()] {
            assert_eq!(
                t2i.capabilities.conditioning,
                vec![ConditioningKind::Reference]
            );
            assert!(!t2i
                .capabilities
                .conditioning
                .contains(&ConditioningKind::MultiReference));
        }
    }

    #[test]
    fn edit_validate_reference_count() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(BOOGU_IMAGE_EDIT_ID, &spec)
            .unwrap();
        let img = |w: u32, h: u32| Image {
            width: w,
            height: h,
            pixels: vec![0u8; (w * h * 3) as usize],
        };
        let one_ref = || Conditioning::Reference {
            image: img(512, 512),
            strength: None,
        };
        let base = GenerationRequest {
            prompt: "make it autumn".into(),
            width: 512,
            height: 512,
            ..Default::default()
        };
        // No reference → error.
        assert!(g.validate(&base).is_err());
        // A single `Reference` → ok.
        let one = GenerationRequest {
            conditioning: vec![one_ref()],
            ..base.clone()
        };
        assert!(g.validate(&one).is_ok());
        // Two references (now supported, up to 5) → ok.
        let two = GenerationRequest {
            conditioning: vec![one_ref(), one_ref()],
            ..base.clone()
        };
        assert!(g.validate(&two).is_ok());
        // A `MultiReference` with the max 5 images → ok.
        let five = GenerationRequest {
            conditioning: vec![Conditioning::MultiReference {
                images: (0..5).map(|_| img(512, 512)).collect(),
            }],
            ..base.clone()
        };
        assert!(g.validate(&five).is_ok());
        // Six references → error (past the `image_index_embedding` cap).
        let six = GenerationRequest {
            conditioning: vec![Conditioning::MultiReference {
                images: (0..6).map(|_| img(512, 512)).collect(),
            }],
            ..base.clone()
        };
        assert!(g.validate(&six).is_err());

        // Mutation guard: the cap is cumulative across multiple carriers, not per conditioning.
        let split_six = GenerationRequest {
            conditioning: vec![
                Conditioning::MultiReference {
                    images: (0..3).map(|_| img(16, 16)).collect(),
                },
                Conditioning::MultiReference {
                    images: (0..3).map(|_| img(16, 16)).collect(),
                },
            ],
            ..base
        };
        let error = g.validate(&split_six).unwrap_err().to_string();
        assert!(error.contains("at most 5"), "{error}");
    }

    #[test]
    fn edit_reference_geometry_and_rgb8_are_rejected_at_validation_boundary() {
        let generator = weights_free_generator_for(Variant::Edit);
        let img = |w: u32, h: u32| Image {
            width: w,
            height: h,
            pixels: vec![0u8; (w * h * 3) as usize],
        };
        let request = |image| GenerationRequest {
            prompt: "make it autumn".into(),
            width: 512,
            height: 512,
            conditioning: vec![Conditioning::Reference {
                image,
                strength: None,
            }],
            ..Default::default()
        };

        // Source geometry may be below the output minimum as long as it is non-zero and aligned.
        assert!(generator.validate(&request(img(16, 16))).is_ok());
        assert!(generator.validate(&request(img(RES_MAX, 16))).is_ok());
        assert!(generator.validate(&request(img(16, RES_MAX))).is_ok());
        let cases = [
            (
                Image {
                    width: 0,
                    height: 16,
                    pixels: vec![],
                },
                "non-zero",
            ),
            (img(RES_MAX + SIZE_MULTIPLE, 16), "reference envelope"),
            (img(RES_MAX - 1, 512), "multiples of 16"),
            (
                Image {
                    width: 512,
                    height: 512,
                    pixels: vec![0; 512 * 512 * 3 - 1],
                },
                "RGB8 buffer",
            ),
        ];
        for (image, expected) in cases {
            let error = generator.validate(&request(image)).unwrap_err().to_string();
            assert!(
                error.contains(expected),
                "expected {expected:?} from early edit validation, got: {error}"
            );
        }

        // Mutation guard: every ordered MultiReference member is validated, not just the first.
        let malformed_second = GenerationRequest {
            prompt: "make it autumn".into(),
            width: 512,
            height: 512,
            conditioning: vec![Conditioning::MultiReference {
                images: vec![
                    img(512, 512),
                    Image {
                        width: 512,
                        height: 512,
                        pixels: vec![0; 12],
                    },
                ],
            }],
            ..Default::default()
        };
        let error = generator
            .validate(&malformed_second)
            .unwrap_err()
            .to_string();
        assert!(error.contains("reference 1 RGB8 buffer"), "{error}");
    }

    #[test]
    fn edit_rejects_per_reference_strength_as_typed_unsupported_only_on_edit() {
        let image = Image {
            width: 512,
            height: 512,
            pixels: vec![0u8; 512 * 512 * 3],
        };
        let request = GenerationRequest {
            prompt: "make it autumn".into(),
            width: 512,
            height: 512,
            conditioning: vec![Conditioning::Reference {
                image,
                strength: Some(0.6),
            }],
            ..Default::default()
        };
        let edit = weights_free_generator_for(Variant::Edit);
        let error = edit.validate(&request).unwrap_err();
        assert!(matches!(error, gen_core::Error::Unsupported(_)));
        assert!(
            error.to_string().contains("per-reference strength"),
            "{error}"
        );

        // The typed field error is stable even when an earlier carrier is independently over the
        // cardinality cap; validation must not silently reinterpret strength as a count failure.
        let strength_after_over_cap = GenerationRequest {
            prompt: "make it autumn".into(),
            width: 512,
            height: 512,
            conditioning: vec![
                Conditioning::MultiReference {
                    images: (0..6)
                        .map(|_| Image {
                            width: 16,
                            height: 16,
                            pixels: vec![0; 16 * 16 * 3],
                        })
                        .collect(),
                },
                Conditioning::Reference {
                    image: Image {
                        width: 16,
                        height: 16,
                        pixels: vec![0; 16 * 16 * 3],
                    },
                    strength: Some(0.6),
                },
            ],
            ..Default::default()
        };
        assert!(matches!(
            edit.validate(&strength_after_over_cap),
            Err(gen_core::Error::Unsupported(_))
        ));

        // Base/Turbo consume the field as img2img start strength; the edit-only rejection must not
        // narrow those supported routes.
        assert!(weights_free_generator_for(Variant::Base)
            .validate(&request)
            .is_ok());
        assert!(weights_free_generator_for(Variant::Turbo)
            .validate(&request)
            .is_ok());
        assert_eq!(
            pipeline::resolve_reference(&request, BOOGU_IMAGE_ID)
                .unwrap()
                .unwrap()
                .1,
            0.6
        );
    }

    #[test]
    fn base_and_turbo_accept_a_single_img2img_reference() {
        // sc-11786: Base/Turbo advertise a single-`Reference` img2img surface, so the capability floor
        // accepts one reference (with or without a strength) but a second reference on the t2i path is
        // rejected (single img2img init only; multi-image is the Edit checkpoint's path).
        let img = |w: u32, h: u32| Image {
            width: w,
            height: h,
            pixels: vec![0u8; (w * h * 3) as usize],
        };
        let one_ref = || Conditioning::Reference {
            image: img(512, 512),
            strength: Some(0.6),
        };
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        for id in [BOOGU_IMAGE_ID, BOOGU_IMAGE_TURBO_ID] {
            let g = crate::provider_registry().unwrap().load(id, &spec).unwrap();
            let one = GenerationRequest {
                prompt: "make it autumn".into(),
                width: 512,
                height: 512,
                conditioning: vec![one_ref()],
                ..Default::default()
            };
            assert!(
                g.validate(&one).is_ok(),
                "{id}: single Reference is img2img"
            );
            // Two references on the t2i path → error (single img2img init only).
            let two = GenerationRequest {
                conditioning: vec![one_ref(), one_ref()],
                ..one
            };
            assert!(g.validate(&two).is_err(), "{id}: two references rejected");
            // A `MultiReference` is not advertised on Base/Turbo → floor rejects it.
            let multi = GenerationRequest {
                prompt: "x".into(),
                width: 512,
                height: 512,
                conditioning: vec![Conditioning::MultiReference {
                    images: vec![img(512, 512), img(512, 512)],
                }],
                ..Default::default()
            };
            assert!(g.validate(&multi).is_err(), "{id}: MultiReference rejected");
        }
    }

    #[test]
    fn resolve_reference_strength_has_a_shared_default() {
        // sc-21678: a per-reference strength overrides req.strength, while a bare Reference receives
        // the shared img2img default before a denoise path can classify it as inert/txt2img.
        let img = Image {
            width: 512,
            height: 512,
            pixels: vec![0u8; 512 * 512 * 3],
        };
        let fallback = GenerationRequest {
            prompt: "x".into(),
            strength: Some(0.4),
            conditioning: vec![Conditioning::Reference {
                image: img.clone(),
                strength: None,
            }],
            ..Default::default()
        };
        assert_eq!(
            pipeline::resolve_reference(&fallback, BOOGU_IMAGE_ID)
                .unwrap()
                .unwrap()
                .1,
            0.4
        );
        let default = GenerationRequest {
            prompt: "x".into(),
            conditioning: vec![Conditioning::Reference {
                image: img,
                strength: None,
            }],
            ..Default::default()
        };
        assert_eq!(
            pipeline::resolve_reference(&default, BOOGU_IMAGE_TURBO_ID)
                .unwrap()
                .unwrap()
                .1,
            pipeline::DEFAULT_IMG2IMG_STRENGTH
        );
        // No reference → None (pure txt2img).
        assert!(
            pipeline::resolve_reference(&GenerationRequest::default(), BOOGU_IMAGE_ID)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn validate_accepts_txt2img_and_rejects_bad() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(BOOGU_IMAGE_ID, &spec)
            .unwrap();
        let ok = GenerationRequest {
            prompt: "a red apple on a wooden table".into(),
            guidance: Some(4.0),
            ..Default::default()
        };
        assert!(g.validate(&ok).is_ok());
        for bad in [
            GenerationRequest::default(),
            GenerationRequest {
                prompt: "x".into(),
                width: 1000,
                ..Default::default()
            },
            GenerationRequest {
                prompt: "x".into(),
                steps: Some(0),
                ..Default::default()
            },
        ] {
            assert!(g.validate(&bad).is_err(), "should reject: {bad:?}");
        }

        // sc-12612: `SIZE_MULTIPLE` is the pinned stride SceneWorks ties every advertised Boogu bucket
        // to. Pin the value and mutation-check that an in-range size which is a multiple of 8 (the VAE
        // scale) but not SIZE_MULTIPLE (16) is still rejected with the stride error, and on-stride passes.
        assert_eq!(SIZE_MULTIPLE, 16);
        let off_stride = g
            .validate(&GenerationRequest {
                prompt: "x".into(),
                width: 1000, // 125×8 — a multiple of 8 but not SIZE_MULTIPLE
                ..Default::default()
            })
            .unwrap_err()
            .to_string();
        assert!(
            off_stride.contains("multiples of 16"),
            "expected the stride error, got: {off_stride}"
        );
        assert!(g
            .validate(&GenerationRequest {
                prompt: "x".into(),
                width: 1024, // 64×16 — on-stride
                ..Default::default()
            })
            .is_ok());
    }

    /// F-154 (sc-11210): the empty-prompt guard rejects a whitespace-only prompt (`trim().is_empty()`),
    /// matching the chroma/krea-control siblings — a whitespace prompt otherwise reaches the TE as an
    /// effectively-empty sequence.
    #[test]
    fn validate_rejects_whitespace_only_prompt() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(BOOGU_IMAGE_ID, &spec)
            .unwrap();
        for ws in ["   ", "\t", "\n", " \t\n "] {
            let req = GenerationRequest {
                prompt: ws.into(),
                guidance: Some(4.0),
                ..Default::default()
            };
            assert!(
                g.validate(&req).is_err(),
                "whitespace-only prompt {ws:?} must be rejected"
            );
        }
    }

    #[test]
    fn load_rejects_single_file_and_unwired_surfaces() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        let file = LoadSpec::new(WeightsSource::File("/tmp/q.safetensors".into()));
        assert!(load(&file).is_err());
        let lora = LoadSpec::new(WeightsSource::Dir("/snap".into())).with_adapters(vec![
            AdapterSpec::new("/lora.safetensors".into(), 1.0, AdapterKind::Lora),
        ]);
        assert!(matches!(
            load(&lora).err().expect("err"),
            gen_core::Error::Unsupported(_)
        ));
    }

    #[test]
    fn tier0_render_plan_and_low_res_start_conformance() {
        use candle_gen::gen_core::{FeatureInapplicabilityCode, LowResStartSpec};

        let registry = crate::provider_registry().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/boogu".into()));

        // Base T2I with low_res_start compiles a two-phase RenderPlan
        let mut t2i = GenerationRequest {
            prompt: "a red apple on a wooden table".into(),
            width: 1024,
            height: 1024,
            steps: Some(10),
            features: candle_gen::gen_core::FeatureParams {
                low_res_start: Some(LowResStartSpec::new(4, Some(0.5))),
                ..Default::default()
            },
            ..Default::default()
        };
        let plan = registry
            .compile_render_plan(BOOGU_IMAGE_ID, &spec, &t2i)
            .unwrap()
            .expect("boogu_image compiles a RenderPlan");
        assert_eq!(plan.denoise_spans(), vec![0..4, 4..10]);
        assert_eq!(plan.phase_output_size(0), (512, 512));
        assert_eq!(plan.phase_output_size(1), (1024, 1024));
        let lrs = plan.low_res_start().expect("low_res_start plan resolved");
        assert_eq!(lrs.k, 4);
        assert_eq!(lrs.executed_steps, 10);
        assert_eq!(lrs.low_width, 512);
        assert_eq!(lrs.low_height, 512);

        // Base single-reference img2img with low_res_start truncates schedule and compiles two phases
        t2i.conditioning = vec![Conditioning::Reference {
            image: boundary_image(512, 512),
            strength: Some(0.6),
        }];
        t2i.features.low_res_start = Some(LowResStartSpec::new(2, Some(0.5)));
        let i2i_plan = registry
            .compile_render_plan(BOOGU_IMAGE_ID, &spec, &t2i)
            .unwrap()
            .expect("boogu_image img2img compiles a RenderPlan");
        assert_eq!(i2i_plan.denoise_spans(), vec![0..2, 2..4]);
        assert_eq!(i2i_plan.phase_output_size(0), (512, 512));
        assert_eq!(i2i_plan.phase_output_size(1), (1024, 1024));

        // Edit compiles a single-phase RenderPlan without low_res_start, and refuses low_res_start with ConflictsWithPass0EditConditioning
        let edit_req = GenerationRequest {
            prompt: "make it autumn".into(),
            width: 1024,
            height: 1024,
            conditioning: vec![Conditioning::Reference {
                image: boundary_image(512, 512),
                strength: None,
            }],
            ..Default::default()
        };
        let edit_plan = registry
            .compile_render_plan(BOOGU_IMAGE_EDIT_ID, &spec, &edit_req)
            .unwrap()
            .expect("boogu_image_edit compiles a RenderPlan");
        assert_eq!(edit_plan.phase_output_size(0), (1024, 1024));

        let mut edit_lrs = edit_req.clone();
        edit_lrs.features.low_res_start = Some(LowResStartSpec::new(4, Some(0.5)));
        assert!(registry
            .compile_render_plan(BOOGU_IMAGE_EDIT_ID, &spec, &edit_lrs)
            .is_err());

        let base_app = registry
            .route_feature_applicability(BOOGU_IMAGE_ID)
            .expect("boogu_image applicability");
        assert!(base_app["low_res_start"].applicable);

        let edit_app = registry
            .route_feature_applicability(BOOGU_IMAGE_EDIT_ID)
            .expect("boogu_image_edit applicability");
        assert!(!edit_app["low_res_start"].applicable);
        assert!(edit_app["low_res_start"]
            .reasons
            .iter()
            .any(|r| r.code == FeatureInapplicabilityCode::ConflictsWithPass0EditConditioning));

        // Turbo (ENG-5) refuses low_res_start with typed refusal
        let turbo_app = registry
            .route_feature_applicability(BOOGU_IMAGE_TURBO_ID)
            .expect("boogu_image_turbo applicability");
        assert!(!turbo_app["low_res_start"].applicable);
        assert!(turbo_app["low_res_start"]
            .reasons
            .iter()
            .any(|r| r.code == FeatureInapplicabilityCode::MissingRenderPlan));
        assert!(validate_request(&descriptor_turbo(), &t2i).is_err());
    }
}
