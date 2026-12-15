//! # candle-gen-kolors
//!
//! The **Kolors** provider crate for [`candle-gen`](candle_gen) — the candle (Windows/CUDA) sibling
//! of `mlx-gen-kolors`. It implements the backend-neutral [`gen_core::Generator`] contract and
//! exposes the candle Kolors generator through its explicit family catalog.
//!
//! **txt2img + source-image img2img:** Kolors is a bilingual (Chinese/English) SDXL-family model —
//! the SDXL UNet + SDXL VAE with a **ChatGLM3-6B** text encoder in place of dual CLIP. `pipeline`
//! runs it through the contract: ChatGLM3 encode (penultimate hidden state → cross-attention
//! context, last-token last-layer state → pooled add-embedding) → either seeded noise or a
//! VAE-encoded reference plus the selected schedule tail → the Kolors UNet (real CFG over the
//! leading-Euler 1100-step schedule) → the SDXL VAE, emitting `Progress`, honoring `req.cancel`,
//! with **deterministic CPU-seeded noise** (sc-3673) so output is launch-portable per seed.
//!
//! The descriptor advertises the wired surface — txt2img, single-reference img2img, and packed
//! **Q4/Q8** MLX-tier inference (sc-10819, epic 9083), plus user LoRA/LoKr on the SDXL-family UNet.
//! ControlNet-pose and
//! IP-Adapter remain separately wired bespoke Candle providers and are deliberately rejected by the
//! registered base/img2img loader rather than silently dropped. `backend` is `"candle"` and
//! `mac_only` is `false`.

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_gen::candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_gen::candle_core::Tensor, ()>::Err(()));
};

mod chatglm3;
// Shared Kolors pipeline scaffolding (sc-9001 / F-021): the time_ids / initial-noise / decode /
// CFG-batched-encode / curated-σ-prior blocks that were copy-pasted across the three entry points.
mod common;
mod config;
pub mod memory_strategy;
mod pipeline;
// Per-step latent preview wiring (epic 16948, sc-16954). No coefficients of its own — Kolors shares
// the SDXL four-channel latent space (one byte-identical VAE file, `scaling_factor` 0.13025) and
// projects through `candle_gen_sdxl::preview` rather than restating the fit.
pub mod preview;
mod route_wrappers;
mod sampler;
pub use sampler::{KolorsLeadingEulerDriver, KolorsLeadingEulerForward};
mod tokenizer;
mod training;
mod unet;
pub mod weight_plan;

// IP-Adapter-Plus reference-image (identity) provider (sc-5488, epic 5480) — CLIP ViT-L/14-336 image
// tokens injected into the vendored SDXL `UNet2DConditionModel` (candle-gen-sdxl) alongside the
// encoder_hid_proj-projected ChatGLM3 text path, denoised with the Kolors leading-Euler sampler.
// Invoked directly by the worker (a bespoke reference stream), not gen-core-registered.
pub mod ip_provider;

// ControlNet (strict-pose) provider (sc-5489, epic 5480) — a rendered OpenPose skeleton drives the
// `Kwai-Kolors/Kolors-ControlNet-Pose` SDXL-family `ControlNetModel`, whose per-block residuals are
// added into the vendored SDXL UNet (no IP installed). Invoked directly by the worker (a bespoke pose
// stream), not gen-core-registered.
pub mod control;

// Kolors IP-Adapter-Plus real-weight GPU validation (sc-5488) — env-driven, `#[ignore]`d integration
// test (the Kolors sibling of the SDXL IP-Adapter Phase-5 harness).
#[cfg(test)]
mod ip_validate;

// Kolors ControlNet (strict-pose) real-weight GPU validation (sc-5489) — env-driven, `#[ignore]`d
// integration test (with-control vs no-control pixel diff + mid-denoise cancel).
#[cfg(test)]
mod control_validate;

use std::path::PathBuf;
use std::sync::Mutex;

use candle_gen::candle_core::Device;
use candle_gen::gen_core::{
    self, Conditioning, GenerationOutput, GenerationRequest, Generator, LoadSpec, ModelDescriptor,
    PidWeights, Progress, WeightsSource,
};

pub use config::{descriptor, MODEL_ID, SIZE_MULTIPLE};
pub use control::{KolorsControl, KolorsControlPaths, KolorsControlRequest, DEFAULT_CONTROL_SCALE};
pub use ip_provider::{
    IpAdapterKolors, IpAdapterKolorsPaths, IpAdapterKolorsRequest, DEFAULT_IP_ADAPTER_SCALE,
};
use sampler::NUM_TRAIN_TIMESTEPS;

use pipeline::{Components, Pipeline};

/// A loaded candle Kolors generator. Loading is **lazy**: `load` does no file I/O (registry
/// introspection against a missing path still resolves), and the heavy components (ChatGLM3 + UNet +
/// VAE) are built on the first [`generate`](Generator::generate) call and then cached.
pub struct KolorsGenerator {
    descriptor: ModelDescriptor,
    root: PathBuf,
    device: Device,
    loaded_spec: LoadSpec,
    /// The `LoadSpec::pid` component captured at load (epic 7840 / sc-7853), threaded into the lazy
    /// component build so the PiD engine loads once alongside the base model. `None` when not opted in.
    pid_spec: Option<PidWeights>,
    adapters: Vec<candle_gen::gen_core::AdapterSpec>,
    components: Mutex<Option<Components>>,
    /// Serializes cache eviction and staged component lifetimes.  A staged request is authoritative:
    /// it first retires any warm resident set and cannot repopulate it.
    lifecycle: Mutex<()>,
    memory_contract: gen_core::MemoryProviderContract,
    load_seal: Option<memory_strategy::KolorsLoadSeal>,
    memory_admission: memory_strategy::AdmissionRegistry,
}

impl KolorsGenerator {
    /// The NAG receipt of one render: the resolved settings over the executed denoise steps.
    fn nag_execution_report(
        &self,
        req: &GenerationRequest,
        plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::NagExecutionReport>> {
        let Some(config) = self.descriptor.capabilities.resolve_nag(req)? else {
            return Ok(None);
        };
        let steps = match plan {
            Some(plan) => plan.executed_steps(),
            None => {
                let steps = req.steps.unwrap_or(config::DEFAULT_STEPS) as usize;
                // The unplanned img2img denoise (native leading Euler and curated alike) runs the
                // `floor(steps · strength)` schedule tail, so the receipt counts that tail alone.
                match pipeline::resolve_reference(req).map_err(gen_core::Error::from)? {
                    Some((_, strength)) => ((steps as f32 * strength) as usize).min(steps),
                    None => steps,
                }
            }
        };
        Ok((steps > 0).then(|| config.execution_report(steps as u32)))
    }

    fn components(&self, pipe: &Pipeline, force_vendored: bool) -> gen_core::Result<Components> {
        let want = if force_vendored {
            pipeline::UnetBuild::Vendored
        } else {
            pipe.unet_build()?
        };
        let stale = {
            let mut slot = candle_gen::lock_recover(&self.components);
            if slot.as_ref().is_some_and(|warm| warm.unet_build() != want) {
                slot.take()
            } else {
                None
            }
        };
        if let Some(stale) = stale {
            release_warm_after_synchronize(&self.device, stale)?;
        }
        Ok(candle_gen::cached(&self.components, || {
            pipe.load_components_with_memory(force_vendored)
        })?)
    }

    fn run_generate(
        &self,
        req: &GenerationRequest,
        plan: Option<&gen_core::RenderPlan>,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.validate(req)?;
        if let Some(plan) = plan {
            plan.check_request(&self.descriptor, req)?;
            plan.check_load_compatible(&self.loaded_spec)?;
        }
        let mut default_observer = match (observer.is_none(), execution) {
            (true, Some(exec)) => Some(
                exec.observer()
                    .with_decode_validator(memory_strategy::decode_validator(MODEL_ID)),
            ),
            _ => None,
        };
        let active_observer: Option<&mut dyn gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn gen_core::PhaseObserver),
        };
        let mut run = plan.map(|plan| {
            gen_core::RenderRun::with_phase_observer(plan, &req.cancel, active_observer)
        });
        // A pre-canceled request must not trigger the lazy multi-gigabyte component load. Render
        // has additional checkpoints after request setup, at every image, and before decode.
        if req.cancel.is_cancelled() {
            return Err(gen_core::Error::Canceled);
        }
        self.memory_admission.consume_for_generate(req)?;
        if let Some(seal) = &self.load_seal {
            seal.ensure_unchanged()?;
        }
        let _lifecycle = candle_gen::lock_recover(&self.lifecycle);
        let memory = execution
            .and_then(|exec| exec.effective_memory_for(req))
            .or(req.memory)
            .unwrap_or_default();
        let resolved_memory =
            memory_strategy::resolve_request_memory_options(&memory, !self.adapters.is_empty())?;
        let pipe = Pipeline::load(
            &self.root,
            &self.device,
            self.pid_spec.clone(),
            self.adapters.clone(),
        )
        .with_load_seal(self.load_seal.clone());
        let images =
            candle_gen_sdxl::with_attention_memory(Some(memory), || -> gen_core::Result<_> {
                if memory.stage_residency {
                    if let Some(warm) = evict_warm_for_staged(&self.components) {
                        release_warm_after_synchronize(&self.device, warm)?;
                    } else {
                        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                        )
                        .map_err(gen_core::Error::from)?;
                    }
                    Ok(pipe.render_staged(
                        req,
                        resolved_memory.decode_tiling.as_ref(),
                        resolved_memory.chunk_attention,
                        resolved_memory.stream_window_size,
                        run.as_mut(),
                        on_progress,
                    )?)
                } else {
                    let components = self.components(
                        &pipe,
                        resolved_memory.chunk_attention || pipeline::nag_unet_build(req),
                    )?;
                    Ok(pipe.render(
                        req,
                        &components,
                        resolved_memory.decode_tiling.as_ref(),
                        run.as_mut(),
                        on_progress,
                    )?)
                }
            })?;
        Ok(GenerationOutput::Images(images))
    }
}

pub(crate) fn validate_low_res_start_kolors(
    spec: Option<&LoadSpec>,
    req: &GenerationRequest,
) -> gen_core::Result<()> {
    let Some(low_res) = req.features.low_res_start.as_ref() else {
        return Ok(());
    };
    if spec.is_some_and(|s| {
        s.control.is_some()
            || !s.extra_controls.is_empty()
            || s.ip_adapter.is_some()
            || s.identity.is_some()
    }) {
        return Err(gen_core::Error::Unsupported(
            "kolors: low_res_start conflicts with ControlNet or IP-Adapter load specs".into(),
        ));
    }
    if req
        .conditioning
        .iter()
        .any(|c| matches!(c, Conditioning::Control { .. } | Conditioning::Mask { .. }))
    {
        return Err(gen_core::Error::Unsupported(
            "kolors: low_res_start conflicts with pass-0 ControlNet or Mask conditioning".into(),
        ));
    }
    if req.scheduler.as_deref() == Some("discrete") {
        return Err(gen_core::Error::Unsupported(
            "kolors: low_res_start is supported only on curated schedules, not the native discrete schedule".into(),
        ));
    }
    if req.sampler.as_deref() == Some(config::DEFAULT_SAMPLER) {
        return Err(gen_core::Error::Unsupported(
            "kolors: low_res_start is supported only on curated samplers, not the native euler_discrete sampler".into(),
        ));
    }
    if pipeline::curated_route(req.sampler.as_deref(), req.scheduler.as_deref()).is_none() {
        return Err(gen_core::Error::Unsupported(
            "kolors: low_res_start requires a curated sampler or scheduler route".into(),
        ));
    }
    if let Some(steps) = req.steps {
        if steps == 0 || steps as usize > NUM_TRAIN_TIMESTEPS {
            return Err(gen_core::Error::Msg(format!(
                "kolors: steps must be in 1..={NUM_TRAIN_TIMESTEPS} (got {steps})"
            )));
        }
    }
    let steps = req.steps.unwrap_or(config::DEFAULT_STEPS) as usize;
    let sched = pipeline::kolors_alpha_schedule().map_err(gen_core::Error::from)?;
    let ms = gen_core::sampling::DiscreteModelSampling::sdxl(&sched);
    let native =
        gen_core::sampling::schedule_sigmas(gen_core::sampling::Scheduler::Normal, &ms, steps);
    let mut sigmas = candle_gen::resolve_schedule(req.scheduler.as_deref(), &ms, steps, &native);
    if let Some((_, raw_strength)) =
        pipeline::resolve_raw_reference(req).map_err(gen_core::Error::from)?
    {
        let start = gen_core::resolve_img2img_init_time_step(
            sigmas.len().saturating_sub(1),
            Some(raw_strength),
        )?;
        sigmas = sigmas[start..].to_vec();
    }
    let executed_steps = sigmas.len().saturating_sub(1);
    let desc = descriptor();
    low_res.resolve_for_descriptor(&desc, req, executed_steps, SIZE_MULTIPLE)?;
    Ok(())
}

pub(crate) fn compile_kolors(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    compile_kolors_for_mode(spec, req, true)
}

fn compile_kolors_for_mode(
    spec: &LoadSpec,
    req: &GenerationRequest,
    allow_exact_load: bool,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    validate_low_res_start_kolors(Some(spec), req)?;
    if spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.ip_adapter.is_some()
        || spec.identity.is_some()
        || req
            .conditioning
            .iter()
            .any(|c| matches!(c, Conditioning::Control { .. } | Conditioning::Mask { .. }))
    {
        return Ok(None);
    }
    let desc = descriptor();
    desc.capabilities.validate_request(MODEL_ID, req)?;
    let reference_count = req
        .conditioning
        .iter()
        .filter(|conditioning| matches!(conditioning, Conditioning::Reference { .. }))
        .count();
    if reference_count > 1 {
        return Err(gen_core::Error::Msg(
            "kolors: multiple reference images are not supported".into(),
        ));
    }
    if req.strength.is_some() && reference_count == 0 && req.source_image.is_none() {
        return Err(gen_core::Error::Unsupported(
            "kolors: img2img strength requires Reference conditioning".into(),
        ));
    }
    if req.prompt.trim().is_empty() {
        return Err(gen_core::Error::Msg(
            "kolors: prompt must not be empty".into(),
        ));
    }
    if let Some(steps) = req.steps {
        if steps == 0 || steps as usize > NUM_TRAIN_TIMESTEPS {
            return Err(gen_core::Error::Msg(format!(
                "kolors: steps must be in 1..={NUM_TRAIN_TIMESTEPS} (got {steps})"
            )));
        }
    }
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(gen_core::Error::Msg(format!(
            "kolors: width/height must be multiples of {SIZE_MULTIPLE} (got {}x{})",
            req.width, req.height
        )));
    }
    let steps = req.steps.unwrap_or(config::DEFAULT_STEPS) as usize;
    let raw_ref = pipeline::resolve_raw_reference(req).map_err(gen_core::Error::from)?;

    let (sigmas, sampler_name): (Vec<f32>, &'static str) = if let Some(curated_name) =
        pipeline::curated_route(req.sampler.as_deref(), req.scheduler.as_deref())
    {
        let solver = gen_core::sampling::Solver::from_name(curated_name)
            .unwrap_or(gen_core::sampling::Solver::Euler);
        let sched = pipeline::kolors_alpha_schedule().map_err(gen_core::Error::from)?;
        let ms = gen_core::sampling::DiscreteModelSampling::sdxl(&sched);
        let native =
            gen_core::sampling::schedule_sigmas(gen_core::sampling::Scheduler::Normal, &ms, steps);
        let mut sigmas =
            candle_gen::resolve_schedule(req.scheduler.as_deref(), &ms, steps, &native);
        if let Some((_, raw_strength)) = raw_ref {
            let start = if req.features.low_res_start.is_some() {
                gen_core::resolve_img2img_init_time_step(
                    sigmas.len().saturating_sub(1),
                    Some(raw_strength),
                )?
            } else {
                let effective = ((steps as f32 * raw_strength.clamp(0.0, 1.0)) as usize).min(steps);
                sigmas.len().saturating_sub(1).saturating_sub(effective)
            };
            sigmas = sigmas[start..].to_vec();
        }
        (sigmas, solver.name())
    } else {
        let sampler = match raw_ref {
            Some((_, raw_strength)) => sampler::KolorsEulerSampler::img2img(steps, raw_strength)
                .map_err(gen_core::Error::Msg)?,
            None => sampler::KolorsEulerSampler::new(steps).map_err(gen_core::Error::Msg)?,
        };
        (sampler.sigmas().to_vec(), config::DEFAULT_SAMPLER)
    };

    let executed_steps = sigmas.len().saturating_sub(1);
    if executed_steps == 0 && req.features.low_res_start.is_none() {
        return Ok(None);
    }
    let guidance = req.guidance.unwrap_or(config::DEFAULT_GUIDANCE);
    let pass = gen_core::render::PackedImagePass {
        pixel_stride: SIZE_MULTIPLE,
        token_width: 4,
        sampler: sampler_name,
        guidance,
        sigmas,
        executed_steps,
        capture_sigma: 0.0,
    };
    let pins = spec.prepared_file_pins();
    let use_exact_load = allow_exact_load
        && (pins.is_finalized() || pins.is_prepared() || spec.file_source_paths().is_empty());
    let plan = if use_exact_load {
        gen_core::RenderPlan::packed_image_trajectory_with_exact_load(&desc, spec, req, pass)?
    } else {
        gen_core::RenderPlan::packed_image_trajectory(&desc, req, pass)?.bind_load(spec)
    };
    Ok(Some(plan))
}

fn evict_warm_for_staged<T>(slot: &Mutex<Option<T>>) -> Option<T> {
    candle_gen::lock_recover(slot).take()
}

fn release_warm_after_synchronize<T>(device: &Device, component: T) -> gen_core::Result<()> {
    candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
        &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
    )
    .map_err(gen_core::Error::from)?;
    drop(component);
    Ok(())
}

impl Generator for KolorsGenerator {
    fn generate_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        if let Some(plan) = compile_kolors_for_mode(&self.loaded_spec, req, false)? {
            return self.generate_planned_with_execution(req, &plan, None, None, on_progress);
        }
        candle_gen::execution::capture_with(self, req, on_progress, || {
            candle_gen::execution::unobserved_adapters(
                self.adapters.len(),
                "candle-gen-kolors/src/lib.rs",
            );
        })
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        if let Some(plan) = compile_kolors_for_mode(&self.loaded_spec, req, false)? {
            return self.generate_planned_with_memory_execution(
                req,
                &plan,
                None,
                None,
                on_progress,
            );
        }
        let output = self.run_generate(req, None, None, None, on_progress)?;
        let mut report = gen_core::GenerationReport::from_output(output);
        report.nag = self.nag_execution_report(req, None)?;
        Ok(report)
    }

    fn generate_planned_with_memory_execution(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        let output = self.run_generate(req, Some(plan), execution, observer, on_progress)?;
        let mut report = gen_core::GenerationReport::from_output(output);
        report.low_res_start = plan.low_res_start_execution_report("f32", 4, "base_unet")?;
        report.nag = self.nag_execution_report(req, Some(plan))?;
        Ok(report)
    }

    fn generate_planned_with_execution(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let completed = candle_gen::execution::capture_planned_with_execution(
            self,
            req,
            plan,
            execution,
            observer,
            on_progress,
            || {
                candle_gen::execution::unobserved_adapters(
                    self.adapters.len(),
                    "candle-gen-kolors/src/lib.rs",
                );
            },
        )?;
        gen_core::generator::CompletedGeneration::new(
            completed.generation,
            completed.execution,
            self.descriptor(),
        )
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        Some(&self.memory_contract)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        let tier = match &self.load_seal {
            Some(seal) => match seal.ensure_unchanged() {
                Ok(()) => seal.tier(),
                Err(error) => {
                    self.memory_admission.clear_approval();
                    return gen_core::MemorySafetyDecision::rejected(error);
                }
            },
            None => {
                self.memory_admission.clear_approval();
                return gen_core::MemorySafetyDecision::Reject {
                    reason: "kolors: physical load seal is unavailable".into(),
                };
            }
        };
        match memory_strategy::safety_check(&self.memory_contract, context, tier) {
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

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        let seal = self.load_seal.as_ref().ok_or_else(|| {
            gen_core::Error::Unsupported("kolors: physical load seal is unavailable".into())
        })?;
        seal.ensure_unchanged()?;
        let tier = seal.tier();
        memory_strategy::validate_context(&self.memory_contract, context, tier)?;
        memory_strategy::prepare_bound_execution(
            self.device.clone(),
            &self.memory_contract,
            context,
            self.memory_admission.clone(),
        )
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        validate_low_res_start_kolors(None, req)?;
        // The shared capability floor accepts only the registered Reference img2img conditioning.
        self.descriptor
            .capabilities
            .validate_request(MODEL_ID, req)?;
        let reference_count = req
            .conditioning
            .iter()
            .filter(|conditioning| matches!(conditioning, Conditioning::Reference { .. }))
            .count();
        if reference_count > 1 {
            return Err(gen_core::Error::Msg(
                "kolors: multiple reference images are not supported".into(),
            ));
        }
        if req.strength.is_some() && reference_count == 0 && req.source_image.is_none() {
            return Err(gen_core::Error::Unsupported(
                "kolors: img2img strength requires Reference conditioning".into(),
            ));
        }
        if req.prompt.trim().is_empty() {
            return Err(gen_core::Error::Msg(
                "kolors: prompt must not be empty".into(),
            ));
        }
        // `steps == 0` would VAE-decode undenoised noise; `steps > NUM_TRAIN_TIMESTEPS` collapses the
        // leading schedule (every timestep maps to one value). Reject both (the sampler errors too).
        if let Some(steps) = req.steps {
            if steps == 0 || steps as usize > NUM_TRAIN_TIMESTEPS {
                return Err(gen_core::Error::Msg(format!(
                    "kolors: steps must be in 1..={NUM_TRAIN_TIMESTEPS} (got {steps})"
                )));
            }
        }
        if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
            return Err(gen_core::Error::Msg(format!(
                "kolors: width/height must be multiples of {SIZE_MULTIPLE} (got {}x{})",
                req.width, req.height
            )));
        }
        Ok(())
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.generate_with_report(req, on_progress)?
            .output
            .ok_or_else(|| gen_core::Error::Msg("kolors: generator returned no output".into()))
    }
}

/// Construct the (lazy) candle Kolors generator from a [`LoadSpec`]. `spec.weights` must be a
/// [`WeightsSource::Dir`] pointing at a `Kwai-Kolors/Kolors-diffusers` snapshot OR a packed
/// `SceneWorks/kolors-mlx` q4/q8 tier (`text_encoder/`, `tokenizer/`, `unet/`, `vae/`, with
/// `tokenizer/tokenizer.json` materialized). A packed tier is auto-detected from disk (sc-10819), so
/// `spec.quantize` is an advisory no-op. LoRA adapters and control / IP-adapter overlays are still
/// rejected — none are wired on the candle lane, so refusing is more honest than silently dropping them.
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => {
            return Err(gen_core::Error::Msg(
                "kolors expects a Kolors-diffusers snapshot directory (text_encoder/ tokenizer/ \
                 unet/ vae/), not a single .safetensors file"
                    .into(),
            ));
        }
    };
    // Packed q4/q8 MLX tiers are wired end-to-end (sc-10819, epic 9083): the tier is packed-detected
    // from disk (`unet/` & `text_encoder/` `config.json` `quantization` blocks; see
    // `pipeline::load_components`), so the `LoadSpec::quantize` overlay is an advisory no-op on an
    // already-packed tier — exactly as SDXL/boogu/flux2-dev treat it. No reject here.
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(
            "candle kolors registered base/img2img generator does not accept control / IP-adapter \
             overlays; use the dedicated Kolors control or IP-Adapter provider"
                .into(),
        ));
    }
    let device = candle_gen::default_device()?;
    let (load_seal, memory_contract) = if root.exists() {
        let seal = memory_strategy::KolorsLoadSeal::capture_load(
            &root,
            &spec.adapters,
            spec.pid.as_ref(),
            spec.load_shape,
        )?;
        let contract = seal.contract().clone();
        (Some(seal), contract)
    } else {
        // Registry/catalog introspection intentionally permits a missing lazy root. It cannot begin
        // an admitted request: physical-tier and receipt validation both require the real source.
        // sc-22732: the declaration surface carries the SPEC's load shape, so this arm and
        // `memory_strategy::registered_contract` cannot disagree about it.
        (None, route_base().weights_free_memory_contract(spec)?)
    };
    Ok(Box::new(KolorsGenerator {
        descriptor: descriptor(),
        root,
        device,
        loaded_spec: spec.clone(),
        // PiD is an optional aux decoder (epic 7840 / sc-7853): capture the load-spec component (if
        // any) so the lazy component build loads the engine once. Unlike adapters/quant/control above,
        // it is not rejected — `None` simply keeps the byte-exact native-VAE path.
        pid_spec: spec.pid.clone(),
        adapters: spec.adapters.clone(),
        components: Mutex::new(None),
        lifecycle: Mutex::new(()),
        memory_contract,
        load_seal,
        memory_admission: memory_strategy::AdmissionRegistry::new(),
    }))
}

/// Extra activation geometry of NAG on the Kolors UNet's text cross-attention: the SDXL UNet's
/// widest cross-attention level (1280 channels, 5120-wide GEGLU), the 256-token, 4096-wide ChatGLM3
/// context, and one token per 16 pixels at the finest attention level. Mirrors
/// `mlx-gen-kolors`.
pub const KOLORS_NAG_WORKSPACE: gen_core::NagWorkspace = gen_core::NagWorkspace {
    hidden_size: 1280,
    intermediate_size: 5120,
    text_embedding_width: 4096,
    max_text_tokens: 256,
    max_edit_text_tokens: 256,
    activation_element_bytes: 4,
    image_patch_edge: 16,
};

/// NAG on the Kolors UNet: classifier-free guidance (default 5.0) must be off (1.0).
pub fn kolors_nag_capability() -> gen_core::NagCapability {
    gen_core::NagCapability::new(config::DEFAULT_GUIDANCE, 1.0).with_workspace(KOLORS_NAG_WORKSPACE)
}

/// Primary typed route declaration for Candle Kolors (`SW-6979`, `REG-1`).
pub(crate) fn route_base() -> gen_core::RouteRecord {
    gen_core::RouteRecord {
        route_id: MODEL_ID,
        family: "kolors",
        backend: "candle",
        modality: gen_core::Modality::Image,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new(
                    "chatglm3_6b",
                    Some(256),
                )],
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                // The registered generator accepts one Reference as a deterministic latent-init
                // img2img. ControlNet-pose and IP-Adapter remain separate, already-wired bespoke
                // providers.
                kinds: vec![gen_core::ConditioningKind::Reference],
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: true,
                modules: vec![],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: candle_gen::menu_with_aliases(
                    candle_gen::curated_sampler_names(),
                    &[config::DEFAULT_SAMPLER],
                ),
                schedulers: candle_gen::menu_with_aliases(
                    candle_gen::curated_scheduler_names(),
                    &["discrete"],
                ),
                guidance_methods: vec![],
                supports_guidance: true,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                requires_sigma_shift: false,
                supports_h3_image_sampler: false,
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("kolors_sdxl_unet")
                    .with_low_res_start()
                    .with_nag(kolors_nag_capability()),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("sdxl_vae"),
                output_latent_space: Some(&candle_gen::gen_core::SDXL_LATENT_SPACE),
                pixel_stride: Some(SIZE_MULTIPLE),
                token_width: Some(4),
                tiling_law: Some(&candle_gen::gen_core::KL2D_SDXL_TILING_LAW),
                ..Default::default()
            },
            upsamplers: gen_core::UpsamplerSurface {
                components: vec!["pid_decoder"],
                max_temporal_upsample_rounds: 0,
            },
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::FusedMerge,
            )
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "kolors-candle",
                "unet",
                gen_core::adapter_routing::families::sdxl_alias_table(),
                false,
            )),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["chatglm3_6b"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["kolors_sdxl_unet"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["sdxl_vae"],
                        false,
                    ),
                ],
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[gen_core::Quant::Q4, gen_core::Quant::Q8],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::kolors_weight_plan()),
                ..Default::default()
            },
            memory_contract: Some(memory_strategy::memory_contract_spec(MODEL_ID)),
            output: gen_core::OutputSurface {
                preview: gen_core::PreviewSupport::LatentProjection,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            execution: gen_core::ExecutionSurface {
                cfg_batching: gen_core::CfgBatchingDomain::Modes(
                    crate::common::CFG_BATCHING_MODES.to_vec(),
                ),
                ..gen_core::ExecutionSurface::default()
            },
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: 512,
            max_size: 2048,
            size_floor: gen_core::SizeFloor::RangeChecked,
            supported_steps: gen_core::StepSupport::Range {
                min: 1,
                max: NUM_TRAIN_TIMESTEPS as u32,
            },
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: 8,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(config::DEFAULT_STEPS),
            guidance: Some(config::DEFAULT_GUIDANCE),
            sampler: Some(config::DEFAULT_SAMPLER),
            schedule: Some("discrete"),
            shift: None,
            strength: None,
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings: gen_core::RouteBindings::generator(descriptor, load)
            .with_render_plan(compile_kolors)
            .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
            .with_memory_registration(memory_strategy::memory_registration())
            .with_memory_execution_registration(memory_strategy::memory_execution()),
    }
}

pub(crate) fn route_ip_composed() -> gen_core::RouteRecord {
    let mut route = route_base();
    route.route_id = memory_strategy::IP_PROVIDER_ID;
    route.structure.conditioning.pass0_requirement =
        gen_core::Pass0ConditioningRequirement::RequiresReference;
    route.structure.conditioning.modules = vec!["kolors_ip_adapter"];
    route.structure.weight_plan.requires_ip_adapter_overlay = true;
    // The composed IP-Adapter route runs the same NAG-capable UNet text cross-attention.
    route.structure.denoiser = gen_core::ModelBinding::family_model(
        gen_core::FamilyModelSpec::new("kolors_sdxl_unet").with_nag(kolors_nag_capability()),
    );
    route.structure.memory_contract = Some(memory_strategy::memory_contract_spec(
        memory_strategy::IP_PROVIDER_ID,
    ));
    route.defaults.strength = Some(DEFAULT_IP_ADAPTER_SCALE);
    route.bindings = gen_core::RouteBindings::default()
        .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
        .with_composed_memory_registration(memory_strategy::IP_MEMORY_REGISTRATION)
        .with_memory_execution_registration(memory_strategy::ip_memory_execution());
    route
}

pub(crate) fn route_control_composed() -> gen_core::RouteRecord {
    let mut route = route_base();
    route.route_id = memory_strategy::CONTROL_PROVIDER_ID;
    route.structure.conditioning.kinds = vec![gen_core::ConditioningKind::Control];
    route.structure.conditioning.control_kinds = Some(gen_core::AcceptedControlKinds::Only(vec![
        gen_core::ControlKind::Pose,
    ]));
    route.structure.conditioning.pass0_requirement =
        gen_core::Pass0ConditioningRequirement::RequiresControl;
    route.structure.conditioning.modules = vec!["kolors_controlnet_pose"];
    route.structure.weight_plan.requires_control_overlay = true;
    // The composed pose route runs the same NAG-capable UNet text cross-attention.
    route.structure.denoiser = gen_core::ModelBinding::family_model(
        gen_core::FamilyModelSpec::new("kolors_sdxl_unet").with_nag(kolors_nag_capability()),
    );
    route.structure.memory_contract = Some(memory_strategy::memory_contract_spec(
        memory_strategy::CONTROL_PROVIDER_ID,
    ));
    route.defaults.strength = Some(DEFAULT_CONTROL_SCALE);
    route.bindings = gen_core::RouteBindings::default()
        .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
        .with_composed_memory_registration(memory_strategy::CONTROL_MEMORY_REGISTRATION)
        .with_memory_execution_registration(memory_strategy::control_memory_execution());
    route
}

/// Add the Candle Kolors provider to an explicit media registry builder via one-call
/// [`ProviderRegistryBuilder::register_route`](candle_gen::gen_core::ProviderRegistryBuilder::register_route)
/// (`SW-6979`, `REG-1`).
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    // Unconditional (no `cfg(feature = "cuda")`): the memory seams construct on any platform and
    // open no device, so a selector can price Kolors before load on CPU catalogs too.
    registry
        .register_route(route_base())
        .register_route(route_wrappers::route_ip_adapter())
        .register_route(route_wrappers::route_control())
        .register_route(route_ip_composed())
        .register_route(route_control_composed())
        .register_trainer(training::TRAINER_REGISTRATION)
}

/// Register every Kolors memory route's weights-free contract and behavior surface.
///
/// Three routes, two shapes. The registered `kolors` generator takes an ordinary
/// `register_memory_strategy`. The bespoke IP-Adapter and strict-pose compositions are assembled
/// from typed path structs by the worker and have no generator descriptor, so they take
/// `register_composed_memory_strategy` — the seam gen-core provides for a generator-less route
/// (`z_image_control` is the same shape). An ordinary registration would make
/// `ProviderRegistryBuilder::build` fail with "has no matching generator registration", and the
/// catalog's `BESPOKE_MEMORY_ROUTE_WAIVERS` cannot hold them either: that table is keyed on
/// `BESPOKE_UTILITY_CRATES` (descriptor-less crates), and `candle-gen-kolors` ships a descriptor.
pub fn register_memory_contract_surfaces(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_memory_strategy(memory_strategy::memory_registration())
        .register_memory_execution(memory_strategy::memory_execution())
        .register_composed_memory_strategy(memory_strategy::IP_MEMORY_REGISTRATION)
        .register_memory_execution(memory_strategy::ip_memory_execution())
        .register_composed_memory_strategy(memory_strategy::CONTROL_MEMORY_REGISTRATION)
        .register_memory_execution(memory_strategy::control_memory_execution())
}

/// Build the complete explicit Candle Kolors provider catalog.
pub fn provider_registry() -> candle_gen::gen_core::Result<candle_gen::gen_core::ProviderRegistry> {
    register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new()).build()
}

#[cfg(test)]
mod sw6979_route_conformance_tests {
    #[test]
    fn sw6979_route_records_pass_tier0_conformance() {
        let registry = super::provider_registry().unwrap();
        assert_eq!(registry.route_records().len(), 5);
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

        assert_eq!(explicit, ["kolors", "kolors_ip_adapter", "kolors_control"]);
        let trainers: Vec<String> = registry
            .trainers()
            .map(|registration| (registration.descriptor)().id.to_string())
            .collect();
        assert_eq!(trainers, ["kolors"]);
    }

    /// sc-20762 review (BLOCKER 4): the crate used to register **no** memory route, so a selector
    /// could not price any Kolors route before load. `register_providers` alone — no CUDA gate, no
    /// catalog help — must now carry all three routes with their weights-free contract fixtures and
    /// behavior seams, and every one must survive executable conformance.
    #[test]
    fn register_providers_alone_carries_every_kolors_memory_route() {
        use candle_gen::gen_core::{LoadSpec, WeightsSource};
        use std::collections::BTreeSet;

        let expected = BTreeSet::from([
            super::MODEL_ID,
            super::memory_strategy::IP_PROVIDER_ID,
            super::memory_strategy::CONTROL_PROVIDER_ID,
        ]);
        let registry = super::provider_registry().unwrap();
        assert_eq!(
            registry
                .memory_strategy_registrations()
                .map(|registration| registration.provider_id)
                .collect::<BTreeSet<_>>(),
            expected
        );
        for id in &expected {
            assert!(
                registry
                    .route_record(id)
                    .is_some_and(|route| route.structure.memory_contract.is_some()),
                "expected route '{id}' to derive memory contract"
            );
        }
        assert_eq!(
            registry
                .memory_contract_surfaces()
                .unwrap()
                .into_iter()
                .map(|surface| surface.contract.provider_id)
                .collect::<BTreeSet<String>>(),
            expected
                .iter()
                .map(|id| (*id).to_owned())
                .collect::<BTreeSet<_>>()
        );
        assert_eq!(
            registry
                .memory_execution_registrations()
                .map(|registration| registration.provider_id)
                .collect::<BTreeSet<_>>(),
            expected
        );

        gen_core_testkit::memory_contract_surface_registry_conformance(&registry);
        gen_core_testkit::memory_execution_registry_conformance(
            &registry,
            &LoadSpec::new(WeightsSource::Dir("/__weights_free__".into())),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{AdapterKind, AdapterSpec, Conditioning, Image, Modality, Quant};

    #[test]
    fn kolors_registers_and_resolves_as_candle() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .expect("candle kolors is registered");
        assert_eq!(g.descriptor().id, "kolors");
        assert_eq!(g.descriptor().family, "kolors");
        assert_eq!(g.descriptor().backend, "candle");
        assert_eq!(g.descriptor().modality, Modality::Image);
    }

    #[test]
    fn validate_accepts_txt2img_and_single_reference_img2img() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .unwrap();

        let ok = GenerationRequest {
            prompt: "一只猫 / a cat holding a lit candle".into(),
            guidance: Some(5.0),
            negative_prompt: Some("blurry".into()),
            ..Default::default()
        };
        assert!(g.validate(&ok).is_ok());

        let reference = GenerationRequest {
            prompt: "restyle the source as watercolor".into(),
            strength: Some(0.45),
            conditioning: vec![Conditioning::Reference {
                image: Image {
                    width: 8,
                    height: 8,
                    pixels: vec![127; 8 * 8 * 3],
                },
                strength: Some(0.6),
            }],
            ..Default::default()
        };
        assert!(g.validate(&reference).is_ok());

        for bad in [
            GenerationRequest::default(), // empty prompt
            GenerationRequest {
                prompt: "x".into(),
                width: 1020, // not a multiple of 8
                ..Default::default()
            },
            GenerationRequest {
                prompt: "x".into(),
                steps: Some(0),
                ..Default::default()
            },
            GenerationRequest {
                prompt: "x".into(),
                steps: Some(NUM_TRAIN_TIMESTEPS as u32 + 1),
                ..Default::default()
            },
            GenerationRequest {
                prompt: "x".into(),
                conditioning: vec![
                    Conditioning::Reference {
                        image: Image::default(),
                        strength: None,
                    },
                    Conditioning::Reference {
                        image: Image::default(),
                        strength: None,
                    },
                ],
                ..Default::default()
            },
            GenerationRequest {
                prompt: "x".into(),
                strength: Some(0.5),
                ..Default::default()
            },
        ] {
            assert!(g.validate(&bad).is_err(), "should reject: {bad:?}");
        }

        // sc-12612: `SIZE_MULTIPLE` is the pinned stride SceneWorks ties every advertised Kolors
        // bucket to. Pin the value and mutation-check that a size which is a multiple of 4 but not
        // SIZE_MULTIPLE (8) is still rejected with the stride error, and an on-stride size passes.
        assert_eq!(SIZE_MULTIPLE, 8);
        let off_stride = g
            .validate(&GenerationRequest {
                prompt: "x".into(),
                width: 1020, // 255×4 — a multiple of 4 but not SIZE_MULTIPLE
                ..Default::default()
            })
            .unwrap_err()
            .to_string();
        assert!(
            off_stride.contains("multiples of 8"),
            "expected the stride error, got: {off_stride}"
        );
        assert!(g
            .validate(&GenerationRequest {
                prompt: "x".into(),
                width: 1024, // 128×8 — on-stride
                ..Default::default()
            })
            .is_ok());
    }

    #[test]
    fn pre_cancelled_zero_strength_native_and_curated_skip_component_load() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .unwrap();

        for sampler in [None, Some("dpmpp_2m".to_string())] {
            let request = GenerationRequest {
                prompt: "edit the reference".into(),
                width: 512,
                height: 512,
                steps: Some(10),
                sampler: sampler.map(Into::into),
                conditioning: vec![Conditioning::Reference {
                    image: Image {
                        width: 8,
                        height: 8,
                        pixels: vec![127; 8 * 8 * 3],
                    },
                    strength: Some(0.0),
                }],
                ..Default::default()
            };
            request.cancel.cancel();
            let err = g
                .generate(&request, &mut |_| {})
                .expect_err("pre-cancellation must win before the missing snapshot is opened");
            assert!(matches!(err, gen_core::Error::Canceled));
        }
    }

    /// sc-7124: the curated ε/DDPM menu is advertised, so `validate` accepts a curated sampler +
    /// scheduler pair (the worker may send one) and the native `euler_discrete` default, while still
    /// rejecting an unadvertised name — the shared `validate_request` only passes a named sampler that is
    /// in `descriptor().samplers`. GPU-free (lazy generator).
    #[test]
    fn validate_accepts_curated_sampler_and_scheduler() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let g = crate::provider_registry()
            .unwrap()
            .load(MODEL_ID, &spec)
            .unwrap();

        // The native default is still accepted.
        let native = GenerationRequest {
            prompt: "x".into(),
            sampler: Some("euler_discrete".into()),
            ..Default::default()
        };
        assert!(g.validate(&native).is_ok());

        // A curated ε/DDPM sampler + curated scheduler validate OK.
        let curated = GenerationRequest {
            prompt: "x".into(),
            sampler: Some("dpmpp_2m".into()),
            scheduler: Some("karras".into()),
            ..Default::default()
        };
        assert!(g.validate(&curated).is_ok());

        // An unadvertised sampler is still rejected (not silently downgraded).
        let bogus = GenerationRequest {
            prompt: "x".into(),
            sampler: Some("not_a_sampler".into()),
            ..Default::default()
        };
        assert!(g.validate(&bogus).is_err());
    }

    #[test]
    fn load_accepts_adapters_and_rejects_single_file() {
        // `/snap` exists on Ubuntu hosts, which would turn this lazy-loader test into an
        // unintended physical-receipt probe. Keep the fixture guaranteed missing while preserving
        // the exact Kolors repository/revision/tier path shape.
        let temp = tempfile::tempdir().unwrap();
        let root = temp
            .path()
            .join("models--SceneWorks--kolors-mlx")
            .join("snapshots")
            .join(memory_strategy::KOLORS_REVISION)
            .join("bf16");
        let lora =
            LoadSpec::new(WeightsSource::Dir(root.clone())).with_adapters(vec![AdapterSpec::new(
                "/lora.safetensors".into(),
                1.0,
                AdapterKind::Lora,
            )]);
        assert!(load(&lora).is_ok());

        // sc-10819: a packed q4/q8 tier is auto-detected from disk, so `quantize` is NO LONGER a load
        // reject (contrast the LoRA/control overlays above). Load is lazy (no file I/O), so a quant-only
        // spec at a nonexistent dir succeeds — the packed tier is resolved on the first `generate`.
        let quant = LoadSpec::new(WeightsSource::Dir(root)).with_quant(Quant::Q8);
        assert!(
            load(&quant).is_ok(),
            "a quant spec must not be rejected — packed tiers are wired (sc-10819)"
        );

        let single = LoadSpec::new(WeightsSource::File("/x.safetensors".into()));
        let err = load(&single).err().expect("err").to_string();
        assert!(err.contains("snapshot directory"), "got: {err}");
    }

    #[test]
    fn kolors_curated_shared_driver_render_plan_and_eng5_refusals() {
        let registry = provider_registry().expect("candle kolors provider registry");
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/kolors".into()));
        let all_features = registry.all_route_feature_applicability();
        assert!(
            all_features[MODEL_ID]["low_res_start"].applicable,
            "kolors curated route must advertise low_res_start"
        );

        let req = GenerationRequest {
            prompt: "a lighthouse in a storm".into(),
            width: 1024,
            height: 1024,
            count: 1,
            seed: Some(7),
            steps: Some(8),
            guidance: Some(5.0),
            sampler: Some("euler".into()),
            scheduler: Some("karras".into()),
            features: candle_gen::gen_core::FeatureParams {
                low_res_start: Some(gen_core::LowResStartSpec::new(4, Some(0.5))),
                ..Default::default()
            },
            ..Default::default()
        };
        let plan = registry
            .compile_render_plan(MODEL_ID, &spec, &req)
            .expect("compile kolors render plan")
            .expect("curated kolors request produces a RenderPlan");
        assert_eq!(plan.phase_output_size(0), (512, 512));
        assert_eq!(plan.output_size(), (1024, 1024));
        assert_eq!(plan.denoise_spans(), vec![0..4, 4..8]);
        let report = plan
            .low_res_start_execution_report("f32", 4, "base_unet")
            .expect("low_res_start execution report")
            .expect("report present");
        assert_eq!((report.low_width, report.low_height), (512, 512));
        assert_eq!((report.full_width, report.full_height), (1024, 1024));
        assert_eq!(report.k, 4);
        assert_eq!(report.executed_steps, 8);

        // Plain single-reference img2img (`Conditioning::Reference`) compiles with phase-0 reduced grid and sliced schedule.
        let img2img_req = GenerationRequest {
            conditioning: vec![Conditioning::Reference {
                image: Image {
                    width: 64,
                    height: 64,
                    pixels: vec![128; 64 * 64 * 3],
                },
                strength: Some(0.5),
            }],
            features: candle_gen::gen_core::FeatureParams {
                low_res_start: Some(gen_core::LowResStartSpec::new(2, Some(0.5))),
                ..Default::default()
            },
            ..req.clone()
        };
        let img2img_plan = registry
            .compile_render_plan(MODEL_ID, &spec, &img2img_req)
            .expect("compile kolors img2img render plan")
            .expect("curated kolors img2img produces a RenderPlan");
        assert_eq!(img2img_plan.phase_output_size(0), (512, 512));
        assert_eq!(img2img_plan.output_size(), (1024, 1024));
        assert_eq!(img2img_plan.denoise_spans(), vec![0..2, 2..4]);

        // Verify transition_clean_estimate_f32 over DiscreteModelSampling (1100 train steps, 4ch 8x8 unpacked).
        let low_res_plan = *plan.low_res_start().unwrap();
        let sigma_k = plan.denoise_sigmas()[low_res_plan.k];
        let sched = pipeline::kolors_alpha_schedule().unwrap();
        let ms = gen_core::sampling::DiscreteModelSampling::sdxl(&sched);
        let low_latent = vec![0.25f32; 4 * 64 * 64];
        let transitioned = gen_core::transition_clean_estimate_f32(
            gen_core::BoundaryState::CleanEstimate {
                latent: &low_latent,
                source: gen_core::EstimateSource::EndpointEvaluation,
            },
            1,
            4,
            8,
            &low_res_plan,
            sigma_k,
            &ms,
            plan.base_seed(),
            0,
            0,
            0,
        )
        .unwrap();
        assert_eq!(transitioned.len(), 4 * 128 * 128);
        assert!(transitioned.iter().all(|v| v.is_finite()));

        // ENG-5 refusal: native `euler_discrete` sampler refuses `low_res_start`.
        let mut native_req = req.clone();
        native_req.sampler = Some("euler_discrete".into());
        native_req.scheduler = None;
        assert!(matches!(
            registry.compile_render_plan(MODEL_ID, &spec, &native_req),
            Err(gen_core::Error::Unsupported(_))
        ));

        // ENG-5 refusal: `"discrete"` schedule refuses `low_res_start`.
        let mut discrete_req = req.clone();
        discrete_req.scheduler = Some("discrete".into());
        assert!(matches!(
            registry.compile_render_plan(MODEL_ID, &spec, &discrete_req),
            Err(gen_core::Error::Unsupported(_))
        ));

        // ENG-5 refusal: ControlNet / IP-Adapter load specs refuse `low_res_start`.
        let mut ip_spec = spec.clone();
        ip_spec.ip_adapter = Some(WeightsSource::File("/nonexistent/ip.safetensors".into()));
        for eng5_spec in [
            spec.clone()
                .with_control(WeightsSource::Dir("/nonexistent/control".into())),
            ip_spec,
        ] {
            assert!(matches!(
                registry.compile_render_plan(MODEL_ID, &eng5_spec, &req),
                Err(gen_core::Error::Unsupported(_))
            ));
        }

        // ENG-5 refusal: Control conditioning refuses `low_res_start`.
        let mut control_req = req.clone();
        control_req.conditioning = vec![Conditioning::Control {
            image: Image {
                width: 64,
                height: 64,
                pixels: vec![0; 64 * 64 * 3],
            },
            kind: gen_core::ControlKind::Pose,
            scale: Some(0.8),
        }];
        assert!(matches!(
            registry.compile_render_plan(MODEL_ID, &spec, &control_req),
            Err(gen_core::Error::Unsupported(_))
        ));

        let g = registry.load(MODEL_ID, &spec).expect("load kolors");
        // Small non-zero strength with `low_res_start` uses `resolve_img2img_init_time_step` (`start = 1`, `M = 7`),
        // matching `mlx-gen-kolors` instead of truncating to `steps - (steps * strength) = 0`.
        let small_strength_req = GenerationRequest {
            conditioning: vec![Conditioning::Reference {
                image: Image {
                    width: 64,
                    height: 64,
                    pixels: vec![128; 64 * 64 * 3],
                },
                strength: Some(0.05),
            }],
            features: candle_gen::gen_core::FeatureParams {
                low_res_start: Some(gen_core::LowResStartSpec::new(3, Some(0.5))),
                ..Default::default()
            },
            ..req.clone()
        };
        assert!(g.validate(&small_strength_req).is_ok());
        let small_strength_plan = registry
            .compile_render_plan(MODEL_ID, &spec, &small_strength_req)
            .expect("compile small-strength kolors low_res_start plan")
            .expect("plan present");
        assert_eq!(small_strength_plan.denoise_spans(), vec![0..3, 3..7]);

        // Out-of-range reference strength (`1.5`) with `low_res_start` must be refused with `Unsupported`
        // rather than silently clamped in both `compile_render_plan` and `validate`.
        let out_of_range_strength_req = GenerationRequest {
            conditioning: vec![Conditioning::Reference {
                image: Image {
                    width: 64,
                    height: 64,
                    pixels: vec![128; 64 * 64 * 3],
                },
                strength: Some(1.5),
            }],
            features: candle_gen::gen_core::FeatureParams {
                low_res_start: Some(gen_core::LowResStartSpec::new(2, Some(0.5))),
                ..Default::default()
            },
            ..req.clone()
        };
        assert!(matches!(
            registry.compile_render_plan(MODEL_ID, &spec, &out_of_range_strength_req),
            Err(gen_core::Error::Unsupported(_))
        ));
        assert!(matches!(
            g.validate(&out_of_range_strength_req),
            Err(gen_core::Error::Unsupported(_))
        ));

        // `executed_steps == 0` (`strength == 1.0` -> `start == steps`) with `low_res_start` must fail
        // with `Error::Unsupported`, not return `Ok(None)` or `Ok(())`.
        let zero_executed_steps_req = GenerationRequest {
            conditioning: vec![Conditioning::Reference {
                image: Image {
                    width: 64,
                    height: 64,
                    pixels: vec![128; 64 * 64 * 3],
                },
                strength: Some(1.0),
            }],
            features: candle_gen::gen_core::FeatureParams {
                low_res_start: Some(gen_core::LowResStartSpec::new(2, Some(0.5))),
                ..Default::default()
            },
            ..req.clone()
        };
        assert!(matches!(
            registry.compile_render_plan(MODEL_ID, &spec, &zero_executed_steps_req),
            Err(gen_core::Error::Unsupported(_))
        ));
        assert!(matches!(
            g.validate(&zero_executed_steps_req),
            Err(gen_core::Error::Unsupported(_))
        ));

        // `validate(&req)` must reject illegal `low_res_start` step splits (`k == 0`, `k >= executed_steps`)
        // and illegal phase-0 geometries (`scale: Some(0.3)` or phase-0 dimensions below `min_size`).
        for bad_low_res_req in [
            GenerationRequest {
                features: candle_gen::gen_core::FeatureParams {
                    low_res_start: Some(gen_core::LowResStartSpec::new(0, Some(0.5))),
                    ..Default::default()
                },
                ..req.clone()
            },
            GenerationRequest {
                features: candle_gen::gen_core::FeatureParams {
                    low_res_start: Some(gen_core::LowResStartSpec::new(8, Some(0.5))),
                    ..Default::default()
                },
                ..req.clone()
            },
            GenerationRequest {
                features: candle_gen::gen_core::FeatureParams {
                    low_res_start: Some(gen_core::LowResStartSpec::new(4, Some(0.3))),
                    ..Default::default()
                },
                ..req.clone()
            },
            GenerationRequest {
                width: 256,
                height: 256,
                features: candle_gen::gen_core::FeatureParams {
                    low_res_start: Some(gen_core::LowResStartSpec::new(4, Some(0.5))),
                    ..Default::default()
                },
                ..req.clone()
            },
        ] {
            assert!(
                matches!(
                    g.validate(&bad_low_res_req),
                    Err(gen_core::Error::Unsupported(_))
                ),
                "validate must reject illegal low_res_start request: {bad_low_res_req:?}"
            );
            assert!(
                matches!(
                    registry.compile_render_plan(MODEL_ID, &spec, &bad_low_res_req),
                    Err(gen_core::Error::Unsupported(_))
                ),
                "compile_render_plan must reject illegal low_res_start request: {bad_low_res_req:?}"
            );
        }
    }

    #[test]
    fn candle_kolors_native_euler_discrete_compiles_render_plan_with_exact_load_rebind() {
        let registry = provider_registry().expect("kolors registry");
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/kolors".into()));
        let req = GenerationRequest {
            prompt: "a misty mountain landscape".into(),
            width: 1024,
            height: 1024,
            steps: Some(8),
            seed: Some(19),
            ..Default::default()
        };
        let plan = registry
            .compile_render_plan(MODEL_ID, &spec, &req)
            .unwrap()
            .expect("native Kolors txt2img must compile a RenderPlan");
        assert_eq!(plan.sampler(), config::DEFAULT_SAMPLER);
        assert_eq!(plan.executed_steps(), 8);
        assert_eq!(plan.sigmas().last(), Some(&0.0));
        let rebound = plan
            .rebind_load_placement(
                &spec
                    .clone()
                    .with_offload_policy(gen_core::OffloadPolicy::Sequential),
            )
            .unwrap();
        assert_eq!(rebound.executed_steps(), 8);

        let img2img_req = GenerationRequest {
            conditioning: vec![Conditioning::Reference {
                image: Image {
                    width: 64,
                    height: 64,
                    pixels: vec![128; 64 * 64 * 3],
                },
                strength: Some(0.5),
            }],
            ..req
        };
        let img_plan = registry
            .compile_render_plan(MODEL_ID, &spec, &img2img_req)
            .unwrap()
            .expect("native Kolors img2img must compile a RenderPlan");
        assert_eq!(img_plan.sampler(), config::DEFAULT_SAMPLER);
        assert_eq!(img_plan.executed_steps(), 4);
    }

    /// Kolors guides its UNet text cross-attention with NAG (CFG off) on every route: the base route
    /// (whose UNet is then the vendored build) and the IP-Adapter and pose ControlNet routes, registered
    /// and composed, which keep their image and control branches unguided (MLX serves the same modes
    /// with NAG through its single Kolors route). All declare the one capability over the one workspace.
    #[test]
    fn kolors_declares_nag_on_every_route() {
        use candle_gen::gen_core::{FeatureParams, NagConfig, PagConfig};
        let guided = |guidance: Option<f32>| GenerationRequest {
            prompt: "a lantern".into(),
            guidance,
            features: FeatureParams {
                nag: Some(NagConfig {
                    negative_prompt: "blurry".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let base = descriptor();
        assert_eq!(base.capabilities.nag, Some(kolors_nag_capability()));
        let request = guided(Some(1.0));
        assert!(pipeline::nag_unet_build(&request));
        let mut off = guided(Some(1.0));
        off.features.nag.as_mut().unwrap().phi = 0.0;
        assert!(!pipeline::nag_unet_build(&off));
        assert!(!pipeline::nag_unet_build(&GenerationRequest::default()));
        for descriptor in [
            base,
            route_ip_composed().compute_descriptor(),
            route_control_composed().compute_descriptor(),
            route_wrappers::ip_adapter_descriptor(),
            route_wrappers::control_descriptor(),
        ] {
            let id = descriptor.id;
            let capabilities = &descriptor.capabilities;
            assert_eq!(capabilities.nag, Some(kolors_nag_capability()), "{id}");
            assert_eq!(
                capabilities.nag.unwrap().workspace,
                Some(KOLORS_NAG_WORKSPACE),
                "{id}"
            );
            let resolved = capabilities.resolve_nag(&request).unwrap();
            assert_eq!(resolved.unwrap().negative_prompt, "blurry", "{id}");
            // CFG (the 5.0 default or explicit) and PAG are refused alongside NAG.
            assert!(capabilities.resolve_nag(&guided(None)).is_err(), "{id}");
            assert!(
                capabilities.resolve_nag(&guided(Some(5.0))).is_err(),
                "{id}"
            );
            let mut pag = guided(Some(1.0));
            pag.features.pag = Some(PagConfig {
                scale: 1.5,
                ..Default::default()
            });
            assert!(capabilities.resolve_nag(&pag).is_err(), "{id}");
            for (phi, alpha) in [(0.0, 0.25), (4.0, 0.0)] {
                let mut inactive = guided(Some(1.0));
                let nag = inactive.features.nag.as_mut().unwrap();
                (nag.phi, nag.alpha) = (phi, alpha);
                assert!(
                    capabilities.resolve_nag(&inactive).unwrap().is_none(),
                    "{id}"
                );
            }
        }
    }
}
