//! `ZImage` — the **base** (non-distilled, full-CFG) Z-Image implementation of
//! [`mlx_gen::Generator`] (sc-8320), registered as its own engine id `z_image` alongside the
//! distilled `z_image_turbo` ([`crate::model`]) and `z_image_turbo_control`
//! ([`crate::model_control`]).
//!
//! The base and Turbo share the **identical** `ZImageTransformer2DModel` architecture (n_layers=30,
//! dim=3840, n_heads=30, cap_feat_dim=2560, qk_norm, rope_theta=256, t_scale=1000) — verified against
//! both `transformer/config.json`s — so this generator **reuses** [`crate::transformer::ZImageTransformer`],
//! the loader, the VAE, and the text encoder unchanged. The deltas (all from the base model card /
//! `scheduler/scheduler_config.json`) are:
//!
//! * **Scheduler shift = 6.0** (Turbo = 3.0). `FlowMatchEulerDiscreteScheduler`, `shift=6.0`,
//!   `use_dynamic_shifting=false` — static, resolution-independent.
//! * **Default steps = 50** (Turbo = 4). The base is undistilled; the card recommends 28–50.
//! * **Real classifier-free guidance** (Turbo is guidance-distilled → CFG-free). The base is a
//!   non-distilled foundation model: it supports full CFG (`guidance_scale` 3.0–5.0, default 4.0) and
//!   a negative prompt. Each step runs the DiT twice (cond + uncond) and combines
//!   `v = v_uncond + guidance·(v_cond − v_uncond)` — see [`pipeline::denoise_cfg_with_progress`].
//!   `guidance == 1.0` collapses to a single cond forward (Turbo-equivalent cost).
//!
//! [`load`] assembles the model from a `Tongyi-MAI/Z-Image` snapshot directory (the same diffusers
//! multi-component tree the Turbo loader consumes); the coordinator points the catalog entry + re-pin
//! at that snapshot (a follow-up). Turbo and the control variant are untouched.

use std::sync::{Arc, Mutex};

use mlx_gen::gen_core;
use mlx_gen::gen_core::weight_plan::WeightPlanReceipt;
use mlx_gen::tokenizer::TextTokenizer;
use mlx_gen::{
    GenerationOutput, GenerationRequest, Generator, LatentDecoder, LoadSpec, ModelDescriptor,
    Progress, Residency, Result,
};
use mlx_gen_pid::resolve_pid_decoder_at_sigma;

use crate::model::{validate_request, ZImageHeavyOwned};
use crate::pipeline::{self, encode_init_latents, init_time_step};
use crate::text_encoder::TextEncoder;

/// Base Z-Image default steps — undistilled foundation model. The card recommends 28–50; 50 matches
/// the reference `ZImagePipeline` example (`num_inference_steps=50`). Used when a request omits `steps`.
pub(crate) const DEFAULT_STEPS: u32 = 50;

/// Flow-match time-shift for the **base** Z-Image: `scheduler/scheduler_config.json`
/// (`FlowMatchEulerDiscreteScheduler`, `shift=6.0`, `use_dynamic_shifting=false`) — static,
/// resolution-independent. **This is the sole scheduler delta vs Turbo (3.0).**
pub(crate) const SCHEDULE_SHIFT: f32 = 6.0;

/// Default CFG scale for the base — the card recommends 3.0–5.0; 4.0 matches the reference
/// `ZImagePipeline` example (`guidance_scale=4`). Used when a request omits `guidance`.
pub(crate) const DEFAULT_GUIDANCE: f32 = 4.0;

/// Registry id for the **base** Z-Image (non-Turbo). Coexists with `z_image_turbo` +
/// `z_image_turbo_control` — distinct id and registration, no clash.
pub const MODEL_ID: &str = "z_image";

/// PiD backbone tag for the base Z-Image (epic 7840). Identical VAE latent space to Turbo (Flux1-dev's
/// 16-ch VAE), so it reuses the same `flux` PiD student via the `zimage-turbo` registry alias.
pub const PID_BACKBONE: &str = "zimage-turbo";

/// Perturbed-Attention Guidance (PAG) capability descriptor for base (non-Turbo) Z-Image.
pub fn base_pag_capability() -> gen_core::PagCapability {
    gen_core::PagCapability {
        num_blocks: 30,
        block_domain: std::borrow::Cow::Borrowed("layers"),
        default_layers: vec![15],
        default_start: 0.0,
        default_stop: 1.0,
        recommended_scale: 1.5,
        max_scale: gen_core::DEFAULT_PAG_MAX_SCALE,
    }
}

/// Primary typed route declaration for base Z-Image (`REG-1`, `AP5`).
pub(crate) fn route_base() -> gen_core::RouteRecord {
    let mut route = crate::model::route_turbo();
    route.route_id = MODEL_ID;
    route.structure.sampling.supports_true_cfg = true;
    route.structure.denoiser = gen_core::ModelBinding::family_model(
        gen_core::FamilyModelSpec::new("z_image_dit")
            .with_low_res_start()
            .with_pag(base_pag_capability()),
    );
    route.defaults.steps = Some(DEFAULT_STEPS);
    route.defaults.guidance = Some(DEFAULT_GUIDANCE);
    route.defaults.shift = Some(SCHEDULE_SHIFT);
    route.bindings =
        gen_core::RouteBindings::generator(descriptor, |spec| load(spec).map_err(Into::into))
            .with_footprint(crate::model::component_footprint)
            .with_render_plan(crate::model::compile_base)
            .with_memory_registration(MEMORY_REGISTRATION)
            .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
            .with_memory_behavior_registration(MEMORY_BEHAVIOR_REGISTRATION)
            .with_memory_execution_registration(MEMORY_EXECUTION_REGISTRATION);
    route
}

/// Base Z-Image's identity + capabilities — constructible without loading weights. Unlike Turbo, the
/// base is a non-distilled foundation model: real CFG (guidance + negative prompt) is supported.
pub fn descriptor() -> ModelDescriptor {
    route_base().compute_descriptor()
}

/// A loaded base Z-Image generator — the cached descriptor, the (tiny, always-warm) tokenizer, and the
/// component-residency strategy. Same component set as [`crate::model::ZImageTurbo`] (Qwen text
/// encoder, DiT, VAE, and an optional PiD overlay), driven through the identical shared [`Residency`]
/// seam. SC-15806 makes residency request-scoped: `GenerationMemory::stage_residency` selects
/// phase-staged execution, while the legacy [`LoadSpec::offload_policy`] is ignored for Z-Image.
pub struct ZImage {
    descriptor: ModelDescriptor,
    tokenizer: TextTokenizer,
    /// The provider's half of the shared memory-strategy handshake (SC-15449 / SC-15615), built from the
    /// `LoadSpec` at load so its asset facts describe the snapshot this generator actually loaded.
    memory_strategy: mlx_gen::gen_core::MemoryProviderContract,
    loaded_tier: mlx_gen::gen_core::MemoryNumericTier,
    loaded_spec: LoadSpec,
    adapters: Vec<mlx_gen::AdapterSpec>,
    /// Shared request-scoped residency. The first warm request populates the pair; staged requests
    /// evict it before loading either phase.
    residency: Residency<TextEncoder, ZImageHeavyOwned>,
    /// Retained deterministic [`WeightPlanReceipt`]s emitted by every component load through the
    /// 10-stage weight lifecycle (`SW-6992`, `WGT-1`, `WGT-2`).
    weight_plan_receipts: Arc<Mutex<Vec<WeightPlanReceipt>>>,
}

impl ZImage {
    /// Return all typed [`WeightPlanReceipt`]s emitted while loading components for this generator.
    pub fn weight_plan_receipts(&self) -> Vec<WeightPlanReceipt> {
        self.weight_plan_receipts
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }
}

/// Construct a [`ZImage`] from a [`LoadSpec`].
///
/// `spec.weights` must be a [`mlx_gen::WeightsSource::Dir`] pointing at a `Tongyi-MAI/Z-Image` snapshot (the
/// diffusers multi-component tree — `tokenizer/ text_encoder/ transformer/ vae/`). The load is
/// byte-identical to the Turbo loader (the transformer architecture is the same); only the generate-time
/// schedule + CFG differ. `spec.quantize` (Q4/Q8) quantizes the **whole model** after the dense bf16
/// load, exactly as Turbo.
pub fn load(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    // F-090 + F-172: the non-control load body is byte-identical to the plain Turbo loader (same
    // loaders, whole-model quant order, adapter path, PiD overlay) and shares the request-scoped
    // residency builder. Only the per-id error text (precision override / single-file rejection)
    // differs.
    let (tokenizer, residency, weight_plan_receipts) = crate::model::load_residency_with_receipts(
        spec,
        MODEL_ID,
        "z_image: only dense bf16 is wired in the Rust port; the text encoder already runs f32 \
         internally (drop the precision override)",
        "z_image expects a snapshot directory (tokenizer/ text_encoder/ transformer/ vae/), \
                 not a single .safetensors file",
    )?;
    let loaded_tier = crate::memory_strategy::loaded_tier(spec, MODEL_ID)?;
    Ok(Box::new(ZImage {
        memory_strategy: crate::memory_strategy::memory_strategy_contract(MODEL_ID, spec)?,
        loaded_tier,
        loaded_spec: spec.clone(),
        adapters: spec.adapters.clone(),
        descriptor: descriptor(),
        tokenizer,
        residency,
        weight_plan_receipts,
    }))
}

// Hand-written rather than `impl_generator!` because this provider also implements the shared
// memory-strategy hooks (SC-15449 / SC-15615); `descriptor` / `validate` / `generate` are the identical
// plain delegation the macro would have emitted.
impl Generator for ZImage {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        validate_request(self.descriptor.id, &self.descriptor.capabilities, req).map_err(Into::into)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        let plan = crate::model::compile_base_trajectory(req)?;
        self.generate_planned(req, &plan, None, on_progress)?
            .output
            .ok_or_else(|| {
                gen_core::Error::Msg(format!("{MODEL_ID}: generator returned no output"))
            })
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let plan = crate::model::compile_base_trajectory(req)?;
        self.generate_planned(req, &plan, None, on_progress)
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        self.generate_with_memory_execution(req, None, None, on_progress)
    }

    fn generate_with_memory_execution(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        let plan = crate::model::compile_base_trajectory(req)?;
        self.generate_planned_with_execution(req, &plan, execution, observer, on_progress)
    }

    fn generate_planned(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        scope: Option<&mut dyn gen_core::MemoryRequestScope>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let mut scope_observer = scope.map(gen_core::LegacyScopePhaseObserver);
        let observer = scope_observer
            .as_mut()
            .map(|obs| obs as &mut dyn gen_core::PhaseObserver);
        mlx_gen::image_execution::without_capture(|| {
            self.generate_planned_with_memory_execution(req, plan, None, observer, on_progress)
        })
    }

    fn generate_planned_with_memory_execution(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        self.render_planned(req, plan, execution, observer, on_progress)
            .map_err(Into::into)
    }

    fn generate_planned_with_execution_report(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        scope: Option<&mut dyn gen_core::MemoryRequestScope>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        let mut scope_observer = scope.map(gen_core::LegacyScopePhaseObserver);
        let observer = scope_observer
            .as_mut()
            .map(|obs| obs as &mut dyn gen_core::PhaseObserver);
        self.generate_planned_with_execution(req, plan, None, observer, on_progress)
    }

    fn generate_planned_with_execution(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        mlx_gen::image_execution::complete_planned_image_report_with_execution(
            self,
            req,
            plan,
            execution,
            observer,
            on_progress,
            || {
                mlx_gen::image_execution::applied_adapter_controls(
                    "ZImage.applied_adapter_controls",
                    &self.adapters,
                );
            },
        )
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        Some(&self.memory_strategy)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        crate::memory_strategy::safety_check(&self.memory_strategy, self.loaded_tier, context)
    }

    fn begin_memory_strategy_request(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::Result<Option<Box<dyn gen_core::MemoryRequestScope + '_>>> {
        crate::memory_strategy::begin_request(
            MODEL_ID,
            &self.memory_strategy,
            self.loaded_tier,
            context,
        )
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        crate::memory_strategy::prepare_execution(
            MODEL_ID,
            &self.memory_strategy,
            self.loaded_tier,
            context,
        )
    }
}

impl ZImage {
    /// The rich-`Result` body behind [`Generator::generate`] and [`Generator::generate_planned`].
    ///
    /// The staged residency lifecycle (encode cond+uncond → drop the text encoder under `Sequential`
    /// → load the DiT/VAE/PiD → denoise/decode → free the heavy bundle) is driven by
    /// [`ResidencyStageDriver`] (`SW-7014`) and [`gen_core::RenderRun`] (`SW-6947`).
    /// Base delta vs Turbo: real CFG (a negative-prompt uncond branch) and no bf16 cap cast.
    fn render_planned(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<gen_core::GenerationReport> {
        self.validate(req)?;
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&gen_core::RenderLoadBinding::from_spec(&self.loaded_spec))?;
        let resolved_pag = self.descriptor.capabilities.resolve_pag(MODEL_ID, req)?;

        let mut default_observer = if observer.is_none() {
            execution.map(|exec| exec.observer())
        } else {
            None
        };
        let active_observer: Option<&mut dyn gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn gen_core::PhaseObserver),
        };
        let run = gen_core::RenderRun::with_phase_observer(plan, &req.cancel, active_observer);
        let steps = req.steps.unwrap_or(DEFAULT_STEPS) as usize;
        let base_seed = run.plan().base_seed();
        // Real CFG: the request's `guidance` is the classifier-free guidance scale; default 4.0. A
        // value of 1.0 turns CFG off (single cond forward, Turbo-equivalent cost).
        let guidance = run.plan().guidance();
        let cfg_on = guidance != 1.0;

        // img2img: a single `Reference` image, with a per-reference strength overriding `req.strength`.
        let reference = pipeline::resolve_reference(req, MODEL_ID)?;
        let start_step = match reference {
            Some((_, strength)) => {
                if req.features.low_res_start.is_some() {
                    gen_core::resolve_img2img_init_time_step(steps, strength)?
                } else {
                    init_time_step(steps, strength)
                }
            }
            None => 0,
        };
        let is_img2img = start_step > 0;

        // sc-13571 / GitHub #1658: DiT-dropping staged decode (see `crate::model` for the turbo path).
        let pipeline::RequestRungs {
            stage_residency,
            streamable,
            tiling,
            attention_budget,
            block_window,
            encoder_window,
        } = pipeline::resolve_request_rungs(req, &self.memory_strategy, MODEL_ID)?;
        let lifetimes = crate::memory_strategy::component_lifetimes(MODEL_ID)?;
        let driver =
            self.residency
                .stage_driver(execution, lifetimes, stage_residency, streamable)?;
        let stage_residency = driver.stage_residency();
        let streamable = driver.streamable();
        mlx_gen::image_execution::policy_debug("stage_residency", &stage_residency);
        mlx_gen::image_execution::policy_debug("streamable", &streamable);
        mlx_gen::image_execution::policy_debug("decode_tiling", &tiling);
        mlx_gen::image_execution::policy_debug("attention_budget", &attention_budget);
        mlx_gen::image_execution::policy_debug("transformer_window", &block_window);
        mlx_gen::image_execution::policy_debug(
            "encoder_window",
            &encoder_window.map(|scope| scope.window),
        );
        if let Some(pag) = resolved_pag.as_ref() {
            mlx_gen::image_execution::policy_debug("pag", pag);
        }
        let images = driver.run_three_phase_with_prepare(
            &req.cancel,
            req.use_pid(),
            on_progress,
            None::<fn() -> Result<()>>,
            |_| Ok(()),
            // ── Phase A: prompt → (cap, neg_cap). The base is undistilled and runs real CFG; unlike
            // Turbo there is no bf16 seed-parity golden to match, so keep the conditioning at the text
            // encoder's native precision and let the DiT promote per-op against the bf16 weights.
            |text_encoder: &TextEncoder, ()| {
                run.encode(|| {
                    pipeline::calibration_fault(
                        req,
                        mlx_gen::gen_core::MemoryPhase::Conditioning,
                        MODEL_ID,
                    )?;
                    let cap = pipeline::encode_prompt(
                        &self.tokenizer,
                        text_encoder,
                        &req.prompt,
                        MODEL_ID,
                        encoder_window,
                    )?;
                    let neg_cap = if cfg_on {
                        let neg = req.negative_prompt.as_deref().unwrap_or("");
                        Some(pipeline::encode_uncond(
                            &self.tokenizer,
                            text_encoder,
                            neg,
                            encoder_window,
                        )?)
                    } else {
                        None
                    };
                    Ok((cap, neg_cap))
                })
            },
            // Materialize cap (+neg_cap) while the encoder is still alive (Sequential only) — MLX is
            // lazy, so an un-evaluated output keeps the encoder referenced through the graph and the
            // drop would free nothing.
            |encoded| {
                let Some((cap, neg_cap)) = encoded else {
                    return Ok(());
                };
                use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
                let policy = mlx_gen::exec_policy::MlxExecPolicy::new();
                match neg_cap {
                    Some(neg) => policy.materialize_all([cap, neg])?,
                    None => policy.materialize(cap)?,
                }
                Ok(())
            },
            // ── Phase B (denoise): heavy bundle + (cap, neg_cap) → (evaluated latents, PiD decoder).
            |heavy: &ZImageHeavyOwned, (cap, neg_cap), on_progress| {
                run.begin_rendering()?;
                pipeline::calibration_fault(
                    req,
                    mlx_gen::gen_core::MemoryPhase::Denoise,
                    MODEL_ID,
                )?;
                let capture_sigma = run.plan().capture_sigma();
                let pid_decoder = resolve_pid_decoder_at_sigma(
                    heavy.pid.as_ref(),
                    req,
                    base_seed,
                    MODEL_ID,
                    capture_sigma,
                )?;

                // VAE-encode the init image once at Phase-0 output dimensions.
                let clean = if is_img2img {
                    let (image, _) = reference.expect("is_img2img implies a reference");
                    let (init_w, init_h) = run.plan().phase_output_size(0);
                    Some(encode_init_latents(&heavy.vae, image, init_w, init_h)?)
                } else {
                    None
                };

                let sampler_name = req.sampler.as_deref();
                let sigmas = run.plan().denoise_sigmas();
                let spans = run.plan().denoise_spans();
                let neg_cap_ref = neg_cap.as_ref();
                let resolved_pag_ref = resolved_pag.as_ref();
                let actual_steps = run.plan().executed_steps() as u32;
                let latents = pipeline::denoise_batch_planned(
                    &run,
                    req.count,
                    clean.as_ref(),
                    on_progress,
                    |latents, seed, op| {
                        pipeline::denoise_cfg_planned(
                            &heavy.transformer,
                            sigmas,
                            &spans,
                            Some(&run),
                            sampler_name,
                            seed,
                            latents,
                            &cap,
                            neg_cap_ref,
                            guidance,
                            attention_budget,
                            block_window,
                            &req.cancel,
                            &req.preview,
                            resolved_pag_ref,
                            op,
                        )
                    },
                )?;
                Ok((latents, pid_decoder, actual_steps))
            },
            // Materialize the latents so the DiT is no longer held via the lazy graph, then it is shed.
            |mid| {
                let Some(mid) = mid else {
                    return Ok(());
                };
                use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
                mlx_gen::exec_policy::MlxExecPolicy::new().materialize_all(mid.0.iter())
            },
            // ── Phase C (decode): light (VAE) view + latents → images. Tiled under `Sequential`.
            |view, (latents, pid_decoder, actual_steps), on_progress| {
                let report = run.decode_phase(|| -> Result<_> {
                    pipeline::calibration_fault(
                        req,
                        mlx_gen::gen_core::MemoryPhase::Decode,
                        MODEL_ID,
                    )?;
                    let decoder: &dyn LatentDecoder = pid_decoder
                        .as_ref()
                        .map(|d| d as &dyn LatentDecoder)
                        .unwrap_or(view.vae);
                    let images = pipeline::decode_batch(
                        decoder,
                        tiling.as_ref(),
                        latents,
                        &req.cancel,
                        on_progress,
                    )?;
                    let mut report =
                        gen_core::GenerationReport::from_output(GenerationOutput::Images(images));
                    report.pag = resolved_pag
                        .as_ref()
                        .map(|resolved| resolved.execution_report(actual_steps));
                    report.low_res_start =
                        plan.low_res_start_execution_report("bf16", 2, "base_dit")?;
                    Ok(report)
                })?;
                run.finish_rendering();
                Ok(report)
            },
        )?;
        Ok(images)
    }
}

/// The shared memory-strategy contract registration (SC-15449) — resolvable before any weights load, so
/// the worker can select a strategy from the static declaration plus its own measured evidence.
pub const MEMORY_REGISTRATION: mlx_gen::gen_core::MemoryRegistration = mlx_gen::gen_core::profile_memory_registration!(
    crate::memory_strategy::MEMORY_PROFILE,
    MODEL_ID,
    |spec| crate::memory_strategy::memory_strategy_contract(MODEL_ID, spec),
);
pub const MEMORY_BEHAVIOR_REGISTRATION: mlx_gen::gen_core::MemoryBehaviorRegistration = mlx_gen::gen_core::profile_memory_behavior_registration!(
    crate::memory_strategy::MEMORY_PROFILE,
    MODEL_ID,
    crate::memory_strategy::registered_scope,
);
pub const MEMORY_EXECUTION_REGISTRATION: mlx_gen::gen_core::MemoryExecutionRegistration = mlx_gen::gen_core::profile_memory_execution_registration!(
    crate::memory_strategy::MEMORY_PROFILE,
    MODEL_ID,
    crate::memory_strategy::registered_execution,
);

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::Modality;

    #[test]
    fn descriptor_is_base_z_image() {
        let d = descriptor();
        assert_eq!(d.id, "z_image");
        assert_eq!(d.family, "z-image");
        assert_eq!(d.modality, Modality::Image);
        assert!(d.capabilities.supports_lora && d.capabilities.supports_lokr);
        // The base delta vs Turbo: real CFG + negative prompt are supported.
        assert!(d.capabilities.supports_guidance);
        assert!(d.capabilities.supports_true_cfg);
        assert!(d.capabilities.supports_negative_prompt);
    }

    #[test]
    fn base_descriptor_differs_from_turbo_only_in_cfg() {
        // The two share family/backend/modality/size envelope; the documented delta is CFG support.
        let base = descriptor();
        let turbo = crate::model::descriptor();
        assert_eq!(base.family, turbo.family);
        assert_eq!(base.backend, turbo.backend);
        assert_eq!(base.modality, turbo.modality);
        assert_eq!(base.capabilities.min_size, turbo.capabilities.min_size);
        assert_eq!(base.capabilities.max_size, turbo.capabilities.max_size);
        // Distinct ids — they coexist in the registry.
        assert_ne!(base.id, turbo.id);
        // Turbo is guidance-distilled (CFG off); base is full-CFG.
        assert!(turbo.capabilities.supports_guidance);
        assert!(base.capabilities.supports_guidance);
    }

    #[test]
    fn base_schedule_and_steps_match_the_model_card() {
        // The base config's two scalar deltas vs Turbo: shift 6.0 (Turbo 3.0) and default steps 50
        // (Turbo 4). These are the load-bearing port values from scheduler_config.json + the card.
        assert_eq!(SCHEDULE_SHIFT, 6.0);
        assert_eq!(crate::model::SCHEDULE_SHIFT, 3.0);
        assert_eq!(DEFAULT_STEPS, 50);
        assert_eq!(crate::model::DEFAULT_STEPS, 4);
        assert_eq!(DEFAULT_GUIDANCE, 4.0);
    }

    #[test]
    fn validate_accepts_guidance_and_negative_prompt() {
        // Real-CFG variant: guidance + a negative prompt are accepted (the Turbo descriptor rejects them).
        let caps = descriptor().capabilities;
        let req = GenerationRequest {
            prompt: "a fox".into(),
            guidance: Some(4.0),
            negative_prompt: Some("blurry".into()),
            ..Default::default()
        };
        assert!(
            validate_request(MODEL_ID, &caps, &req).is_ok(),
            "base must accept guidance + negative prompt"
        );
    }

    #[test]
    fn load_rejects_single_file_source() {
        use mlx_gen::WeightsSource;
        let spec = LoadSpec::new(WeightsSource::File("/tmp/z.safetensors".into()));
        let err = load(&spec).err().expect("expected an error").to_string();
        assert!(err.contains("snapshot directory"), "got: {err}");
    }

    // SC-15806: weight-free proof that BASE construction is request-scoped for both legacy policy
    // values. The fixture is complete through encoder/tokenizer admission but deliberately omits the
    // transformer and VAE, so construction can only succeed by retaining the heavy loader closures.
    // Uses the base's own precision/single-file messages so the guard strings match `load`.
    const BASE_PRECISION_MSG: &str =
        "z_image: only dense bf16 is wired in the Rust port; the text encoder already runs f32 \
         internally (drop the precision override)";
    const BASE_FILE_MSG: &str =
        "z_image expects a snapshot directory (tokenizer/ text_encoder/ transformer/ vae/), \
         not a single .safetensors file";

    fn incomplete_snapshot_spec(policy: mlx_gen::OffloadPolicy) -> (tempfile::TempDir, LoadSpec) {
        use mlx_gen::WeightsSource;
        let snapshot = tempfile::tempdir().expect("snapshot fixture dir");
        gen_core_testkit::write_encoder_contract_fixture(
            &snapshot.path().join("text_encoder"),
            crate::bounded_encoder_contract(),
        )
        .expect("bounded validation-complete encoder and tokenizer fixture");
        let spec = LoadSpec::new(WeightsSource::Dir(snapshot.path().to_path_buf()))
            .with_offload_policy(policy);
        (snapshot, spec)
    }

    #[test]
    fn build_residency_defers_for_both_legacy_offload_values() {
        let _guard = crate::scoped_bounded_encoder_contract();
        for policy in [
            mlx_gen::OffloadPolicy::Resident,
            mlx_gen::OffloadPolicy::Sequential,
        ] {
            let (snapshot, spec) = incomplete_snapshot_spec(policy);
            assert!(!snapshot.path().join("transformer").exists());
            assert!(!snapshot.path().join("vae").exists());
            let (_tokenizer, res) =
                crate::model::load_residency(&spec, MODEL_ID, BASE_PRECISION_MSG, BASE_FILE_MSG)
                    .unwrap_or_else(|error| {
                        panic!("{policy:?} must defer absent heavy components: {error}")
                    });
            assert!(
                res.with_resident_parts(|_, _| ()).unwrap().is_none(),
                "{policy:?} must begin with no warm request-scoped pair"
            );
        }
    }

    #[test]
    fn base_pag_capability_and_validation_match_contract() {
        let cap = base_pag_capability();
        assert_eq!(cap.num_blocks, 30);
        assert_eq!(cap.block_domain, "layers");
        assert_eq!(cap.default_layers, vec![15]);
        assert_eq!(cap.default_start, 0.0);
        assert_eq!(cap.default_stop, 1.0);
        assert_eq!(cap.recommended_scale, 1.5);
        assert_eq!(cap.max_scale, gen_core::DEFAULT_PAG_MAX_SCALE);

        let d = descriptor();
        assert_eq!(d.capabilities.pag.as_ref(), Some(&cap));

        let active = GenerationRequest {
            prompt: "a fox".into(),
            features: mlx_gen::gen_core::FeatureParams {
                pag: Some(gen_core::PagConfig {
                    scale: 1.5,
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(validate_request(MODEL_ID, &d.capabilities, &active).is_ok());
        let resolved = d
            .capabilities
            .resolve_pag(MODEL_ID, &active)
            .unwrap()
            .expect("active PAG resolves");
        assert_eq!(resolved.execution_report(50).active_steps, 50);

        let noop = GenerationRequest {
            prompt: "a fox".into(),
            features: mlx_gen::gen_core::FeatureParams {
                pag: Some(gen_core::PagConfig {
                    scale: 0.0,
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(validate_request(MODEL_ID, &d.capabilities, &noop).is_ok());
        assert_eq!(d.capabilities.resolve_pag(MODEL_ID, &noop).unwrap(), None);
    }
}
