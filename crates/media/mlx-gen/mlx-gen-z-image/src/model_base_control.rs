//! `ZImageControl` — the **base** (non-distilled, full-CFG) Z-Image **Fun-Controlnet-Union** variant
//! (sc-8251): VACE-style structural conditioning (pose/canny/depth — input-agnostic) via the base
//! control checkpoint `alibaba-pai/Z-Image-Fun-Controlnet-Union-2.1`, registered as its own
//! `Generator` (`z_image_control`).
//!
//! It is the [`crate::model_control::ZImageTurboControl`] variant re-pointed at the base `z_image`
//! model + the base control repo:
//!
//! * **Base DiT, base schedule, real CFG.** Same `ZImageControlTransformer` (base DiT + control
//!   branch) as the Turbo control variant, but assembled from a base `Tongyi-MAI/Z-Image` snapshot and
//!   driven with the base model's scheduler (`shift=6.0`, default 50 steps) and **classifier-free
//!   guidance** (the base is undistilled — guidance + a negative prompt, unlike the guidance-distilled
//!   Turbo). The control denoise threads the constant control context through **both** the cond and the
//!   uncond forward of the CFG combine — see [`pipeline::denoise_control_cfg_with_progress`].
//! * **Same control branch shape.** The base control checkpoint
//!   `Z-Image-Fun-Controlnet-Union-2.1.safetensors` is **byte-structurally identical** to the Turbo
//!   control checkpoint (verified vs the cached Turbo ckpt: 295 keys, identical `control_all_x_embedder`
//!   / `control_layers` / `control_noise_refiner` prefixes, zero shape/dtype mismatches), so the shared
//!   [`crate::load_control_transformer`] + [`crate::ZImageControlTransformer::from_weights`] loader is reused
//!   unchanged — no remap, no loader adaptation.
//!
//! [`load`] needs the base snapshot (`spec.weights`) **and** the base control checkpoint
//! (`spec.control`); the SceneWorks catalog row + re-pin at the base control repo is a coordinator
//! follow-up. The `z_image`, `z_image_turbo`, and `z_image_turbo_control` variants are untouched.

use mlx_gen::gen_core;
use mlx_gen::tokenizer::TextTokenizer;
use mlx_gen::{
    default_seed, AcceptedControlKinds, ConditioningKind, ControlBranch, ControlKind,
    FlowMatchEuler, GenerationOutput, GenerationRequest, Generator, LoadSpec, ModelDescriptor,
    Progress, Residency, Result,
};

use crate::model::validate_request;
use crate::model_base::{DEFAULT_GUIDANCE, DEFAULT_STEPS, SCHEDULE_SHIFT};
use crate::model_control::{load_control_residency, ZImageControlHeavyOwned};
use crate::pipeline::{
    self, denoise_control_cfg_with_progress_preview_and_pag, encode_control_context,
    encode_init_latents, init_time_step,
};
use crate::text_encoder::TextEncoder;

/// Registry id for the **base** (non-Turbo) Z-Image Fun-Controlnet-Union variant. Coexists with
/// `z_image`, `z_image_turbo`, and `z_image_turbo_control` — distinct id and registration, no clash.
pub const MODEL_ID: &str = "z_image_control";

/// Primary typed route declaration for base Z-Image Fun-Controlnet-Union (`REG-1`, `AP5`).
pub(crate) fn route_base_control() -> mlx_gen::gen_core::RouteRecord {
    let mut route = crate::model_base::route_base();
    route.route_id = MODEL_ID;
    route.structure.conditioning.kinds =
        vec![ConditioningKind::Control, ConditioningKind::Reference];
    route.structure.conditioning.control_kinds = Some(accepted_kinds());
    route.structure.conditioning.pass0_requirement =
        mlx_gen::gen_core::Pass0ConditioningRequirement::RequiresControl;
    route.structure.conditioning.modules = vec!["z_image_fun_controlnet_union"];
    route.structure.denoiser = mlx_gen::gen_core::ModelBinding::family_model(
        mlx_gen::gen_core::FamilyModelSpec::new("z_image_dit_control")
            .with_pag(crate::model_base::base_pag_capability()),
    );
    route.structure.upsamplers.components.clear();
    route.structure.adapters.install_policy =
        mlx_gen::gen_core::AdapterInstallPolicy::BaseDenoiserOnly;
    route.structure.weight_plan.requires_control_overlay = true;
    route.bindings = mlx_gen::gen_core::RouteBindings::generator(descriptor, |spec| {
        load(spec).map_err(Into::into)
    })
    .with_footprint(crate::model::component_footprint)
    .with_render_plan(crate::model::compile_base_control)
    .with_feature_route(Some(crate::model_base::MODEL_ID), descriptor)
    .with_memory_registration(MEMORY_REGISTRATION)
    .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
    .with_memory_behavior_registration(MEMORY_BEHAVIOR_REGISTRATION)
    .with_memory_execution_registration(MEMORY_EXECUTION_REGISTRATION);
    route
}

/// The base control variant's identity + capabilities. Same undistilled base (real CFG + a negative
/// prompt) as `z_image`, plus `Control` conditioning (the required structural control image) and
/// `Reference` (an optional img2img init — the fork's `generate_image` accepts both).
pub fn descriptor() -> ModelDescriptor {
    route_base_control().compute_descriptor()
}

/// A loaded base control generator: the cached descriptor, the (tiny, always-warm) tokenizer, and the
/// component-residency strategy (base text encoder + control transformer + VAE), driven through the
/// shared request-scoped [`Residency`] seam. Same component set + seam as
/// [`crate::model_control::ZImageTurboControl`]; only the generate-time schedule + CFG differ.
pub struct ZImageControl {
    descriptor: ModelDescriptor,
    tokenizer: TextTokenizer,
    /// The provider's half of the shared memory-strategy handshake (SC-15449 / SC-15615), built from the
    /// `LoadSpec` at load so its asset facts describe the snapshot this generator actually loaded.
    memory_strategy: mlx_gen::gen_core::MemoryProviderContract,
    loaded_tier: mlx_gen::gen_core::MemoryNumericTier,
    adapters: Vec<mlx_gen::AdapterSpec>,
    /// Request-scoped residency shared with the Turbo control variant.
    residency: Residency<TextEncoder, ZImageControlHeavyOwned>,
}

/// The per-id precision-override rejection message for the base control variant, threaded into the
/// shared [`load_control_residency`] builder.
const PRECISION_MSG: &str = "z_image_control: only dense bf16 is wired (the text encoder runs f32 \
     internally); drop the precision override";

/// Construct a [`ZImageControl`] from a [`LoadSpec`].
///
/// `spec.weights` must be a [`mlx_gen::WeightsSource::Dir`] base `Tongyi-MAI/Z-Image` snapshot, and
/// `spec.control` (required) the base Fun-Controlnet-Union checkpoint
/// (`alibaba-pai/Z-Image-Fun-Controlnet-Union-2.1` — a single `.safetensors` `File`, or a `Dir` of
/// them). Weights load dense (bf16); `spec.quantize` (Q4/Q8) then quantizes the whole transformer
/// (base + control, group_size 64) plus the text encoder + VAE — the fork's whole-model quant, with the
/// control patch embedder left dense (its in-features is not a multiple of 64). Byte-identical load path
/// to [`crate::model_control::load`] (the control branch shape is identical — see the module doc) — it
/// shares the same request-scoped `load_control_residency` builder; only the generate-time schedule
/// + CFG differ.
pub fn load(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    let (tokenizer, residency) = load_control_residency(spec, MODEL_ID, PRECISION_MSG)?;
    let loaded_tier = crate::memory_strategy::loaded_tier(spec, MODEL_ID)?;
    Ok(Box::new(ZImageControl {
        memory_strategy: crate::memory_strategy::memory_strategy_contract(MODEL_ID, spec)?,
        loaded_tier,
        adapters: spec.adapters.clone(),
        descriptor: descriptor(),
        tokenizer,
        residency,
    }))
}

/// The base Fun-Controlnet-Union admits the three structural control signals — pose, canny, and depth
/// — differing only by the preprocessor-produced control image (no mode index, S0). Spelled out as
/// `Only([Pose, Canny, Depth])` so a free-form `ControlKind::Other` is rejected rather than silently
/// coerced into the union path. A free function so the policy is unit-testable without a loaded model.
/// `pub(crate)` so the Turbo variant (same Fun-Controlnet-Union checkpoint) shares it — F-089: the
/// turbo variant previously fell back to `AcceptedControlKinds::Any`, accepting `Other("scribble")`
/// the base rejects, an inconsistent contract on the same weights.
pub(crate) fn accepted_kinds() -> AcceptedControlKinds {
    AcceptedControlKinds::Only(vec![
        ControlKind::Pose,
        ControlKind::Canny,
        ControlKind::Depth,
    ])
}

/// The Fun-Controlnet-Union is a *union* ControlNet (pose/canny/depth share one VAE-encoded control
/// path — input-agnostic, no mode index, S0). The structural kinds {Pose, Canny, Depth} are all
/// accepted; the shared trait supplies the resolve/validate-present plumbing (sc-8241).
impl ControlBranch for ZImageControl {
    fn model_id(&self) -> &'static str {
        MODEL_ID
    }

    /// Fun-Union accepts pose/canny/depth; only the catch-all `Other` reaches this rejection, so the
    /// default Qwen "pose control only" wording is replaced with the union family's actual surface.
    fn unsupported_kind_message(&self, kind: &ControlKind) -> String {
        format!("{MODEL_ID}: Fun-Controlnet-Union accepts pose/canny/depth control, got {kind:?}")
    }
}

impl ZImageControl {
    /// The rich-`Result` body behind [`Generator::generate`]. Kept on the crate's own
    /// [`mlx_gen::Error`] so the `?` operator lifts both `mlx_rs` device exceptions and the family
    /// helpers transparently; the trait wrapper bridges the tail into [`gen_core::Error`] (epic 3720).
    fn generate_report_impl(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<gen_core::GenerationReport> {
        self.generate_report_impl_with_execution(req, None, on_progress)
    }

    fn generate_report_impl_with_execution(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<gen_core::GenerationReport> {
        self.validate(req)?;
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        let resolved_pag = self.descriptor.capabilities.resolve_pag(MODEL_ID, req)?;

        let steps = req.steps.unwrap_or(DEFAULT_STEPS) as usize;
        let base_seed = req.seed.unwrap_or_else(default_seed);
        // Real CFG: the request's `guidance` is the classifier-free guidance scale; default 4.0 (the
        // base card). 1.0 collapses CFG to a single cond forward (Turbo-control-equivalent cost).
        let guidance = req.guidance.unwrap_or(DEFAULT_GUIDANCE);
        let cfg_on = guidance != 1.0;

        // Required structural control + optional img2img init.
        let (control_image, control_scale) = self.resolve_control(req)?;
        let reference = pipeline::resolve_reference(req, MODEL_ID)?;
        let start_step = match reference {
            Some((_, strength)) => init_time_step(steps, strength),
            None => 0,
        };
        let is_img2img = start_step > 0;

        // The staged residency lifecycle (encode cond+uncond → drop the text encoder under `Sequential`
        // → load the control DiT/VAE → denoise/decode → free the heavy bundle) is driven by the shared
        // [`Residency::run`] seam (sc-11124). Base-control delta vs the Turbo control variant: real CFG
        // (a negative-prompt uncond branch) and no bf16 cap cast.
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
            // No PiD overlay on the control path (sc-7846 is base-turbo-only); the heavy loader ignores
            // this flag.
            false,
            on_progress,
            None::<fn() -> Result<()>>,
            |_| Ok(()),
            // ── Phase A: prompt → (cap, neg_cap). The base is undistilled and runs real CFG; like the
            // base `z_image` (and unlike the Turbo bf16 seed-parity golden), keep the conditioning at
            // the text encoder's native precision and let the DiT promote per-op against the bf16
            // weights. The control branch's f32 mixed-precision flow (sc-2720) is preserved inside the
            // denoise closure regardless.
            |text_encoder: &TextEncoder, ()| {
                // Calibration-only fault injection at a physical phase boundary (SC-15449);
                // `None` for every production request, so this is a `None` comparison.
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
                // Uncond conditioning = the negative prompt (empty string when unset), encoded only
                // when CFG is active. Empty prompt is valid for the negative branch.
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
            },
            // Materialize cap (+neg_cap) while the encoder is still alive (Sequential only).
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
            // ── Phase B (denoise): heavy bundle + (cap, neg_cap) → evaluated latents.
            |heavy: &ZImageControlHeavyOwned, (cap, neg_cap), on_progress| {
                pipeline::calibration_fault(
                    req,
                    mlx_gen::gen_core::MemoryPhase::Denoise,
                    MODEL_ID,
                )?;
                // Static shift=6.0 schedule (the base model's scheduler_config.json) — build once. An
                // unset `req.scheduler` keeps it byte-exact (epic 7114 N1); a curated name re-shapes σ
                // over shift=6.0.
                let native = FlowMatchEuler::for_static_shift(steps, SCHEDULE_SHIFT);
                let scheduler =
                    FlowMatchEuler::from_sigmas(mlx_gen::resolve_flow_schedule_with_shift(
                        req.scheduler.as_deref(),
                        req.scheduler_shift,
                        SCHEDULE_SHIFT.ln(),
                        steps,
                        &native.sigmas,
                    )?)?;

                // The 33ch control context is constant across steps + the batch + both CFG branches —
                // build once. It stays **f32** (the fork feeds it f32, promoting the control branch to
                // f32).
                let control_context =
                    encode_control_context(&heavy.vae, control_image, req.width, req.height)?;

                // VAE-encode the init image once too (constant across the batch — only the noise
                // varies, F-034).
                let clean = if is_img2img {
                    let (image, _) = reference.expect("is_img2img implies a reference");
                    Some(encode_init_latents(
                        &heavy.vae, image, req.width, req.height,
                    )?)
                } else {
                    None
                };

                let sampler_name = req.sampler.as_deref();
                let neg_cap_ref = neg_cap.as_ref();
                let resolved_pag_ref = resolved_pag.as_ref();
                let start = start_step.min(scheduler.sigmas.len().saturating_sub(1));
                let actual_steps = scheduler
                    .sigmas
                    .len()
                    .saturating_sub(1)
                    .saturating_sub(start) as u32;
                let latents = pipeline::denoise_batch(
                    &scheduler,
                    clean.as_ref(),
                    start_step,
                    base_seed,
                    req,
                    on_progress,
                    |latents, seed, op| {
                        denoise_control_cfg_with_progress_preview_and_pag(
                            &heavy.transformer,
                            &scheduler,
                            sampler_name,
                            seed,
                            latents,
                            &cap,
                            neg_cap_ref,
                            guidance,
                            &control_context,
                            control_scale,
                            start_step,
                            attention_budget,
                            block_window,
                            &req.cancel,
                            &req.preview,
                            resolved_pag_ref,
                            op,
                        )
                    },
                )?;
                Ok((latents, actual_steps))
            },
            // Materialize the latents so the control DiT is no longer held via the lazy graph, then shed.
            |mid: Option<&(Vec<mlx_rs::Array>, u32)>| {
                let Some((latents, _steps)) = mid else {
                    return Ok(());
                };
                use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
                mlx_gen::exec_policy::MlxExecPolicy::new().materialize_all(latents.iter())
            },
            // ── Phase C (decode): light (VAE) view + latents → images (no PiD on control). Tiled under
            // `Sequential`.
            |view, (latents, actual_steps), on_progress| {
                pipeline::calibration_fault(req, mlx_gen::gen_core::MemoryPhase::Decode, MODEL_ID)?;
                let images = pipeline::decode_batch(
                    view.vae,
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
                Ok(report)
            },
        )?;
        Ok(images)
    }
}

impl Generator for ZImageControl {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        // Shared capability checks (size/count/guidance/negative/accepted conditioning), then the
        // shared control-present check (sc-8241's `ControlBranch::require_control_present`).
        validate_request(self.descriptor.id, &self.descriptor.capabilities, req)?;
        self.require_control_present(req)?;
        Ok(())
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        mlx_gen::image_execution::without_capture(|| {
            self.generate_report_impl(req, on_progress)
                .map_err(Into::<gen_core::Error>::into)?
                .output
                .ok_or_else(|| {
                    gen_core::Error::Msg(format!("{MODEL_ID}: generator returned no output"))
                })
        })
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        mlx_gen::image_execution::without_capture(|| {
            self.generate_report_impl(req, on_progress)
                .map_err(Into::into)
        })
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
        _observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        mlx_gen::image_execution::complete_image_report_attempt(
            &self.descriptor,
            &req.cancel,
            || {
                mlx_gen::image_execution::applied_adapter_controls(
                    "ZImageControl.applied_adapter_controls",
                    &self.adapters,
                );
                let mut progress =
                    |event| mlx_gen::image_execution::without_capture(|| on_progress(event));
                self.generate_report_impl_with_execution(req, execution, &mut progress)
                    .map_err(Into::into)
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

/// The shared memory-strategy contract registration (SC-15449) — resolvable before any weights load, so
/// the worker can select a strategy from the static declaration plus its own measured evidence.
pub const MEMORY_REGISTRATION: mlx_gen::gen_core::MemoryRegistration = mlx_gen::gen_core::profile_memory_registration!(
    crate::memory_strategy::CONTROL_MEMORY_PROFILE,
    MODEL_ID,
    |spec| crate::memory_strategy::memory_strategy_contract(MODEL_ID, spec),
);
pub const MEMORY_BEHAVIOR_REGISTRATION: mlx_gen::gen_core::MemoryBehaviorRegistration = mlx_gen::gen_core::profile_memory_behavior_registration!(
    crate::memory_strategy::CONTROL_MEMORY_PROFILE,
    MODEL_ID,
    crate::memory_strategy::registered_scope,
);
pub const MEMORY_EXECUTION_REGISTRATION: mlx_gen::gen_core::MemoryExecutionRegistration = mlx_gen::gen_core::profile_memory_execution_registration!(
    crate::memory_strategy::CONTROL_MEMORY_PROFILE,
    MODEL_ID,
    crate::memory_strategy::registered_execution,
);

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::{Modality, OffloadPolicy, WeightsSource};

    #[test]
    fn descriptor_is_z_image_control() {
        let d = descriptor();
        assert_eq!(d.id, "z_image_control");
        assert_eq!(d.family, "z-image");
        assert_eq!(d.modality, Modality::Image);
        assert!(d.capabilities.accepts(ConditioningKind::Control));
        assert!(d.capabilities.accepts(ConditioningKind::Reference));
        // Base control = undistilled → real CFG + a negative prompt (unlike the Turbo control variant).
        assert!(d.capabilities.supports_guidance);
        assert!(d.capabilities.supports_true_cfg);
        assert!(d.capabilities.supports_negative_prompt);
        assert!(d.capabilities.supports_lora && d.capabilities.supports_lokr);
    }

    #[test]
    fn base_and_turbo_control_share_cfg_capability() {
        // The two control variants share family/backend/modality/size envelope + the Control+Reference
        // conditioning; both accept experimental CFG with distinct native defaults.
        let base = descriptor();
        let turbo = crate::model_control::descriptor();
        assert_eq!(base.family, turbo.family);
        assert_eq!(base.backend, turbo.backend);
        assert_eq!(base.modality, turbo.modality);
        assert_eq!(base.capabilities.min_size, turbo.capabilities.min_size);
        assert_eq!(base.capabilities.max_size, turbo.capabilities.max_size);
        assert_ne!(base.id, turbo.id);
        // Turbo control defaults to CFG off while retaining experimental CFG support.
        assert!(turbo.capabilities.supports_guidance);
        assert!(base.capabilities.supports_guidance);
    }

    #[test]
    fn accepts_pose_canny_depth_via_control_branch() {
        // The Fun-Union family is input-agnostic: pose, canny, and depth are all accepted (they differ
        // only by the preprocessor-produced control image). A free-form `Other` kind is rejected. This
        // is exactly the `accepted_control_kinds()` policy the `ControlBranch` impl returns.
        let accepted = accepted_kinds();
        assert!(accepted.accepts(&ControlKind::Pose));
        assert!(accepted.accepts(&ControlKind::Canny));
        assert!(accepted.accepts(&ControlKind::Depth));
        assert!(!accepted.accepts(&ControlKind::Other("scribble".into())));
    }

    #[test]
    fn load_rejects_missing_control_weights() {
        // Without `spec.control`, load must fail on the missing control weights (not the missing
        // snapshot) — proving the control overlay is wired as a hard requirement.
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let err = load(&spec).err().expect("expected an error").to_string();
        assert!(err.contains("Fun-Controlnet-Union"), "got: {err}");
    }

    #[test]
    fn load_rejects_single_file_base() {
        let spec = LoadSpec::new(WeightsSource::File("/tmp/z.safetensors".into()))
            .with_control(WeightsSource::File("/tmp/control.safetensors".into()));
        let err = load(&spec).err().expect("expected an error").to_string();
        assert!(err.contains("base snapshot directory"), "got: {err}");
    }

    // SC-15806: weight-free proof that BASE-CONTROL construction is request-scoped for both legacy
    // policy values. Encoder/tokenizer admission is complete, while transformer, VAE, and control
    // weights are deliberately absent; construction therefore succeeds only by retaining loaders.
    fn incomplete_control_spec(policy: OffloadPolicy) -> (tempfile::TempDir, LoadSpec) {
        let snapshot = tempfile::tempdir().expect("snapshot fixture dir");
        gen_core_testkit::write_encoder_contract_fixture(
            &snapshot.path().join("text_encoder"),
            crate::bounded_encoder_contract(),
        )
        .expect("bounded validation-complete encoder and tokenizer fixture");
        let spec = LoadSpec::new(WeightsSource::Dir(snapshot.path().to_path_buf()))
            .with_control(WeightsSource::File(
                snapshot.path().join("control.safetensors"),
            ))
            .with_offload_policy(policy);
        (snapshot, spec)
    }

    #[test]
    fn build_control_residency_defers_for_both_legacy_offload_values() {
        let _guard = crate::scoped_bounded_encoder_contract();
        for policy in [OffloadPolicy::Resident, OffloadPolicy::Sequential] {
            let (snapshot, spec) = incomplete_control_spec(policy);
            assert!(!snapshot.path().join("transformer").exists());
            assert!(!snapshot.path().join("vae").exists());
            assert!(!snapshot.path().join("control.safetensors").exists());
            let (_tokenizer, res) =
                crate::model_control::load_control_residency(&spec, MODEL_ID, PRECISION_MSG)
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
    fn base_control_descriptor_advertises_base_pag_capability() {
        let d = descriptor();
        assert_eq!(
            d.capabilities.pag.as_ref(),
            Some(&crate::model_base::base_pag_capability())
        );
    }
}
