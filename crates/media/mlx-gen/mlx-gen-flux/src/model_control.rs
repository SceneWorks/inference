//! `Flux1DevControl` — the FLUX.1-dev **Fun-Controlnet-Union** variant (sc-8238, epic 8236): VACE-like
//! strict structural conditioning (pose / canny / depth — input-agnostic, no discrete mode index) via
//! `Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0`.
//!
//! This is the **E1 engine** story: the control branch struct, its weight load, the control-latent
//! encode, the residual computation, and the injection into the FLUX.1-dev denoise. The transformer is a
//! [`FluxControlTransformer`] (the parity-proven dev DiT + a diffusers-style
//! [`crate::control_transformer::FluxControlNet`] residual
//! branch); `generate` threads a VAE-encoded control latent through it under the embedded-guidance
//! denoise (dev is guidance-distilled — a single forward, no true-CFG). [`load_dev_control`] needs the
//! dev snapshot (`spec.weights`) **and** the control checkpoint (`spec.control`).
//!
//! ## Compose-readiness (constraint 2)
//! The control-residual injection coexists with the existing [`DitImageInjector`] seam (PuLID /
//! `FluxIpInjector`): the denoise routes through [`FluxControlTransformer::forward_composed`], which
//! threads an optional identity injector into the SAME base double-block stream as the control
//! residuals (see [`crate::transformer::FluxTransformer::forward_control`]). A follow-on epic can stack
//! identity (PuLID/IP-Adapter) + control in one denoise step by passing `Some(injector)` here — this
//! E1 story wires the seam and exposes [`Flux1DevControl::generate_with_injector`] for it; the worker
//! wiring + the registered descriptor are E2 (sc-8239).
//!
//! ## Scope note (E1 + E2)
//! E1 (sc-8238) shipped the engine + a descriptor STUB. E2 (sc-8239) finalized the capability surface:
//! [`descriptor_dev_control`] now mirrors FLUX.2's `flux2_dev_control` shape, the [`ControlBranch`] impl
//! pins the accepted control kinds to pose/canny/depth (input-agnostic — no mode index, S0 sc-8237), and
//! `tests/control_real_weights.rs` carries one `#[ignore]` real-weight Metal smoke per mode. The model
//! resolves through the explicit registry as `flux1_dev_control`; the SceneWorks worker
//! exposure + manifest re-pin are the driver/manifest stories (sc-8243/sc-8244), not this crate.

use mlx_gen::array::scalar;
use mlx_gen::gen_core;
use mlx_gen::image::decoded_to_image;
use mlx_gen::img2img::preprocess_init_image;
use mlx_gen::{
    require_base_dir, require_control, run_flow_sampler_with_latent_hook_spans,
    AcceptedControlKinds, Conditioning, ConditioningKind, ControlBranch, ControlKind, Error,
    GenerationOutput, GenerationRequest, Generator, Image, LoadSpec, ModelDescriptor,
    OffloadPolicy, Precision, Progress, Residency, Result, SamplerRun, TimestepConvention,
};
use mlx_rs::ops::{add, multiply, subtract};
use mlx_rs::{Array, Dtype};

use crate::config::{FLUX1_DEV_CONTROL_ID, HYPER_SAMPLER};
use crate::control_transformer::FluxControlTransformer;
use crate::loader;
use crate::model::{load_flux_text, FluxTextOwned, SIZE_MULTIPLE};
use crate::pipeline::{build_sigmas_with, create_noise, pack_latents, unpack_latents};
use crate::transformer::DitImageInjector;
use mlx_gen_z_image::vae::Vae;

use crate::config::{FluxVariant, DEFAULT_GUIDANCE};

/// Default control-conditioning scale when a `Conditioning::Control` omits / does not override it. The
/// Shakker recommends ~0.7 for Union-Pro-2.0; the request's per-control `scale` wins when set.
const DEFAULT_CONTROL_SCALE: f32 = 0.7;

/// Shared conditioning module specification for FLUX.1-dev ControlNet-Union (`COMP-5` / `SW-7008`).
/// Keeps `proof_qualified: false` (fail-closed `DEC-13`) until the MLX control denoise loop
/// executes two-phase `low_res_start`.
pub fn flux_controlnet_module_spec() -> mlx_gen::conditioning::ConditioningModuleSpec {
    mlx_gen::conditioning::ConditioningModuleSpec::controlnet(
        "flux_controlnet_union",
        mlx_gen::conditioning::BoundaryRebuildSupport::Supported,
    )
}

/// Complete route conditioning declaration for `flux1_dev_control` (`COMP-5`).
pub fn flux_controlnet_route_declaration() -> mlx_gen::conditioning::RouteConditioningDeclaration {
    mlx_gen::conditioning::RouteConditioningDeclaration::new(
        FLUX1_DEV_CONTROL_ID,
        vec![flux_controlnet_module_spec()],
    )
}

/// Primary typed route declaration for the FLUX.1-dev Fun-Controlnet-Union variant (`REG-1`, `AP5`).
pub fn route_dev_control() -> gen_core::RouteRecord {
    let mut route = FluxVariant::Dev.route_record();
    route.route_id = FLUX1_DEV_CONTROL_ID;
    route.structure.conditioning.kinds = vec![ConditioningKind::Control];
    route.structure.conditioning.control_kinds = Some(accepted_control_kinds());
    route.structure.conditioning.pass0_requirement =
        gen_core::Pass0ConditioningRequirement::RequiresControl;
    route.structure.conditioning.modules = vec!["flux_controlnet_union"];
    route.structure.conditioning.module_specs = vec![flux_controlnet_module_spec()];
    route
        .structure
        .conditioning
        .low_res_start_forbids_reference_conditioning = false;
    route.structure.denoiser = gen_core::ModelBinding::family_model(
        gen_core::FamilyModelSpec::new("flux1_mmdit_control")
            .with_pag(FluxVariant::Dev.pag_capability()),
    );
    route.structure.upsamplers.components.clear();
    route.structure.adapters.install_policy = gen_core::AdapterInstallPolicy::BaseDenoiserOnly;
    route.structure.weight_plan.requires_control_overlay = true;
    route.structure.weight_plan.plan = Some(crate::weight_plan::flux_control_weight_plan());
    route.structure.memory_contract = Some(crate::memory_strategy::flux_memory_contract_spec(
        "dev-control",
    ));
    route.defaults.strength = Some(DEFAULT_CONTROL_SCALE);
    route.bindings = gen_core::RouteBindings::generator(descriptor_dev_control, |spec| {
        load_dev_control(spec).map_err(Into::into)
    })
    .with_footprint(crate::model::component_footprint)
    .with_render_plan(compile_control)
    .with_feature_route(Some(crate::FLUX1_DEV_ID), descriptor_dev_control)
    .with_memory_registration(DEV_CONTROL_MEMORY_REGISTRATION)
    .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
    .with_memory_behavior_registration(DEV_CONTROL_MEMORY_BEHAVIOR)
    .with_memory_execution_registration(DEV_CONTROL_MEMORY_EXECUTION);
    route
}

/// The control variant's identity + capabilities (E2 sc-8239, finalized), computed from
/// `route_dev_control`.
pub fn descriptor_dev_control() -> ModelDescriptor {
    route_dev_control().compute_descriptor()
}

/// The heavy render-phase components for the control variant — the control transformer (the dev DiT
/// plus the Shakker control branch, loaded together) and the VAE. No PiD overlay (the control path
/// stays on the native VAE — mirroring the Z-Image Fun-ControlNet PiD scoping decision). Owned by the
/// `Resident` components or by a `Sequential` generate.
pub(crate) struct FluxControlHeavyOwned {
    transformer: FluxControlTransformer,
    vae: Vae,
}

/// A loaded control generator: the dev base text encoders + the control transformer + VAE, held via
/// the shared [`Residency`] seam (sc-10840). `Resident` (default) keeps every component warm;
/// `Sequential` drops the T5-XXL + CLIP-L text encoders after the prompt encode, then loads the
/// control transformer (base DiT + control branch) + VAE, bounding peak to
/// `max(T5+CLIP, DiT+control+VAE)`.
pub struct Flux1DevControl {
    descriptor: ModelDescriptor,
    residency: Residency<FluxTextOwned, FluxControlHeavyOwned>,
    /// Loaded contract and exact axes used by the registered request-scope lifecycle.
    memory_strategy: gen_core::MemoryProviderContract,
    loaded_spec: LoadSpec,
}

/// FLUX.1-dev Fun-Controlnet-Union (sc-8238): load the dev snapshot + the Shakker control checkpoint and
/// assemble the [`Flux1DevControl`] generator, honoring [`LoadSpec::offload_policy`] (sc-10840).
///
/// `spec.weights` must be the dev snapshot directory (tokenizer/ tokenizer_2/ text_encoder/
/// text_encoder_2/ transformer/ vae/); `spec.control` (required) the
/// `FLUX.1-dev-ControlNet-Union-Pro-2.0` checkpoint (a single `.safetensors` `File`, or a `Dir`).
/// `spec.quantize` (Q4/Q8) quantizes the whole model — base DiT + control branch + text encoders + VAE.
pub fn load_dev_control(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    if spec.precision != Precision::Bf16 {
        return Err(Error::Msg(format!(
            "{FLUX1_DEV_CONTROL_ID}: only dense bf16 is wired (Q4/Q8 = spec.quantize)"
        )));
    }
    // Shared load boilerplate (sc-8241): the base must be a snapshot dir, the control checkpoint is
    // required — checked up front (fail fast, before any residency work) so a missing control
    // checkpoint errors before component loads.
    require_base_dir(
        spec,
        FLUX1_DEV_CONTROL_ID,
        "a FLUX.1-dev snapshot directory",
    )?;
    require_control(
        spec,
        FLUX1_DEV_CONTROL_ID,
        "FLUX.1-dev-ControlNet-Union-Pro-2.0",
    )?;
    let memory_strategy =
        crate::memory_strategy::memory_strategy_contract(FLUX1_DEV_CONTROL_ID, spec)?;
    // F-181: a `Sequential` + `spec.quantize` load over a dense snapshot re-quantizes every generate.
    if let Some(q) = spec.quantize {
        if matches!(spec.offload_policy, OffloadPolicy::Sequential) {
            mlx_gen::residency::warn_sequential_requantize(FLUX1_DEV_CONTROL_ID, q.bits());
        }
    }

    Ok(Box::new(Flux1DevControl {
        descriptor: descriptor_dev_control(),
        residency: build_control_residency(spec)?,
        memory_strategy,
        loaded_spec: spec.clone(),
    }))
}

/// The policy→[`Residency`] dispatch for the control variant (sc-10840). `Resident` eager-loads the
/// text encoders + control heavy bundle now; `Sequential` captures the two per-phase loaders and loads
/// nothing now. The text phase reuses the base FLUX.1-dev [`load_flux_text`] (byte-identical encoders);
/// the heavy loader builds the control transformer (base + control branch) + VAE.
fn build_control_residency(
    spec: &LoadSpec,
) -> Result<Residency<FluxTextOwned, FluxControlHeavyOwned>> {
    let spec_text = spec.clone();
    let spec_heavy = spec.clone();
    Residency::from_policy(
        spec.offload_policy,
        move || load_flux_text(FluxVariant::Dev, &spec_text, None),
        // The control variant has no PiD overlay, so the heavy loader ignores `use_pid`.
        move |_use_pid| load_control_heavy(&spec_heavy),
    )
}

/// Load the control heavy bundle — the control transformer (dev DiT + the Shakker control branch, from
/// `spec.control`) and the VAE (+ Q4/Q8 + LoRA/LoKr residuals on the base DiT) — everything but the
/// text encoders. Factored so the `Sequential` path loads these AFTER the encoders are dropped. The
/// control branch loads here with the DiT (the heavy phase), not the text-encoder phase. Byte-identical
/// to the pre-seam composition (same loaders + quantize-then-adapters order over independent files).
fn load_control_heavy(spec: &LoadSpec) -> Result<FluxControlHeavyOwned> {
    let root = require_base_dir(
        spec,
        FLUX1_DEV_CONTROL_ID,
        "a FLUX.1-dev snapshot directory",
    )?;
    let control = require_control(
        spec,
        FLUX1_DEV_CONTROL_ID,
        "FLUX.1-dev-ControlNet-Union-Pro-2.0",
    )?;
    let mut transformer = loader::load_control_transformer_dev(root, control)?;
    let mut vae = loader::load_vae(root)?;
    if let Some(q) = spec.quantize {
        let bits = q.bits();
        transformer.quantize(bits)?;
        vae.quantize(bits)?;
    }
    // LoRA/LoKr (sc-2657): applied to the base DiT (the control branch is never an adapter target),
    // after quantization, as forward-time residuals. No-op when empty.
    crate::adapters::apply_flux_adapters(transformer.base_mut(), &spec.adapters)?;
    Ok(FluxControlHeavyOwned { transformer, vae })
}

/// Compile the shipped Union-Pro control route before any model or control weights move.
pub(crate) fn compile_control(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    let descriptor = descriptor_dev_control();
    descriptor
        .capabilities
        .validate_request(FLUX1_DEV_CONTROL_ID, req)?;
    if req.prompt.trim().is_empty() {
        return Err(gen_core::Error::Msg(format!(
            "{FLUX1_DEV_CONTROL_ID}: prompt is required"
        )));
    }
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(gen_core::Error::Msg(format!(
            "{FLUX1_DEV_CONTROL_ID}: width and height must be multiples of {SIZE_MULTIPLE}, got {}x{}",
            req.width, req.height
        )));
    }
    match req.conditioning.as_slice() {
        [Conditioning::Control { kind, .. }] if accepted_control_kinds().accepts(kind) => {}
        [Conditioning::Control { kind, .. }] => {
            return Err(gen_core::Error::Unsupported(format!(
                "{FLUX1_DEV_CONTROL_ID} supports pose/canny/depth control (Fun-Controlnet-Union), got {kind:?}"
            )));
        }
        _ => {
            return Err(gen_core::Error::Unsupported(format!(
                "{FLUX1_DEV_CONTROL_ID} needs exactly one Control conditioning"
            )));
        }
    }
    crate::memory_strategy::validate_load_contract(FLUX1_DEV_CONTROL_ID, spec)?;
    if req.cancel.is_cancelled() {
        return Err(gen_core::Error::Canceled);
    }
    let sampler = req
        .sampler
        .as_deref()
        .unwrap_or(crate::config::DEFAULT_SAMPLER);
    let steps = req.steps.unwrap_or(if sampler == HYPER_SAMPLER {
        8
    } else {
        FluxVariant::Dev.default_steps()
    }) as usize;
    let sigmas = build_sigmas_with(
        steps,
        req.width,
        req.height,
        FluxVariant::Dev.requires_sigma_shift(),
        req.scheduler.as_deref(),
    )?;
    let sigmas = mlx_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        crate::pipeline::linear_sigma_mu(req.width, req.height, true),
        steps,
        &sigmas,
    )?;
    let executed_steps = sigmas.len().saturating_sub(1);
    Ok(Some(
        gen_core::RenderPlan::packed_image_trajectory(
            &descriptor,
            req,
            gen_core::render::PackedImagePass {
                pixel_stride: SIZE_MULTIPLE,
                token_width: crate::pipeline::PACKED_TOKEN_WIDTH as u32,
                sampler,
                guidance: req.guidance.unwrap_or(DEFAULT_GUIDANCE),
                capture_sigma: 0.0,
                executed_steps,
                sigmas,
            },
        )?
        .bind_load(spec),
    ))
}

impl Flux1DevControl {
    /// VAE-encode + pack the control hint into the packed control latent `[1, seq, 64]` (constant
    /// across steps + the batch). The Shakker FLUX.1 ControlNet encodes the control image with the same
    /// VAE and 2×2 pack as the noise latents (diffusers `prepare_image` → `vae.encode` →
    /// `_pack_latents`), so the control latent aligns 1:1 with the base image tokens.
    fn encode_control_latent(vae: &Vae, image: &Image, width: u32, height: u32) -> Result<Array> {
        let image_nchw = preprocess_init_image(image, width, height)?;
        let encoded = vae.encode(&image_nchw)?; // [1, 16, H/8, W/8]
        pack_latents(&encoded, width, height)
    }

    /// As [`Generator::generate`], but threading an OPTIONAL identity injector (PuLID / XLabs
    /// IP-Adapter) into every control-denoise step — the **compose-ready** seam (constraint 2). With
    /// `injector = None` this is the plain control path; `Some(..)` stacks identity + control in one
    /// denoise (the seam a follow-on epic uses). `injector = None` IS [`Generator::generate`]'s path.
    ///
    /// Driven by the shared [`Residency`] seam (sc-10840): under `Sequential` the T5 + CLIP encoders
    /// load, the prompt encodes + materializes, then they DROP + `clear_cache()` before the control
    /// transformer + VAE load — the control-latent VAE-encode + denoise + decode all run in the heavy
    /// phase, byte-identical to the `Resident` order (the encode is seed- and heavy-independent).
    pub fn generate_with_injector(
        &self,
        req: &GenerationRequest,
        injector: Option<&dyn DitImageInjector>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        self.validate(req)?;
        let plan = compile_control(&self.loaded_spec, req)?
            .ok_or_else(|| Error::Msg("control plan compiler returned no route".into()))?;
        let run = gen_core::RenderRun::new(&plan, &req.cancel, None);
        self.run_planned_with_injector(req, injector, &run, None, on_progress)
    }

    fn run_planned_with_injector(
        &self,
        req: &GenerationRequest,
        injector: Option<&dyn DitImageInjector>,
        run: &gen_core::RenderRun<'_, '_>,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        let (control_image, control_scale) = self.resolve_control(req)?;
        observe_control_scale(control_scale);
        let plan = run.plan();
        let sigmas = plan.denoise_sigmas();
        let spans = plan.denoise_spans();
        let sampler_name = plan.sampler();
        let guidance = plan.guidance();
        mlx_gen::image_execution::scalar("flux.guidance", guidance);
        let default_lifetimes =
            crate::memory_strategy::flux_component_lifetimes(FLUX1_DEV_CONTROL_ID)?;
        let driver = self.residency.stage_driver(
            execution,
            default_lifetimes,
            matches!(self.loaded_spec.offload_policy, OffloadPolicy::Sequential),
            false,
        )?;
        // Sequential residency drops text weights before loading the VAE. Keep one Conditioning
        // phase open across that handoff so the control-image VAE encode is included without
        // retaining the text weights beside its large packed latent.
        run.begin_conditioning()?;
        driver.run_two_phase(
            &req.cancel,
            // The control variant has no PiD overlay; `use_pid` is inert for the heavy loader.
            req.use_pid(),
            on_progress,
            |text: &FluxTextOwned| text.encode_materialized(&req.prompt),
            |encoded| {
                let Some((prompt_embeds, pooled_prompt_embeds)) = encoded else {
                    return Ok(());
                };
                mlx_gen::exec_policy::materialize_all([prompt_embeds, pooled_prompt_embeds])?;
                Ok(())
            },
            |heavy, (prompt_embeds, pooled_prompt_embeds), on_progress| {
                // The control latent is seed-independent (image + dims only), so encode it once here —
                // after the encoders were dropped and the VAE loaded under `Sequential`.
                let control_latent =
                    Self::encode_control_latent(&heavy.vae, control_image, req.width, req.height)?;
                mlx_gen::exec_policy::materialize(&control_latent)?;
                run.end_conditioning()?;

                // Compiled elementwise glue (sc-2963), shared with the base flux1 path. Scoped +
                // restored on drop by the RAII guard (F-007).
                let _compile_glue = crate::transformer::CompileGlueGuard::enable();
                let pag = self
                    .descriptor
                    .capabilities
                    .resolve_pag(FLUX1_DEV_CONTROL_ID, req)?;
                mlx_gen::image_execution::policy_debug("flux.pag", &pag);
                let canonical_solver =
                    mlx_gen::gen_core::sampling::canonical_solver_or_euler(Some(sampler_name));
                let total_steps = sigmas.len().saturating_sub(1);

                let images = run.images_with_denoise_phases(
                    on_progress,
                    |seed| create_noise(seed, req.width, req.height),
                    |seed, latents, on_progress| {
                        let previews = mlx_gen::preview::PreviewCounter::new(sigmas);
                        let mut eval_idx = 0usize;
                        run_flow_sampler_with_latent_hook_spans(
                            SamplerRun {
                                sampler_name: Some(sampler_name),
                                sigmas,
                                seed,
                                cancel: &req.cancel,
                                on_progress,
                            },
                            TimestepConvention::Sigma,
                            latents,
                            &spans,
                            Some(run),
                            |latents, sigma| {
                                crate::preview::emit_preview(
                                    &req.preview,
                                    &previews,
                                    sigmas,
                                    sigma,
                                    latents,
                                    req.width,
                                    req.height,
                                );
                            },
                            |x_in, timestep| {
                                let current_eval = eval_idx;
                                eval_idx += 1;
                                let step_idx = mlx_gen::gen_core::sampling::step_index_for_eval(
                                    canonical_solver,
                                    current_eval,
                                    total_steps,
                                );
                                let step_pag = pag
                                    .as_ref()
                                    .map_or(0.0, |p| p.step_scale(step_idx, total_steps));
                                if step_pag > 0.0 {
                                    let residuals = heavy.transformer.compute_residuals(
                                        x_in,
                                        &control_latent,
                                        &prompt_embeds,
                                        &pooled_prompt_embeds,
                                        timestep,
                                        guidance,
                                        req.width,
                                        req.height,
                                    )?;
                                    mlx_gen::exec_policy::materialize_all(residuals.iter())?;
                                    let pos = heavy.transformer.base().forward_control_pag(
                                        x_in,
                                        &prompt_embeds,
                                        &pooled_prompt_embeds,
                                        timestep,
                                        guidance,
                                        req.width,
                                        req.height,
                                        injector,
                                        Some((&residuals, control_scale)),
                                        None,
                                    )?;
                                    mlx_gen::exec_policy::materialize(&pos)?;
                                    let layers = pag
                                        .as_ref()
                                        .map_or(&[][..], |p| p.step_layers(step_idx, total_steps));
                                    let pert = heavy.transformer.base().forward_control_pag(
                                        x_in,
                                        &prompt_embeds,
                                        &pooled_prompt_embeds,
                                        timestep,
                                        guidance,
                                        req.width,
                                        req.height,
                                        injector,
                                        Some((&residuals, control_scale)),
                                        Some(layers),
                                    )?;
                                    Ok(add(
                                        &pos,
                                        &multiply(&subtract(&pos, &pert)?, scalar(step_pag))?,
                                    )?)
                                } else {
                                    heavy.transformer.forward_composed(
                                        x_in,
                                        &control_latent,
                                        &prompt_embeds,
                                        &pooled_prompt_embeds,
                                        timestep,
                                        guidance,
                                        req.width,
                                        req.height,
                                        control_scale,
                                        injector,
                                    )
                                }
                            },
                        )
                    },
                    |_, final_latents, on_progress| {
                        on_progress(Progress::Decoding);
                        let unpacked = unpack_latents(&final_latents, req.width, req.height)?;
                        let decoded = heavy.vae.decode(&unpacked)?.as_dtype(Dtype::Float32)?;
                        decoded_to_image(&decoded)
                    },
                )?;
                Ok(GenerationOutput::Images(images))
            },
        )
    }

    fn generate_impl(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        // The plain control path is the compose-ready path with NO identity injector — exercising the
        // same seam keeps the two from drifting (constraint 2: control never bypasses the injector hook).
        self.generate_with_injector(req, None, on_progress)
    }

    fn validate_capability(&self, req: &GenerationRequest) -> Result<()> {
        if req.prompt.trim().is_empty() {
            return Err(Error::Msg(format!(
                "{FLUX1_DEV_CONTROL_ID}: prompt is required"
            )));
        }
        // Shared capability floor (F-025): the hand-rolled copy only checked sampler/scheduler and
        // multiple-of-16, silently skipping min/max size, count bounds (`count: 0` succeeded on an
        // empty batch), the steps>=1 floor, and negative_prompt/true_cfg/guidance rejection. Delegate
        // to core (like Kolors, F-132) so those are enforced; the `?` preserves the typed
        // `Error::Unsupported` for capability gaps.
        self.descriptor
            .capabilities
            .validate_request(FLUX1_DEV_CONTROL_ID, req)?;
        if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
            return Err(Error::Msg(format!(
                "{FLUX1_DEV_CONTROL_ID}: width and height must be multiples of {SIZE_MULTIPLE}, got {}x{}",
                req.width, req.height
            )));
        }
        Ok(())
    }
}

/// The control kinds the Shakker Union-Pro-2.0 checkpoint admits: pose / canny / depth (input-agnostic
/// — the kind is metadata, not a forward branch). Exposed as a free function so the policy is unit
/// testable without a loaded generator (the [`ControlBranch::accepted_control_kinds`] method delegates
/// here).
fn accepted_control_kinds() -> AcceptedControlKinds {
    AcceptedControlKinds::Only(vec![
        ControlKind::Pose,
        ControlKind::Canny,
        ControlKind::Depth,
    ])
}

/// The Shakker Union-Pro-2.0 is an *input-agnostic* union ControlNet: pose / canny / depth all share
/// one VAE-encoded control path (the 2.0 checkpoint dropped the 1.0 discrete `control_mode` index — S0
/// sc-8237 verified the whole Fun-Controlnet-Union family selects the control kind purely by which
/// preprocessor produced the control image, NOT by a mode index). The control kind therefore never
/// branches the forward; it is metadata only.
///
/// We accept exactly the three kinds Union-Pro-2.0 documents support
/// ([`AcceptedControlKinds::Only`] of `Pose`/`Canny`/`Depth`) rather than the bare
/// [`AcceptedControlKinds::Any`]: this rejects an unmodelled `ControlKind::Other(..)` at
/// `resolve_control` with a clear message instead of silently feeding an unsupported hint through the
/// VAE-encode path. All control boilerplate (resolve/validate-present + the load helpers) still comes
/// from the shared trait (sc-8241).
impl ControlBranch for Flux1DevControl {
    fn model_id(&self) -> &'static str {
        FLUX1_DEV_CONTROL_ID
    }

    fn unsupported_kind_message(&self, kind: &ControlKind) -> String {
        // The trait default wording ("v1 supports pose control only") is Qwen-v1 specific. Union-Pro-2.0
        // supports pose/canny/depth — say so.
        format!(
            "{FLUX1_DEV_CONTROL_ID} supports pose/canny/depth control (Fun-Controlnet-Union), got {kind:?}"
        )
    }

    fn default_control_scale(&self) -> f32 {
        // The Shakker Union-Pro-2.0 recommendation for an unset (`scale = None`) control (F-085); an
        // explicit `Some(x)` — including `Some(0.0)` for an inert branch — wins over this.
        DEFAULT_CONTROL_SCALE
    }
}

impl Flux1DevControl {
    /// Load-time selections bound to every reported attempt.
    fn observe_loaded(&self) {
        mlx_gen::image_execution::policy_debug(
            "Flux1DevControl.loaded_sequential_residency",
            &self.residency.is_sequential(),
        );
        mlx_gen::image_execution::policy_debug(
            "Flux1DevControl.load_precision_policy",
            &self.loaded_spec.precision,
        );
        mlx_gen::image_execution::policy_debug(
            "Flux1DevControl.load_quantization_policy",
            &self.loaded_spec.quantize,
        );
        mlx_gen::image_execution::policy_debug(
            "Flux1DevControl.applied_adapter_controls",
            &crate::model::applied_adapter_controls(&self.loaded_spec),
        );
    }
}

impl Generator for Flux1DevControl {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        // Capability floor (size/count/sampler/scheduler/prompt), then the shared control-present check
        // (sc-8241's `ControlBranch::require_control_present`).
        self.validate_capability(req)?;
        self.require_control_present(req)?;
        Ok(())
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        mlx_gen::image_execution::without_capture(|| self.generate_observed(req, on_progress))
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
        self.generate_planned_with_observer(req, plan, None, observer, on_progress)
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
        self.generate_planned_with_observer(req, plan, execution, observer, on_progress)
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        mlx_gen::image_execution::without_capture(|| {
            self.generate_with_report_observed(req, on_progress)
        })
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        Some(&self.memory_strategy)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        crate::memory_strategy::safety_check(&self.loaded_spec, &self.memory_strategy, context)
    }

    fn begin_memory_strategy_request(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::Result<Option<Box<dyn gen_core::MemoryRequestScope + '_>>> {
        crate::memory_strategy::begin_request(
            FLUX1_DEV_CONTROL_ID,
            &self.loaded_spec,
            &self.memory_strategy,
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
            FLUX1_DEV_CONTROL_ID,
            &self.loaded_spec,
            &self.memory_strategy,
            context,
        )
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        mlx_gen::image_execution::complete_image_report_attempt(
            self.descriptor(),
            &req.cancel,
            || {
                self.observe_loaded();
                let mut progress =
                    |event| mlx_gen::image_execution::without_capture(|| on_progress(event));
                self.generate_with_report_observed(req, &mut progress)
            },
        )
    }

    /// The admitted runner's entry: the same planned body, captured as one attempt that covers
    /// the work inside its Conditioning/Denoise/Decode scopes.
    fn generate_planned_with_execution_report(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        scope: Option<&mut dyn gen_core::MemoryRequestScope>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        mlx_gen::image_execution::complete_planned_image_report(
            self,
            req,
            plan,
            scope,
            on_progress,
            || self.observe_loaded(),
        )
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
            || self.observe_loaded(),
        )
    }
}

impl Flux1DevControl {
    fn generate_planned_with_observer(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        self.validate(req)?;
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&gen_core::RenderLoadBinding::from_spec(&self.loaded_spec))?;
        let mut default_observer = match (observer.is_none(), execution) {
            (true, Some(exec)) => Some(exec.observer()),
            _ => None,
        };
        let active_observer: Option<&mut dyn gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn gen_core::PhaseObserver),
        };
        let run = gen_core::RenderRun::with_phase_observer(plan, &req.cancel, active_observer);
        let output = self.run_planned_with_injector(req, None, &run, execution, on_progress)?;
        let pag_report = self
            .descriptor
            .capabilities
            .resolve_pag(FLUX1_DEV_CONTROL_ID, req)?
            .map(|p| p.execution_report(plan.denoise_sigmas().len().saturating_sub(1) as u32));
        let mut report = gen_core::GenerationReport::from_output(output);
        report.pag = pag_report;
        Ok(report)
    }

    fn generate_with_report_observed(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        self.validate(req)?;
        let plan = compile_control(&self.loaded_spec, req)?.ok_or_else(|| {
            gen_core::Error::Msg("control plan compiler returned no route".into())
        })?;
        self.generate_planned(req, &plan, None, on_progress)
    }

    fn generate_observed(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.generate_impl(req, on_progress).map_err(Into::into)
    }
}

pub const DEV_CONTROL_MEMORY_REGISTRATION: gen_core::MemoryRegistration =
    gen_core::MemoryRegistration {
        provider_id: FLUX1_DEV_CONTROL_ID,
        contract: |spec| {
            crate::memory_strategy::memory_strategy_contract(FLUX1_DEV_CONTROL_ID, spec)
        },
        safety_check: crate::memory_strategy::registered_safety_check,
    };

pub const DEV_CONTROL_MEMORY_BEHAVIOR: gen_core::MemoryBehaviorRegistration =
    gen_core::MemoryBehaviorRegistration {
        provider_id: FLUX1_DEV_CONTROL_ID,
        valid_fixtures: crate::memory_strategy::registered_valid_fixture,
        begin_request: |spec, contract, context| {
            crate::memory_strategy::registered_begin_request(
                FLUX1_DEV_CONTROL_ID,
                spec,
                contract,
                context,
            )
        },
    };

pub const DEV_CONTROL_MEMORY_EXECUTION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: FLUX1_DEV_CONTROL_ID,
        valid_fixtures: crate::memory_strategy::registered_valid_fixture,
        prepare_execution: |spec, contract, context| {
            crate::memory_strategy::registered_prepare_execution(
                FLUX1_DEV_CONTROL_ID,
                spec,
                contract,
                context,
            )
        },
    };

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::{Quant, WeightsSource};

    #[test]
    fn control_plan_freezes_native_schedule_and_source_before_load() {
        let registry = crate::provider_registry().unwrap();
        let spec = missing_snapshot_spec(OffloadPolicy::Sequential);
        let mut req = GenerationRequest {
            prompt: "a fox".into(),
            width: 512,
            height: 512,
            steps: Some(4),
            seed: Some(11),
            conditioning: vec![Conditioning::Control {
                image: Image {
                    width: 64,
                    height: 64,
                    pixels: vec![7; 64 * 64 * 3],
                },
                kind: ControlKind::Pose,
                scale: Some(0.0),
            }],
            ..Default::default()
        };
        let plan = registry
            .compile_render_plan(FLUX1_DEV_CONTROL_ID, &spec, &req)
            .unwrap()
            .expect("control needs a pre-load trajectory");
        let native = build_sigmas_with(4, 512, 512, true, None).unwrap();
        assert_eq!(plan.denoise_sigmas(), native);
        assert_eq!(plan.base_seed(), 11);
        plan.check_request(&descriptor_dev_control(), &req).unwrap();
        let mut restrided = req.clone();
        restrided.steps = Some(30);
        restrided.scheduler = Some("ddim_uniform".into());
        let restrided_plan = registry
            .compile_render_plan(FLUX1_DEV_CONTROL_ID, &spec, &restrided)
            .unwrap()
            .expect("re-strided control schedule remains valid");
        assert_eq!(restrided_plan.denoise_sigmas().len() - 1, 31);
        restrided_plan
            .check_request(&descriptor_dev_control(), &restrided)
            .unwrap();
        if let Conditioning::Control { scale, .. } = &mut req.conditioning[0] {
            *scale = None;
        }
        assert!(plan.check_request(&descriptor_dev_control(), &req).is_err());
        let mut changed_spec = spec.clone();
        changed_spec.control = Some(WeightsSource::File("/different/control".into()));
        assert!(plan
            .check_load(&gen_core::RenderLoadBinding::from_spec(&changed_spec))
            .is_err());
    }

    #[test]
    fn control_plan_refuses_missing_overlay_and_mixed_modes_before_load() {
        let mut spec = missing_snapshot_spec(OffloadPolicy::Sequential);
        let mut req = GenerationRequest {
            prompt: "a fox".into(),
            conditioning: vec![Conditioning::Control {
                image: Image {
                    width: 64,
                    height: 64,
                    pixels: vec![0; 64 * 64 * 3],
                },
                kind: ControlKind::Pose,
                scale: None,
            }],
            ..Default::default()
        };
        spec.control = None;
        assert!(compile_control(&spec, &req).is_err());
        spec = missing_snapshot_spec(OffloadPolicy::Sequential);
        req.conditioning.push(Conditioning::Reference {
            image: Image {
                width: 64,
                height: 64,
                pixels: vec![0; 64 * 64 * 3],
            },
            strength: None,
        });
        assert!(compile_control(&spec, &req).is_err());
        req.conditioning.pop();
        if let Conditioning::Control { kind, .. } = &mut req.conditioning[0] {
            *kind = ControlKind::Other("unsupported".into());
        }
        assert!(compile_control(&spec, &req).is_err());
    }

    /// Zero steps, an off-grid width and a below-minimum size are refused by the pre-load compiler
    /// (direct and through the registry) at a missing snapshot, so no weight is ever opened.
    #[test]
    fn control_plan_refuses_zero_steps_and_invalid_sizes_before_load() {
        let registry = crate::provider_registry().unwrap();
        let spec = missing_snapshot_spec(OffloadPolicy::Sequential);
        let valid = GenerationRequest {
            prompt: "a fox".into(),
            width: 512,
            height: 512,
            steps: Some(4),
            conditioning: vec![Conditioning::Control {
                image: Image {
                    width: 64,
                    height: 64,
                    pixels: vec![7; 64 * 64 * 3],
                },
                kind: ControlKind::Pose,
                scale: None,
            }],
            ..Default::default()
        };
        compile_control(&spec, &valid).unwrap();
        for (width, height, steps, expected) in [
            (512, 512, Some(0), "steps must be >= 1"),
            (321, 512, Some(4), "multiples of 16"),
            (512, 321, Some(4), "multiples of 16"),
            (128, 512, Some(4), "outside supported range"),
            (512, 240, Some(4), "outside supported range"),
        ] {
            let req = GenerationRequest {
                width,
                height,
                steps,
                ..valid.clone()
            };
            let direct = compile_control(&spec, &req).unwrap_err().to_string();
            assert!(direct.contains(expected), "{width}x{height}: {direct}");
            let registered = registry
                .compile_render_plan(FLUX1_DEV_CONTROL_ID, &spec, &req)
                .unwrap_err()
                .to_string();
            assert!(
                registered.contains(expected),
                "{width}x{height}: {registered}"
            );
        }
    }

    #[test]
    fn loaded_control_generator_exposes_and_executes_its_registered_scope() {
        let spec = missing_snapshot_spec(OffloadPolicy::Sequential);
        let model = load_dev_control(&spec)
            .expect("Sequential load must construct the loaded control generator");
        let contract = model
            .memory_strategy_contract()
            .expect("loaded control generator must expose its exact contract");
        let fixture_contract = crate::memory_strategy::weights_free_memory_strategy_contract(
            FLUX1_DEV_CONTROL_ID,
            &spec,
        )
        .unwrap();
        let mut fixture = crate::memory_strategy::registered_valid_fixture(
            &spec,
            &fixture_contract,
            gen_core::MemoryStrategy::StagedResidency,
        )
        .unwrap()
        .remove(0);
        assert_eq!(contract.provider_id, FLUX1_DEV_CONTROL_ID);
        fixture.context.optimization_authority = gen_core::MemoryOptimizationAuthority::Estimated;
        assert_eq!(
            model.memory_strategy_safety_check(&fixture.context),
            gen_core::MemorySafetyDecision::Accept
        );
        let mut scope = model
            .begin_memory_strategy_request(&fixture.context)
            .unwrap()
            .expect("loaded control generator must open its registered request scope");
        scope.configure_request(&mut fixture.request).unwrap();
        assert!(fixture.request.memory.unwrap().stage_residency);

        let mut handle = model
            .prepare_memory_execution(&fixture.request, &fixture.context, None)
            .unwrap()
            .expect("loaded control generator must open its prepared memory execution handle");
        let mut exec_req = fixture.request.clone();
        let cadence = gen_core::GraphEvalCadence::new(7).unwrap();
        let ffn_chunk = gen_core::FfnChunk::new(4).unwrap();
        exec_req.memory = Some(gen_core::GenerationMemory {
            graph_eval_cadence: Some(cadence),
            ffn_chunk: Some(ffn_chunk),
            ..Default::default()
        });
        handle.apply_to_request(&mut exec_req).unwrap();
        let mem = exec_req.memory.unwrap();
        assert!(mem.stage_residency);
        assert_eq!(mem.graph_eval_cadence, Some(cadence));
        assert_eq!(mem.ffn_chunk, Some(ffn_chunk));
        handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();

        let mut pid_context = fixture.context;
        pid_context.use_pid = true;
        assert!(matches!(
            model.memory_strategy_safety_check(&pid_context),
            gen_core::MemorySafetyDecision::Reject { .. }
        ));
        assert!(model.begin_memory_strategy_request(&pid_context).is_err());
        assert!(model
            .prepare_memory_execution(&fixture.request, &pid_context, None)
            .is_err());
    }

    #[test]
    fn production_control_load_rejects_the_same_unsupported_components_as_registry_admission() {
        let mut spec = missing_snapshot_spec(OffloadPolicy::Sequential);
        spec.extra_controls.push(WeightsSource::File(
            "/nonexistent/extra-control.safetensors".into(),
        ));
        assert!(
            crate::memory_strategy::memory_strategy_contract(FLUX1_DEV_CONTROL_ID, &spec).is_err()
        );
        assert!(load_dev_control(&spec).is_err());
    }

    #[test]
    fn descriptor_is_flux1_dev_control() {
        let d = descriptor_dev_control();
        assert_eq!(d.id, "flux1_dev_control");
        assert_eq!(d.family, "flux");
        assert!(d.capabilities.accepts(ConditioningKind::Control));
        // dev embedded guidance: guidance on, negative / true-CFG off; no KV cache; mac-only.
        assert!(d.capabilities.supports_guidance);
        assert!(!d.capabilities.supports_negative_prompt);
        assert!(!d.capabilities.supports_true_cfg);
        assert!(!d.capabilities.supports_kv_cache);
        assert!(d.capabilities.mac_only);
    }

    #[test]
    fn descriptor_mirrors_flux2_dev_control_shape() {
        // The finalized FLUX.1 control descriptor mirrors the FLUX.2 `flux2_dev_control` capability
        // shape (guidance-distilled dev base: guidance on, no negative/true-CFG/KV-cache, mac-only,
        // LoRA/LoKr on, Q4/Q8) and declares a required `Control` conditioning. Neither declares a
        // standalone `Depth` `ConditioningKind` — depth is a `ControlKind::Depth` control image.
        let d = descriptor_dev_control();
        assert!(d.capabilities.supports_guidance);
        assert!(!d.capabilities.supports_negative_prompt);
        assert!(!d.capabilities.supports_true_cfg);
        assert!(!d.capabilities.supports_kv_cache);
        assert!(d.capabilities.mac_only);
        assert!(d.capabilities.supports_lora);
        assert!(d.capabilities.supports_lokr);
        assert_eq!(d.capabilities.supported_quants, &[Quant::Q4, Quant::Q8]);
        assert!(d.capabilities.accepts(ConditioningKind::Control));
        assert!(!d.capabilities.accepts(ConditioningKind::Depth));
    }

    #[test]
    fn accepted_control_kinds_are_pose_canny_depth() {
        // Input-agnostic Union (S0 sc-8237): no discrete mode index; we accept exactly the three kinds
        // Shakker Union-Pro-2.0 documents (pose/canny/depth) and reject an unmodelled `Other(..)`.
        let policy = accepted_control_kinds();
        assert_eq!(
            policy,
            AcceptedControlKinds::Only(vec![
                ControlKind::Pose,
                ControlKind::Canny,
                ControlKind::Depth,
            ])
        );
        assert!(policy.accepts(&ControlKind::Pose));
        assert!(policy.accepts(&ControlKind::Canny));
        assert!(policy.accepts(&ControlKind::Depth));
        assert!(!policy.accepts(&ControlKind::Other("scribble".into())));
    }

    #[test]
    fn validate_floor_rejects_zero_count_and_capability_gaps() {
        // F-025: the hand-rolled `validate_capability` skipped count/size bounds and negative/true_cfg
        // rejection — `count: 0` silently succeeded on an empty batch. `validate_capability` now
        // delegates to this shared floor; exercise it directly (no loaded weights needed).
        let caps = descriptor_dev_control().capabilities;
        let base = GenerationRequest {
            prompt: "a fox".into(),
            width: 1024,
            height: 1024,
            conditioning: vec![mlx_gen::Conditioning::Control {
                image: Image {
                    width: 64,
                    height: 64,
                    pixels: vec![0u8; 64 * 64 * 3],
                },
                kind: ControlKind::Pose,
                scale: Some(1.0),
            }],
            ..Default::default()
        };
        assert!(
            caps.validate_request(FLUX1_DEV_CONTROL_ID, &base).is_ok(),
            "a well-formed control request should pass the floor"
        );
        // count: 0 must be rejected (previously an empty-batch success).
        let zero_count = GenerationRequest {
            count: 0,
            ..base.clone()
        };
        assert!(caps
            .validate_request(FLUX1_DEV_CONTROL_ID, &zero_count)
            .is_err());
        // Below-min size must be rejected.
        let tiny = GenerationRequest {
            width: 16,
            height: 16,
            ..base.clone()
        };
        assert!(caps.validate_request(FLUX1_DEV_CONTROL_ID, &tiny).is_err());
        // true_cfg / negative_prompt are unadvertised → typed Unsupported.
        let tcfg = GenerationRequest {
            true_cfg: Some(4.0),
            ..base.clone()
        };
        assert!(matches!(
            caps.validate_request(FLUX1_DEV_CONTROL_ID, &tcfg),
            Err(gen_core::Error::Unsupported(_))
        ));

        // The control provider declares Control only. A Reference carried alongside the pose is
        // therefore a typed refusal, rather than an identity hint that might be ignored.
        let reference_plus_control = GenerationRequest {
            conditioning: vec![
                mlx_gen::Conditioning::Reference {
                    image: Image {
                        width: 64,
                        height: 64,
                        pixels: vec![0u8; 64 * 64 * 3],
                    },
                    strength: Some(0.7),
                },
                base.conditioning[0].clone(),
            ],
            ..base
        };
        assert!(matches!(
            caps.validate_request(FLUX1_DEV_CONTROL_ID, &reference_plus_control),
            Err(gen_core::Error::Unsupported(_))
        ));
    }

    #[test]
    fn load_rejects_missing_control_weights() {
        // Without `spec.control`, load must fail on the missing control weights (proving the control
        // overlay is a hard requirement) — not on the missing snapshot.
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let err = load_dev_control(&spec)
            .err()
            .expect("expected error")
            .to_string();
        assert!(
            err.contains("FLUX.1-dev-ControlNet-Union-Pro-2.0"),
            "got: {err}"
        );
    }

    #[test]
    fn load_rejects_single_file_base() {
        let spec = LoadSpec::new(WeightsSource::File("/tmp/dev.safetensors".into()))
            .with_control(WeightsSource::File("/tmp/control.safetensors".into()));
        let err = load_dev_control(&spec)
            .err()
            .expect("expected error")
            .to_string();
        assert!(err.contains("snapshot directory"), "got: {err}");
    }

    // ── sc-10840: weight-free, default-run proof that the FLUX.1 control dispatch HONORS
    // `offload_policy`. `build_control_residency` at a non-existent snapshot *directory* + a control
    // checkpoint: `Sequential` defers (captures both loaders, no weights → `is_sequential`); `Resident`
    // eager-loads the text encoders from the missing dir → `Err`. The real-weight A/B is deferred.
    fn missing_snapshot_spec(policy: OffloadPolicy) -> LoadSpec {
        LoadSpec::new(WeightsSource::Dir(
            "/nonexistent/flux1-control-residency-test-snapshot".into(),
        ))
        .with_control(WeightsSource::File(
            "/nonexistent/control.safetensors".into(),
        ))
        .with_offload_policy(policy)
    }

    #[test]
    fn build_residency_sequential_defers_all_component_loads() {
        let res = build_control_residency(&missing_snapshot_spec(OffloadPolicy::Sequential))
            .expect("Sequential must defer loads and not touch the (missing) snapshot dir");
        assert!(
            res.is_sequential(),
            "Sequential policy must build a Sequential (deferred) residency"
        );
    }

    #[test]
    fn build_residency_resident_eager_loads_and_fails_on_missing_snapshot() {
        let err = build_control_residency(&missing_snapshot_spec(OffloadPolicy::Resident))
            .err()
            .expect("Resident must eager-load and fail on a missing snapshot dir");
        // An eager-load failure, not the up-front snapshot/control guard (those live in load_dev_control).
        assert!(
            !err.to_string().contains("single .safetensors file"),
            "expected an eager-load failure: {err}"
        );
    }
}

fn observe_control_scale(control_scale: f32) {
    mlx_gen::image_execution::scalar("flux.control_scale", control_scale);
}

#[cfg(test)]
mod execution_policy_tests {
    use super::*;

    fn capture(observe: impl FnOnce()) -> mlx_gen::gen_core::generator::ExecutionIdentity {
        let descriptor = crate::model_control::descriptor_dev_control();
        mlx_gen::image_execution::complete_image_attempt(
            &descriptor,
            &mlx_gen::CancelFlag::new(),
            || {
                mlx_gen::image_execution::policy_debug("test.output", &"rgb8");
                observe();
                mlx_gen::image_execution::sampled_native(
                    "test-metadata",
                    "resolved-sigmas",
                    mlx_rs::Dtype::Float32,
                    &[1.0, 0.5, 0.0],
                    17,
                );
                Ok(mlx_gen::GenerationOutput::Images(vec![mlx_gen::Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0, 0, 0],
                }]))
            },
        )
        .unwrap()
        .execution
    }

    #[test]
    fn execution_control_strength_distinguishes_same_seed_and_schedule() {
        let weak = capture(|| observe_control_scale(0.25));
        let strong = capture(|| observe_control_scale(0.75));
        let weak = weak.resolved().unwrap();
        let strong = strong.resolved().unwrap();
        assert_eq!(weak.randomness, strong.randomness);
        assert_eq!(weak.schedule, strong.schedule);
        assert_ne!(weak.provider_choices, strong.provider_choices);
    }
}
