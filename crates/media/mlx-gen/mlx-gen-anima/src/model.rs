//! The three Anima generators (`anima_base`, `anima_aesthetic`, `anima_turbo`) — [`Generator`]
//! implementations + descriptors + [`load_base`], [`load_aesthetic`], and [`load_turbo`] entry points,
//! plus explicit registration constants. All three share the same
//! architecture (Cosmos-Predict2 DiT + `AnimaTextConditioner` + Qwen3-0.6B TE + Qwen-Image VAE) and
//! differ only in the DiT weights file + default steps/CFG.

use mlx_gen::gen_core::{
    AdapterInstallPolicy, AdapterSurface, ConditioningSurface, FamilyModelSpec,
    LatentCodecDeclaration, ModelBinding, OutputSurface, Pass0ConditioningRequirement,
    PreviewSupport, ProductLimits, ResidencyPhaseKind, ResidencyPhaseNode, ResidencySurface,
    RouteBindings, RouteDefaults, RouteRecord, RouteStructure, SamplingSurface,
    SeedAndBatchSemantics, SeedScheme, SizeFloor, StepSupport, TextEncoderDeclaration,
    TextEncoderSurface, WeightPlanDeclaration, WeightSourceKind, QWEN_KREA_Z16_LATENT_SPACE,
};
use mlx_gen::{
    curated_sampler_names, curated_scheduler_names, Error, GenerationOutput, GenerationRequest,
    Generator, LoadSpec, Modality, ModelDescriptor, OffloadPolicy, Precision, Progress, Quant,
    Residency, Result,
};

use crate::config::{Variant, RES_MULTIPLE};
use crate::pipeline::{AnimaCondInputs, AnimaDecodeView, AnimaHeavy, AnimaText};

const MAX_COUNT: u32 = 8;
const RES_MIN: u32 = 512;
/// Above ~1920 px/side the Cosmos RoPE would index out of its trained range; `rope.rs` **rejects**
/// (errors on) such a request rather than clamping. The shipped ceiling is 1536² (post-patch 96, well
/// within the 120-position max_size), so the guard is unreachable via the normal path. See [`crate::rope`].
pub(crate) const RES_MAX: u32 = 1536;

/// Extra activation geometry of NAG on the Cosmos-Predict2 DiT text cross-attention: the 2048-wide
/// trunk with its 8192-wide MLP, the 512-token, 1024-wide conditioner output, and one token per 16
/// pixels (VAE ×8, patch 2). Mirrors `candle-gen-anima`.
pub const ANIMA_NAG_WORKSPACE: mlx_gen::gen_core::NagWorkspace = mlx_gen::gen_core::NagWorkspace {
    hidden_size: 2048,
    intermediate_size: 8192,
    text_embedding_width: 1024,
    max_text_tokens: 512,
    max_edit_text_tokens: 512,
    activation_element_bytes: 4,
    image_patch_edge: 16,
};

/// NAG on an Anima variant: classifier-free guidance (the variant's default) must be off (1.0).
pub fn anima_nag_capability(variant: Variant) -> mlx_gen::gen_core::NagCapability {
    mlx_gen::gen_core::NagCapability::new(variant.default_guidance(), 1.0)
        .with_workspace(ANIMA_NAG_WORKSPACE)
}

/// The NAG receipt of a finished Anima render.
fn nag_execution_report(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
    plan: &mlx_gen::gen_core::RenderPlan,
) -> mlx_gen::gen_core::Result<Option<mlx_gen::gen_core::NagExecutionReport>> {
    let steps = plan.executed_steps();
    Ok(descriptor
        .capabilities
        .resolve_nag(req)?
        .filter(|_| steps > 0)
        .map(|config| config.execution_report(steps as u32)))
}

/// Primary typed route declaration for an Anima variant (`REG-1`, `AP5`).
///
/// Turbo is the merged CFG-free student (default guidance 1.0); Base/Aesthetic run true
/// classifier-free guidance (default guidance 4.5).
pub fn route_for(variant: Variant) -> RouteRecord {
    let cfg_capable = true;
    let id = variant.id();
    type LoadFn = fn(&LoadSpec) -> mlx_gen::gen_core::Result<Box<dyn Generator>>;
    let (descriptor_fn, load_fn, mem_reg, mem_exec): (
        fn() -> ModelDescriptor,
        LoadFn,
        mlx_gen::gen_core::MemoryRegistration,
        mlx_gen::gen_core::MemoryExecutionRegistration,
    ) = match variant {
        Variant::Base => (
            descriptor_base,
            |spec| load_base(spec).map_err(Into::into),
            BASE_MEMORY_REGISTRATION,
            BASE_MEMORY_EXECUTION,
        ),
        Variant::Aesthetic => (
            descriptor_aesthetic,
            |spec| load_aesthetic(spec).map_err(Into::into),
            AESTHETIC_MEMORY_REGISTRATION,
            AESTHETIC_MEMORY_EXECUTION,
        ),
        Variant::Turbo => (
            descriptor_turbo,
            |spec| load_turbo(spec).map_err(Into::into),
            TURBO_MEMORY_REGISTRATION,
            TURBO_MEMORY_EXECUTION,
        ),
    };
    let mut bindings = RouteBindings::generator(descriptor_fn, load_fn)
        .with_footprint(crate::loader::component_footprint)
        .with_render_plan(match variant {
            Variant::Base => |spec, req| compile_variant_plan(Variant::Base, spec, req),
            Variant::Aesthetic => |spec, req| compile_variant_plan(Variant::Aesthetic, spec, req),
            Variant::Turbo => |spec, req| compile_variant_plan(Variant::Turbo, spec, req),
        })
        .with_memory_registration(mem_reg)
        .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
        .with_memory_execution_registration(mem_exec);
    if variant == Variant::Base {
        bindings =
            bindings.with_activation_memory(crate::BASE_ACTIVATION_MEMORY_REGISTRATION.anchor);
    }

    RouteRecord {
        route_id: id,
        family: "anima",
        backend: "mlx",
        modality: Modality::Image,
        mac_only: true,
        structure: RouteStructure {
            text_encoders: TextEncoderSurface {
                encoders: vec![
                    TextEncoderDeclaration::new("qwen3_0_6b", None),
                    TextEncoderDeclaration::new("anima_text_conditioner", Some(512)),
                ],
                ..Default::default()
            },
            conditioning: ConditioningSurface {
                kinds: vec![],
                control_kinds: None,
                pass0_requirement: Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: cfg_capable,
                modules: vec![],
                ..Default::default()
            },
            sampling: SamplingSurface {
                samplers: curated_sampler_names(),
                schedulers: curated_scheduler_names(),
                guidance_methods: vec![],
                supports_guidance: cfg_capable,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                requires_sigma_shift: true,
                supports_h3_image_sampler: false,
            },
            denoiser: ModelBinding::family_model(
                FamilyModelSpec::new("cosmos_dit")
                    .with_low_res_start()
                    .with_nag(anima_nag_capability(variant)),
            ),
            latent_codec: LatentCodecDeclaration {
                codec_id: Some("qwen_image_vae"),
                output_latent_space: Some(&QWEN_KREA_Z16_LATENT_SPACE),
                pixel_stride: Some(RES_MULTIPLE),
                token_width: Some(64),
                supports_diffusion_decoder: false,
                tiling_law: Some(&mlx_gen::gen_core::QWEN_IMAGE_TILING_LAW),
                ..Default::default()
            },
            adapters: AdapterSurface::lora_and_lokr(AdapterInstallPolicy::ForwardResidual)
                .with_routing(mlx_gen::gen_core::CanonicalAdapterRouting::new(
                    "anima-mlx",
                    "transformer",
                    mlx_gen::gen_core::adapter_routing::families::anima_alias_table(),
                    true,
                )),
            residency: ResidencySurface {
                lifetime_graph: vec![
                    ResidencyPhaseNode::new(ResidencyPhaseKind::PromptEncode, ["qwen3_0_6b"], true),
                    ResidencyPhaseNode::new(
                        ResidencyPhaseKind::Denoise,
                        ["anima_text_conditioner", "cosmos_dit"],
                        true,
                    ),
                    ResidencyPhaseNode::new(ResidencyPhaseKind::Decode, ["qwen_image_vae"], false),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            memory_contract: Some(crate::memory_strategy::anima_memory_contract_spec()),
            weight_plan: WeightPlanDeclaration {
                source_kind: WeightSourceKind::SnapshotDirectory,
                supported_quants: &[Quant::Q4, Quant::Q8],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::anima_weight_plan()),
                ..Default::default()
            },
            output: OutputSurface {
                preview: PreviewSupport::LatentProjection,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            ..Default::default()
        },
        limits: ProductLimits {
            min_size: RES_MIN,
            max_size: RES_MAX,
            size_floor: SizeFloor::RangeChecked,
            supported_steps: StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: SeedAndBatchSemantics {
            seed_scheme: SeedScheme::BackendGlobalSeeded,
            max_count: MAX_COUNT,
            supports_prompt_batch: false,
        },
        defaults: RouteDefaults {
            steps: Some(variant.default_steps()),
            guidance: Some(variant.default_guidance()),
            sampler: Some(crate::pipeline::DEFAULT_SAMPLER),
            schedule: None,
            shift: Some(crate::config::SIGMA_SHIFT),
            strength: None,
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings,
    }
}

pub fn route_base() -> RouteRecord {
    route_for(Variant::Base)
}
pub fn route_aesthetic() -> RouteRecord {
    route_for(Variant::Aesthetic)
}
pub fn route_turbo() -> RouteRecord {
    route_for(Variant::Turbo)
}

/// Build the descriptor for a variant from its primary [`RouteRecord`].
fn descriptor_for(variant: Variant) -> ModelDescriptor {
    route_for(variant).compute_descriptor()
}

pub fn descriptor_base() -> ModelDescriptor {
    descriptor_for(Variant::Base)
}
pub fn descriptor_aesthetic() -> ModelDescriptor {
    descriptor_for(Variant::Aesthetic)
}
pub fn descriptor_turbo() -> ModelDescriptor {
    descriptor_for(Variant::Turbo)
}

/// A loaded Anima generator: the cached descriptor + variant + the component-residency strategy
/// (epic 10834, sc-10840). Holds ONLY the [`Residency`] (no direct encoder/DiT/VAE fields — a retained
/// component would defeat the `Sequential` drop): `Resident` (default) holds the Qwen3 TE + DiT +
/// bundled conditioner + VAE warm for the whole job and across jobs; `Sequential` holds only the
/// per-phase loader closures and re-loads each per generation in phase order (encode → **drop the
/// Qwen3 TE** → conditioner/DiT/VAE), bounding peak unified memory to
/// `max(Qwen3-TE, DiT+conditioner+VAE)`.
pub struct Anima {
    descriptor: ModelDescriptor,
    variant: Variant,
    residency: Residency<AnimaText, AnimaHeavy>,
    /// The spec this generator was loaded from — the memory contract is per-`LoadSpec` (rung 4 is a
    /// per-LOAD declaration), and `safety_check` must reproduce the loaded generator's tier.
    loaded_spec: LoadSpec,
    memory_strategy: mlx_gen::gen_core::MemoryProviderContract,
    /// Ladder rung 1's default when a request carries no `GenerationMemory` — the legacy load-time
    /// `OffloadPolicy`. A shared-contract request overrides it per request.
    default_stage_residency: bool,
    /// Whether this load can rebuild transformer blocks per window (ladder rung 4).
    streamable: bool,
}

pub fn load_base(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    load_variant(spec, Variant::Base)
}
pub fn load_aesthetic(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    load_variant(spec, Variant::Aesthetic)
}
pub fn load_turbo(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    load_variant(spec, Variant::Turbo)
}

pub(crate) fn validate_load_precision(spec: &LoadSpec, id: &str) -> Result<()> {
    if spec.precision != Precision::Bf16 {
        return Err(Error::Msg(format!(
            "{id}: only the default dense bf16 precision is wired (drop the precision override)"
        )));
    }
    Ok(())
}

fn load_variant(spec: &LoadSpec, variant: Variant) -> Result<Box<dyn Generator>> {
    let id = variant.id();
    validate_load_precision(spec, id)?;
    // Q4/Q8 tiers (sc-10517) are NOT quantized at load. Anima is convert-at-install: the SceneWorks
    // worker packs the Cosmos DiT on-device (`convert::quantize_anima_dit`, conditioner + Qwen3 TE +
    // VAE kept dense bf16), and the DiT's `AdaptableLinear`s packed-detect the tier off the on-disk
    // `{base}.scales` inside `CosmosDiT::from_weights`. So a `spec.quantize` value is ADVISORY — the
    // resolved tier directory dictates the actual precision — and we accept any tier without a
    // load-time `.quantize()` (mirrors SANA, the Group-B packed-detect convert-at-install path;
    // Kolors/sd3 by contrast load-time-quantize, so SANA is the true precedent here).
    //
    // Quant + LoRA/LoKr together IS supported (sc-10578). No guard is needed here: the DiT's
    // `AdaptableLinear`s already carry a `LinearBase::Quantized` on a packed tier, and `AdaptableLinear`
    // evaluates `base(x) + Σ adapter.residual(x)` — i.e. the additive branch `y = xW_packed + scale·(xA)B`
    // (epic 10043) — leaving the packed codes untouched. A LoKr on a packed base installs as the
    // structured `Adapter::LokrStructured` (the Kronecker vec-trick), so it never materializes an
    // `[out,in]` delta; the shared `install_lycoris_groups` picks that form off `is_quantized()`.
    // (A LoHa has no deferred form, so it falls back to the materialized delta there — correct, but
    // memory-hungry. Whether a packed base should refuse that is sc-10678, not a load-gate concern.)
    let _ = spec.quantize;
    Ok(Box::new(Anima {
        descriptor: descriptor_for(variant),
        variant,
        residency: build_residency(spec, variant)?,
        memory_strategy: crate::memory_strategy::memory_strategy_contract(id, spec)
            .map_err(|error| Error::Msg(error.to_string()))?,
        default_stage_residency: spec.offload_policy == OffloadPolicy::Sequential,
        streamable: crate::memory_strategy::streamable(spec),
        loaded_spec: spec.clone(),
    }))
}

/// The policy→[`Residency`] dispatch every Anima variant shares (sc-10840), routed through the single
/// [`Residency::from_policy`] seam (F-180) so no variant re-derives the `match offload_policy`.
/// `Resident` eager-loads the Qwen3 TE phase + heavy bundle now; `Sequential` captures the two loader
/// closures and loads nothing now, deferring each to [`Residency::run`]. Both use the same
/// [`AnimaText::load`] / [`AnimaHeavy::load`], so the `Resident` composition is byte-identical to the
/// pre-seam `AnimaComponents` (independent files, RNG-free load + adapter merge). Anima has no PiD
/// overlay, so the heavy loader's `use_pid` flag is ignored. Adapters are baked in the heavy loader
/// (the DiT + bundled conditioner both live there), stacked/mixed and strict — an unmatched target
/// errors rather than loading a partial distillation (sc-10521 / sc-10274). The deferral is
/// weight-free-testable: under `Sequential` this touches no component weights, so a dispatch that
/// ignored `offload_policy` would eager-load and fail the "Sequential defers" unit test.
pub(crate) fn build_residency(
    spec: &LoadSpec,
    variant: Variant,
) -> Result<Residency<AnimaText, AnimaHeavy>> {
    let spec_text = spec.clone();
    let spec_heavy = spec.clone();
    Residency::request_scoped_from_policy(
        spec.offload_policy,
        // The Qwen3 TE has no re-materializable form here: rung 4's only implemented component scope
        // is the DiT, and rung 1 already sheds the whole tower before the heavy phase loads.
        move |_streamable| AnimaText::load(&spec_text.weights, variant),
        move |_use_pid, streamable| {
            let mut heavy = AnimaHeavy::load_with_stream(&spec_heavy.weights, variant, streamable)?;
            if !spec_heavy.adapters.is_empty() {
                // Strict-applies DiT + conditioner in one pass AND captures the per-block adapters
                // rung 4 replays, so a windowed render carries the same LoRA the resident one does.
                heavy.apply_adapters(&spec_heavy.adapters)?;
            }
            Ok(heavy)
        },
    )
}

/// A successful Anima render has strict-applied every load-time adapter in this order.
fn applied_adapter_controls(spec: &LoadSpec) -> Vec<(usize, mlx_gen::runtime::AdapterKind, f32)> {
    spec.adapters
        .iter()
        .enumerate()
        .map(|(index, adapter)| (index, adapter.kind, adapter.scale))
        .collect()
}

impl Generator for Anima {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> mlx_gen::gen_core::Result<()> {
        validate_request(&self.descriptor, req).map_err(Into::into)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<GenerationOutput> {
        self.generate_with_report(req, on_progress)?
            .output
            .ok_or_else(|| {
                mlx_gen::gen_core::Error::Msg(format!(
                    "{}: generation completed without output",
                    self.descriptor.id
                ))
            })
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::GenerationReport> {
        mlx_gen::image_execution::without_capture(|| {
            let plan = compile_trajectory_for(self.variant, req)?.bind_load(&self.loaded_spec);
            self.generate_planned_with_memory_execution(req, &plan, None, None, on_progress)
        })
    }

    fn generate_planned_with_memory_execution(
        &self,
        req: &GenerationRequest,
        plan: &mlx_gen::gen_core::RenderPlan,
        execution: Option<&mlx_gen::gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::GenerationReport> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        let output = self.generate_planned_with_observer(
            req,
            plan,
            execution,
            observer,
            &req.preview,
            on_progress,
        )?;
        let mut report = mlx_gen::gen_core::GenerationReport::from_output(output);
        report.low_res_start = plan.low_res_start_execution_report("bf16", 2, "base_dit")?;
        report.nag = nag_execution_report(&self.descriptor, req, plan)?;
        Ok(report)
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        let plan = compile_trajectory_for(self.variant, req)?.bind_load(&self.loaded_spec);
        self.generate_planned_with_execution(req, &plan, None, None, on_progress)
    }

    fn generate_planned_with_execution(
        &self,
        req: &GenerationRequest,
        plan: &mlx_gen::gen_core::RenderPlan,
        execution: Option<&mlx_gen::gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        let preview = mlx_gen::image_execution::isolated_preview(&req.preview);
        mlx_gen::image_execution::complete_image_report_attempt(
            &self.descriptor,
            &req.cancel,
            || {
                if let Some(exec) = execution {
                    exec.validate_admitted_request(req)?;
                }
                let mut progress =
                    |event| mlx_gen::image_execution::without_capture(|| on_progress(event));
                let output = self
                    .generate_planned_with_observer(
                        req,
                        plan,
                        execution,
                        observer,
                        &preview,
                        &mut progress,
                    )
                    .map_err(mlx_gen::gen_core::Error::from)?;
                let mut report = mlx_gen::gen_core::GenerationReport::from_output(output);
                report.low_res_start =
                    plan.low_res_start_execution_report("bf16", 2, "base_dit")?;
                report.nag = nag_execution_report(&self.descriptor, req, plan)?;
                Ok(report)
            },
        )
    }

    fn memory_strategy_contract(&self) -> Option<&mlx_gen::gen_core::MemoryProviderContract> {
        Some(&self.memory_strategy)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &mlx_gen::gen_core::MemoryRunContext,
    ) -> mlx_gen::gen_core::MemorySafetyDecision {
        crate::memory_strategy::safety_check(&self.loaded_spec, &self.memory_strategy, context)
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &mlx_gen::gen_core::MemoryRunContext,
        _plan: Option<&mlx_gen::gen_core::RenderPlan>,
    ) -> mlx_gen::gen_core::Result<Option<mlx_gen::gen_core::MemoryRunHandle<'_>>> {
        crate::memory_strategy::prepare_execution(
            self.descriptor.id,
            &self.loaded_spec,
            &self.memory_strategy,
            context,
        )
    }
}

impl Anima {
    /// One request, driven by the shared three-phase [`ResidencyStageDriver::run_three_phase_with_prepare`] seam
    /// (SC-15524) and [`mlx_gen::gen_core::RenderRun`]. It owns the eval/drop/`clear_cache`
    /// discipline, the stage-boundary cancel checks and the error-safe flush; this body only
    /// supplies Anima's phase tensors.
    ///
    /// **Rung 1 is request-scoped.** `stage_residency` comes from the request's
    /// [`GenerationMemory`](mlx_gen::gen_core::GenerationMemory) or admitted
    /// [`PreparedMemoryExecution`](mlx_gen::gen_core::PreparedMemoryExecution), and falls back to
    /// the legacy load-time `OffloadPolicy` otherwise — so one cached generator serves
    /// warm → staged → warm without reconstruction, and a request that carries no memory block is
    /// byte-for-byte unaffected.
    ///
    /// **Staging is a real three-phase schedule here, not two.** The historical seam released only
    /// the Qwen3 TE and then held the DiT + conditioner + VAE through the decode. Every latent is now
    /// materialized while the DiT is alive, the 4.18 GB DiT + conditioner are shed, and only the
    /// ~250 MB VAE survives into the decode — which is also what makes rung 4's window worth
    /// selecting, and why rung 4 declares rung 1 as a same-request prerequisite.
    fn generate_planned_with_observer(
        &self,
        req: &GenerationRequest,
        plan: &mlx_gen::gen_core::RenderPlan,
        execution: Option<&mlx_gen::gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        preview: &mlx_gen::PreviewSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&mlx_gen::gen_core::RenderLoadBinding::from_spec(
            &self.loaded_spec,
        ))?;
        validate_request(&self.descriptor, req)?;
        // iOS: one cache-limit scope for the whole request (loads, encode, denoise, decode); inert
        // on every other target.
        let _quantum_scope = mlx_gen::ios_quantum::Scope::try_new()?;
        let steps = req.steps.unwrap_or(self.variant.default_steps()) as usize;
        mlx_gen::ios_quantum::diagnostic_metadata(
            self.descriptor.id,
            "request",
            &[
                ("schema", 1),
                ("serial_count", req.count as u64),
                ("requested_steps", steps as u64),
            ],
        );
        let variant = self.variant;
        let guidance = plan.guidance();
        let nag = self.descriptor.capabilities.resolve_nag(req)?.cloned();
        // NAG replaces classifier-free guidance: its capability admits only guidance 1.0, where the
        // CFG blend is the conditional prediction, so the unconditional forward is not run.
        let cfg_on = nag.is_none() && (variant.uses_cfg() || guidance != 1.0);
        let negative = req.negative_prompt.clone().unwrap_or_default();

        // Resolve the whole ladder up front so an unimplementable request fails BEFORE any component
        // loads, rather than part-way through a staged schedule.
        let stage_residency =
            crate::memory_strategy::stage_residency(req, self.default_stage_residency);
        let attention = crate::memory_strategy::attention_plan(req);
        let window_size = crate::memory_strategy::transformer_window_size(req)?;
        let decode_tiling = crate::memory_strategy::decode_tiling(req)?;
        let lifetimes = crate::memory_strategy::component_lifetimes(self.descriptor.id)?;
        let driver = self.residency.stage_driver(
            execution,
            lifetimes,
            stage_residency,
            window_size.is_some(),
        )?;
        mlx_gen::image_execution::policy_debug("stage_residency", &driver.stage_residency());
        mlx_gen::image_execution::policy_debug("attention_budget", &attention.budget);
        mlx_gen::image_execution::policy_debug("transformer_window", &window_size);
        mlx_gen::image_execution::policy_debug("decode_tiling", &decode_tiling);
        mlx_gen::image_execution::policy_debug(
            "applied_adapter_controls",
            &applied_adapter_controls(&self.loaded_spec),
        );
        mlx_gen::image_execution::scalar("guidance", guidance);
        mlx_gen::image_execution::policy_debug("cfg_active", &cfg_on);
        if driver.streamable() && !self.streamable {
            return Err(Error::Unsupported(format!(
                "{}: bounded transformer residency requires a DeferredMaterialization load",
                self.descriptor.id
            )));
        }
        if driver.streamable() && !driver.stage_residency() {
            return Err(Error::Unsupported(format!(
                "{}: bounded transformer residency requires staged residency engaged in the same \
                 request — bounding the DiT while the conditioner and VAE stay resident does not \
                 move the request peak",
                self.descriptor.id
            )));
        }
        let mut default_observer = match (observer.is_none(), execution) {
            (true, Some(exec)) => Some(exec.observer()),
            _ => None,
        };
        let active_observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn mlx_gen::gen_core::PhaseObserver),
        };
        let run =
            mlx_gen::gen_core::RenderRun::with_phase_observer(plan, &req.cancel, active_observer);

        driver.run_three_phase_with_prepare(
            &req.cancel,
            // Anima has no PiD overlay; the heavy loader ignores `use_pid`.
            false,
            on_progress,
            None::<fn() -> Result<()>>,
            |_| Ok(()),
            // ── Phase A: encode the conditioner INPUTS (Qwen3 forward + mask-multiply). Seed-independent
            // (no RNG). `uncond` is encoded iff the variant uses CFG (NOT gated on the guidance value —
            // preserving the pre-seam behavior of running the uncond forward even at guidance 1.0). When
            // staged, the shared seam materializes these + DROPS the Qwen3 TE before the heavy load.
            |text: &AnimaText, ()| {
                run.encode(|| {
                    calibration_fault(req, mlx_gen::gen_core::MemoryPhase::Conditioning)?;
                    let cond = text.encode_inputs(&req.prompt)?;
                    let uncond = if cfg_on {
                        Some(text.encode_inputs(&negative)?)
                    } else {
                        None
                    };
                    let nag_inputs = nag
                        .as_ref()
                        .map(|config| text.encode_inputs(&config.negative_prompt))
                        .transpose()?;
                    Ok((cond, uncond, nag_inputs))
                })
            },
            // Materialize the masked Qwen3 states + T5 ids (cond + optional uncond) while the TE is still
            // alive (staged only) — MLX is lazy, so an un-evaluated `source` keeps the TE referenced
            // and dropping it would free nothing. The T5 weights are host data (no eval).
            |encoded: Option<&(
                AnimaCondInputs,
                Option<AnimaCondInputs>,
                Option<AnimaCondInputs>,
            )>| {
                let Some((cond, uncond, nag_inputs)) = encoded else {
                    return Ok(());
                };
                materialize_conditioning_inputs(cond, uncond.as_ref())?;
                match nag_inputs {
                    Some(nag_inputs) => materialize_conditioning_inputs(nag_inputs, None),
                    None => Ok(()),
                }
            },
            // ── Phase B: conditioner forward (once per cond/uncond — seed-independent) then the count
            // loop of denoise. Identical body for every residency and rung, so a staged or windowed job
            // is numerically identical to a warm unbounded one.
            |heavy: &AnimaHeavy,
             (cond, uncond, nag_inputs),
             on_progress: &mut dyn FnMut(Progress)| {
                run.begin_rendering()?;
                calibration_fault(req, mlx_gen::gen_core::MemoryPhase::Denoise)?;
                let window = heavy.block_window(window_size, &req.cancel)?;
                let cond_enc = heavy.conditioner_forward(&cond)?;
                let uncond_enc = match &uncond {
                    Some(u) => Some(heavy.conditioner_forward(u)?),
                    None => None,
                };
                let nag_text = match (&nag_inputs, &nag) {
                    (Some(inputs), Some(config)) => Some(crate::transformer::AnimaNag::new(
                        heavy.conditioner_forward(inputs)?,
                        config.clone(),
                    )),
                    _ => None,
                };
                let mut latents = Vec::with_capacity(req.count as usize);
                for (n, seed) in (0..req.count)
                    .map(|n| (n as usize, plan.base_seed().wrapping_add(u64::from(n))))
                {
                    mlx_gen::ios_quantum::diagnostic_metadata(
                        self.descriptor.id,
                        "serial",
                        &[
                            ("schema", 1),
                            ("serial", n as u64),
                            ("completed_batches", latents.len() as u64),
                            ("forward_rows", 1),
                            ("cfg_present", u64::from(uncond_enc.is_some())),
                        ],
                    );
                    // Release the MLX cache between images so a batch doesn't accumulate to a SIGKILL
                    // (sc-5567).
                    if n > 0 {
                        mlx_rs::memory::clear_cache();
                    }
                    run.reset_image_denoise_phases();
                    latents.push(heavy.denoise_one_planned(
                        &run,
                        &cond_enc,
                        uncond_enc.as_ref(),
                        nag_text.as_ref(),
                        seed,
                        preview,
                        &req.cancel,
                        on_progress,
                        attention,
                        window,
                    )?);
                    run.finish_image_denoise_phases()?;
                    mlx_gen::ios_quantum::diagnostic_metadata(
                        self.descriptor.id,
                        "serial_complete",
                        &[
                            ("schema", 1),
                            ("serial", n as u64),
                            ("completed_batches", latents.len() as u64),
                        ],
                    );
                }
                Ok(latents)
            },
            // Force every latent before the DiT + conditioner are shed: an unevaluated latent still
            // references the DiT graph, so dropping it would free nothing (the SC-15750 MLX trap, one
            // level up from the block window).
            |latents: Option<&Vec<mlx_rs::Array>>| {
                let Some(latents) = latents else {
                    return Ok(());
                };
                materialize_latents(latents)
            },
            // ── Phase C: decode from whichever VAE survived — the warm bundle's or the shed one's.
            |view: AnimaDecodeView<'_>, latents, on_progress: &mut dyn FnMut(Progress)| {
                calibration_fault(req, mlx_gen::gen_core::MemoryPhase::Decode)?;
                on_progress(Progress::Decoding);
                let mut images = Vec::with_capacity(latents.len());
                for latent in &latents {
                    // Rung 1 moved the decodes out of the denoise loop into this trailing batch, so
                    // a `count = 8` request runs eight decodes back to back and the phase needs a
                    // per-IMAGE cancel check rather than one per phase. That check is the first
                    // thing `decode_one` does — deliberately there and not duplicated here, because
                    // it is the point where the tiled and untiled arms converge and it covers the
                    // resident `render_one` path too. Each decode is one lazy graph forced by its
                    // own readback, so this loop is synchronous per image and the check lands
                    // between them.
                    images.push(run.decode_phase(|| {
                        view.decode_one(latent, &req.cancel, decode_tiling.as_ref())
                    })?);
                }
                run.finish_rendering();
                Ok(GenerationOutput::Images(images))
            },
        )
    }
}

/// iOS quantum labels for the two phase-boundary materializations outside any model quantum.
pub(crate) const CONDITIONING_INPUTS_QUANTUM: &str = "Anima conditioning inputs materialize";
pub(crate) const LATENTS_QUANTUM: &str = "Anima latents materialize";

/// Force the phase-A conditioner inputs while the Qwen3 TE is alive (staged only — MLX is lazy, so
/// an unevaluated `source` keeps the TE referenced and dropping it would free nothing). The Qwen3
/// tower's last quantum materialized its states; what is still lazy here is each prompt's
/// mask-multiply, priced at [`AnimaTextConditioner::mask_multiply_bytes`] and checked before the
/// graph runs on iOS. The T5 ids are host data.
///
/// [`AnimaTextConditioner::mask_multiply_bytes`]: crate::conditioner::AnimaTextConditioner::mask_multiply_bytes
pub(crate) fn materialize_conditioning_inputs(
    cond: &AnimaCondInputs,
    uncond: Option<&AnimaCondInputs>,
) -> Result<()> {
    let inputs: Vec<&AnimaCondInputs> = std::iter::once(cond).chain(uncond).collect();
    let scratch = inputs.iter().fold(0u64, |total, input| {
        total.saturating_add(
            crate::conditioner::AnimaTextConditioner::mask_multiply_bytes(&input.source),
        )
    });
    let arrays: Vec<&mlx_rs::Array> = inputs
        .iter()
        .flat_map(|input| [&input.source, &input.t5_ids])
        .collect();
    mlx_gen::ios_quantum::before(CONDITIONING_INPUTS_QUANTUM, scratch)?;
    mlx_gen::exec_policy::materialize_all(arrays.iter().copied())?;
    mlx_gen::ios_quantum::finish(CONDITIONING_INPUTS_QUANTUM, &arrays)
}

/// Force every latent before the DiT + conditioner are shed (an unevaluated latent still references
/// the DiT graph, so dropping it would free nothing — the SC-15750 MLX trap, one level up from the
/// block window). The DiT's quanta materialized every velocity; what is still lazy here is each
/// latent's LAST CFG combine + sampler update, priced at
/// [`mlx_gen::ios_quantum::sampler_step_bytes`] per latent and checked before the graph runs on iOS.
pub(crate) fn materialize_latents(latents: &[mlx_rs::Array]) -> Result<()> {
    let scratch = latents.iter().fold(0u64, |total, latent| {
        total.saturating_add(mlx_gen::ios_quantum::sampler_step_bytes(
            latent.size() as u64
        ))
    });
    mlx_gen::ios_quantum::before(LATENTS_QUANTUM, scratch)?;
    mlx_gen::exec_policy::materialize_all(latents.iter())?;
    let arrays: Vec<&mlx_rs::Array> = latents.iter().collect();
    mlx_gen::ios_quantum::finish(LATENTS_QUANTUM, &arrays)
}

/// Request-local, calibration-only fault injection at a physical phase boundary (SC-15449's
/// [`GenerationMemory::calibration_error_phase`](mlx_gen::gen_core::GenerationMemory)).
///
/// This is what lets a conformance/calibration harness verify the ladder's **cleanup on error**
/// requirement the same way it verifies cancellation: fail deterministically at a named boundary,
/// then assert the next request on the same cached generator is unaffected. Anima's three
/// boundaries are real ones — rung 1 shed the Qwen3 TE before the denoise and the DiT + conditioner
/// before the decode — so a fault at each of them exercises a different set of live components.
///
/// **Both fields are required, and the authorization is not decoration.** The shared request floor
/// ([`mlx_gen::Capabilities::validate_request`]) already rejects a phase without authorization and
/// an authorization without a phase, so by the time this runs the pair is coherent; checking the
/// flag here as well means a provider-internal failure seam can never be reached by a request that
/// merely set a field. Production selectors leave both at their defaults, so every ordinary request
/// takes one `is_some_and` and nothing else.
fn calibration_fault(req: &GenerationRequest, phase: mlx_gen::gen_core::MemoryPhase) -> Result<()> {
    if req.memory.is_some_and(|memory| {
        memory.calibration_fault_harness_authorized && memory.calibration_error_phase == Some(phase)
    }) {
        return Err(Error::Msg(format!(
            "anima: authorized calibration fault at {phase:?}"
        )));
    }
    Ok(())
}

pub(crate) fn resolved_sampling(
    variant: Variant,
    req: &GenerationRequest,
) -> Result<(mlx_gen::Solver, Vec<f32>)> {
    let steps = req.steps.unwrap_or(variant.default_steps()).max(1) as usize;
    let guidance = req.guidance.unwrap_or(variant.default_guidance());
    let cfg_on = variant.uses_cfg() || guidance != 1.0;
    let sampler = req
        .sampler
        .as_deref()
        .unwrap_or(crate::pipeline::DEFAULT_SAMPLER);
    let selected = mlx_gen::sampler::canonical_solver(Some(sampler), mlx_gen::Solver::Euler);
    let request = GenerationRequest {
        sampler: Some(selected.name().into()),
        scheduler: req
            .scheduler
            .as_deref()
            .filter(|name| mlx_gen::Scheduler::from_name(name).is_some())
            .map(Into::into),
        scheduler_shift: req.scheduler_shift,
        steps: Some(steps as u32),
        guidance: Some(guidance),
        ..Default::default()
    };
    let native = crate::pipeline::anima_sigmas(steps);
    let mut defaults = crate::sampling::defaults();
    defaults.guidance = cfg_on.then_some(guidance);
    let sampling = mlx_gen::sampler::flow_sampling::ResolvedFlowSampling::resolve(
        &request,
        defaults,
        &native,
        crate::config::SIGMA_SHIFT.ln(),
        mlx_gen::TimestepConvention::Sigma,
    )?;
    Ok((sampling.solver(), sampling.sigmas().to_vec()))
}

/// Capability-driven request validation (testable without loaded weights): non-empty prompt, size a
/// multiple of 16, steps ≥ 1, on top of the shared [`Capabilities::validate_request`] floor.
pub(crate) fn validate_request(desc: &ModelDescriptor, req: &GenerationRequest) -> Result<()> {
    let id = desc.id;
    if req.source_image.is_some() {
        return Err(Error::Unsupported(format!(
            "{id}: source_image is not supported on this route"
        )));
    }
    if req.prompt.is_empty() {
        return Err(Error::Msg(format!("{id}: prompt must not be empty")));
    }
    desc.capabilities.validate_request(id, req)?;
    let variant = Variant::from_id(id).unwrap_or(Variant::Base);
    let guidance = req.guidance.unwrap_or_else(|| variant.default_guidance());
    if guidance == 1.0
        && req
            .negative_prompt
            .as_ref()
            .is_some_and(|text| !text.trim().is_empty())
    {
        return Err(Error::Msg(format!(
            "{id}: a negative prompt requires guidance != 1.0"
        )));
    }
    if !req.width.is_multiple_of(RES_MULTIPLE) || !req.height.is_multiple_of(RES_MULTIPLE) {
        return Err(Error::Msg(format!(
            "{id}: {}x{} must be a multiple of {RES_MULTIPLE}",
            req.width, req.height
        )));
    }
    if let Some(low_res) = &req.features.low_res_start {
        let (_, sigmas) = resolved_sampling(variant, req)?;
        low_res.resolve_for_descriptor(desc, req, sigmas.len().saturating_sub(1), RES_MULTIPLE)?;
    }
    Ok(())
}

/// Compile the weights-free Anima trajectory for `variant` and `req`.
pub fn compile_trajectory_for(
    variant: Variant,
    req: &GenerationRequest,
) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::RenderPlan> {
    let descriptor = descriptor_for(variant);
    validate_request(&descriptor, req)?;
    let (solver, sigmas) = resolved_sampling(variant, req)?;
    let executed_steps = sigmas.len().saturating_sub(1);
    let guidance = req.guidance.unwrap_or(variant.default_guidance());
    mlx_gen::gen_core::RenderPlan::base_image(
        &descriptor,
        req,
        mlx_gen::gen_core::render::PackedImagePass {
            pixel_stride: RES_MULTIPLE,
            token_width: 64,
            sampler: solver.name(),
            guidance,
            sigmas,
            executed_steps,
            capture_sigma: 0.0,
        },
    )
}

pub(crate) fn compile_variant_plan(
    variant: Variant,
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> mlx_gen::gen_core::Result<Option<mlx_gen::gen_core::RenderPlan>> {
    validate_load_precision(spec, variant.id())?;
    if req.use_pid() {
        return Err(mlx_gen::gen_core::Error::Unsupported(format!(
            "{}: anima has no PiD decoder",
            variant.id()
        )));
    }
    compile_trajectory_for(variant, req)
        .map(|plan| plan.bind_load(spec))
        .map(Some)
}

/// The shared-ladder registration pair every Anima catalog entry publishes. All three route to the
/// SAME contract builder and safety check — the implementation is shared by construction — while the
/// contract itself is still built per `LoadSpec`, so rung 4's per-LOAD declaration is preserved.
macro_rules! memory_registration {
    ($registration:ident, $execution:ident, $provider_id:expr) => {
        pub(crate) const $registration: mlx_gen::gen_core::MemoryRegistration =
            mlx_gen::gen_core::MemoryRegistration {
                provider_id: $provider_id,
                contract: |spec| {
                    crate::memory_strategy::memory_strategy_contract($provider_id, spec)
                },
                safety_check: crate::memory_strategy::safety_check,
            };
        pub(crate) const $execution: mlx_gen::gen_core::MemoryExecutionRegistration =
            mlx_gen::gen_core::MemoryExecutionRegistration {
                provider_id: $provider_id,
                valid_fixtures: crate::memory_strategy::registered_valid_fixture,
                prepare_execution: |spec, contract, context| {
                    crate::memory_strategy::registered_prepare_execution(
                        $provider_id,
                        spec,
                        contract,
                        context,
                    )
                },
            };
    };
}

memory_registration!(
    BASE_MEMORY_REGISTRATION,
    BASE_MEMORY_EXECUTION,
    "anima_base"
);
memory_registration!(
    AESTHETIC_MEMORY_REGISTRATION,
    AESTHETIC_MEMORY_EXECUTION,
    "anima_aesthetic"
);
memory_registration!(
    TURBO_MEMORY_REGISTRATION,
    TURBO_MEMORY_EXECUTION,
    "anima_turbo"
);

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::WeightsSource;

    fn req(w: u32, h: u32) -> GenerationRequest {
        GenerationRequest {
            prompt: "an anime girl with silver hair, detailed".into(),
            width: w,
            height: h,
            ..Default::default()
        }
    }

    #[test]
    fn three_variants_registered() {
        for id in ["anima_base", "anima_aesthetic", "anima_turbo"] {
            assert!(
                crate::provider_registry()
                    .unwrap()
                    .generators()
                    .copied()
                    .any(|r| (r.descriptor)().id == id),
                "id {id} not registered"
            );
        }
    }

    #[test]
    fn descriptors_surface() {
        let b = descriptor_base();
        assert_eq!(b.id, "anima_base");
        assert_eq!(b.family, "anima");
        assert_eq!(b.backend, "mlx");
        assert_eq!(b.modality, Modality::Image);
        assert!(b.capabilities.supports_guidance);
        assert!(b.capabilities.supports_negative_prompt);
        assert!(b.capabilities.requires_sigma_shift);
        assert!(b.capabilities.supports_lora && b.capabilities.supports_lokr);
        assert!(b.capabilities.supports_preview);
        assert!(b.capabilities.mac_only);
        // Q4/Q8 tiers advertised (sc-10517): convert-at-install packs the DiT on-device and the loader
        // packed-detects each tier, so every advertised tier actually loads — an honest advertisement.
        assert_eq!(b.capabilities.supported_quants, &[Quant::Q4, Quant::Q8]);
        assert_eq!(b.capabilities.min_size, 512);
        assert_eq!(b.capabilities.max_size, 1536);
        // Turbo is the CFG-free merged student.
        let t = descriptor_turbo();
        assert!(descriptor_aesthetic().capabilities.supports_preview);
        assert!(t.capabilities.supports_preview);
        assert!(t.capabilities.supports_guidance);
        assert!(t.capabilities.supports_negative_prompt);
        // er_sde is advertised in the curated menu.
        assert!(
            b.capabilities.samplers.contains(&"er_sde"),
            "er_sde not advertised"
        );
    }

    #[test]
    fn validate_rejects_bad_requests() {
        for guidance in [None, Some(1.0)] {
            let request = GenerationRequest {
                guidance,
                negative_prompt: Some("blurry".into()),
                ..req(1024, 1024)
            };
            assert!(validate_request(&descriptor_turbo(), &request).is_err());
        }
        assert!(validate_request(&descriptor_base(), &GenerationRequest::default()).is_err()); // empty prompt
        assert!(validate_request(&descriptor_base(), &req(1000, 1024)).is_err()); // not mult of 16
        assert!(validate_request(&descriptor_base(), &req(256, 256)).is_err()); // below min
        assert!(validate_request(&descriptor_base(), &req(2048, 2048)).is_err()); // above max
        assert!(validate_request(&descriptor_base(), &req(1024, 1024)).is_ok());
        assert!(validate_request(&descriptor_base(), &req(1536, 1536)).is_ok());

        // sc-12612: `RES_MULTIPLE` is the pinned stride SceneWorks ties every advertised Anima bucket
        // to. Pin the value and mutation-check that a size which is a multiple of 8 (the VAE scale) but
        // not RES_MULTIPLE (16) — 1000 = 125×8, in range [512, 1536] — is rejected with the stride
        // error, and an on-stride in-range size passes.
        assert_eq!(RES_MULTIPLE, 16);
        let off_stride = validate_request(&descriptor_base(), &req(1000, 1024))
            .unwrap_err()
            .to_string();
        assert!(
            off_stride.contains("multiple of 16"),
            "expected the stride error, got: {off_stride}"
        );
        assert!(validate_request(&descriptor_base(), &req(1024, 1024)).is_ok());

        // Turbo retains CFG-off defaults but accepts experimental two-pass CFG.
        assert!(validate_request(
            &descriptor_turbo(),
            &GenerationRequest {
                guidance: Some(1.5),
                negative_prompt: Some("blurry".into()),
                ..req(1024, 1024)
            }
        )
        .is_ok());
    }

    #[test]
    fn load_accepts_quant_spec() {
        // Q4/Q8 are wired (sc-10517) as packed-detected tiers: a quantize request must get PAST the
        // load gate (no "unsupported"/defer rejection) and fail later on the missing snapshot instead —
        // proving `spec.quantize` is accepted as advisory, not rejected.
        for q in [Quant::Q4, Quant::Q8] {
            let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-anima".into())).with_quant(q);
            let e = load_base(&spec).err().expect("error").to_string();
            assert!(
                !e.contains("quant") && !e.contains("sc-10517"),
                "quant spec must be accepted, got a quant-rejection: {e}"
            );
        }
    }

    #[test]
    fn load_accepts_quant_plus_adapter_sc10578() {
        // The inverse of the guard this story removed. A packed tier requested WITH an adapter must no
        // longer be rejected on CAPABILITY grounds: `AdaptableLinear` runs `base(x) + Σ residual(x)`
        // over a `LinearBase::Quantized` (the epic-10043 additive branch), and a packed LoKr installs as
        // the structured Kronecker form. The pair is supported.
        //
        // A nonexistent weights dir still errors — but it must now fail on WEIGHTS/IO, not on the pair.
        // Asserting the absence of the old rejection is what keeps a future "narrow the guard back"
        // refactor from silently re-breaking q4+LoRA, which is the single most common Anima workflow.
        //
        // This test only guards the load GATE. The numeric proof that the residual actually rides on
        // the packed codes lives in the real-weights `tests/packed_adapters.rs` (`#[ignore]`d, not run
        // in CI); the CI-covered proof of the install math is in the shared core unit tests,
        // `mlx-gen/src/adapters/loader.rs::lokr_on_packed_base_installs_structured_and_matches_dense`.
        use mlx_gen::runtime::{AdapterKind, AdapterSpec};
        for variant_load in [load_base, load_aesthetic, load_turbo] {
            let adapter = AdapterSpec::new(
                "/nonexistent-anima-lora.safetensors".into(),
                1.0,
                AdapterKind::Lora,
            );
            let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-anima".into()))
                .with_quant(Quant::Q8)
                .with_adapters(vec![adapter]);
            let e = variant_load(&spec)
                .err()
                .expect("a nonexistent weights dir still errors")
                .to_string();
            assert!(
                !e.contains("sc-10578") && !e.contains("not supported"),
                "packed tier + adapter must NOT be rejected as unsupported, got: {e}"
            );
        }
    }

    #[test]
    fn applied_adapter_controls_distinguish_scale_and_order() {
        use mlx_gen::runtime::{AdapterKind, AdapterSpec};
        let first = AdapterSpec::new("/fixture/one".into(), 0.5, AdapterKind::Lora);
        let second = AdapterSpec::new("/fixture/two".into(), 1.0, AdapterKind::Lokr);
        let spec = LoadSpec::new(WeightsSource::Dir("/fixture/base".into()))
            .with_adapters(vec![first.clone(), second.clone()]);
        assert_eq!(
            applied_adapter_controls(&spec),
            vec![(0, AdapterKind::Lora, 0.5), (1, AdapterKind::Lokr, 1.0)]
        );
        let different_scale = LoadSpec::new(WeightsSource::Dir("/fixture/base".into()))
            .with_adapters(vec![
                AdapterSpec::new(first.path, 0.75, first.kind),
                second.clone(),
            ]);
        assert_ne!(
            applied_adapter_controls(&spec),
            applied_adapter_controls(&different_scale)
        );
        let reversed =
            LoadSpec::new(WeightsSource::Dir("/fixture/base".into())).with_adapters(vec![
                second,
                AdapterSpec::new("/fixture/one".into(), 0.5, AdapterKind::Lora),
            ]);
        assert_ne!(
            applied_adapter_controls(&spec),
            applied_adapter_controls(&reversed)
        );
    }

    // ── Sequential residency (epic 10834, sc-10840): weight-free proof the dispatch HONORS
    // `offload_policy`. `build_residency` points at a non-existent snapshot dir; the discriminator is
    // deferral:
    //   * `Sequential` captures the two per-phase loaders, touches NO weights → `Ok` + `is_sequential`.
    //   * `Resident` eager-loads the Qwen3 TE from the missing dir → `Err`.
    // A dispatch that ignored `offload_policy` (always `Resident`) would eager-load under a `Sequential`
    // request and fail the first assertion. The real-weights A/B is `#[ignore]`d; this runs by default.
    fn missing_snapshot_spec(policy: mlx_gen::OffloadPolicy) -> LoadSpec {
        LoadSpec::new(WeightsSource::Dir(
            "/nonexistent/anima-residency-test-snapshot".into(),
        ))
        .with_offload_policy(policy)
    }

    #[test]
    fn build_residency_sequential_defers_all_component_loads() {
        // All three variants share the one dispatch — assert on Base.
        let res = build_residency(
            &missing_snapshot_spec(mlx_gen::OffloadPolicy::Sequential),
            Variant::Base,
        )
        .expect("Sequential must defer loads and not touch the (missing) snapshot dir");
        assert!(
            res.is_sequential(),
            "Sequential policy must build a Sequential (deferred) residency"
        );
    }

    #[test]
    fn build_residency_resident_eager_loads_and_fails_on_missing_snapshot() {
        let err = build_residency(
            &missing_snapshot_spec(mlx_gen::OffloadPolicy::Resident),
            Variant::Base,
        )
        .err()
        .expect("Resident must eager-load and fail on a missing snapshot dir");
        let msg = err.to_string();
        // An eager-load failure (missing split_files / TE file), not a policy/precision rejection.
        assert!(
            !msg.contains("precision override"),
            "expected an eager-load failure, not the up-front precision guard: {msg}"
        );
    }

    /// SC-15449's calibration fault hook is honored at every one of Anima's three phase boundaries,
    /// and only when the harness authorization accompanies the phase.
    ///
    /// Weight-free: the hook is a pure request predicate, so the interesting cases (which phase
    /// fires, and what an *un*authorized request does) do not need the 4.18 GB checkpoint. The
    /// real-weight suite then proves the same hook fires inside a live staged render and that the
    /// generator recovers.
    #[test]
    fn the_calibration_fault_hook_fires_only_at_the_authorized_phase() {
        use mlx_gen::gen_core::{GenerationMemory, MemoryPhase};

        const PHASES: [MemoryPhase; 3] = [
            MemoryPhase::Conditioning,
            MemoryPhase::Denoise,
            MemoryPhase::Decode,
        ];

        // A request with no memory block at all is untouched at every boundary.
        let plain = req(1024, 1024);
        for phase in PHASES {
            assert!(calibration_fault(&plain, phase).is_ok());
        }

        for named in PHASES {
            let mut memory = GenerationMemory {
                stage_residency: true,
                ..Default::default()
            };
            memory.authorize_calibration_fault(named);
            let request = GenerationRequest {
                memory: Some(memory),
                ..req(1024, 1024)
            };
            // Exactly the named boundary fails, and it names itself so a harness can tell WHICH
            // boundary it stopped at rather than inferring it from timing.
            for phase in PHASES {
                let result = calibration_fault(&request, phase);
                if phase == named {
                    let error = result.expect_err("the named phase must fault").to_string();
                    assert!(
                        error.contains("calibration fault")
                            && error.contains(&format!("{phase:?}")),
                        "the fault must name its phase, got: {error}"
                    );
                } else {
                    assert!(
                        result.is_ok(),
                        "{phase:?} must not fault for a {named:?} fault"
                    );
                }
            }
            // The authorized pair still passes the shared request floor — an advertised knob a
            // provider honors must not be rejected before it reaches the provider.
            assert!(validate_request(&descriptor_base(), &request).is_ok());
        }

        // A phase WITHOUT authorization never reaches the seam: the shared floor rejects the
        // request outright, and the hook itself refuses to fire on the field alone.
        let unauthorized = GenerationRequest {
            memory: Some(GenerationMemory {
                calibration_error_phase: Some(MemoryPhase::Decode),
                ..Default::default()
            }),
            ..req(1024, 1024)
        };
        assert!(validate_request(&descriptor_base(), &unauthorized).is_err());
        for phase in PHASES {
            assert!(
                calibration_fault(&unauthorized, phase).is_ok(),
                "an unauthorized phase must not reach the failure seam"
            );
        }
        // ...and authorization without a phase is rejected by the floor as well.
        let dangling = GenerationRequest {
            memory: Some(GenerationMemory {
                calibration_fault_harness_authorized: true,
                ..Default::default()
            }),
            ..req(1024, 1024)
        };
        assert!(validate_request(&descriptor_base(), &dangling).is_err());
    }

    #[test]
    fn descriptors_advertise_sequential_offload() {
        // All three anima ids honor the shared Residency seam (the descriptor bit consumers read).
        for d in [
            descriptor_base(),
            descriptor_aesthetic(),
            descriptor_turbo(),
        ] {
            assert!(
                d.capabilities.supports_sequential_offload,
                "{} must advertise supports_sequential_offload",
                d.id
            );
        }
    }

    /// Every Anima variant guides its DiT text cross-attention with NAG once CFG is off (guidance
    /// 1.0, Turbo's default); CFG, PAG and an inactive setting never reach the NAG path. Mirrors
    /// `candle-gen-anima`.
    #[test]
    fn anima_variants_declare_nag_with_cfg_off() {
        let guided = |guidance: Option<f32>| GenerationRequest {
            guidance,
            features: mlx_gen::gen_core::FeatureParams {
                nag: Some(mlx_gen::gen_core::NagConfig {
                    negative_prompt: "blurry".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..req(1024, 1024)
        };
        for (variant, descriptor) in [
            (Variant::Base, descriptor_base()),
            (Variant::Aesthetic, descriptor_aesthetic()),
            (Variant::Turbo, descriptor_turbo()),
        ] {
            assert_eq!(
                descriptor.capabilities.nag,
                Some(anima_nag_capability(variant))
            );
            let on = guided(Some(1.0));
            validate_request(&descriptor, &on).unwrap();
            assert!(descriptor.capabilities.resolve_nag(&on).unwrap().is_some());
            assert!(validate_request(&descriptor, &guided(Some(4.5))).is_err());
            assert_eq!(
                descriptor.capabilities.resolve_nag(&guided(None)).is_ok(),
                variant == Variant::Turbo,
                "{}",
                descriptor.id
            );
            let mut pag = guided(Some(1.0));
            pag.features.pag = Some(mlx_gen::gen_core::PagConfig {
                scale: 1.5,
                ..Default::default()
            });
            assert!(descriptor.capabilities.resolve_nag(&pag).is_err());
            let mut off = guided(Some(1.0));
            off.features.nag.as_mut().unwrap().alpha = 0.0;
            assert!(descriptor.capabilities.resolve_nag(&off).unwrap().is_none());
        }
    }
}
