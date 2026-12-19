//! `Sana` — the [`mlx_gen::Generator`] implementation for SANA-1.6B 1024px, plus its
//! [`descriptor`]/[`load`] entry points and explicit registration under the id `"sana_1600m"`
//! (epic 8485, story sc-8489 **Phase B**).
//!
//! Phase A (sc-8486..8489 on mlx-gen) built the three native components and the composed
//! [`crate::pipeline::SanaPipeline`]; this module is the thin gen-core `Generator` adapter the
//! SceneWorks worker drives end-to-end through the explicit MLX platform catalog.
//!
//! ## Snapshot layout
//!
//! [`load`] assembles the pipeline from a `Sana_1600M_1024px_diffusers`-shaped snapshot directory
//! (the SceneWorks `SceneWorks/Sana_1600M_1024px_mlx` mirror ships this exact tree):
//!
//! ```text
//!   transformer/diffusion_pytorch_model.safetensors   → SanaTransformer   (the Linear-DiT trunk)
//!   vae/diffusion_pytorch_model.safetensors           → DcAeDecoder       (DC-AE f32c32 decoder)
//!   text_encoder/gemma-2-2b-it.safetensors            → SanaTextEncoder   (gemma-2-2b-it CHI TE)
//!   text_encoder/tokenizer.json                       ↗ (bundled gemma TE, from the un-gated
//!                                                        SceneWorks/gemma-2-2b-it mirror — epic 7840)
//! ```
//!
//! The gemma-2-2b-it caption encoder is bundled under `text_encoder/` exactly as LTX bundles its
//! gemma TE (the worker points the engine at the snapshot, no separate gemma download), so a single
//! [`WeightsSource::Dir`] is a complete, self-contained SANA load.
//!
//! ## Sampling recipe
//!
//! SANA-1.6B is a **true-CFG** flow-match model: default **20 steps / guidance 4.5** (diffusers
//! `SanaPipeline.__call__`), negative prompt supported, flow-match Euler over a static shift 3.0
//! schedule routed through the unified epic-7114 sampler. When `guidance <= 1.0` the uncond forward
//! is skipped (CFG off), matching diffusers' `do_classifier_free_guidance = guidance_scale > 1.0`.

use std::path::Path;

use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::weights::Weights;
use mlx_gen::{
    curated_sampler_names, curated_scheduler_names, default_seed, Conditioning, ConditioningKind,
    Error, GenerationOutput, GenerationRequest, Generator, Image, LoadSpec, Modality,
    ModelDescriptor, Precision, Progress, Quant, Residency, Result, WeightsSource,
};

use crate::config::{DcAeConfig, SanaTransformerConfig};
use crate::dc_ae::{DcAeDecoder, DcAeEncoder};
use crate::pipeline::{SanaConditioning, SanaGenerateRequest, SanaHeavy, DEFAULT_GUIDANCE};
use crate::text_encoder::SanaTextEncoder;
use crate::transformer::SanaTransformer;
use mlx_gen::StagedHeavy;

/// Registry id for SANA-1.6B 1024px (matches the SceneWorks worker's `payload.model`).
pub const MODEL_ID: &str = "sana_1600m";

/// Registry id for **SANA-Sprint** 1.6B 1024px (the CFG-free, SCM/TrigFlow few-step variant, sc-8490).
pub const SPRINT_MODEL_ID: &str = "sana_sprint_1600m";

/// SANA-1.6B's native generation resolution. The model is bucket-trained at 1024² and the only
/// real-weight e2e that exists validates 1024² ([`real_weight_1024_e2e`]), so 1024 is the validated
/// engine envelope — and the advertised [`Capabilities::max_size`] is bounded to it.
///
/// **Why not 2048 (F-032, sc-9095):** the DC-AE decoder ([`crate::dc_ae::DcAeDecoder::decode`]) runs
/// the full f32 decode monolithically — no tiling — so at 2048² the shallow 128-channel stage
/// materializes ~2.1 GB tensors with several live at once (GLUMBConv expands 8×), an uncatchable
/// OOM/SIGKILL class the workspace already budgeted for wan (sc-4998) and seedvr2 (sc-8135/8261). DC-AE
/// is a deep conv stack that *could* be spatially tiled, but no larger-than-1024 output is validated,
/// so we advertise only what we can honor rather than tiling toward an unvalidated envelope. Raising
/// this ceiling later means porting wan's budgeted spatial tiling, not just bumping the constant.
const RES_MIN: u32 = 256;
const RES_MAX: u32 = 1024;
/// DC-AE 32× spatial compression — requested dims must be a multiple of this so the latent edge
/// (`image / 32`) is integral. Exposed as the pinned-engine stride SceneWorks ties each advertised
/// SANA image bucket to (sc-12612), mirroring `wan::config::SIZE_MULTIPLE_14B`. `validate_request`
/// enforces exactly this value, so the const cannot drift from the check.
pub const RES_MULTIPLE: u32 = crate::pipeline::SPATIAL_SCALE;
/// Max images per request (the image-model standard, shared with the other MLX families).
const MAX_COUNT: u32 = 8;

/// Primary typed route declaration for SANA-1.6B 1024px (`REG-1`, `AP5`).
pub(crate) fn route_base() -> mlx_gen::gen_core::RouteRecord {
    let mut samplers = curated_sampler_names();
    samplers.push("default");
    let mut schedulers = curated_scheduler_names();
    schedulers.push("default");

    mlx_gen::gen_core::RouteRecord {
        route_id: MODEL_ID,
        family: "sana",
        backend: "mlx",
        modality: Modality::Image,
        mac_only: true,
        structure: mlx_gen::gen_core::RouteStructure {
            text_encoders: mlx_gen::gen_core::TextEncoderSurface {
                encoders: vec![mlx_gen::gen_core::TextEncoderDeclaration::new(
                    "gemma2_2b_it",
                    Some(300),
                )],
                ..Default::default()
            },
            conditioning: mlx_gen::gen_core::ConditioningSurface {
                // img2img (sc-10190): a single `Reference` image seeds the denoise from the
                // DC-AE-encoded init latent (`ui.img2img` in the catalog).
                kinds: vec![ConditioningKind::Reference],
                control_kinds: None,
                pass0_requirement:
                    mlx_gen::gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: true,
                modules: Vec::new(),
                ..Default::default()
            },
            sampling: mlx_gen::gen_core::SamplingSurface {
                samplers,
                schedulers,
                guidance_methods: Vec::new(),
                supports_guidance: true,
                supports_true_cfg: true,
                supports_cfg_interval: false,
                requires_sigma_shift: false,
                supports_h3_image_sampler: false,
            },
            denoiser: mlx_gen::gen_core::ModelBinding::family_model(
                mlx_gen::gen_core::FamilyModelSpec::new("sana_linear_dit")
                    .with_low_res_start()
                    .with_nag(sana_nag_capability()),
            ),
            latent_codec: mlx_gen::gen_core::LatentCodecDeclaration {
                codec_id: Some("dc_ae_f32c32"),
                output_latent_space: Some(&mlx_gen::gen_core::SANA_LATENT_SPACE),
                pixel_stride: Some(RES_MULTIPLE),
                token_width: Some(32),
                supports_diffusion_decoder: false,
                tiling_law: Some(&mlx_gen::codecs::DCAE_TILING_LAW),
                ..Default::default()
            },
            upsamplers: mlx_gen::gen_core::UpsamplerSurface::default(),
            adapters: mlx_gen::gen_core::AdapterSurface::unsupported(),
            residency: mlx_gen::gen_core::ResidencySurface {
                lifetime_graph: vec![
                    mlx_gen::gen_core::ResidencyPhaseNode::new(
                        mlx_gen::gen_core::ResidencyPhaseKind::PromptEncode,
                        ["gemma2_2b_it"],
                        true,
                    ),
                    mlx_gen::gen_core::ResidencyPhaseNode::new(
                        mlx_gen::gen_core::ResidencyPhaseKind::Denoise,
                        ["sana_linear_dit"],
                        true,
                    ),
                    mlx_gen::gen_core::ResidencyPhaseNode::new(
                        mlx_gen::gen_core::ResidencyPhaseKind::Decode,
                        ["dc_ae_f32c32"],
                        false,
                    ),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            weight_plan: mlx_gen::gen_core::WeightPlanDeclaration {
                source_kind: mlx_gen::gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[Quant::Q4, Quant::Q8],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::sana_weight_plan()),
                ..Default::default()
            },
            memory_contract: Some(crate::memory_strategy::sana_memory_contract_spec(
                "base", true,
            )),
            output: mlx_gen::gen_core::OutputSurface {
                preview: mlx_gen::gen_core::PreviewSupport::LatentProjection,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            ..Default::default()
        },
        limits: mlx_gen::gen_core::ProductLimits {
            min_size: RES_MIN,
            max_size: RES_MAX,
            size_floor: mlx_gen::gen_core::SizeFloor::RangeChecked,
            supported_steps: mlx_gen::gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: mlx_gen::gen_core::SeedAndBatchSemantics {
            seed_scheme: mlx_gen::gen_core::SeedScheme::BackendGlobalSeeded,
            max_count: MAX_COUNT,
            supports_prompt_batch: false,
        },
        defaults: mlx_gen::gen_core::RouteDefaults {
            steps: Some(crate::pipeline::DEFAULT_STEPS as u32),
            guidance: Some(DEFAULT_GUIDANCE),
            sampler: Some("default"),
            schedule: Some("default"),
            shift: Some(3.0),
            strength: None,
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings: mlx_gen::gen_core::RouteBindings::generator(descriptor, |spec| {
            load(spec).map_err(Into::into)
        })
        .with_footprint(component_footprint)
        .with_render_plan(compile_render_plan)
        .with_memory_registration(BASE_MEMORY_REGISTRATION)
        .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
        .with_memory_execution_registration(BASE_MEMORY_EXECUTION_REGISTRATION),
    }
}

/// Extra activation geometry of NAG on the SANA-1.6B Linear-DiT caption cross-attention: the
/// 2240-wide trunk with its 5600-wide Mix-FFN, the 300-token, 2304-wide Gemma caption, and one
/// token per 32 pixels. Mirrors `candle-gen-sana`.
pub const SANA_NAG_WORKSPACE: mlx_gen::gen_core::NagWorkspace = mlx_gen::gen_core::NagWorkspace {
    hidden_size: 2240,
    intermediate_size: 5600,
    text_embedding_width: 2304,
    max_text_tokens: 300,
    max_edit_text_tokens: 300,
    activation_element_bytes: 4,
    image_patch_edge: 32,
};

/// NAG on SANA base: classifier-free guidance (default 4.5, plain or `true_cfg`) must be off (1.0).
pub fn sana_nag_capability() -> mlx_gen::gen_core::NagCapability {
    mlx_gen::gen_core::NagCapability::new(DEFAULT_GUIDANCE, 1.0).with_workspace(SANA_NAG_WORKSPACE)
}

/// NAG on SANA-Sprint: its guidance is a distilled embedding, never a CFG branch, so NAG composes
/// with any guidance value.
pub fn sana_sprint_nag_capability() -> mlx_gen::gen_core::NagCapability {
    mlx_gen::gen_core::NagCapability::new(1.0, 1.0)
        .with_embedded_guidance()
        .with_workspace(SANA_NAG_WORKSPACE)
}

/// The NAG receipt of a finished SANA render over `steps` denoise steps.
fn nag_execution_report(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
    steps: usize,
) -> mlx_gen::gen_core::Result<Option<mlx_gen::gen_core::NagExecutionReport>> {
    Ok(descriptor
        .capabilities
        .resolve_nag(req)?
        .filter(|_| steps > 0)
        .map(|config| config.execution_report(steps as u32)))
}

/// The SCM steps a Sprint render executes: its few-step schedule, minus an img2img start.
fn sprint_executed_steps(req: &GenerationRequest) -> mlx_gen::gen_core::Result<usize> {
    let steps = req
        .steps
        .map_or(crate::pipeline::SPRINT_DEFAULT_STEPS, |steps| {
            steps as usize
        });
    let start = resolve_reference(req, SPRINT_MODEL_ID)?.map_or(0, |(_, strength)| {
        mlx_gen::img2img::init_time_step(steps, Some(strength))
    });
    Ok(steps.saturating_sub(start))
}

/// Primary typed route declaration for SANA-Sprint 1.6B 1024px (`REG-1`, `AP5`).
pub(crate) fn route_sprint() -> mlx_gen::gen_core::RouteRecord {
    let mut route = route_base();
    route.route_id = SPRINT_MODEL_ID;
    route.structure.memory_contract = Some(crate::memory_strategy::sana_memory_contract_spec(
        "sprint", false,
    ));
    route.structure.conditioning.supports_negative_prompt = false;
    route.structure.sampling = mlx_gen::gen_core::SamplingSurface {
        // The SCM/TrigFlow consistency loop is a dedicated few-step sampler, not a curated
        // epic-7114 `Solver`; only the engine-default sentinel is advertised.
        samplers: vec!["default"],
        schedulers: vec!["default"],
        guidance_methods: Vec::new(),
        supports_guidance: true,
        supports_true_cfg: false,
        supports_cfg_interval: false,
        requires_sigma_shift: false,
        supports_h3_image_sampler: false,
    };
    route.structure.denoiser = mlx_gen::gen_core::ModelBinding::family_model(
        mlx_gen::gen_core::FamilyModelSpec::new("sana_sprint_linear_dit")
            .with_nag(sana_sprint_nag_capability()),
    );
    route.defaults = mlx_gen::gen_core::RouteDefaults {
        steps: Some(crate::pipeline::SPRINT_DEFAULT_STEPS as u32),
        guidance: Some(crate::pipeline::SPRINT_DEFAULT_GUIDANCE),
        sampler: Some("default"),
        schedule: Some("default"),
        shift: None,
        strength: None,
        dimensions: Some((1024, 1024)),
        ..Default::default()
    };
    route.bindings = mlx_gen::gen_core::RouteBindings::generator(sprint_descriptor, |spec| {
        load_sprint(spec).map_err(Into::into)
    })
    .with_footprint(component_footprint)
    .with_activation_memory(crate::SPRINT_ACTIVATION_MEMORY_REGISTRATION.anchor)
    .with_memory_registration(SPRINT_MEMORY_REGISTRATION)
    .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
    .with_memory_execution_registration(SPRINT_MEMORY_EXECUTION_REGISTRATION);
    route
}

/// SANA-1.6B's identity + capabilities — constructible without loading weights (registry
/// introspection / capability advertisement).
pub fn descriptor() -> ModelDescriptor {
    route_base().compute_descriptor()
}

/// **SANA-Sprint** identity + capabilities (sc-8490), computed from `route_sprint`.
pub fn sprint_descriptor() -> ModelDescriptor {
    route_sprint().compute_descriptor()
}

/// A loaded SANA generator: the component-residency seam plus the cached descriptor and the variant
/// flag (`sprint`) the encode phase reads to gate the uncond forward / default guidance.
pub struct Sana {
    descriptor: ModelDescriptor,
    /// Component-residency strategy (epic 10834; the shared seam sc-11125), selected from
    /// [`LoadSpec::offload_policy`] at load. `Resident` (default) holds the Gemma-2 CHI text encoder +
    /// Linear-DiT trunk + DC-AE warm for the whole job and across jobs; `Sequential` holds only the
    /// per-phase loader closures and re-loads per generation in phase order (encode → **drop the Gemma
    /// encoder** → denoise/decode), bounding peak unified memory to `max(Gemma-TE, DiT+DC-AE)` instead
    /// of the sum — the Gemma encoder is comparable to (often ≥) the DiT, so the drop is a large win.
    /// The [`Residency`] seam owns the eval/drop/clear discipline, the stage-boundary cancel checks, and
    /// the error-safe cache flush once for all providers.
    residency: Residency<SanaTextEncoder, SanaHeavy>,
    /// `true` for SANA-Sprint (CFG-free SCM few-step) — read at encode time (before the heavy bundle is
    /// available under `Sequential`) to gate the uncond forward and resolve the default guidance.
    sprint: bool,
    loaded_spec: LoadSpec,
    memory_strategy: mlx_gen::gen_core::MemoryProviderContract,
}

/// Construct a SANA generator from a [`LoadSpec`]. `spec.weights` must be a [`WeightsSource::Dir`]
/// pointing at a `Sana_1600M_1024px_diffusers`-shaped snapshot (`transformer/ vae/ text_encoder/`), or
/// a pre-quantized Q4/Q8 tier of the same shape (packed-detected on load, sc-8489). A precision
/// override or LoRA/LoKr adapters are rejected rather than silently ignored (neither is wired yet).
pub fn load(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    load_from(spec, descriptor(), false)
}

/// Construct a **SANA-Sprint** generator (sc-8490) from a [`LoadSpec`]. Identical snapshot contract to
/// [`load`] (`transformer/ vae/ text_encoder/`), but the transformer is loaded with the Sprint config
/// (guidance embedder + rms-norm-across-heads) and driven by the CFG-free SCM few-step pipeline.
pub fn load_sprint(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    load_from(spec, sprint_descriptor(), true)
}

/// Header-only capture preflight for the mandatory resident warm pair. The shared residency
/// driver calls the heavy loader with `needs_encoder=true`, including for text-only work, so
/// Gemma, the trunk and BOTH DC-AE halves must coexist. Reject an already known nonfit before
/// observation tokenization or the first component's materialization. This uses the existing
/// live load-floor/reserve check; it is not a new physical-memory upper or a model-fit claim.
pub fn preflight_resident_load(spec: &LoadSpec, provider: &str) -> Result<()> {
    if spec.offload_policy != mlx_gen::OffloadPolicy::Resident {
        return Ok(());
    }
    let root = load_components(spec, provider)?;
    mlx_gen::ios_quantum::before_load(
        crate::quantum::labels::RESIDENT_LOAD,
        &[
            root.join("text_encoder"),
            root.join("transformer"),
            root.join("vae"),
        ],
    )
}

/// Catalog capture lookahead, after its real request/source key is bound. A resident render must
/// eventually execute its actual decoder plan. Hoist an already required upsample guard before
/// weights load, so a programme known to refuse later never first warms the resident pair and
/// denoises. The maximum does not add held weights twice, invent a new cap, or claim that these
/// conservative formula bytes are measured physical demand. Sequential capture is unchanged.
pub fn preflight_resident_request(
    spec: &LoadSpec,
    provider: &str,
    request: &GenerationRequest,
) -> Result<()> {
    if spec.offload_policy != mlx_gen::OffloadPolicy::Resident {
        return Ok(());
    }
    let descriptor = match provider {
        MODEL_ID => descriptor(),
        SPRINT_MODEL_ID => sprint_descriptor(),
        _ => return Err(Error::Unsupported("unknown SANA capture provider".into())),
    };
    validate_request(&descriptor, request)?;
    if let Some(memory) = &request.memory {
        crate::memory_strategy::validate_request_memory(provider, spec, memory)
            .map_err(|error| Error::Unsupported(error.to_string()))?;
    }
    let root = load_components(spec, provider)?;
    if !mlx_gen::ios_quantum::enabled() {
        return Ok(());
    }
    let load = mlx_gen::ios_quantum::load_floor_bytes(
        &[
            root.join("text_encoder"),
            root.join("transformer"),
            root.join("vae"),
        ],
        |_| true,
    )?;
    let tiling = crate::pipeline::resolved_decode_plan(request.memory, false)
        .map(|plan| (plan.edge, plan.overlap));
    let future = crate::quantum_pricing::planned_decode_upsample_guard(
        &DcAeConfig::sana_f32c32(),
        request.width,
        request.height,
        tiling,
    );
    // Keep the one existing pre-invocation Checked event/label. The future guard remains in the
    // decoder as well; this early check is not permission to skip its later fresh headroom check.
    mlx_gen::ios_quantum::before(crate::quantum::labels::RESIDENT_LOAD, load.max(future))
}

/// Shared load body for [`load`] / [`load_sprint`]: fail-fast on the unsupported precision / adapter
/// overrides (via [`load_components`]) up front for BOTH residencies, then build the [`Residency`]
/// seam. `Resident` (default) builds the Gemma text encoder + heavy bundle now and holds them warm;
/// `Sequential` keeps only the per-phase loader closures and re-loads per generate in phase order
/// (encode → drop the Gemma encoder → denoise/decode) to bound peak memory to `max(Gemma-TE, DiT+DC-AE)`.
fn load_from(
    spec: &LoadSpec,
    descriptor: ModelDescriptor,
    sprint: bool,
) -> Result<Box<dyn Generator>> {
    let id = descriptor.id;
    // Fail-fast on precision / adapter / single-file guards for BOTH residencies (Sequential defers the
    // component build, but these overrides are still wrong, so reject them here).
    load_components(spec, id)?;
    let residency = build_residency(spec, sprint, id)?;
    let memory_strategy = crate::memory_strategy::memory_strategy_contract(id, spec)?;
    Ok(Box::new(Sana {
        descriptor,
        residency,
        sprint,
        loaded_spec: spec.clone(),
        memory_strategy,
    }))
}

/// The policy→[`Residency`] dispatch both SANA ids share (sc-11126, F-180), routed through the single
/// [`Residency::from_policy`] seam so neither variant re-derives the `match offload_policy`. `Resident`
/// eager-loads the Gemma text encoder + heavy bundle now (byte-identical to the pre-seam composition —
/// the same per-phase loaders over independent weight files; SANA's Q4/Q8 tiers are packed-detected on
/// load, so there is no RNG or load-time re-quantization to diverge); `Sequential` captures the two
/// loader closures and loads nothing now, deferring each to [`Residency::run`]. SANA has no PiD overlay,
/// so the heavy loader's `use_pid` flag is ignored. The deferral is weight-free-testable: under
/// `Sequential` this touches no component weights, so a dispatch that ignored `offload_policy` would
/// eager-load and fail the "Sequential defers" unit test.
pub(crate) fn build_residency(
    spec: &LoadSpec,
    sprint: bool,
    id: &'static str,
) -> Result<Residency<SanaTextEncoder, SanaHeavy>> {
    let spec_text = spec.clone();
    let spec_heavy = spec.clone();
    // SC-15523: rung 4 rebuilds trunk blocks from the snapshot per window, so the trunk carries a
    // re-openable stream only for a load that can actually execute one. The same predicate decides
    // the contract's declaration, so "declared" and "constructed" cannot drift.
    let streamable = crate::memory_strategy::is_streamable(spec);
    Residency::request_scoped_from_policy(
        spec.offload_policy,
        move |stream_text| {
            let root = load_components(&spec_text, id)?;
            if stream_text {
                load_text_encoder_component_with_window(
                    root,
                    Some(crate::memory_strategy::TRANSFORMER_WINDOW_SIZE as usize),
                )
            } else {
                load_text_encoder_component(root)
            }
        },
        move |needs_encoder, _| {
            load_heavy(
                load_components(&spec_heavy, id)?,
                sprint,
                needs_encoder,
                streamable,
            )
        },
    )
}

/// Load the Gemma-2 CHI text encoder (`text_encoder/`) — the phase-A component dropped first under
/// `Sequential`. Bundles the gemma weights + `tokenizer.json` (the un-gated mirror, epic 7840).
pub(crate) fn load_text_encoder_component(root: &Path) -> Result<SanaTextEncoder> {
    load_text_encoder_component_with_window(root, None)
}

fn load_text_encoder_component_with_window(
    root: &Path,
    window: Option<usize>,
) -> Result<SanaTextEncoder> {
    mlx_gen::ios_quantum::before_load(
        crate::quantum::labels::TEXT_LOAD,
        &[root.join("text_encoder")],
    )?;
    SanaTextEncoder::from_snapshot_with_window(root.join("text_encoder"), window)
}

/// Load the heavy render-phase components — the Linear-DiT trunk (base or Sprint config) + the DC-AE
/// encoder/decoder — everything but the Gemma text encoder. Factored so the `Sequential` path loads
/// these AFTER the encoder is dropped (bounding peak to `max(Gemma-TE, DiT+DC-AE)`), and the `Resident`
/// path builds the same bundle up front. Components are independent of the text encoder (separate weight
/// files, packed-detected quant — no RNG), so both residencies are byte-identical. The trunk is loaded
/// first (mirroring the pre-seam `build_pipeline` order), then the DC-AE from the shared `vae/` source.
pub(crate) fn load_heavy(
    root: &Path,
    sprint: bool,
    needs_encoder: bool,
    streamable: bool,
) -> Result<SanaHeavy> {
    let cfg = if sprint {
        SanaTransformerConfig::sana_sprint_1600m()
    } else {
        SanaTransformerConfig::sana_1600m()
    };
    load_heavy_with_config(
        root,
        sprint,
        needs_encoder,
        streamable,
        DcAeConfig::sana_f32c32(),
        cfg,
    )
}

/// Production eager materialization and shared DC-AE ownership, at an explicit geometry. The
/// weights-free endpoint fixture changes only configs, never retention or loader semantics.
pub(crate) fn load_heavy_with_config(
    root: &Path,
    sprint: bool,
    needs_encoder: bool,
    streamable: bool,
    dcfg: DcAeConfig,
    trunk_cfg: SanaTransformerConfig,
) -> Result<SanaHeavy> {
    // Only the components this bundle constructs are priced: a text-to-image bundle (and the
    // Sequential img2img bundle, whose reference was encoded in its own phase) never builds the
    // DC-AE encoder, so its `encoder.*` tensors are never materialized.
    mlx_gen::ios_quantum::before_load_where(
        crate::quantum::labels::HEAVY_LOAD,
        &[root.join("transformer"), root.join("vae")],
        |name| needs_encoder || !name.starts_with("encoder."),
    )?;
    let transformer_dir = root.join("transformer");
    let trunk_w = Weights::from_dir(&transformer_dir)?;
    let vae_w = Weights::from_dir(root.join("vae"))?;
    // The `vae/` snapshot ships BOTH `encoder.*` and `decoder.*` — build both from the one source.
    let decoder = DcAeDecoder::from_weights(&vae_w, dcfg.clone())?;
    let encoder = needs_encoder
        .then(|| DcAeEncoder::from_weights(&vae_w, dcfg.clone()))
        .transpose()?;
    // Materialize at load (sc-24245): MLX runs a safetensors `Load` on its CPU stream; left lazy, the
    // first forward's Metal command buffers wait on the disk read — past the GPU watchdog on a cold
    // page cache (see `mlx_gen_qwen_image::loader::load_transformer_with`).
    vae_w.materialize_accessed()?;
    // The stream carries the SAME config the trunk was built with, so a windowed block cannot be
    // built under a different config than its resident twin — the silent "present but wrong" class
    // SANA-Sprint's `qk_norm` gate would otherwise expose (see `crate::residency`).
    let with_stream = |trunk: SanaTransformer, cfg: &SanaTransformerConfig| {
        if streamable {
            trunk.with_block_stream(crate::residency::SanaBlockStream::new(
                &transformer_dir,
                cfg.clone(),
            ))
        } else {
            trunk
        }
    };
    // The trunk is materialized in full even when the stream is armed: an armed load keeps its
    // resident `blocks`, and every forward runs them while rung 4 is `TRANSFORMER_WINDOW_WITHHELD`.
    let build_trunk = |cfg: &SanaTransformerConfig| -> Result<SanaTransformer> {
        let trunk = SanaTransformer::from_weights(&trunk_w, cfg.clone())?;
        trunk_w.materialize_accessed()?;
        Ok(trunk)
    };
    if sprint {
        let guidance_embeds_scale = trunk_cfg.guidance_embeds_scale;
        let trunk = with_stream(build_trunk(&trunk_cfg)?, &trunk_cfg);
        Ok(match encoder {
            Some(encoder) => {
                SanaHeavy::new_sprint(trunk, encoder, decoder, dcfg, guidance_embeds_scale)
            }
            None => {
                SanaHeavy::new_sprint_text_to_image(trunk, decoder, dcfg, guidance_embeds_scale)
            }
        })
    } else {
        let trunk = with_stream(build_trunk(&trunk_cfg)?, &trunk_cfg);
        Ok(match encoder {
            Some(encoder) => SanaHeavy::new(trunk, encoder, decoder, dcfg),
            None => SanaHeavy::new_text_to_image(trunk, decoder, dcfg),
        })
    }
}

/// Shared load preamble for [`load`] / [`load_sprint`] (F-090): reject the unsupported precision /
/// adapter overrides (neither is wired for SANA) — but ACCEPT a quant spec, since a pre-quantized tier
/// is packed-detected from disk (sc-8489) — then resolve the `LoadSpec` to the snapshot directory. The
/// `{id}` in each message comes from the descriptor, so the two paths' error text differs only by id).
pub(crate) fn load_components<'a>(spec: &'a LoadSpec, id: &str) -> Result<&'a Path> {
    if spec.precision != Precision::Bf16 {
        return Err(Error::Msg(format!(
            "{id}: only the default dense precision is wired (drop the precision override)"
        )));
    }
    // Quantization is NOT load-time here (the 2-bit Clark-Labs quant is still not ported). Instead a
    // pre-quantized Q4/Q8 tier is **packed-detected** from the on-disk `{base}.scales` by the shared
    // `mlx_gen::quant::lin` inside `SanaTransformer`/`Gemma2` `from_weights` (Group-B, sc-8489), so a
    // `spec.quantize` value is advisory: the resolved tier directory dictates the actual precision
    // (dense bf16 when no `.scales`). We therefore accept any `spec.quantize` and never quantize dense
    // weights at load — a request for a tier that is not on disk simply loads whichever tier is.
    if !spec.adapters.is_empty() {
        return Err(Error::Msg(format!(
            "{id}: LoRA/LoKr adapters are not supported"
        )));
    }
    match &spec.weights {
        WeightsSource::Dir(p) => Ok(p.as_path()),
        WeightsSource::File(_) => Err(Error::Msg(format!(
            "{id} expects a snapshot directory (transformer/ vae/ text_encoder/), not a \
             single .safetensors file"
        ))),
    }
}

/// Resolve the optional img2img reference from the request conditioning (sc-10190): at most one
/// `Conditioning::Reference` (multiple → error), returning its image and the effective strength
/// (per-reference → request → [`mlx_gen::img2img::DEFAULT_IMG2IMG_STRENGTH`]). An explicit zero
/// remains a deliberate no-op/txt2img selection. Mirrors the sibling img2img families (Z-Image).
pub(crate) fn resolve_reference<'a>(
    req: &'a GenerationRequest,
    id: &str,
) -> Result<Option<(&'a Image, f32)>> {
    let mut reference = None;
    for c in &req.conditioning {
        if let Conditioning::Reference { image, strength } = c {
            if reference.is_some() {
                return Err(Error::Msg(format!(
                    "{id}: multiple reference images are not supported (single img2img init only)"
                )));
            }
            reference = Some((
                image,
                mlx_gen::img2img::resolve_strength(*strength, req.strength),
            ));
        }
    }
    Ok(reference)
}

/// SANA's true-CFG scale is the effective base-path guidance knob.  `guidance` remains the
/// backwards-compatible spelling, but an explicit `true_cfg` wins just as it does on Candle.
fn resolve_base_guidance(req: &GenerationRequest) -> Option<f32> {
    req.true_cfg.or(req.guidance)
}

/// The base SANA adapter's complete request projection. Keeping the true-CFG precedence here makes
/// the text-conditioning decision and the denoise request consume the same public knobs.
fn base_sana_request<'a>(
    req: &'a GenerationRequest,
    seed: u64,
    init_image: Option<&'a Image>,
    strength: Option<f32>,
    guidance_scale: Option<f32>,
) -> SanaGenerateRequest<'a> {
    SanaGenerateRequest {
        prompt: &req.prompt,
        negative_prompt: req.negative_prompt.as_deref(),
        height: req.height,
        width: req.width,
        steps: req.steps.map(|steps| steps as usize),
        guidance_scale,
        seed: Some(seed),
        sampler: req.sampler.as_deref(),
        scheduler: req.scheduler.as_deref(),
        scheduler_shift: req.scheduler_shift,
        init_image,
        strength,
        phase0_size: None,
    }
}

/// Prepare seed-independent reference state once, then fan the same borrowed value out across the
/// request's seed sequence. Keeping preparation outside the loop is the work-count contract for both
/// resident MLX SANA routes (base and Sprint).
fn render_batch_with_prepared_reference<P, O>(
    base_seed: u64,
    count: u32,
    prepare: impl FnOnce() -> Result<Option<P>>,
    mut render: impl FnMut(u64, Option<&P>) -> Result<O>,
) -> Result<Vec<O>> {
    let prepared_reference = prepare()?;
    let mut outputs = Vec::with_capacity(count as usize);
    for offset in 0..count {
        mlx_gen::ios_quantum::diagnostic_metadata(
            "sana",
            "serial",
            &[
                ("schema", 1),
                ("serial", offset as u64),
                ("completed_batches", outputs.len() as u64),
                ("forward_rows", 1),
            ],
        );
        outputs.push(render(
            base_seed.wrapping_add(offset as u64),
            prepared_reference.as_ref(),
        )?);
        mlx_gen::ios_quantum::diagnostic_metadata(
            "sana",
            "serial_complete",
            &[
                ("schema", 1),
                ("serial", offset as u64),
                ("completed_batches", outputs.len() as u64),
            ],
        );
    }
    Ok(outputs)
}

/// Capability-driven request validation, factored out so it can be unit-tested without loaded
/// weights. Delegates the shared size/count/guidance/negative/conditioning checks to the descriptor
/// (`Capabilities::validate_request`) and adds SANA's `RES_MULTIPLE` (32×, DC-AE) divisor rule.
pub(crate) fn validate_request(desc: &ModelDescriptor, req: &GenerationRequest) -> Result<()> {
    let id = desc.id;
    if req.prompt.is_empty() {
        return Err(Error::Msg(format!("{id}: prompt must not be empty")));
    }
    desc.capabilities.validate_request(id, req)?;
    if req.strength.is_some()
        && !req
            .conditioning
            .iter()
            .any(|conditioning| matches!(conditioning, Conditioning::Reference { .. }))
    {
        return Err(Error::Unsupported(format!(
            "{id}: img2img strength requires Reference conditioning"
        )));
    }
    if req.steps == Some(0) {
        return Err(Error::Msg(format!("{id}: steps must be >= 1")));
    }
    if !req.width.is_multiple_of(RES_MULTIPLE) || !req.height.is_multiple_of(RES_MULTIPLE) {
        return Err(Error::Msg(format!(
            "{id}: {}x{} must be a multiple of {RES_MULTIPLE} (DC-AE 32× spatial compression)",
            req.width, req.height
        )));
    }
    if let Some(low_res) = &req.features.low_res_start {
        if id == SPRINT_MODEL_ID {
            return Err(Error::Unsupported(format!(
                "{id}: low_res_start is not supported on continuous-time consistency SCM Sprint"
            )));
        }
        let has_init = resolve_reference(req, id)?.is_some();
        let sampling = crate::sampling::resolve_base_actual_with_init(req, has_init)?;
        let executed_steps = sampling.sigmas().len().saturating_sub(1);
        low_res.resolve_for_descriptor(desc, req, executed_steps, RES_MULTIPLE)?;
    }
    Ok(())
}

/// Compile a weights-free [`mlx_gen::gen_core::RenderPlan`] for SANA-1.6B (`sana_1600m`).
pub fn compile_trajectory_for(
    desc: &ModelDescriptor,
    req: &GenerationRequest,
) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::RenderPlan> {
    if desc.id == SPRINT_MODEL_ID {
        return Err(mlx_gen::gen_core::Error::Unsupported(format!(
            "{}: RenderPlan compilation is not supported on continuous-time consistency SCM Sprint (ENG-5)",
            desc.id
        )));
    }
    validate_request(desc, req)?;
    let has_init = resolve_reference(req, desc.id)?.is_some();
    let sampling = crate::sampling::resolve_base_actual_with_init(req, has_init)?;
    let sigmas = sampling.sigmas().to_vec();
    let executed_steps = sigmas.len().saturating_sub(1);
    let guidance = resolve_base_guidance(req).unwrap_or(DEFAULT_GUIDANCE);
    let pass = mlx_gen::gen_core::render::PackedImagePass {
        pixel_stride: RES_MULTIPLE,
        token_width: 32,
        sampler: sampling.solver().name(),
        guidance,
        sigmas,
        executed_steps,
        capture_sigma: 0.0,
    };
    if req.conditioning.is_empty() {
        mlx_gen::gen_core::RenderPlan::base_image(desc, req, pass)
    } else {
        mlx_gen::gen_core::RenderPlan::packed_image_trajectory(desc, req, pass)
    }
}

/// Pre-load [`mlx_gen::gen_core::RenderPlanRegistration`] compiler for `sana_1600m`.
pub fn compile_render_plan(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> mlx_gen::gen_core::Result<Option<mlx_gen::gen_core::RenderPlan>> {
    load_components(spec, MODEL_ID)?;
    if spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.ip_adapter.is_some()
        || spec.pid.is_some()
        || spec.identity.is_some()
        || spec.text_encoder.is_some()
        || !spec.components.is_empty()
    {
        return Err(mlx_gen::gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: external overlays and custom component overrides are not supported"
        )));
    }
    compile_trajectory_for(&descriptor(), req).map(|plan| Some(plan.bind_load(spec)))
}

impl Generator for Sana {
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
        if self.sprint {
            return mlx_gen::image_execution::without_capture(|| {
                self.generate_impl(req, None, None, on_progress)
                    .map_err(Into::into)
            });
        }
        self.generate_with_report(req, on_progress)?
            .output
            .ok_or_else(|| mlx_gen::gen_core::Error::Msg("SANA render produced no images".into()))
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::GenerationReport> {
        if self.sprint {
            return mlx_gen::image_execution::without_capture(|| {
                self.sprint_report(req, None, on_progress)
            });
        }
        let plan = compile_trajectory_for(&self.descriptor, req)?;
        mlx_gen::image_execution::without_capture(|| {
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
        if self.sprint {
            return Err(mlx_gen::gen_core::Error::Unsupported(format!(
                "{}: planned execution is not supported on continuous-time consistency SCM Sprint (ENG-5)",
                self.descriptor.id
            )));
        }
        validate_request(&self.descriptor, req)?;
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&mlx_gen::gen_core::RenderLoadBinding::from_spec(
            &self.loaded_spec,
        ))?;
        let mut default_observer = if observer.is_none() {
            execution.map(|exec| exec.observer())
        } else {
            None
        };
        let active_observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn mlx_gen::gen_core::PhaseObserver),
        };
        let run =
            mlx_gen::gen_core::RenderRun::with_phase_observer(plan, &req.cancel, active_observer);
        let output = self
            .generate_impl(req, execution, Some(&run), on_progress)
            .map_err(mlx_gen::gen_core::Error::from)?;
        let mut report = mlx_gen::gen_core::GenerationReport::from_output(output);
        report.low_res_start = plan.low_res_start_execution_report("f32", 4, "base_dit")?;
        report.nag = nag_execution_report(&self.descriptor, req, plan.executed_steps())?;
        Ok(report)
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
        execution: Option<&mlx_gen::gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        if self.sprint {
            return mlx_gen::image_execution::complete_image_report_attempt(
                &self.descriptor,
                &req.cancel,
                || {
                    let mut progress =
                        |event| mlx_gen::image_execution::without_capture(|| on_progress(event));
                    self.sprint_report(req, execution, &mut progress)
                },
            );
        }
        let plan = compile_trajectory_for(&self.descriptor, req)?;
        self.generate_planned_with_execution(req, &plan, execution, observer, on_progress)
    }

    fn generate_planned_with_execution(
        &self,
        req: &GenerationRequest,
        plan: &mlx_gen::gen_core::RenderPlan,
        execution: Option<&mlx_gen::gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        if self.sprint {
            return Err(mlx_gen::gen_core::Error::Unsupported(format!(
                "{}: planned execution is not supported on continuous-time consistency SCM Sprint (ENG-5)",
                self.descriptor.id
            )));
        }
        validate_request(&self.descriptor, req)?;
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&mlx_gen::gen_core::RenderLoadBinding::from_spec(
            &self.loaded_spec,
        ))?;
        mlx_gen::image_execution::complete_planned_image_report_with_execution(
            self,
            req,
            plan,
            execution,
            observer,
            on_progress,
            || {},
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

impl Sana {
    /// One SANA-Sprint render with its NAG receipt. Sprint has no render plan, so the receipt
    /// counts the SCM steps the request executes. Both the direct report path and the memory
    /// execution path complete through this, so neither can drop the receipt.
    fn sprint_report(
        &self,
        req: &GenerationRequest,
        execution: Option<&mlx_gen::gen_core::PreparedMemoryExecution>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::GenerationReport> {
        let output = self
            .generate_impl(req, execution, None, on_progress)
            .map_err(mlx_gen::gen_core::Error::from)?;
        let mut report = mlx_gen::gen_core::GenerationReport::from_output(output);
        report.nag = nag_execution_report(&self.descriptor, req, sprint_executed_steps(req)?)?;
        Ok(report)
    }

    /// The rich-`Result` body behind [`Generator::generate`] — kept on the crate's own
    /// [`mlx_gen::Error`] so `?` lifts `mlx_rs` device exceptions transparently; the trait wrapper
    /// bridges the tail into [`gen_core::Error`]. The staged residency lifecycle (Gemma encode → **drop
    /// the Gemma encoder** under `Sequential` → load the trunk/DC-AE → denoise/decode per image → free
    /// the heavy bundle) is driven by [`ResidencyStageDriver`] (`SW-7014`): the prompt is
    /// encoded ONCE (seed-independent, so hoisting it above the per-image loop is byte-identical to the
    /// pre-seam per-image encode), then each image's seed is derived from the base seed so a `count > 1`
    /// batch is reproducible and distinct.
    fn generate_impl(
        &self,
        req: &GenerationRequest,
        execution: Option<&mlx_gen::gen_core::PreparedMemoryExecution>,
        run: Option<&mlx_gen::gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        // Only THIS original invocation carrier can inherit the joined program.
        // A direct ordinary generation launched by a callback (including legacy
        // None) must not inherit an unrelated thread-local native selector.
        let matching = req.memory.is_some()
            && mlx_gen::ios_quantum::native_retirement_request_matches(
                req as *const GenerationRequest as usize,
            )?
            && mlx_gen::ios_quantum::native_retirement_binding()
                .is_some_and(|binding| binding.provider == self.descriptor.id);
        let _ordinary =
            (!matching).then(mlx_gen::ios_quantum::OrdinaryNativeRetirementScope::enter);
        let _native_model = if matching {
            Some(mlx_gen::ios_quantum::enter_native_retirement_model()?)
        } else {
            None
        };
        validate_request(&self.descriptor, req)?;
        let mut progress = |event| {
            let _ordinary_callback = mlx_gen::ios_quantum::OrdinaryNativeRetirementScope::enter();
            on_progress(event);
        };
        let on_progress: &mut dyn FnMut(Progress) = &mut progress;
        mlx_gen::ios_quantum::diagnostic_metadata(
            self.descriptor.id,
            "request",
            &[
                ("schema", 1),
                ("serial_count", req.count as u64),
                ("sprint", u64::from(self.sprint)),
                (
                    "requested_steps",
                    req.steps.unwrap_or(if self.sprint {
                        crate::pipeline::SPRINT_DEFAULT_STEPS as u32
                    } else {
                        crate::pipeline::DEFAULT_STEPS as u32
                    }) as u64,
                ),
            ],
        );
        let _quantum_scope = mlx_gen::ios_quantum::Scope::try_new()?;
        // SC-15523: a request-scoped memory selection is refused HERE, on the production path, not
        // only at shared-contract admission — a caller that sets `req.memory` directly must not be
        // able to execute an unmeasured tile edge, score budget or block cadence.
        if let Some(memory) = &req.memory {
            crate::memory_strategy::validate_request_memory(
                self.descriptor.id,
                &self.loaded_spec,
                memory,
            )
            .map_err(|error| Error::Msg(error.to_string()))?;
        }

        // img2img (sc-10190): a single `Reference` conditioning, with a per-reference strength
        // overriding `req.strength`. Both render paths (base flow-match + Sprint SCM) seed the denoise
        // from the encoded init when an image + positive strength is present. Seed-independent; resolved
        // above the residency lifecycle.
        let reference = resolve_reference(req, self.descriptor.id)?;
        let (init_image, strength) = match reference {
            Some((image, strength)) => (Some(image), Some(strength)),
            None => (None, None),
        };

        let base_seed = run.map_or_else(
            || req.seed.unwrap_or_else(default_seed),
            |r| r.plan().base_seed(),
        );
        // Resolve guidance against the variant default ONCE so the encode's uncond decision and the
        // render's denoise agree (base 4.5 true-CFG, Sprint's embedded 4.5).
        let sprint_sampling = if self.sprint {
            Some(crate::sampling::resolve_sprint(req)?)
        } else {
            None
        };
        let guidance_scale = resolve_base_guidance(req);
        let guidance = match &sprint_sampling {
            Some(sampling) => sampling.guidance(),
            None => guidance_scale.unwrap_or(DEFAULT_GUIDANCE),
        };
        let lifetimes = crate::memory_strategy::component_lifetimes(self.descriptor.id)?;
        let text_window = crate::memory_strategy::text_encoder_window(req.memory);
        let driver = self.residency.stage_driver(
            execution,
            lifetimes,
            self.residency.is_sequential(),
            text_window.is_some(),
        )?;
        let stage_residency = driver.stage_residency();
        let tiling = crate::pipeline::resolve_decode_tiling(req.memory, stage_residency);
        // img2img's bounded DC-AE encode: iOS, or a request whose bounded-VAE rung asks for it.
        let encode_tile = crate::pipeline::resolved_encode_tile(req.memory);
        mlx_gen::image_execution::policy_debug("stage_residency", &stage_residency);
        mlx_gen::image_execution::policy_debug("decode_tiling", &tiling);
        mlx_gen::image_execution::policy_debug("encode_tile", &encode_tile);
        mlx_gen::image_execution::scalar("guidance", guidance);

        // ── Phase A: Gemma CHI conditioning. Seed-independent (no RNG) — encodes cond (+ uncond for
        // base SANA with CFG active; Sprint is CFG-free). Under `Sequential` the Gemma encoder is
        // LOADED, encodes, materializes, then is DROPPED + the cache cleared before anything else
        // loads. Under `Resident` it borrows the warm encoder (byte-identical to the pre-seam
        // `encode_with_mask`).
        // NAG: the negative prompt guides the caption cross-attention instead of an uncond forward.
        let nag = self.descriptor.capabilities.resolve_nag(req)?;
        let encode = |text_encoder: &SanaTextEncoder| {
            if let Some(window) = text_window {
                text_encoder.set_stream_window_size(window)?;
            }
            let encode_fn = || {
                crate::pipeline::encode_conditioning_with_nag(
                    text_encoder,
                    self.sprint,
                    &req.prompt,
                    req.negative_prompt.as_deref(),
                    guidance,
                    nag,
                    Some(&req.cancel),
                )
            };
            let encoded = match run {
                Some(run) => run.encode(encode_fn),
                None => encode_fn(),
            }?;
            if let Some(window) = text_window {
                let passes =
                    1 + usize::from(encoded.uncond.is_some()) + usize::from(encoded.nag.is_some());
                let observed = text_encoder.verify_streamed_layers(passes)?;
                mlx_gen::image_execution::policy_debug(
                    "text_encoder_streamed_layers",
                    &(window, observed),
                );
            }
            Ok(encoded)
        };
        // Materialize the CHI embedding + pad mask (and their uncond twins) while the encoder is
        // still alive (Sequential only) — MLX is lazy, so an un-evaluated output keeps the Gemma
        // encoder referenced through the graph and the drop would free nothing.
        let materialize_encoded = |cond: Option<&SanaConditioning>| -> Result<()> {
            let Some(cond) = cond else { return Ok(()) };
            let mut arrays = vec![&cond.cond, &cond.cond_mask];
            if let Some((u, um)) = &cond.uncond {
                arrays.push(u);
                arrays.push(um);
            }
            if let Some(nag) = &cond.nag {
                arrays.extend(nag.arrays());
            }
            MlxExecPolicy::new().materialize_all(arrays)?;
            Ok(())
        };
        // Phase B produces and materializes every latent while the DiT is alive. `encoded_reference`
        // is `Some` when the reference was already encoded in its own phase (the Sequential img2img
        // schedule below), else the heavy bundle prepares it once at request scope.
        let denoise = |heavy: &SanaHeavy,
                       cond: SanaConditioning,
                       encoded_reference: Option<Option<mlx_rs::Array>>,
                       on_progress: &mut dyn FnMut(Progress)|
         -> Result<Vec<mlx_rs::Array>> {
            // Rungs 3 and 4, resolved against the trunk that will actually run them.
            let plan = crate::pipeline::resolved_rung_plan(req.memory, heavy.transformer_blocks())?;
            mlx_gen::image_execution::policy_debug("transformer_plan", &plan);
            let mut prepare_req =
                base_sana_request(req, base_seed, init_image, strength, guidance_scale);
            prepare_req.phase0_size = run.map(|r| r.plan().phase_output_size(0));
            if let Some(run) = run {
                run.begin_rendering()?;
            }
            let latents = render_batch_with_prepared_reference(
                base_seed,
                req.count,
                || match encoded_reference {
                    Some(prepared) => Ok(prepared),
                    None => {
                        heavy.prepare_reference_with_tiling(&prepare_req, &req.cancel, encode_tile)
                    }
                },
                |seed, prepared_reference| {
                    if let Some(run) = run {
                        run.reset_image_denoise_phases();
                    }
                    let mut sana_req =
                        base_sana_request(req, seed, init_image, strength, guidance_scale);
                    sana_req.phase0_size = run.map(|r| r.plan().phase_output_size(0));
                    let latent = heavy.denoise_one_with_prepared_reference_and_run(
                        &cond,
                        &sana_req,
                        guidance,
                        prepared_reference,
                        &req.cancel,
                        on_progress,
                        &req.preview,
                        plan,
                        run,
                    )?;
                    if let Some(run) = run {
                        run.finish_image_denoise_phases()?;
                    }
                    Ok(latent)
                },
            )?;
            materialize_latent_batch(&latents)?;
            Ok(latents)
        };
        let decode = |view: crate::pipeline::SanaDecodeView<'_>,
                      latents: Vec<mlx_rs::Array>,
                      on_progress: &mut dyn FnMut(Progress)|
         -> Result<GenerationOutput> {
            on_progress(Progress::Decoding);
            let mut images = Vec::with_capacity(latents.len());
            for latent in &latents {
                let image = match run {
                    Some(run) => {
                        run.decode_phase(|| view.decode_one(latent, &req.cancel, tiling.as_ref()))?
                    }
                    None => view.decode_one(latent, &req.cancel, tiling.as_ref())?,
                };
                images.push(image);
            }
            if let Some(run) = run {
                run.finish_rendering();
            }
            Ok(GenerationOutput::Images(images))
        };

        if stage_residency && init_image.is_some() {
            // Sequential img2img: the reference DC-AE encode runs in its OWN phase with only the
            // VAE encoder resident — after the Gemma encoder is dropped and before the trunk loads —
            // so the encoder's deep attention stages never share memory with the DiT.
            let id = self.descriptor.id;
            let spec = &self.loaded_spec;
            let streamable = crate::memory_strategy::is_streamable(spec);
            let mut prepare_req =
                base_sana_request(req, base_seed, init_image, strength, guidance_scale);
            prepare_req.phase0_size = run.map(|r| r.plan().phase_output_size(0));
            return self.residency.run_exclusive_staged(&req.cancel, || {
                run_staged_img2img(
                    &req.cancel,
                    on_progress,
                    || {
                        load_text_encoder_component_with_window(
                            load_components(spec, id)?,
                            text_window,
                        )
                    },
                    encode,
                    |cond| materialize_encoded(Some(cond)),
                    || load_reference_encoder(load_components(spec, id)?),
                    |encoder| {
                        crate::pipeline::prepare_reference_latent(
                            Some(encoder),
                            &DcAeConfig::sana_f32c32(),
                            self.sprint,
                            &prepare_req,
                            &req.cancel,
                            encode_tile,
                        )
                    },
                    || load_heavy(load_components(spec, id)?, self.sprint, false, streamable),
                    |heavy, cond, reference, on_progress| {
                        denoise(heavy, cond, Some(reference), on_progress)
                    },
                    |heavy: SanaHeavy| heavy.shed_dit(),
                    |light, latents, on_progress| {
                        decode(SanaHeavy::light_view(light), latents, on_progress)
                    },
                )
            });
        }

        driver.run_three_phase_with_prepare(
            &req.cancel,
            // The generic flag is free on SANA and selects the optional DC-AE encoder for img2img.
            init_image.is_some(),
            on_progress,
            None::<fn() -> Result<()>>,
            |_| Ok(()),
            |text_encoder: &SanaTextEncoder, ()| encode(text_encoder),
            materialize_encoded,
            |heavy: &SanaHeavy, cond, on_progress: &mut dyn FnMut(Progress)| {
                denoise(heavy, cond, None, on_progress)
            },
            |latents: Option<&Vec<mlx_rs::Array>>| match latents {
                Some(latents) => materialize_latent_batch(latents),
                None => Ok(()),
            },
            decode,
        )
    }
}

/// The Sequential img2img phase schedule (one component family resident per phase, the cache
/// cleared after each drop):
///
/// 1. **text** — load the Gemma encoder, encode + materialize the conditioning, drop it;
/// 2. **reference encode** — load ONLY the DC-AE encoder, encode + materialize the reference
///    latent (its own guarded quanta), drop it;
/// 3. **denoise** — load the trunk + decoder, denoise from the prepared reference, materialize the
///    latents, shed the trunk;
/// 4. **decode** — decode with only the decoder resident.
///
/// Cancellation is observed at every phase boundary. Generic over the components so the order is
/// weight-free testable; the encode is deterministic, so the reorder changes no value
/// (`pipeline::quantum_tests::sequential_reference_reorder_is_byte_identical`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_staged_img2img<T, C, E, H, L, M, O>(
    cancel: &mlx_gen::CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    load_text: impl FnOnce() -> Result<T>,
    encode: impl FnOnce(&T) -> Result<C>,
    materialize_encoded: impl FnOnce(&C) -> Result<()>,
    load_encoder: impl FnOnce() -> Result<E>,
    encode_reference: impl FnOnce(&E) -> Result<Option<mlx_rs::Array>>,
    load_heavy: impl FnOnce() -> Result<H>,
    denoise: impl FnOnce(&H, C, Option<mlx_rs::Array>, &mut dyn FnMut(Progress)) -> Result<M>,
    shed: impl FnOnce(H) -> L,
    decode: impl FnOnce(&L, M, &mut dyn FnMut(Progress)) -> Result<O>,
) -> Result<O> {
    let boundary = || -> Result<()> {
        mlx_gen::residency::drain_allocator_cache();
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        Ok(())
    };
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    on_progress(Progress::Loading(mlx_gen::LoadPhase::TextEncoder));
    let encoded = {
        let text = load_text()?;
        let encoded = mlx_gen::gen_core::with_prompt_encoding(on_progress, || encode(&text))?;
        materialize_encoded(&encoded)?;
        encoded
    };
    boundary()?;
    on_progress(Progress::Loading(mlx_gen::LoadPhase::Renderer));
    let reference = {
        let encoder = load_encoder()?;
        let reference = encode_reference(&encoder)?;
        crate::pipeline::retire_staged_reference_encoder()?;
        reference
    };
    boundary()?;
    let (light, latents) = {
        let heavy = load_heavy()?;
        let latents = denoise(&heavy, encoded, reference, on_progress)?;
        (shed(heavy), latents)
    };
    boundary()?;
    decode(&light, latents, on_progress)
}

/// Load ONLY the DC-AE encoder (`encoder.*` of `vae/`) for the Sequential img2img reference phase,
/// pre-checked against its own header inventory (the decoder's tensors are not constructed).
pub(crate) fn load_reference_encoder(root: &Path) -> Result<DcAeEncoder> {
    let vae = root.join("vae");
    mlx_gen::ios_quantum::before_load_where(
        crate::quantum::labels::REFERENCE_ENCODER_LOAD,
        std::slice::from_ref(&vae),
        |name| name.starts_with("encoder."),
    )?;
    let vae_w = Weights::from_dir(vae)?;
    let encoder = DcAeEncoder::from_weights(&vae_w, DcAeConfig::sana_f32c32())?;
    // Materialize at load (sc-24245), exactly as the heavy bundle does for its VAE.
    vae_w.materialize_accessed()?;
    Ok(encoder)
}

/// Materialize a batch's denoised latents inside one guarded quantum (their pending graphs are at
/// most one sampler update each; already-materialized latents cost nothing).
pub(crate) fn materialize_latent_batch(latents: &[mlx_rs::Array]) -> Result<()> {
    let elements: u64 = latents.iter().map(|l| l.size() as u64).sum();
    let refs: Vec<&mlx_rs::Array> = latents.iter().collect();
    crate::pipeline::materialize_latents(
        crate::quantum::labels::LATENT_BATCH,
        &refs,
        crate::quantum::scm_step_bytes(elements),
    )
}

// The registration constants bridge the crate's rich `Result` into backend-neutral
// `gen_core::Result`.
pub(crate) fn component_footprint(
    spec: &mlx_gen::LoadSpec,
) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
    mlx_gen::PerComponentBytes::from_spec_subdirs(
        spec,
        &["text_encoder"],
        &["transformer"],
        &["vae"],
    )
}

pub const BASE_MEMORY_REGISTRATION: mlx_gen::gen_core::MemoryRegistration =
    mlx_gen::gen_core::MemoryRegistration {
        provider_id: MODEL_ID,
        contract: |spec| crate::memory_strategy::memory_strategy_contract(MODEL_ID, spec),
        safety_check: crate::memory_strategy::safety_check,
    };
pub const BASE_MEMORY_EXECUTION_REGISTRATION: mlx_gen::gen_core::MemoryExecutionRegistration =
    mlx_gen::gen_core::MemoryExecutionRegistration {
        provider_id: MODEL_ID,
        valid_fixtures: crate::memory_strategy::registered_valid_fixture,
        prepare_execution: |spec, contract, context| {
            crate::memory_strategy::registered_prepare_execution(MODEL_ID, spec, contract, context)
        },
    };
pub const SPRINT_MEMORY_REGISTRATION: mlx_gen::gen_core::MemoryRegistration =
    mlx_gen::gen_core::MemoryRegistration {
        provider_id: SPRINT_MODEL_ID,
        contract: |spec| crate::memory_strategy::memory_strategy_contract(SPRINT_MODEL_ID, spec),
        safety_check: crate::memory_strategy::safety_check,
    };
pub const SPRINT_MEMORY_EXECUTION_REGISTRATION: mlx_gen::gen_core::MemoryExecutionRegistration =
    mlx_gen::gen_core::MemoryExecutionRegistration {
        provider_id: SPRINT_MODEL_ID,
        valid_fixtures: crate::memory_strategy::registered_valid_fixture,
        prepare_execution: |spec, contract, context| {
            crate::memory_strategy::registered_prepare_execution(
                SPRINT_MODEL_ID,
                spec,
                contract,
                context,
            )
        },
    };
pub const BASE_RENDER_PLAN_REGISTRATION: mlx_gen::gen_core::RenderPlanRegistration =
    mlx_gen::gen_core::RenderPlanRegistration {
        provider_id: MODEL_ID,
        compile: compile_render_plan,
    };

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{DEFAULT_GUIDANCE, DEFAULT_STEPS};
    use mlx_gen::Quant;
    use std::cell::{Cell, RefCell};

    #[test]
    fn resident_capture_refuses_the_whole_warm_pair_before_any_tokenizer_or_model_read() {
        struct Restore(mlx_rs::Device);
        impl Drop for Restore {
            fn drop(&mut self) {
                mlx_rs::Device::set_default(&self.0);
            }
        }
        let _restore = Restore(mlx_rs::Device::try_default().unwrap());
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        use mlx_gen::ios_quantum::{
            take_refusal, with_cpu_diagnostic_headroom, PROCESS_RESERVE_BYTES,
        };
        use std::io::Write;
        for quant in [None, Some(Quant::Q4), Some(Quant::Q8)] {
            let root = tempfile::tempdir().unwrap();
            for (component, keys) in [
                ("text_encoder", vec!["model.embed_tokens.weight"]),
                ("transformer", vec!["weight"]),
                ("vae", vec!["encoder.weight", "decoder.weight"]),
            ] {
                let dir = root.path().join(component);
                std::fs::create_dir(&dir).unwrap();
                let mut offset = 0;
                let mut fields = Vec::new();
                for key in keys {
                    fields.push(format!(
                        r#""{key}":{{"dtype":"F32","shape":[2],"data_offsets":[{offset},{}]}}"#,
                        offset + 8
                    ));
                    offset += 8;
                }
                let header = format!("{{{}}}", fields.join(",")).into_bytes();
                let mut file = std::fs::File::create(dir.join("weights.safetensors")).unwrap();
                file.write_all(&(header.len() as u64).to_le_bytes())
                    .unwrap();
                file.write_all(&header).unwrap();
                file.set_len(8 + header.len() as u64 + offset).unwrap();
            }
            // No tokenizer or executable model config exists. Each component fits alone, while
            // their mandatory resident union does not. No Array/model constructor is involved.
            let mut spec = mlx_gen::LoadSpec::new(mlx_gen::WeightsSource::Dir(root.path().into()));
            spec.quantize = quant;
            spec.precision = mlx_gen::Precision::Bf16;
            assert_eq!(spec.offload_policy, mlx_gen::OffloadPolicy::Resident);
            for provider in [MODEL_ID, SPRINT_MODEL_ID] {
                let _ = take_refusal();
                let result = with_cpu_diagnostic_headroom(PROCESS_RESERVE_BYTES + 31, || {
                    preflight_resident_load(&spec, provider)
                });
                assert!(result.is_err());
                let refused = take_refusal()
                    .unwrap_or_else(|| panic!("expected typed pre-allocation refusal: {result:?}"));
                assert_eq!(refused.label, crate::quantum::labels::RESIDENT_LOAD);
                assert_eq!(refused.scratch_bytes, 32);
                with_cpu_diagnostic_headroom(PROCESS_RESERVE_BYTES + 32, || {
                    preflight_resident_load(&spec, provider)
                })
                .unwrap();
                let request = GenerationRequest {
                    prompt: "metadata-only lookahead".into(),
                    width: 1024,
                    height: 1024,
                    memory: Some(mlx_gen::gen_core::GenerationMemory {
                        tile_vae_decode: true,
                        decode_tile_edge: Some(192),
                        decode_overlap: Some(48),
                        ..Default::default()
                    }),
                    ..Default::default()
                };
                let planned = crate::quantum_pricing::planned_decode_upsample_guard(
                    &DcAeConfig::sana_f32c32(),
                    1024,
                    1024,
                    Some((192, 48)),
                );
                assert!(planned > 32);
                with_cpu_diagnostic_headroom(PROCESS_RESERVE_BYTES + planned, || {
                    preflight_resident_request(&spec, provider, &request)
                })
                .unwrap();
                assert!(
                    with_cpu_diagnostic_headroom(PROCESS_RESERVE_BYTES + planned - 1, || {
                        preflight_resident_request(&spec, provider, &request)
                    })
                    .is_err()
                );
                assert_eq!(take_refusal().unwrap().scratch_bytes, planned);
            }
        }
        let missing = mlx_gen::LoadSpec::new(mlx_gen::WeightsSource::Dir(
            "missing-sequential-source".into(),
        ))
        .with_offload_policy(mlx_gen::OffloadPolicy::Sequential);
        with_cpu_diagnostic_headroom(0, || preflight_resident_load(&missing, MODEL_ID)).unwrap();
        with_cpu_diagnostic_headroom(0, || {
            preflight_resident_request(
                &missing,
                MODEL_ID,
                &GenerationRequest {
                    width: 1024,
                    height: 1024,
                    ..Default::default()
                },
            )
        })
        .unwrap();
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

    fn check_registered_reference_path(source: &str) -> Result<()> {
        let generate = braced_item(source, "    fn generate_impl(");
        let prepare = "heavy.prepare_reference_with_tiling(&prepare_req, &req.cancel, encode_tile)";
        let prepared_tail = "heavy.denoise_one_with_prepared_reference_and_run(";
        if generate
            .matches("render_batch_with_prepared_reference(")
            .count()
            != 1
            || generate.matches(prepare).count() != 1
            || generate.matches(prepared_tail).count() != 1
            || generate.contains("heavy.denoise_one_with_preview(")
        {
            return Err(Error::Msg(
                "registered MLX SANA must prepare once and select only the prepared-reference tail"
                    .into(),
            ));
        }
        let prepare_at = generate.find(prepare).unwrap();
        let tail_at = generate.find(prepared_tail).unwrap();
        if prepare_at >= tail_at
            || generate[tail_at..].contains("heavy.prepare_reference(")
            || !generate[tail_at..].contains("prepared_reference,")
        {
            return Err(Error::Msg(
                "registered MLX SANA moved preparation into seed fanout or dropped its borrowed state"
                    .into(),
            ));
        }
        Ok(())
    }

    #[test]
    fn registered_generator_is_bound_to_the_prepared_reference_tail() {
        let shipped = include_str!("model.rs");
        check_registered_reference_path(shipped).unwrap();

        let reverted = shipped.replacen(
            "heavy.denoise_one_with_prepared_reference_and_run(",
            "heavy.denoise_one_with_preview(",
            1,
        );
        assert!(
            check_registered_reference_path(&reverted).is_err(),
            "reverting the real generator to per-seed preparation must fail"
        );

        let dropped = shipped.replacen(
            "heavy.prepare_reference_with_tiling(&prepare_req, &req.cancel, encode_tile)",
            "Ok(None)",
            1,
        );
        assert!(
            check_registered_reference_path(&dropped).is_err(),
            "dropping request-scope preparation must fail"
        );
    }

    /// The Sequential img2img schedule holds ONE component family per phase, in the order text →
    /// reference encode → trunk denoise → decode: each component is dropped (and the cache drained)
    /// before the next loads, the trunk is shed before decode, and a cancel at any phase boundary
    /// stops before the next load. The registered generator routes Sequential img2img through it.
    #[test]
    fn sequential_img2img_encodes_the_reference_alone_between_text_and_trunk() {
        // This driver test uses only byte state and drop witnesses, never learned tensors.
        #[cfg(target_os = "macos")]
        {
            const CHILD: &str = "SANA_STAGED_LIFECYCLE_CHILD";
            if std::env::var_os(CHILD).is_none() {
                let status = std::process::Command::new(std::env::current_exe().unwrap())
                    .args([
                        "--exact",
                        "model::tests::sequential_img2img_encodes_the_reference_alone_between_text_and_trunk",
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
        }
        struct Part(&'static str, std::rc::Rc<RefCell<Vec<String>>>);
        impl Drop for Part {
            fn drop(&mut self) {
                self.1.borrow_mut().push(format!("drop {}", self.0));
            }
        }
        let run = |cancel_after: Option<&'static str>| {
            let log = std::rc::Rc::new(RefCell::new(Vec::<String>::new()));
            let cancel = mlx_gen::CancelFlag::new();
            let event = |e: &str| {
                log.borrow_mut().push(e.to_string());
                if cancel_after == Some(e) {
                    cancel.cancel();
                }
            };
            let result = run_staged_img2img(
                &cancel,
                &mut |p| log.borrow_mut().push(format!("{p:?}")),
                || {
                    event("load text");
                    Ok(Part("text", log.clone()))
                },
                |_text| {
                    event("encode");
                    Ok(7u8)
                },
                |_cond| {
                    event("materialize");
                    Ok(())
                },
                || {
                    event("load encoder");
                    Ok(Part("encoder", log.clone()))
                },
                |_encoder| {
                    event("encode reference");
                    Ok(None)
                },
                || {
                    event("load heavy");
                    Ok(Part("heavy", log.clone()))
                },
                |_heavy, cond, _reference, _p| {
                    event("denoise");
                    Ok(cond)
                },
                |heavy| {
                    event("shed");
                    drop(heavy);
                    Part("light", log.clone())
                },
                |_light, mid, _p| {
                    event("decode");
                    Ok(mid)
                },
            );
            let log = log.borrow().clone();
            (result, log)
        };
        let (result, log) = run(None);
        assert_eq!(result.unwrap(), 7);
        assert_eq!(
            log,
            [
                "Loading(TextEncoder)",
                "load text",
                "Loading(EncodingPrompt)",
                "encode",
                "PromptEncodingComplete",
                "materialize",
                "drop text",
                "Loading(Renderer)",
                "load encoder",
                "encode reference",
                "drop encoder",
                "load heavy",
                "denoise",
                "shed",
                "drop heavy",
                "decode",
                "drop light",
            ]
        );
        for (cancel_after, next) in [
            ("materialize", "load encoder"),
            ("encode reference", "load heavy"),
            ("denoise", "decode"),
        ] {
            let (result, log) = run(Some(cancel_after));
            assert!(matches!(result, Err(Error::Canceled)), "{cancel_after}");
            assert!(!log.iter().any(|e| e == next), "{cancel_after}: {log:?}");
        }
        // The registered generator takes this schedule for Sequential img2img.
        let generate = braced_item(include_str!("model.rs"), "    fn generate_impl(");
        assert!(generate.contains("let stage_residency = driver.stage_residency();"));
        assert!(generate.contains("if stage_residency && init_image.is_some() {"));
        assert!(generate.contains("run_staged_img2img("));
        assert!(generate
            .contains("|| load_heavy(load_components(spec, id)?, self.sprint, false, streamable)"));
    }

    /// Each Sequential img2img load is priced over exactly the tensors it constructs: the reference
    /// phase over `vae/encoder.*` only, the encoder-free heavy bundle over the transformer and
    /// `vae/` WITHOUT `encoder.*`, and the historical encoder-carrying bundle over both.
    #[cfg(target_os = "macos")]
    #[test]
    fn staged_loads_price_only_the_tensors_they_construct() {
        const CHILD: &str = "SANA_STAGED_LOAD_PRICE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "model::tests::staged_loads_price_only_the_tensors_they_construct",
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
        let root = std::env::temp_dir().join(format!("sana-staged-price-{}", std::process::id()));
        let write = |dir: &str, tensors: &[(&str, usize)]| {
            let dir = root.join(dir);
            std::fs::create_dir_all(&dir).unwrap();
            let mut offset = 0;
            let entries: Vec<String> = tensors
                .iter()
                .map(|(name, bytes)| {
                    let e = format!(
                        r#""{name}":{{"dtype":"F32","shape":[{}],"data_offsets":[{offset},{}]}}"#,
                        bytes / 4,
                        offset + bytes
                    );
                    offset += bytes;
                    e
                })
                .collect();
            let header = format!("{{{}}}", entries.join(","));
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend(header.as_bytes());
            file.resize(file.len() + offset, 0);
            std::fs::write(dir.join("diffusion_pytorch_model.safetensors"), file).unwrap();
        };
        write("transformer", &[("t", 64)]);
        write("vae", &[("encoder.x", 32), ("decoder.y", 16)]);
        let seen = std::rc::Rc::new(RefCell::new(Vec::new()));
        let sink = seen.clone();
        mlx_gen::ios_quantum::with_cpu_diagnostic_headroom(1 << 30, || {
            mlx_gen::ios_quantum::with_cpu_diagnostic_observer(
                move |e| sink.borrow_mut().push(e.clone()),
                || {
                    // The synthetic files carry no real model: each load fails AFTER its check.
                    assert!(load_reference_encoder(&root).is_err());
                    assert!(load_heavy(&root, false, false, false).is_err());
                    assert!(load_heavy(&root, false, true, false).is_err());
                    Ok(())
                },
            )
        })
        .unwrap();
        let checks: Vec<(String, u64)> = seen
            .borrow()
            .iter()
            .filter_map(|e| match e {
                mlx_gen::ios_quantum::QuantumEvent::Checked { label, scratch } => {
                    Some((label.clone(), *scratch))
                }
                _ => None,
            })
            .collect();
        assert_eq!(
            checks,
            [
                // encoder.x (32): the proven load floor is the stored bytes
                ("SANA reference encoder load".to_string(), 32),
                // t (64) + decoder.y (16)
                ("SANA heavy load".to_string(), 80),
                // t + encoder.x + decoder.y
                ("SANA heavy load".to_string(), 112),
            ]
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    fn req(w: u32, h: u32) -> GenerationRequest {
        GenerationRequest {
            prompt: "a red panda on a mossy log in a misty forest".into(),
            width: w,
            height: h,
            ..Default::default()
        }
    }

    #[test]
    fn base_and_sprint_prepare_one_reference_before_count_fanout() {
        for route in ["base", "sprint"] {
            let request_preparations = Cell::new(0);
            let encoder_calls = Cell::new(0);
            let rendered = RefCell::new(Vec::new());
            let outputs = render_batch_with_prepared_reference(
                u64::MAX - 1,
                4,
                || {
                    request_preparations.set(request_preparations.get() + 1);
                    let call = encoder_calls.get() + 1;
                    encoder_calls.set(call);
                    Ok(Some(format!("{route}-{call}")))
                },
                |seed, prepared| {
                    rendered.borrow_mut().push((
                        seed,
                        Some(prepared.expect("reference must be shared").clone()),
                    ));
                    Ok(seed)
                },
            )
            .unwrap();

            render_batch_with_prepared_reference(
                9,
                2,
                || {
                    request_preparations.set(request_preparations.get() + 1);
                    Ok(None::<String>)
                },
                |seed, prepared| {
                    rendered.borrow_mut().push((seed, prepared.cloned()));
                    Ok(seed)
                },
            )
            .unwrap();

            render_batch_with_prepared_reference(
                20,
                2,
                || {
                    request_preparations.set(request_preparations.get() + 1);
                    let call = encoder_calls.get() + 1;
                    encoder_calls.set(call);
                    Ok(Some(format!("{route}-{call}")))
                },
                |seed, prepared| {
                    rendered.borrow_mut().push((
                        seed,
                        Some(prepared.expect("second request must prepare fresh").clone()),
                    ));
                    Ok(seed)
                },
            )
            .unwrap();

            assert_eq!(request_preparations.get(), 3, "{route} request preambles");
            assert_eq!(encoder_calls.get(), 2, "{route} reference encode count");
            assert_eq!(outputs, vec![u64::MAX - 1, u64::MAX, 0, 1]);
            assert_eq!(
                *rendered.borrow(),
                vec![
                    (u64::MAX - 1, Some(format!("{route}-1"))),
                    (u64::MAX, Some(format!("{route}-1"))),
                    (0, Some(format!("{route}-1"))),
                    (1, Some(format!("{route}-1"))),
                    (9, None),
                    (10, None),
                    (20, Some(format!("{route}-2"))),
                    (21, Some(format!("{route}-2"))),
                ],
                "{route} must share one latent, skip txt2img encode, and prepare fresh next request"
            );
        }
    }

    #[test]
    fn descriptor_is_sana_1600m() {
        let d = descriptor();
        assert_eq!(d.id, "sana_1600m");
        assert_eq!(d.family, "sana");
        assert_eq!(d.backend, "mlx");
        assert_eq!(d.modality, Modality::Image);
        assert!(d.capabilities.supports_true_cfg);
        assert!(d.capabilities.supports_guidance);
        assert!(d.capabilities.supports_negative_prompt);
        assert!(d.capabilities.supports_preview);
        // sc-10190: img2img reference conditioning is now advertised.
        assert_eq!(
            d.capabilities.conditioning,
            vec![ConditioningKind::Reference]
        );
        // sc-8489/#653: SANA ships packed Q4/Q8 tiers (packed-detected on load), so the descriptor
        // advertises them for first-class quant-tier routing — no longer an empty set.
        assert_eq!(d.capabilities.supported_quants, &[Quant::Q4, Quant::Q8]);
        assert!(d.capabilities.mac_only);
    }

    #[test]
    fn descriptor_defaults_match_diffusers() {
        // The worker reads steps/guidance defaults from the catalog (MODEL_TABLE), but the engine's
        // own diffusers-parity defaults are the source of truth they mirror.
        assert_eq!(DEFAULT_STEPS, 20);
        assert!((DEFAULT_GUIDANCE - 4.5).abs() < 1e-6);
    }

    #[test]
    fn validate_accepts_1024_square() {
        let d = descriptor();
        assert!(validate_request(&d, &req(1024, 1024)).is_ok());
    }

    fn ref_image() -> Image {
        Image {
            width: 32,
            height: 32,
            pixels: vec![128u8; 32 * 32 * 3],
        }
    }

    #[test]
    fn resolve_reference_extracts_single_img2img_init() {
        // sc-10190: a single Reference resolves to (image, strength); an img2img Reference is now an
        // ACCEPTED conditioning kind (advertised on the descriptor), so validate_request passes it.
        let mut r = req(1024, 1024);
        r.conditioning = vec![Conditioning::Reference {
            image: ref_image(),
            strength: Some(0.6),
        }];
        let (_, strength) = resolve_reference(&r, MODEL_ID)
            .unwrap()
            .expect("a reference");
        assert_eq!(strength, 0.6);
        assert!(validate_request(&descriptor(), &r).is_ok());
    }

    #[test]
    fn reference_strength_falls_back_to_request_strength() {
        // A per-reference `None` strength inherits `req.strength` (matches the sibling families).
        let mut r = req(1024, 1024);
        r.strength = Some(0.4);
        r.conditioning = vec![Conditioning::Reference {
            image: ref_image(),
            strength: None,
        }];
        let (_, strength) = resolve_reference(&r, MODEL_ID)
            .unwrap()
            .expect("a reference");
        assert_eq!(strength, 0.4);
    }

    #[test]
    fn img2img_strength_precedence_default_and_start_step_are_explicit() {
        let resolve = |per_reference, request| {
            let mut r = req(1024, 1024);
            r.strength = request;
            r.conditioning = vec![Conditioning::Reference {
                image: ref_image(),
                strength: per_reference,
            }];
            resolve_reference(&r, MODEL_ID).unwrap().unwrap().1
        };

        assert_eq!(resolve(Some(0.7), Some(0.3)), 0.7);
        assert_eq!(resolve(None, Some(0.3)), 0.3);
        assert_eq!(
            resolve(None, None),
            mlx_gen::img2img::DEFAULT_IMG2IMG_STRENGTH
        );
        assert_eq!(
            mlx_gen::img2img::init_time_step(20, Some(resolve(None, None))),
            10
        );
        assert_eq!(resolve(Some(0.0), Some(0.3)), 0.0);
        assert_eq!(
            mlx_gen::img2img::init_time_step(20, Some(resolve(Some(0.0), None))),
            0
        );
    }

    #[test]
    fn base_conditioning_fixture_matches_candle_semantics() {
        // This is the same discriminating base fixture as Candle's adapter test: true_cfg must win
        // over the legacy guidance spelling, and request strength must feed the sole Reference.
        let mut r = req(1024, 1024);
        r.negative_prompt = Some("uncond".into());
        r.guidance = Some(1.0);
        r.true_cfg = Some(4.5);
        r.strength = Some(0.6);
        r.conditioning = vec![Conditioning::Reference {
            image: ref_image(),
            strength: None,
        }];

        assert!(validate_request(&descriptor(), &r).is_ok());
        let (reference, strength) = resolve_reference(&r, MODEL_ID).unwrap().unwrap();
        let sana_req = base_sana_request(
            &r,
            7,
            Some(reference),
            Some(strength),
            resolve_base_guidance(&r),
        );
        assert_eq!(
            sana_req.prompt,
            "a red panda on a mossy log in a misty forest"
        );
        assert_eq!(sana_req.negative_prompt, Some("uncond"));
        assert_eq!(sana_req.guidance_scale, Some(4.5));
        assert!(sana_req.init_image.is_some());
        assert_eq!(sana_req.strength, Some(0.6));
    }

    #[test]
    fn refree_strength_is_a_typed_unsupported_knob() {
        let mut r = req(1024, 1024);
        r.strength = Some(0.6);
        let error = validate_request(&descriptor(), &r).unwrap_err();
        assert!(matches!(error, Error::Unsupported(_)));
        assert!(error.to_string().contains("requires Reference"));

        // Omitted reference and omitted strength remain the existing text-to-image request.
        r.strength = None;
        assert!(validate_request(&descriptor(), &r).is_ok());
    }

    #[test]
    fn resolve_reference_rejects_multiple_images() {
        let mut r = req(1024, 1024);
        r.conditioning = vec![
            Conditioning::Reference {
                image: ref_image(),
                strength: None,
            },
            Conditioning::Reference {
                image: ref_image(),
                strength: None,
            },
        ];
        assert!(resolve_reference(&r, MODEL_ID).is_err());
    }

    #[test]
    fn max_size_is_the_validated_1024_envelope() {
        // F-032 (sc-9095): the DC-AE decode is monolithic f32 (no tiling), so we advertise only the
        // validated 1024² envelope — not the old, un-decodable 2048² — on both the base and Sprint
        // descriptors. Advertising must match what we refuse.
        assert_eq!(descriptor().capabilities.max_size, 1024);
        assert_eq!(sprint_descriptor().capabilities.max_size, 1024);
    }

    #[test]
    fn validate_rejects_2048_over_the_dc_ae_envelope() {
        // A 2048² request (a legal multiple of 32) now falls outside the advertised max_size and is
        // refused up front with the shared size error — rather than proceeding into a monolithic f32
        // DC-AE decode that OOMs on a smaller Mac (F-032).
        let d = descriptor();
        let err = validate_request(&d, &req(2048, 2048))
            .expect_err("2048² is above the validated DC-AE envelope");
        assert!(
            err.to_string().contains("size"),
            "size-range refusal, got: {err}"
        );
    }

    #[test]
    fn validate_rejects_empty_prompt() {
        let d = descriptor();
        let mut r = req(1024, 1024);
        r.prompt.clear();
        assert!(validate_request(&d, &r).is_err());
    }

    #[test]
    fn validate_rejects_non_multiple_of_32() {
        let d = descriptor();
        // 1024 % 32 == 0, 1000 % 32 != 0.
        assert!(validate_request(&d, &req(1000, 1024)).is_err());

        // sc-12612: `RES_MULTIPLE` is the pinned stride SceneWorks ties every advertised SANA bucket
        // to. Pin the value and mutation-check that an in-range size which is a multiple of 16 but
        // not RES_MULTIPLE (32) is still rejected with the stride error, and an on-stride size passes.
        assert_eq!(RES_MULTIPLE, 32);
        let off_stride = validate_request(&d, &req(1008, 1024)) // 63×16 — a multiple of 16, not 32
            .expect_err("off-stride width must be refused")
            .to_string();
        assert!(
            off_stride.contains("multiple of 32"),
            "expected the stride error, got: {off_stride}"
        );
        assert!(validate_request(&d, &req(1024, 1024)).is_ok());
    }

    #[test]
    fn validate_rejects_zero_steps() {
        let d = descriptor();
        let mut r = req(1024, 1024);
        r.steps = Some(0);
        assert!(validate_request(&d, &r).is_err());
    }

    #[test]
    fn load_rejects_single_file_source() {
        let spec = LoadSpec::new(WeightsSource::File("/tmp/x.safetensors".into()));
        let e = load(&spec).err().expect("error").to_string();
        assert!(e.contains("snapshot directory"), "got: {e}");
    }

    #[test]
    fn load_accepts_prequantized_tier() {
        // Group-B (sc-8489): a Q4/Q8 tier is packed-detected from the on-disk `.scales`, so the
        // loader no longer rejects a quant spec — it proceeds past the quant check and fails only on
        // the missing snapshot directory, NOT with the old "quantization is not supported" message.
        let spec =
            LoadSpec::new(WeightsSource::Dir("/nonexistent-sana".into())).with_quant(Quant::Q8);
        let e = load(&spec).err().expect("error").to_string();
        assert!(
            !e.contains("quantization"),
            "quant tier must be accepted, got: {e}"
        );
    }

    #[test]
    fn registry_resolves_sana_descriptor() {
        // The registration constants must surface in the family catalog.
        let found = crate::provider_registry()
            .unwrap()
            .generators()
            .copied()
            .map(|reg| (reg.descriptor)())
            .any(|d| d.id == MODEL_ID);
        assert!(
            found,
            "sana_1600m must be registered in the gen-core registry"
        );
    }

    #[test]
    fn registry_resolves_sana_sprint_descriptor() {
        // The Sprint variant (sc-8490) must register alongside the base under its own id.
        let found = crate::provider_registry()
            .unwrap()
            .generators()
            .copied()
            .map(|reg| (reg.descriptor)())
            .any(|d| d.id == SPRINT_MODEL_ID);
        assert!(
            found,
            "sana_sprint_1600m must be registered in the gen-core registry"
        );
    }

    #[test]
    fn sprint_descriptor_is_cfg_free_few_step() {
        let d = sprint_descriptor();
        assert_eq!(d.id, "sana_sprint_1600m");
        assert_eq!(d.family, "sana");
        assert_eq!(d.backend, "mlx");
        assert_eq!(d.modality, Modality::Image);
        // CFG-free distilled: embedded guidance scalar, NO true CFG / negative prompt / combine ops.
        assert!(!d.capabilities.supports_true_cfg);
        assert!(!d.capabilities.supports_negative_prompt);
        assert!(d.capabilities.supports_guidance);
        assert!(d.capabilities.supports_preview);
        assert!(d.capabilities.supported_guidance_methods.is_empty());
        // sc-10190: Sprint also advertises img2img reference conditioning.
        assert_eq!(
            d.capabilities.conditioning,
            vec![ConditioningKind::Reference]
        );
        // Sprint advertises the same packed Q4/Q8 tiers as base SANA (sc-8489).
        assert_eq!(d.capabilities.supported_quants, &[Quant::Q4, Quant::Q8]);
        assert!(d.capabilities.mac_only);
    }

    #[test]
    fn sprint_load_accepts_prequantized_tier() {
        // Sprint mirrors the base load path (sc-8489): a quant spec is packed-detected, not rejected.
        let spec =
            LoadSpec::new(WeightsSource::Dir("/nonexistent-sana".into())).with_quant(Quant::Q8);
        let e = load_sprint(&spec).err().expect("error").to_string();
        assert!(
            !e.contains("quantization"),
            "quant tier must be accepted, got: {e}"
        );
    }

    // ── F-180 (sc-11126): weight-free, default-run proof that SANA's dispatch HONORS `offload_policy`.
    // `build_residency` points at a non-existent snapshot *directory* (so the up-front single-file /
    // precision / adapter guard in `load_components` passes) and the discriminator is deferral:
    //   * `Sequential` captures the two per-phase loaders, touches NO weights → `Ok` + `is_sequential`.
    //   * `Resident` eager-loads the Gemma text encoder from the missing dir → `Err`.
    // A dispatch that ignored `offload_policy` (always `Resident`) would eager-load under a `Sequential`
    // request and fail the first assertion. The `sequential_residency_real_weights.rs` A/B is
    // `#[ignore]`d (needs a snapshot); this runs by default. Both `sprint` variants share the one
    // dispatch — asserted on the base here.
    fn missing_snapshot_spec(policy: mlx_gen::OffloadPolicy) -> LoadSpec {
        LoadSpec::new(WeightsSource::Dir(
            "/nonexistent/sana-residency-test-snapshot".into(),
        ))
        .with_offload_policy(policy)
    }

    #[test]
    fn build_residency_sequential_defers_all_component_loads() {
        let res = build_residency(
            &missing_snapshot_spec(mlx_gen::OffloadPolicy::Sequential),
            false,
            MODEL_ID,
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
            false,
            MODEL_ID,
        )
        .err()
        .expect("Resident must eager-load and fail on a missing snapshot dir");
        let msg = err.to_string();
        assert!(
            !msg.contains("single .safetensors file") && !msg.contains("precision override"),
            "expected an eager-load failure, not the up-front guard: {msg}"
        );
    }

    #[test]
    fn descriptor_advertises_sequential_offload() {
        // Both SANA ids honor the shared Residency seam (the descriptor bit consumers read).
        assert!(descriptor().capabilities.supports_sequential_offload);
        assert!(sprint_descriptor().capabilities.supports_sequential_offload);
    }

    #[test]
    fn tier0_render_plan_and_low_res_start_conformance() {
        use mlx_gen::gen_core::{FeatureInapplicabilityCode, LowResStartSpec};

        let registry = crate::provider_registry().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/sana".into()));

        // T2I with low_res_start on sana_1600m compiles a two-phase RenderPlan
        let mut t2i = req(1024, 1024);
        t2i.steps = Some(10);
        t2i.features.low_res_start = Some(LowResStartSpec::new(4, Some(0.5)));
        let plan = registry
            .compile_render_plan(MODEL_ID, &spec, &t2i)
            .unwrap()
            .expect("sana_1600m compiles a RenderPlan");
        assert_eq!(plan.denoise_spans(), vec![0..4, 4..10]);
        assert_eq!(plan.phase_output_size(0), (512, 512));
        assert_eq!(plan.phase_output_size(1), (1024, 1024));
        let lrs = plan.low_res_start().expect("low_res_start plan resolved");
        assert_eq!(lrs.k, 4);
        assert_eq!(lrs.executed_steps, 10);
        assert_eq!(lrs.low_width, 512);
        assert_eq!(lrs.low_height, 512);
        assert_eq!(lrs.full_width, 1024);
        assert_eq!(lrs.full_height, 1024);

        // Plain img2img with low_res_start on sana_1600m truncates schedule and compiles two phases
        let mut i2i = t2i.clone();
        i2i.conditioning = vec![Conditioning::Reference {
            image: ref_image(),
            strength: Some(0.6),
        }];
        // 10 steps @ strength 0.6 -> start_step = 6 -> 4 executed steps (5 sigmas); warmup 2 steps
        i2i.features.low_res_start = Some(LowResStartSpec::new(2, Some(0.5)));
        let i2i_plan = registry
            .compile_render_plan(MODEL_ID, &spec, &i2i)
            .unwrap()
            .expect("sana_1600m img2img compiles a RenderPlan");
        assert_eq!(i2i_plan.denoise_spans(), vec![0..2, 2..4]);
        assert_eq!(i2i_plan.phase_output_size(0), (512, 512));
        assert_eq!(i2i_plan.phase_output_size(1), (1024, 1024));

        // Feature applicability: sana_1600m supports low_res_start; sana_sprint_1600m (ENG-5) refuses
        let base_app = registry
            .route_feature_applicability(MODEL_ID)
            .expect("base route applicability");
        assert!(base_app["low_res_start"].applicable);

        let sprint_app = registry
            .route_feature_applicability(SPRINT_MODEL_ID)
            .expect("sprint route applicability");
        assert!(!sprint_app["low_res_start"].applicable);
        assert!(sprint_app["low_res_start"]
            .reasons
            .iter()
            .any(|r| r.code == FeatureInapplicabilityCode::MissingRenderPlan));
        assert!(validate_request(&sprint_descriptor(), &t2i).is_err());
    }

    /// Both SANA routes declare NAG on their caption cross-attention: base needs CFG off (1.0),
    /// Sprint's embedded guidance never conflicts. An inactive setting is the ordinary path, PAG
    /// refuses it, and the receipt counts the executed steps. Mirrors `candle-gen-sana`.
    #[test]
    fn sana_routes_declare_nag_and_report_it_only_when_active() {
        let guided = |guidance: Option<f32>| {
            let mut r = req(256, 256);
            r.prompt = "a lighthouse".into();
            r.guidance = guidance;
            r.features.nag = Some(mlx_gen::gen_core::NagConfig {
                negative_prompt: "blurry".into(),
                ..Default::default()
            });
            r
        };
        let base = descriptor();
        assert_eq!(base.capabilities.nag, Some(sana_nag_capability()));
        let on = guided(Some(1.0));
        validate_request(&base, &on).unwrap();
        assert!(base.capabilities.resolve_nag(&on).unwrap().is_some());
        assert_eq!(
            nag_execution_report(&base, &on, 20)
                .unwrap()
                .unwrap()
                .active_steps,
            20
        );
        assert!(validate_request(&base, &guided(None)).is_err());
        let mut true_cfg = guided(Some(1.0));
        true_cfg.true_cfg = Some(4.5);
        assert!(validate_request(&base, &true_cfg).is_err());
        let mut pag = guided(Some(1.0));
        pag.features.pag = Some(mlx_gen::gen_core::PagConfig {
            scale: 1.5,
            ..Default::default()
        });
        assert!(base.capabilities.resolve_nag(&pag).is_err());
        let mut off = guided(Some(1.0));
        off.features.nag.as_mut().unwrap().phi = 0.0;
        assert!(nag_execution_report(&base, &off, 20).unwrap().is_none());

        let sprint = sprint_descriptor();
        assert_eq!(sprint.capabilities.nag, Some(sana_sprint_nag_capability()));
        for guidance in [None, Some(4.5), Some(1.0)] {
            let request = guided(guidance);
            assert!(sprint.capabilities.resolve_nag(&request).unwrap().is_some());
        }
        let request = guided(None);
        assert_eq!(
            sprint_executed_steps(&request).unwrap(),
            crate::pipeline::SPRINT_DEFAULT_STEPS
        );
    }

    fn check_sprint_paths_carry_the_nag_receipt(source: &str) -> Result<()> {
        let body = braced_item(source, "    fn sprint_report(");
        if !body.contains("report.nag = nag_execution_report(&self.descriptor, req, sprint_executed_steps(req)?)?;") {
            return Err(Error::Msg("the Sprint report no longer attaches its NAG receipt".into()));
        }
        for marker in [
            "    fn generate_with_report(",
            "    fn generate_with_memory_execution(",
        ] {
            let path = braced_item(source, marker);
            if !path.contains("self.sprint_report(req,")
                || path.contains("complete_image_attempt(")
                || path.contains("from_output(")
            {
                return Err(Error::Msg(format!(
                    "{marker} completes a Sprint render without the receipt-carrying report"
                )));
            }
        }
        if !braced_item(source, "    fn generate_with_memory_execution(")
            .contains("complete_image_report_attempt(")
        {
            return Err(Error::Msg(
                "the Sprint execution path must keep the provider report".into(),
            ));
        }
        Ok(())
    }

    /// The worker completes a Sprint render through `generate_with_memory_execution`, not
    /// `generate_with_report`; both must keep the NAG receipt `sprint_report` builds. An
    /// output-only completion (`complete_image_attempt`) rebuilds a bare report and drops it.
    #[test]
    fn sprint_report_paths_keep_the_nag_receipt() {
        let shipped = include_str!("model.rs");
        check_sprint_paths_carry_the_nag_receipt(shipped).unwrap();
        let reverted = shipped.replacen(
            "image_execution::complete_image_report_attempt(",
            "image_execution::complete_image_attempt(",
            1,
        );
        assert_ne!(reverted, shipped);
        assert!(check_sprint_paths_carry_the_nag_receipt(&reverted).is_err());
    }
}
