//! `QwenImage` — the Qwen-Image T2I implementation of [`mlx_gen::Generator`], plus its
//! [`descriptor`]/[`load`] entry points and explicit registration constant.
//!
//! [`load`] assembles the model from a `Qwen/Qwen-Image` snapshot directory (see [`crate::loader`])
//! — tokenizer, Qwen2.5-VL text encoder, 60-layer MMDiT, causal-Conv3d VAE — and
//! [`QwenImage::generate`] runs the prompt→image pipeline: tokenize (+ system template) → encode
//! (drop the 34 template tokens) → seeded packed noise → flow-match Euler denoise with classifier-
//! free guidance (two forwards/step) → unpack → VAE decode → RGB8. The component math is parity-
//! proven against the frozen Python fork (slices 1–3); the e2e bf16 path is gated by
//! `tests/e2e_real_weights.rs`.

use mlx_gen::exec_policy::MlxExecPolicy;
use mlx_gen::gen_core::exec_policy::ExecPolicy as _;
use mlx_gen::img2img::resolve_reference;
use mlx_gen::tokenizer::TextTokenizer;
use mlx_gen::{
    gen_core, Capabilities, ConditioningKind, Error, GenerationOutput, GenerationRequest,
    Generator, LatentDecoder, LoadSpec, Modality, ModelDescriptor, OffloadPolicy, Precision,
    Progress, Quant, Residency, Result, WeightsSource, VAE_COMPONENT,
};
use mlx_gen_pid::{flow_capture_for_request, resolve_pid_decoder_at_sigma, PidEngine};
use mlx_gen_wan::OwnedWanSingleFrameDecoder;
use std::path::Path;

use crate::loader;
use crate::pipeline::{
    add_noise_by_interpolation, create_noise, encode_init_latents, encode_prompt, init_time_step,
    nonblank_or_fallback, qwen_samplers, qwen_schedulers, resolve_run_params, LIGHTNING_SAMPLER,
    PID_BACKBONE,
};
use crate::text_encoder::QwenTextEncoder;
use crate::transformer::QwenTransformer;
use crate::vae::QwenVae;

/// Registry id for Qwen-Image (matches the SceneWorks worker's `payload.model`).
pub const MODEL_ID: &str = "qwen_image";

/// Both image dims must be multiples of **16** per side: the Qwen-Image VAE downsamples /8 and the
/// DiT patchifies that 2×2. Exposed as the pinned-engine stride SceneWorks ties each advertised
/// Qwen-Image image bucket to (sc-12612), shared by the base T2I, Edit-2511, and control lanes.
/// `validate_request` enforces exactly this value, so the const cannot drift from the check.
pub const SIZE_MULTIPLE: u32 = 16;

/// Shared PAG capability advertised by Qwen-Image 1.0 / Edit 2511 / Control (60 blocks,
/// default block `[30]`).
pub fn pag_capability() -> gen_core::PagCapability {
    gen_core::PagCapability {
        num_blocks: 60,
        block_domain: std::borrow::Cow::Borrowed("blocks"),
        default_layers: vec![30],
        default_start: 0.0,
        default_stop: 1.0,
        recommended_scale: 1.5,
        max_scale: gen_core::DEFAULT_PAG_MAX_SCALE,
    }
}

/// Extra activation geometry of one NAG denoise: the 3072-wide MMDiT (24 × 128 heads, 4× GELU
/// MLP) over 3584-wide Qwen2.5-VL caption rows, activations in f32. A text caption keeps at most
/// 1024 rows after the template drop; an edit caption adds the reference's vision tokens.
pub const QWEN_IMAGE_NAG_WORKSPACE: gen_core::NagWorkspace = gen_core::NagWorkspace {
    hidden_size: 3072,
    intermediate_size: 12288,
    text_embedding_width: 3584,
    max_text_tokens: 1024,
    max_edit_text_tokens: 2048,
    activation_element_bytes: 4,
    image_patch_edge: 16,
};

/// NAG on the text-to-image and edit routes: the request's guidance is true CFG and must be off
/// (`1.0`); `default_guidance` is the route's default CFG scale.
pub fn nag_capability(default_guidance: f32) -> gen_core::NagCapability {
    gen_core::NagCapability::new(default_guidance, 1.0).with_workspace(QWEN_IMAGE_NAG_WORKSPACE)
}

fn nag_selected_default(req: &GenerationRequest) -> Option<f32> {
    Some(crate::pipeline::default_guidance(req))
}

/// The request's CFG default under its selected sampler, from the resolution the sampler uses: the
/// `lightning` sampler defaults to CFG off, so NAG on it needs no `guidance`. Declared beside
/// [`nag_capability`] on the text-to-image and edit routes, which share the sampler menu.
pub const NAG_SELECTED_DEFAULT: gen_core::nag::NagSelectedDefault =
    gen_core::nag::NagSelectedDefault::new(nag_selected_default);

/// Primary typed route declaration for Qwen-Image T2I (`REG-1`, `AP5`).
pub(crate) fn route_qwen_image() -> gen_core::RouteRecord {
    gen_core::RouteRecord {
        route_id: MODEL_ID,
        family: "qwen-image",
        backend: "mlx",
        modality: Modality::Image,
        mac_only: true,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new(
                    "qwen2_5_vl_text",
                    Some(1058),
                )],
                encoder_contract: Some(crate::ENCODER_CONTRACT),
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                // img2img: a single init `Reference` image (+ `image_strength`) seeds the latents
                // via the noise blend (sc-2530). Reference conditioning for editing is `qwen_image_edit`.
                kinds: vec![ConditioningKind::Reference],
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                // True CFG with a negative prompt + guidance (not distilled).
                supports_negative_prompt: true,
                modules: Vec::new(),
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: qwen_samplers(),
                schedulers: qwen_schedulers(),
                guidance_methods: Vec::new(),
                supports_guidance: true,
                supports_true_cfg: true,
                supports_cfg_interval: false,
                requires_sigma_shift: true,
                supports_h3_image_sampler: false,
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("qwen_image_mmdit")
                    .with_low_res_start()
                    .with_pag(pag_capability())
                    .with_nag(nag_capability(crate::pipeline::DEFAULT_GUIDANCE))
                    .with_nag_selected_default(NAG_SELECTED_DEFAULT),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("qwen_vae"),
                output_latent_space: Some(&mlx_gen::gen_core::QWEN_KREA_Z16_LATENT_SPACE),
                pixel_stride: Some(SIZE_MULTIPLE),
                token_width: Some(64),
                supports_diffusion_decoder: false,
                tiling_law: Some(&gen_core::QWEN_IMAGE_TILING_LAW),
                ..Default::default()
            },
            upsamplers: gen_core::UpsamplerSurface {
                components: vec!["pid_decoder"],
                max_temporal_upsample_rounds: 0,
            },
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::ForwardResidual,
            )
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "qwen-image-mlx",
                "transformer",
                gen_core::adapter_routing::families::qwen_image_alias_table(),
                true,
            )),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["qwen2_5_vl_text"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["qwen_image_mmdit"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["qwen_vae"],
                        false,
                    ),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[Quant::Q4, Quant::Q8],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::qwen_image_weight_plan()),
                ..Default::default()
            },
            memory_contract: Some(crate::memory_strategy::qwen_memory_contract_spec(false)),
            output: gen_core::OutputSurface {
                preview: gen_core::PreviewSupport::LatentProjection,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: 256,
            max_size: 2048,
            size_floor: gen_core::SizeFloor::RangeChecked,
            supported_steps: gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::BackendGlobalSeeded,
            max_count: 8,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(crate::pipeline::DEFAULT_STEPS),
            guidance: Some(crate::pipeline::DEFAULT_GUIDANCE),
            sampler: Some("euler"),
            schedule: Some("normal"),
            shift: None,
            strength: None,
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings: gen_core::RouteBindings::generator(descriptor, |spec| {
            load(spec).map_err(Into::into)
        })
        .with_footprint(component_footprint)
        .with_render_plan(compile_render_plan)
        .with_activation_memory(crate::ACTIVATION_MEMORY_REGISTRATION.anchor)
        .with_memory_registration(MEMORY_REGISTRATION)
        .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
        .with_memory_execution_registration(MEMORY_EXECUTION_REGISTRATION),
    }
}

/// Qwen-Image's identity + capabilities — constructible without loading weights (registry
/// introspection). This is the **T2I** variant (`qwen_image`), which also accepts a single init
/// `Reference` image for **img2img** (sc-2530); Qwen-Image-Edit ships as a separate `qwen_image_edit`
/// model (sc-2465). LoRA/LoKr is wired (sc-2528). Few-step **Lightning** acceleration is exposed as
/// the `lightning` sampler (sc-2909); an unset sampler is the production flow-match path.
pub fn descriptor() -> ModelDescriptor {
    route_qwen_image().compute_descriptor()
}

/// A loaded Qwen-Image generator: the cached descriptor, the (tiny, always-warm) tokenizer, and the
/// heavy-component residency strategy.
pub struct QwenImage {
    descriptor: ModelDescriptor,
    tokenizer: TextTokenizer,
    /// Component-residency strategy (epic 10834 Phase 1, sc-11000; hoisted to the shared seam in
    /// sc-11125), selected from [`LoadSpec::offload_policy`]. `Resident` (default) holds the
    /// Qwen2.5-VL text encoder + DiT + VAE warm for the whole job and across jobs; `Sequential` holds
    /// only the per-phase loader closures and re-loads per generation in phase order (encode → **drop
    /// the text encoder** → denoise/decode), bounding peak unified memory to `max(text-encoder,
    /// DiT+VAE)` instead of the sum — the biggest image-lane win (the Qwen2.5-VL encoder ≈15 GB is
    /// comparable to the 20 GB DiT: 36→20 GB). The [`Residency`] seam owns the eval/drop/clear
    /// discipline, the stage-boundary cancel checks, and the error-safe cache flush.
    residency: Residency<QwenTextEncoder, QwenHeavyOwned>,
    memory_strategy: gen_core::MemoryProviderContract,
    precision: Precision,
    quant: Option<Quant>,
    adapters: Vec<mlx_gen::AdapterSpec>,
    loaded_spec: LoadSpec,
}

/// The heavy render-phase components (the MMDiT transformer, the VAE, and the optional PiD decoder) —
/// everything but the text encoder. Owned by the `Resident` components or by a `Sequential` generate.
pub(crate) struct QwenHeavyOwned {
    transformer: QwenTransformer,
    vae: QwenVae,
    /// Optional PiD super-resolving decoder (epic 7840, sc-7845), loaded when `spec.pid` is set;
    /// `req.use_pid` then routes decode through it instead of the VAE. `None` for the plain VAE path.
    pid: Option<PidEngine>,
    alternate_decoder: Option<OwnedWanSingleFrameDecoder>,
}

/// A borrow of the heavy render-phase components, so the denoise/decode body runs identically
/// whether they are held resident or were just loaded by the `Sequential` path (candle's `DitRef`).
struct QwenHeavy<'a> {
    transformer: &'a QwenTransformer,
    vae: &'a QwenVae,
    pid: Option<&'a PidEngine>,
    alternate_decoder: Option<&'a OwnedWanSingleFrameDecoder>,
}

impl QwenHeavyOwned {
    fn as_ref(&self) -> QwenHeavy<'_> {
        QwenHeavy {
            transformer: &self.transformer,
            vae: &self.vae,
            pid: self.pid.as_ref(),
            alternate_decoder: self.alternate_decoder.as_ref(),
        }
    }
}

/// Construct a [`QwenImage`] from a [`LoadSpec`].
///
/// `spec.weights` must be a [`WeightsSource::Dir`] pointing at a `Qwen/Qwen-Image` snapshot (the
/// diffusers multi-component tree). Weights load dense at their on-disk dtype (bf16); the text
/// encoder promotes to f32 internally. `spec.quantize` (Q4/Q8) quantizes the transformer only
/// (group_size 64) — the fork's full `quantize=N` scope (sc-2565; see the inline note in
/// `load_heavy`). An fp32 precision override is not wired (the validated dense path is bf16) and
/// is rejected rather than silently ignored.
///
/// Component residency (epic 10834 Phase 1, sc-11000; hoisted to the shared [`Residency::from_policy`]
/// seam in sc-11126): `Resident` (default) builds every heavy component now via `build_residency`
/// and holds it warm; `Sequential` keeps only the spec and re-loads per generate in phase order
/// (encode → drop the text encoder → denoise/decode) to bound peak memory to `max(text-encoder,
/// DiT+VAE)`. Both use the same per-phase loaders, so the components are byte-identical.
pub fn load(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    mlx_gen::gen_core::reject_unknown_components(spec, &[VAE_COMPONENT], MODEL_ID)?;
    mlx_gen_wan::validate_selected_single_frame_decoder(spec, &descriptor())?;
    // Resolve the snapshot dir up front — fail-fast for BOTH policies — then the always-warm
    // tokenizer, then the shared [`build_residency`] dispatch.
    let root = resolve_root(spec)?;
    // F-181: Sequential + a load-time quant over a dense snapshot re-quantizes every generate. An
    // already-packed turnkey loads packed (no re-quant); `Resident` quantizes once. So warn only for
    // the Sequential-over-dense combination that actually pays the repeated cost.
    if let Some(q) = spec.quantize {
        if matches!(spec.offload_policy, OffloadPolicy::Sequential)
            && mlx_gen::quant::needs_load_time_quant(root, "transformer", q.bits(), MODEL_ID)?
        {
            mlx_gen::residency::warn_sequential_requantize(MODEL_ID, q.bits());
        }
    }
    let text_encoder_source = crate::active_encoder_contract().source_for_load(spec, root)?;
    text_encoder_source.load_time_quant_bits(None, MODEL_ID)?;
    let tokenizer = loader::load_validated_tokenizer(&text_encoder_source)?;
    Ok(Box::new(QwenImage {
        descriptor: descriptor(),
        tokenizer,
        residency: build_residency_with_source(spec, text_encoder_source)?,
        memory_strategy: crate::memory_strategy::memory_strategy_contract(MODEL_ID, spec)?,
        precision: spec.precision,
        quant: spec.quantize,
        adapters: spec.adapters.clone(),
        loaded_spec: spec.clone(),
    }))
}

/// The policy→[`Residency`] dispatch, routed through the single [`Residency::from_policy`] seam
/// (sc-11000; hoisted to the shared seam in sc-11126, F-180) so the `match offload_policy` lives in
/// one place. `Resident` eager-loads the text encoder + heavy bundle now (the heavy loader with
/// `use_pid = true`, loading any PiD overlay once and reusing it); `Sequential` captures the two
/// per-phase loaders and loads nothing now, deferring each to [`Residency::run`]. Both use the same
/// [`load_text_encoder_only`] / [`load_heavy`], so the `Resident` composition is byte-identical to the
/// pre-seam one. The deferral is weight-free-testable: under `Sequential` this touches no component
/// weights, so a dispatch that ignored `offload_policy` would eager-load and fail the "Sequential
/// defers" unit test.
fn build_residency_with_source(
    spec: &LoadSpec,
    text_encoder_source: mlx_gen::gen_core::ValidatedEncoderSource,
) -> Result<Residency<QwenTextEncoder, QwenHeavyOwned>> {
    let spec_heavy = spec.clone();
    residency_from_spec(
        spec,
        move || load_text_encoder_only(&text_encoder_source),
        move |use_pid| load_heavy(&spec_heavy, resolve_root(&spec_heavy)?, use_pid),
    )
}

pub(crate) fn residency_from_spec<Text: Send + 'static, Heavy: Send + 'static>(
    spec: &LoadSpec,
    load_text: impl Fn() -> Result<Text> + Send + Sync + 'static,
    load_heavy: impl Fn(bool) -> Result<Heavy> + Send + Sync + 'static,
) -> Result<Residency<Text, Heavy>> {
    Residency::from_policy(spec.offload_policy, load_text, load_heavy)
}

/// Precision guard (only dense bf16 is wired) + snapshot-dir resolution (rejecting a single-file
/// source), shared by [`build_residency`]'s per-phase loaders (sc-11000, sc-11126).
fn resolve_root(spec: &LoadSpec) -> Result<&Path> {
    if spec.precision != Precision::Bf16 {
        return Err(Error::Msg(
            "qwen_image: only dense bf16 is wired in the Rust port (drop the precision override)"
                .into(),
        ));
    }
    match &spec.weights {
        WeightsSource::Dir(p) => Ok(p),
        WeightsSource::File(_) => Err(Error::Msg(
            "qwen_image expects a snapshot directory (tokenizer/ text_encoder/ transformer/ \
             vae/), not a single .safetensors file"
                .into(),
        )),
    }
}

/// Load the Qwen2.5-VL text encoder — the phase-A component dropped first under `Sequential`.
/// Qwen-Image quantizes the **transformer only** (the fork marks the `text_encoder` component
/// `skip_quantization=True` — "Quantization causes significant semantic degradation"), so unlike
/// Z-Image the encoder is never quantized; the `Resident` and `Sequential` paths build byte-identical
/// encoders.
fn load_text_encoder_only(
    source: &mlx_gen::gen_core::ValidatedEncoderSource,
) -> Result<QwenTextEncoder> {
    source.read_unchanged(loader::load_text_encoder_from_source)
}

/// Load the heavy render-phase components — MMDiT transformer (+ Q4/Q8 + LoRA/LoKr residuals), VAE,
/// and the optional PiD overlay — everything but the text encoder. Factored so the `Sequential`
/// path loads these AFTER the encoder is dropped (bounding peak to `max(text-encoder, DiT+VAE)`).
/// Quantize-then-adapters order matches the pre-sc-11000 `load`; the components are independent of
/// the text encoder (separate weight files, deterministic RNG-free quant), so the `Resident`
/// composition is byte-identical.
fn load_heavy(spec: &LoadSpec, root: &Path, load_pid: bool) -> Result<QwenHeavyOwned> {
    // Q4/Q8 quantizes the **transformer only** (group_size 64) after the dense bf16 load. This is
    // the fork's full `quantize=N` scope, not a descope (sc-2565): `QwenWeightDefinition` marks the
    // `text_encoder` component `skip_quantization=True`, and the VAE is all-conv (`nn.Conv2d`/
    // `Conv3d` lack `to_quantized`), so the fork's `nn.quantize(vae)` is a no-op. The transformer is
    // the only component with quantizable leaves. (Z-Image differs — its fork *does* quantize the
    // TE+VAE, hence sc-2532; do not generalize that here.)
    let streamed = crate::memory_strategy::should_arm_block_stream(MODEL_ID, spec);
    let mut transformer = loader::load_transformer_with(
        root,
        &crate::transformer::QwenTransformerConfig::qwen_image(),
        streamed,
    )?;
    if streamed {
        transformer =
            transformer.with_block_stream(WeightsSource::Dir(root.join("transformer")), "");
    }
    if let Some(q) = spec.quantize {
        // F-076: reject a requested-vs-packed quant-tier mismatch instead of silently serving the
        // snapshot's tier; skip the no-op quantize when the turnkey is already packed at the
        // requested bits (see `loader::needs_load_time_quant`).
        if mlx_gen::quant::needs_load_time_quant(root, "transformer", q.bits(), MODEL_ID)? {
            transformer.quantize(q.bits())?;
        }
    }
    // LoRA/LoKr (sc-2528): applied after quantization, as forward-time residuals over the
    // (possibly quantized) transformer — fork-faithful. No-op when `spec.adapters` is empty.
    if !spec.adapters.is_empty() {
        crate::adapters::apply_qwen_adapters(&mut transformer, &spec.adapters)?;
    }
    transformer.capture_block_adapters();
    // Optional PiD decoder overlay (sc-7845): load the qwenimage student + Gemma-2 caption encoder
    // once when `spec.pid` is set AND this generate uses it (`load_pid`, F-177) — Resident passes
    // `true` (loaded once, reused), Sequential passes `req.use_pid` so a non-PiD generate skips the
    // student + its Gemma-2 caption encoder entirely.
    let pid = if load_pid {
        spec.pid
            .as_ref()
            .map(|p| PidEngine::from_spec(p, PID_BACKBONE))
            .transpose()?
    } else {
        None
    };
    let vae = loader::load_vae(root)?;
    let alternate_decoder = mlx_gen_wan::load_selected_single_frame_decoder(spec, &descriptor())?;
    Ok(QwenHeavyOwned {
        transformer,
        vae,
        pid,
        alternate_decoder,
    })
}

impl Generator for QwenImage {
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
        mlx_gen::image_execution::without_capture(|| self.generate_observed(req, on_progress))
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        Some(&self.memory_strategy)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        crate::memory_strategy::safety_check(
            &self.memory_strategy,
            self.precision,
            self.quant,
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
            self.precision,
            self.quant,
            context,
        )
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let plan = compile_trajectory_for(req)?;
        mlx_gen::image_execution::without_capture(|| {
            self.generate_planned_with_memory_execution(req, &plan, None, None, on_progress)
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
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        let plan = compile_trajectory_for(req)?;
        self.generate_planned_with_execution(req, &plan, execution, observer, on_progress)
    }

    fn generate_planned_with_memory_execution(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        self.validate(req)?;
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&gen_core::RenderLoadBinding::from_spec(&self.loaded_spec))?;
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
        let mut report =
            self.generate_with_report_observed_with_run(req, execution, Some(&run), on_progress)?;
        report.low_res_start = low_res_start_report(plan)?;
        Ok(report)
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
                mlx_gen::image_execution::policy_debug("QwenImage.precision", &self.precision);
                mlx_gen::image_execution::policy_debug("QwenImage.quant", &self.quant);
                mlx_gen::image_execution::policy_debug(
                    "QwenImage.loaded_sequential_residency",
                    &self.residency.is_sequential(),
                );
                mlx_gen::image_execution::applied_adapter_controls(
                    "QwenImage.applied_adapter_controls",
                    &self.adapters,
                );
            },
        )
    }
}

fn low_res_start_report(
    plan: &mlx_gen::gen_core::RenderPlan,
) -> mlx_gen::gen_core::Result<Option<mlx_gen::gen_core::LowResStartExecutionReport>> {
    // The retained boundary estimate lives in the f32 sampler trajectory.
    plan.low_res_start_execution_report("f32", 4, "base_dit")
}

impl QwenImage {
    fn generate_observed(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        let plan = compile_trajectory_for(req)?;
        mlx_gen::image_execution::without_capture(|| {
            self.generate_planned_with_memory_execution(req, &plan, None, None, on_progress)
        })?
        .output
        .ok_or_else(|| gen_core::Error::Msg(format!("{MODEL_ID}: the render produced no output")))
    }

    fn generate_with_report_observed_with_run(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        self.generate_impl_with_run(req, execution, run, on_progress)
            .map_err(Into::into)
    }
}

impl QwenImage {
    /// The rich-`Result` body behind [`Generator::generate`]. Kept on the crate's own
    /// [`mlx_gen::Error`] so the `?` operator lifts both `mlx_rs` device exceptions and the family
    /// helpers transparently; the trait wrapper bridges the tail into [`gen_core::Error`] (epic 3720).
    ///
    /// The staged residency lifecycle (encode pos+neg → drop the Qwen2.5-VL encoder under `Sequential`
    /// → load the DiT/VAE/PiD → denoise/decode → free the heavy bundle) is driven by the shared
    /// [`ResidencyStageDriver::run_two_phase`] seam (`SW-7014`), which owns the eval/drop/clear
    /// discipline, the stage-boundary cancel checks, and the error-safe cache flush.
    fn generate_impl_with_run(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<gen_core::GenerationReport> {
        self.validate(req)?;
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        let resolved_pag = self.descriptor.capabilities.resolve_pag(MODEL_ID, req)?;
        mlx_gen::image_execution::policy_debug("qwen-image.pag", &resolved_pag);
        let resolved_nag = self.descriptor.capabilities.resolve_nag(req)?;
        let crate::pipeline::RequestRungs {
            block_window,
            attention_budget,
            decode_tiling,
        } = crate::pipeline::resolve_request_rungs(req, &self.memory_strategy)?;

        // Shared step/sampler/guidance/seed resolution (F-117); `req.sampler == "lightning"` selects
        // the few-step recipe, else the production resolution-dependent schedule.
        let mut params = resolve_run_params(req, req.width, req.height)?;
        if let Some(run) = run {
            params.base_seed = run.plan().base_seed();
        }
        mlx_gen::image_execution::scalar("qwen-image.guidance", params.guidance);
        mlx_gen::image_execution::policy_debug("qwen-image.lightning", &params.is_lightning);
        // img2img: a single `Reference` image, with a per-reference strength overriding `req.strength`.
        // `start_step = 0` for pure txt2img (the fork's `Config.init_time_step`).
        let reference = resolve_reference(req, MODEL_ID)?;
        let start_step = match reference {
            Some((_, strength)) => init_time_step(params.steps, strength),
            None => 0,
        };
        let is_img2img = start_step > 0;
        // Lightning is the CFG-distilled few-step *txt2img* recipe; an init image (img2img) is out of
        // scope (its blend seeds a different trajectory than the distillation targets).
        if params.is_lightning && is_img2img {
            return Err(Error::Msg(
                "qwen_image: the lightning sampler is txt2img-only (no img2img init image)".into(),
            ));
        }
        let (phase0_w, phase0_h) = run
            .map(|r| r.plan().phase_output_size(0))
            .unwrap_or((req.width, req.height));

        let lifetimes = crate::memory_strategy::component_lifetimes(MODEL_ID)?;
        let driver = self.residency.stage_driver(
            execution,
            lifetimes,
            self.residency.is_sequential(),
            false,
        )?;
        let mut actual_steps = 0u32;
        // Phase A: prompt → embeds (epic 10834 Phase 1, sc-11000; sc-11125). Under `Sequential` the
        // shared seam loads the Qwen2.5-VL encoder, encodes pos+neg, materializes, then DROPS it +
        // `clear_cache()` so its ~15 GB frees before the DiT/VAE load below — the peak-bounding win.
        // Under `Resident` it borrows the warm encoder. Positive conditioning (bf16) always; the
        // negative branch is built only for true CFG (`neg` is `None` under Lightning, CFG-distilled).
        let output = driver.run_two_phase(
            &req.cancel,
            req.use_pid(),
            on_progress,
            |te: &QwenTextEncoder| {
                let encode_body = || -> Result<_> {
                    let pos = encode_prompt(&self.tokenizer, te, &req.prompt, MODEL_ID)?;
                    // The NAG negative when NAG is active (CFG off), else the CFG negative.
                    let neg = match req.negative_conditioning_prompt(params.guidance != 1.0) {
                        Some(negative) => Some(encode_prompt(
                            &self.tokenizer,
                            te,
                            nonblank_or_fallback(negative),
                            MODEL_ID,
                        )?),
                        None => None,
                    };
                    let encoded = (pos, neg);
                    crate::pipeline::finish_conditioning(req, MODEL_ID, || {
                        let policy = MlxExecPolicy::new();
                        match &encoded.1 {
                            Some(neg) => policy.materialize_all([&encoded.0, neg])?,
                            None => policy.materialize(&encoded.0)?,
                        }
                        Ok(())
                    })?;
                    Ok(encoded)
                };
                match run {
                    Some(run) => run.encode(encode_body),
                    None => encode_body(),
                }
            },
            // The shared post-conditioning boundary above already forces the lazy arrays while the
            // encoder is alive, for both Resident and Sequential. Nothing remains to materialize
            // before the Sequential text drop.
            |_| Ok(()),
            // ── Establish the heavy render components (DiT + VAE + PiD) and run the denoise/decode
            // body once against the `heavy` borrow — identical for both residencies.
            |heavy_owned, enc, on_progress| {
                let heavy = heavy_owned.as_ref();
                let (pos, neg) = enc;
                // VAE-encode the init image to packed clean latents (f32) ONCE — it's seed-independent
                // (LANCZOS resize + a full VAE encode), so doing it inside the per-image loop ran the encoder
                // `count` times for identical output (F-118). Under `Sequential` this runs after the text
                // encoder was dropped and the VAE loaded — independent of `pos`/`neg`, so byte-identical.
                let clean = if is_img2img {
                    let (image, _) = reference.expect("is_img2img implies a reference");
                    Some(encode_init_latents(heavy.vae, image, phase0_w, phase0_h)?)
                } else {
                    None
                };

                // Decode seam (sc-7845) + `from_ldm` early-stop (sc-7993): when `req.use_pid` and
                // `req.pid_capture_sigma` ask for an early exit on this flow-match schedule, decode the
                // partially-denoised x_k at the achieved degrade σ and truncate the denoise to the matching
                // step; otherwise the clean σ=0 full-denoise path (`capture_sigma = 0`, full schedule).
                let (capture_sigma, keep) =
                    flow_capture_for_request(req, &params.sigmas, start_step);
                let pid_decoder = resolve_pid_decoder_at_sigma(
                    heavy.pid,
                    req,
                    params.base_seed,
                    MODEL_ID,
                    capture_sigma,
                )?;
                let denoise_sigmas = &params.sigmas[..keep];
                actual_steps = denoise_sigmas
                    [start_step.min(denoise_sigmas.len().saturating_sub(1))..]
                    .len()
                    .saturating_sub(1) as u32;
                mlx_gen::diagnostics::record_phase_boundary(
                    mlx_gen::diagnostics::BenchmarkPhaseBoundary::DenoiseStart,
                );
                let decoder = pid_decoder
                    .as_ref()
                    .map(|decoder| decoder as &dyn LatentDecoder)
                    .or_else(|| {
                        heavy
                            .alternate_decoder
                            .map(|decoder| decoder as &dyn LatentDecoder)
                    });
                if let Some(run) = run {
                    run.begin_rendering()?;
                }
                let images = crate::pipeline::decode_and_collect_with_run(
                    heavy.vae,
                    decoder,
                    decode_tiling.as_ref(),
                    req,
                    MODEL_ID,
                    req.count,
                    params.base_seed,
                    req.width,
                    req.height,
                    run,
                    on_progress,
                    |seed, progress| {
                        // Latents stay f32 through the loop: the fork keeps txt2img/img2img noise f32, and MLX
                        // promotes the bf16 transformer weights to f32 per-op (only `prompt_embeds` is bf16).
                        let noise = create_noise(seed, phase0_w, phase0_h)?;
                        let latents = match &clean {
                            // Blend the (hoisted) clean latents with this image's noise at
                            // `sigma = sigmas[init_time_step]` (fork `create_for_txt2img_or_img2img`).
                            Some(clean) => {
                                let sigma = run
                                    .and_then(|r| r.plan().denoise_sigmas().first().copied())
                                    .unwrap_or(params.sigmas[start_step]);
                                add_noise_by_interpolation(clean, &noise, sigma)?
                            }
                            None => noise,
                        };
                        let (active_sigmas, active_start_step) = match run {
                            Some(run) => (run.plan().denoise_sigmas(), 0),
                            None => (denoise_sigmas, start_step),
                        };
                        let latents = crate::pipeline::denoise_with_progress_windowed_pag_and_run(
                            heavy.transformer,
                            params.sampler_name.as_deref(),
                            active_sigmas,
                            seed,
                            latents,
                            &pos,
                            neg.as_ref(),
                            params.guidance,
                            req.width,
                            req.height,
                            active_start_step,
                            attention_budget,
                            block_window,
                            resolved_pag.as_ref(),
                            resolved_nag,
                            run,
                            &req.cancel,
                            &req.preview,
                            progress,
                        )?;
                        crate::pipeline::calibration_fault(
                            req,
                            mlx_gen::gen_core::MemoryPhase::Denoise,
                            MODEL_ID,
                        )?;
                        Ok(latents)
                    },
                )?;
                if let Some(run) = run {
                    run.finish_rendering();
                }
                Ok(GenerationOutput::Images(images))
            },
        )?;
        Ok(gen_core::GenerationReport {
            pag: resolved_pag
                .as_ref()
                .map(|p| p.execution_report(actual_steps)),
            nag: resolved_nag.map(|n| n.execution_report(actual_steps)),
            ..gen_core::GenerationReport::from_output(output)
        })
    }
}

pub fn compile_trajectory_for(req: &GenerationRequest) -> gen_core::Result<gen_core::RenderPlan> {
    let desc = descriptor();
    validate_request(MODEL_ID, &desc.capabilities, req)?;
    let params = resolve_run_params(req, req.width, req.height)?;
    let reference = resolve_reference(req, MODEL_ID)?;
    let start_step = match reference {
        Some((_, strength)) => init_time_step(params.steps, strength),
        None => 0,
    };
    if params.is_lightning && start_step > 0 {
        return Err(gen_core::Error::Msg(
            "qwen_image: the lightning sampler is txt2img-only (no img2img init image)".into(),
        ));
    }
    let (_capture_sigma, keep) = flow_capture_for_request(req, &params.sigmas, start_step);
    let start = start_step.min(keep.saturating_sub(1));
    let sliced = params.sigmas[start..].to_vec();
    let executed_steps = keep.saturating_sub(start).saturating_sub(1);
    let capture_sigma = *sliced.get(executed_steps).unwrap_or(&0.0);
    let solver = gen_core::sampling::canonical_solver_or_euler(params.sampler_name.as_deref());
    let pass = gen_core::render::PackedImagePass {
        pixel_stride: SIZE_MULTIPLE,
        token_width: 64,
        sampler: solver.name(),
        guidance: params.guidance,
        sigmas: sliced,
        executed_steps,
        capture_sigma,
    };
    if req.conditioning.is_empty() {
        gen_core::RenderPlan::base_image(&desc, req, pass)
    } else {
        gen_core::RenderPlan::packed_image_trajectory(&desc, req, pass)
    }
}

pub(crate) fn validate_plan_load_spec(spec: &LoadSpec, id: &str) -> gen_core::Result<()> {
    gen_core::reject_unknown_components(spec, &[VAE_COMPONENT], id)?;
    let _ = spec.quantize.map(Quant::affine_bits).transpose()?;
    if spec.precision != Precision::Bf16 {
        return Err(gen_core::Error::Msg(format!(
            "{id}: only dense bf16 is wired in the Rust port (drop the precision override)"
        )));
    }
    if matches!(spec.weights, WeightsSource::File(_)) {
        return Err(gen_core::Error::Msg(format!(
            "{id} expects a snapshot directory (tokenizer/ text_encoder/ transformer/ vae/), not a single .safetensors file"
        )));
    }
    if spec.ip_adapter.is_some() || spec.identity.is_some() || !spec.extra_controls.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "{id}: IP-Adapter / identity overlays are not supported"
        )));
    }
    if id != crate::model_control::MODEL_ID && spec.control.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{id}: control overlay belongs to qwen_image_control"
        )));
    }
    if id == crate::model_control::MODEL_ID && spec.control.is_none() {
        return Err(gen_core::Error::Msg(format!(
            "{id}: requires a control checkpoint (spec.control)"
        )));
    }
    Ok(())
}

pub fn compile_render_plan(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    validate_plan_load_spec(spec, MODEL_ID)?;
    compile_trajectory_for(req).map(|plan| Some(plan.bind_load(spec)))
}

pub const RENDER_PLAN_REGISTRATION: gen_core::RenderPlanRegistration =
    gen_core::RenderPlanRegistration {
        provider_id: MODEL_ID,
        compile: compile_render_plan,
    };

/// Capability-driven request validation, factored out for unit testing without loaded weights.
pub(crate) fn validate_request(
    id: &str,
    caps: &Capabilities,
    req: &GenerationRequest,
) -> Result<()> {
    // The shared capability floor (F-101): count, steps==0 + the F-004 ceiling, size range,
    // negative/guidance/true_cfg support gating + the F-053/F-001 finiteness guard, and — the checks
    // qwen's hand-rolled validator missed — sampler/scheduler/guidance_method membership (an unknown
    // scheduler silently fell back to the native schedule; guidance_method was silently ignored) and
    // non-finite guidance/true_cfg (NaN rendered garbage). `?` keeps the typed `Unsupported` for gaps.
    caps.validate_request(id, req)?;
    // Qwen-Image latents pack 2×2; sizes must be a multiple of 16 per side (VAE/8 then patch/2).
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(Error::Msg(format!(
            "{}x{} must be a multiple of {SIZE_MULTIPLE} per side",
            req.width, req.height
        )));
    }
    // The production flow-match schedule needs >= 2 steps: at 1 step `qwen_sigmas`' terminal-sigma
    // rescale divides by zero (`scale == 0`) and produces a `[NaN, 0.0]` schedule that silently
    // renders garbage (F-113). The floor already rejects an explicit `0`; this catches the production
    // `1` (lightning's distilled few-step recipe is unaffected, so only guard the production path; an
    // unset `steps` uses the safe `DEFAULT_STEPS`).
    let is_lightning = req.sampler.as_deref() == Some(LIGHTNING_SAMPLER);
    if !is_lightning {
        if let Some(steps) = req.steps {
            if steps < 2 {
                return Err(Error::Msg(format!(
                    "qwen_image: steps must be >= 2 for the production sampler (got {steps})"
                )));
            }
        }
    }
    if let Some(low_res) = &req.features.low_res_start {
        let params = resolve_run_params(req, req.width, req.height)?;
        let reference = resolve_reference(req, id)?;
        let start_step = match reference {
            Some((_, strength)) => init_time_step(params.steps, strength),
            None => 0,
        };
        if params.is_lightning && start_step > 0 {
            return Err(Error::Msg(
                "qwen_image: the lightning sampler is txt2img-only (no img2img init image)".into(),
            ));
        }
        let (_, keep) = flow_capture_for_request(req, &params.sigmas, start_step);
        let denoise_sigmas = &params.sigmas[..keep];
        let executed_steps = denoise_sigmas
            [start_step.min(denoise_sigmas.len().saturating_sub(1))..]
            .len()
            .saturating_sub(1);
        let mut desc = descriptor();
        desc.id = match id {
            crate::model_edit::MODEL_ID => crate::model_edit::MODEL_ID,
            crate::model_control::MODEL_ID => crate::model_control::MODEL_ID,
            _ => MODEL_ID,
        };
        desc.capabilities = caps.clone();
        low_res.resolve_for_descriptor(&desc, req, executed_steps, SIZE_MULTIPLE)?;
    }
    Ok(())
}

// The registration constant bridges the crate's rich `Result` into backend-neutral
// `gen_core::Result`.
pub(crate) fn component_footprint_for(
    provider_id: &str,
    spec: &mlx_gen::LoadSpec,
) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
    let root = match &spec.weights {
        WeightsSource::Dir(root) => root.as_path(),
        WeightsSource::File(_) => {
            return Err(mlx_gen::gen_core::Error::Msg(
                "qwen-image component footprint requires a snapshot directory".to_owned(),
            ))
        }
    };
    let encoder_contract = crate::active_encoder_contract();
    let selected = encoder_contract.source_for_load(spec, root)?;
    let language = selected.materialized_language_tensor_headers(&encoder_contract)?;
    let vision = if provider_id == crate::model_edit::MODEL_ID {
        let builtin = encoder_contract
            .validate_source_against_base(&WeightsSource::Dir(root.join("text_encoder")), root)?;
        Some(builtin.materialized_vision_tensor_headers(
            &crate::active_vision_encoder_contract(),
            &encoder_contract,
        )?)
    } else {
        None
    };
    let text_encoder = projected_conditioning_headers(&language, vision.as_deref())?;
    let mut footprint = mlx_gen::PerComponentBytes::from_spec_subdirs(
        spec,
        &["text_encoder"],
        &["transformer"],
        &["vae"],
    )?;
    footprint.text_encoder = text_encoder;
    Ok(footprint)
}

pub(crate) fn projected_conditioning_headers(
    language: &[mlx_gen::gen_core::SafetensorsTensorHeader],
    vision: Option<&[mlx_gen::gen_core::SafetensorsTensorHeader]>,
) -> mlx_gen::gen_core::Result<u64> {
    let language = mlx_gen::asset_facts::projected_tensor_headers_bytes(language, |_| {
        mlx_gen::asset_facts::ResidentProjection::Stored
    })?;
    let vision = vision.map_or(Ok(0), |headers| {
        mlx_gen::asset_facts::projected_tensor_headers_bytes(headers, |_| {
            mlx_gen::asset_facts::ResidentProjection::Stored
        })
    })?;
    language.checked_add(vision).ok_or_else(|| {
        mlx_gen::gen_core::Error::Msg("qwen-image conditioning byte sum overflow".into())
    })
}

pub(crate) fn component_footprint(
    spec: &mlx_gen::LoadSpec,
) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
    component_footprint_for(MODEL_ID, spec)
}

pub(crate) fn edit_component_footprint(
    spec: &mlx_gen::LoadSpec,
) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
    component_footprint_for(crate::model_edit::MODEL_ID, spec)
}

pub(crate) fn control_component_footprint(
    spec: &mlx_gen::LoadSpec,
) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
    component_footprint_for(crate::model_control::MODEL_ID, spec)
}

pub const MEMORY_REGISTRATION: mlx_gen::gen_core::MemoryRegistration =
    mlx_gen::gen_core::MemoryRegistration {
        provider_id: MODEL_ID,
        contract: |spec| crate::memory_strategy::memory_strategy_contract(MODEL_ID, spec),
        safety_check: crate::memory_strategy::registered_safety_check,
    };
pub const MEMORY_EXECUTION_REGISTRATION: mlx_gen::gen_core::MemoryExecutionRegistration =
    mlx_gen::gen_core::MemoryExecutionRegistration {
        provider_id: MODEL_ID,
        valid_fixtures: crate::memory_strategy::registered_valid_fixture,
        prepare_execution: |spec, contract, context| {
            crate::memory_strategy::registered_prepare_execution(MODEL_ID, spec, contract, context)
        },
    };

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::Conditioning;

    #[test]
    fn routes_advertise_nag_with_cfg_off_and_refuse_it_elsewhere() {
        let request = |guidance: Option<f32>, phi: f32| GenerationRequest {
            prompt: "a fox".into(),
            guidance,
            features: mlx_gen::gen_core::FeatureParams {
                nag: Some(mlx_gen::gen_core::NagConfig {
                    negative_prompt: "blurry".into(),
                    phi,
                    tau: 2.5,
                    alpha: 0.25,
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(QWEN_IMAGE_NAG_WORKSPACE.is_valid());
        for desc in [descriptor(), crate::model_edit::descriptor()] {
            let caps = &desc.capabilities;
            assert_eq!(
                caps.nag,
                Some(nag_capability(crate::pipeline::DEFAULT_GUIDANCE)),
                "{}",
                desc.id
            );
            assert!(caps
                .resolve_nag(&request(Some(1.0), 4.0))
                .unwrap()
                .is_some());
            assert!(caps
                .resolve_nag(&request(Some(1.0), 0.0))
                .unwrap()
                .is_none());
            assert!(matches!(
                caps.resolve_nag(&request(None, 4.0)),
                Err(gen_core::Error::Msg(_))
            ));
            let mut with_pag = request(Some(1.0), 4.0);
            with_pag.features.pag = Some(mlx_gen::gen_core::PagConfig {
                scale: 1.5,
                ..Default::default()
            });
            assert!(caps.resolve_nag(&with_pag).is_err());

            // The `lightning` sampler's own default is CFG off, so NAG on it needs no guidance,
            // and the sampler resolves that same default.
            assert_eq!(
                caps.nag_selected_default,
                Some(NAG_SELECTED_DEFAULT),
                "{}",
                desc.id
            );
            let lightning = |guidance: Option<f32>, true_cfg: Option<f32>| GenerationRequest {
                sampler: Some(LIGHTNING_SAMPLER.into()),
                true_cfg,
                ..request(guidance, 4.0)
            };
            let omitted = lightning(None, None);
            assert_eq!(
                resolve_run_params(&omitted, 1024, 1024).unwrap().guidance,
                1.0
            );
            assert!(caps.resolve_nag(&omitted).unwrap().is_some(), "{}", desc.id);
            assert!(caps
                .resolve_nag(&lightning(Some(1.0), None))
                .unwrap()
                .is_some());
            // An explicit CFG scale is still refused, through either knob.
            for (guidance, true_cfg) in [(Some(4.0), None), (None, Some(4.0))] {
                assert!(
                    matches!(
                        caps.resolve_nag(&lightning(guidance, true_cfg)),
                        Err(gen_core::Error::Msg(_))
                    ),
                    "{}: {guidance:?} {true_cfg:?}",
                    desc.id
                );
            }
            // A curated solver keeps the production default of CFG on.
            let euler = GenerationRequest {
                sampler: Some("euler".into()),
                ..request(None, 4.0)
            };
            assert!(matches!(
                caps.resolve_nag(&euler),
                Err(gen_core::Error::Msg(_))
            ));
        }
        let control = crate::model_control::descriptor();
        assert!(control.capabilities.nag.is_none());
        assert!(matches!(
            control.capabilities.resolve_nag(&request(Some(1.0), 4.0)),
            Err(gen_core::Error::Unsupported(_))
        ));
    }

    /// Documents + guards the PiD `from_ldm` capture-index policy (sc-7993) on the **production
    /// flow-match** schedule — the 50-step trajectory the sc-7843 runB validation captured. A σ ceiling
    /// is schedule-agnostic, so the worker/web can expose one knob and it maps to the right step on any
    /// trajectory. Prints the table with `--nocapture`; the assertions pin the runB anchor
    /// (`x_t@step44, σ≈0.199`) so a schedule/mu regression that moved the capture index would fail here.
    #[test]
    fn pid_capture_indices_production_50step() {
        let sigmas = crate::pipeline::qwen_scheduler(50, 1024, 1024).sigmas; // 51 entries, trailing 0
        for ceiling in [0.5_f32, 0.3, 0.2, 0.1] {
            if let Some(p) = mlx_gen::flow_capture_plan(&sigmas, Some(ceiling)) {
                eprintln!(
                    "[qwen 50-step] ceiling σ≤{ceiling:.2} -> stop after {} of 50 steps, decode at σ={:.4} (saves {} steps)",
                    p.keep - 1,
                    p.sigma,
                    50 - (p.keep - 1),
                );
            }
        }
        // runB anchor: ceiling 0.2 lands at the same x_t@44 (σ≈0.199) the sc-7843 runB harness decoded.
        let p = mlx_gen::flow_capture_plan(&sigmas, Some(0.2)).expect("a sub-0.2 capture exists");
        assert_eq!(
            p.keep, 45,
            "ceiling 0.2 → keep first 45 (stop after step 44)"
        );
        assert!(
            (0.18..=0.20).contains(&p.sigma),
            "achieved σ at step 44 ≈ 0.199, got {}",
            p.sigma
        );
        assert_eq!(p.sigma, sigmas[44]);
    }

    /// The same policy over Krea's 8-step Turbo trajectory and the production path's few-step Lightning
    /// regime: a *coarse* schedule means a σ ceiling resolves to a much earlier fractional stop (fewer
    /// steps total), which is exactly why the index differs per trajectory (the story's "8-step ≠
    /// 50-step"). Prints the table; asserts the early-stop is a genuine truncation with residual noise.
    #[test]
    fn pid_capture_indices_fewstep_trajectories() {
        // Krea Turbo (8-step) shares the exponential-mu flow-match shape; reuse the production builder
        // at 8 steps as a faithful stand-in for the coarse trajectory (same family of sigmas).
        let sigmas8 = crate::pipeline::qwen_scheduler(8, 1024, 1024).sigmas; // 9 entries
        for ceiling in [0.5_f32, 0.3, 0.2] {
            if let Some(p) = mlx_gen::flow_capture_plan(&sigmas8, Some(ceiling)) {
                eprintln!(
                    "[8-step] ceiling σ≤{ceiling:.2} -> stop after {} of 8 steps, decode at σ={:.4}",
                    p.keep - 1,
                    p.sigma,
                );
                assert!(p.sigma <= ceiling && p.sigma > 0.0);
                assert!(p.keep < sigmas8.len(), "a real early stop");
            }
        }
    }

    #[test]
    fn descriptor_is_qwen_image() {
        let d = descriptor();
        assert_eq!(d.id, "qwen_image");
        assert_eq!(d.family, "qwen-image");
        assert_eq!(d.modality, Modality::Image);
        assert!(d.capabilities.supports_guidance);
        assert!(d.capabilities.supports_negative_prompt);
        assert!(d.capabilities.supports_true_cfg);
        assert!(d.capabilities.requires_sigma_shift);
        // Lightning acceleration is advertised (sc-2909).
        assert!(d.capabilities.samplers.contains(&LIGHTNING_SAMPLER));
    }

    #[test]
    fn validate_sampler_selection() {
        let caps = descriptor().capabilities;
        // Unset sampler → the production flow-match path.
        let req = GenerationRequest {
            prompt: "a fox".into(),
            ..Default::default()
        };
        assert!(validate_request(MODEL_ID, &caps, &req).is_ok());
        // The advertised `lightning` sampler is accepted.
        let req = GenerationRequest {
            prompt: "a fox".into(),
            sampler: Some(LIGHTNING_SAMPLER.into()),
            ..Default::default()
        };
        assert!(validate_request(MODEL_ID, &caps, &req).is_ok());
        // A curated sampler (epic 7114) is now accepted — `lcm`/`dpmpp_2m`/… select that integrator.
        let req = GenerationRequest {
            prompt: "a fox".into(),
            sampler: Some("dpmpp_2m".into()),
            ..Default::default()
        };
        assert!(validate_request(MODEL_ID, &caps, &req).is_ok());
        // A name outside the menu is still rejected, not silently downgraded.
        let req = GenerationRequest {
            prompt: "a fox".into(),
            sampler: Some("nonsense".into()),
            ..Default::default()
        };
        let err = validate_request(MODEL_ID, &caps, &req)
            .expect_err("expected an error")
            .to_string();
        assert!(err.contains("unsupported sampler"), "got: {err}");
    }

    #[test]
    fn validate_rejects_production_steps_below_two() {
        // F-113: 0/1 production steps make qwen_sigmas' terminal rescale divide by zero → NaN
        // schedule. Reject them; Lightning few-step and the default (unset) path stay valid.
        let caps = descriptor().capabilities;
        let prod = |steps| GenerationRequest {
            prompt: "a fox".into(),
            steps,
            ..Default::default()
        };
        // An explicit `0` is rejected by the shared floor ("steps must be >= 1"); the production `1`
        // is caught by qwen's own >= 2 guard. Both are rejected — that is the contract.
        let err0 = validate_request(MODEL_ID, &caps, &prod(Some(0)))
            .expect_err("steps 0 must be rejected")
            .to_string();
        assert!(err0.contains("steps must be >= 1"), "steps 0 got: {err0}");
        let err1 = validate_request(MODEL_ID, &caps, &prod(Some(1)))
            .expect_err("production steps 1 must be rejected")
            .to_string();
        assert!(err1.contains("steps must be >= 2"), "steps 1 got: {err1}");
        assert!(validate_request(MODEL_ID, &caps, &prod(Some(2))).is_ok());
        assert!(validate_request(MODEL_ID, &caps, &prod(None)).is_ok());
        // Lightning at 1 step is fine (distilled few-step recipe).
        let lightning = GenerationRequest {
            prompt: "a fox".into(),
            steps: Some(1),
            sampler: Some(LIGHTNING_SAMPLER.into()),
            ..Default::default()
        };
        assert!(validate_request(MODEL_ID, &caps, &lightning).is_ok());
    }

    #[test]
    fn validate_rejects_bad_size_and_conditioning() {
        let caps = descriptor().capabilities;
        // out-of-range size.
        let req = GenerationRequest {
            width: 64,
            height: 64,
            ..Default::default()
        };
        assert!(validate_request(MODEL_ID, &caps, &req).is_err());
        // non-multiple-of-16 size.
        let req = GenerationRequest {
            width: 1000,
            height: 1024,
            ..Default::default()
        };
        assert!(validate_request(MODEL_ID, &caps, &req).is_err());
        // T2I accepts no conditioning.
        let req = GenerationRequest {
            conditioning: vec![Conditioning::Depth {
                image: mlx_gen::Image::default(),
            }],
            ..Default::default()
        };
        assert!(validate_request(MODEL_ID, &caps, &req).is_err());
        // guidance + negative prompt + valid size passes.
        let req = GenerationRequest {
            prompt: "a fox".into(),
            negative_prompt: Some("blurry".into()),
            guidance: Some(4.0),
            ..Default::default()
        };
        assert!(validate_request(MODEL_ID, &caps, &req).is_ok());

        // sc-12612: `SIZE_MULTIPLE` is the pinned stride SceneWorks ties every advertised Qwen-Image
        // bucket to. Pin the value and mutation-check that a size which is a multiple of 8 (a lower
        // divisor) but not SIZE_MULTIPLE (16) is still rejected with the stride error, and an
        // on-stride in-range size passes.
        assert_eq!(SIZE_MULTIPLE, 16);
        let off_stride = validate_request(
            MODEL_ID,
            &caps,
            &GenerationRequest {
                width: 1000, // 125×8 — a multiple of 8 but not SIZE_MULTIPLE
                height: 1024,
                ..Default::default()
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            off_stride.contains("multiple of 16"),
            "expected the stride error, got: {off_stride}"
        );
        assert!(validate_request(
            MODEL_ID,
            &caps,
            &GenerationRequest {
                prompt: "a fox".into(),
                width: 1024, // 64×16 — on-stride
                height: 1024,
                ..Default::default()
            }
        )
        .is_ok());
    }

    #[test]
    fn load_rejects_single_file() {
        let spec = LoadSpec::new(WeightsSource::File("/tmp/q.safetensors".into()));
        let err = load(&spec).err().expect("expected an error").to_string();
        assert!(err.contains("snapshot directory"), "got: {err}");
    }

    #[test]
    fn load_accepts_q8_spec() {
        // Q8 is wired (transformer-only); a Q8 spec must get past the quant gate and fail later on
        // the missing snapshot, not on quantization being unsupported.
        let spec =
            LoadSpec::new(WeightsSource::Dir("/nonexistent".into())).with_quant(mlx_gen::Quant::Q8);
        let err = load(&spec).err().expect("expected an error").to_string();
        assert!(!err.contains("quantization"), "got: {err}");
    }

    #[test]
    fn load_uses_shared_tier_guard_before_weights() {
        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp.path().to_path_buf();
        std::fs::create_dir_all(root.join("transformer")).unwrap();
        std::fs::write(
            root.join("transformer/config.json"),
            r#"{"quantization":{"bits":8,"group_size":64}}"#,
        )
        .unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(root.clone()))
            .with_quant(mlx_gen::Quant::Q4)
            .with_offload_policy(OffloadPolicy::Sequential);
        let error = load(&spec)
            .err()
            .expect("tier mismatch must fail")
            .to_string();
        assert!(error.contains(MODEL_ID), "{error}");
        assert!(error.contains("Q8") && error.contains("Q4"), "{error}");

        std::fs::write(root.join("transformer/config.json"), "{").unwrap();
        let error = load(&spec)
            .err()
            .expect("malformed marker must fail")
            .to_string();
        assert!(
            error.contains("parse") && error.contains("config.json"),
            "{error}"
        );
    }

    // F-180 (sc-11126): exercise the real Qwen-Image residency builder with a bounded sealed
    // encoder. Mutating the source after admission makes eager loading fail at ArtifactSeal before
    // MLX/Metal, while Sequential must retain the same production loader without opening it.
    fn sealed_then_mutated_source(
        policy: OffloadPolicy,
    ) -> (
        tempfile::TempDir,
        LoadSpec,
        mlx_gen::gen_core::ValidatedEncoderSource,
    ) {
        let fixture = tempfile::tempdir().unwrap();
        let component = fixture.path().join("text_encoder");
        let contract = crate::active_encoder_contract();
        gen_core_testkit::write_encoder_contract_fixture(&component, contract).unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(fixture.path().to_path_buf()))
            .with_offload_policy(policy);
        let source = contract.source_for_load(&spec, fixture.path()).unwrap();
        std::fs::write(component.join("config.json"), b"{}\n").unwrap();
        (fixture, spec, source)
    }

    #[test]
    fn build_residency_sequential_defers_all_component_loads() {
        let _guard = crate::scoped_bounded_encoder_contract();
        let (_fixture, spec, source) = sealed_then_mutated_source(OffloadPolicy::Sequential);
        let residency = build_residency_with_source(&spec, source).unwrap();
        assert!(residency.is_sequential());
    }

    #[test]
    fn build_residency_resident_eagerly_invokes_the_text_loader() {
        let _guard = crate::scoped_bounded_encoder_contract();
        let (_fixture, spec, source) = sealed_then_mutated_source(OffloadPolicy::Resident);
        let error = build_residency_with_source(&spec, source)
            .err()
            .expect("Resident must eagerly invoke the production text loader")
            .to_string();
        assert!(error.contains("changed after load"), "{error}");
    }

    #[test]
    fn descriptors_advertise_aligned_60_block_pag_and_validate_bounds() {
        let base = descriptor();
        let edit = crate::model_edit::descriptor();
        let control = crate::model_control::descriptor();
        for desc in [&base, &edit, &control] {
            let pag = desc
                .capabilities
                .pag
                .as_ref()
                .expect("Qwen-Image descriptor must advertise PagCapability");
            assert_eq!(pag.num_blocks, 60);
            assert_eq!(pag.block_domain, "blocks");
            assert_eq!(pag.default_layers, vec![30]);
            assert_eq!(pag.default_start, 0.0);
            assert_eq!(pag.default_stop, 1.0);
            assert_eq!(pag.recommended_scale, 1.5);
            assert_eq!(pag.max_scale, 15.0);
            pag.validate_definition().unwrap();
        }

        // Zero-scale PAG is a strict no-op, while out-of-range layers remain rejected.
        let caps = &base.capabilities;
        let zero_req = GenerationRequest {
            prompt: "a fox".into(),
            features: mlx_gen::gen_core::FeatureParams {
                pag: Some(mlx_gen::gen_core::PagConfig {
                    scale: 0.0,
                    layers: Some(vec![30]),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(validate_request(MODEL_ID, caps, &zero_req).is_ok());
        assert!(mlx_gen::gen_core::resolve_pag(
            caps.pag.as_ref(),
            MODEL_ID,
            zero_req.effective_pag().unwrap()
        )
        .unwrap()
        .is_none());

        let oob_req = GenerationRequest {
            prompt: "a fox".into(),
            features: mlx_gen::gen_core::FeatureParams {
                pag: Some(mlx_gen::gen_core::PagConfig {
                    scale: 0.0,
                    layers: Some(vec![60]),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(validate_request(MODEL_ID, caps, &oob_req).is_err());

        let active = mlx_gen::gen_core::resolve_pag(
            caps.pag.as_ref(),
            MODEL_ID,
            Some(&mlx_gen::gen_core::PagConfig {
                scale: 1.5,
                ..Default::default()
            }),
        )
        .unwrap()
        .unwrap();
        active
            .execution_report(20)
            .validate_with_capability(caps.pag.as_ref().unwrap())
            .unwrap();
    }

    #[test]
    fn previous_evaluation_reports_f32_retained_estimate_bytes() {
        use mlx_gen::gen_core::sampling::{
            FlowModelSampling, Solver, SolverRunState, TimestepConvention,
        };
        use mlx_gen::gen_core::{EstimateSource, EvaluationKind, LowResStartSpec};
        use mlx_gen::sampler::MlxLatentOps;

        let req = GenerationRequest {
            prompt: "a fox in the forest".into(),
            width: 512,
            height: 512,
            seed: Some(42),
            steps: Some(4),
            sampler: Some("euler".into()),
            features: mlx_gen::gen_core::FeatureParams {
                low_res_start: Some(
                    LowResStartSpec::new(2, Some(0.5))
                        .with_estimate_source(EstimateSource::PreviousEvaluation),
                ),
                ..Default::default()
            },
            ..Default::default()
        };
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let registry = crate::register_providers(mlx_gen::gen_core::ProviderRegistryBuilder::new())
            .build()
            .unwrap();
        let plan = registry
            .compile_render_plan(MODEL_ID, &spec, &req)
            .unwrap()
            .unwrap();
        let (width, height) = plan.phase_output_size(0);
        let noise = create_noise(42, width, height).unwrap();
        let sigmas = plan.denoise_sigmas();
        let mut state = SolverRunState::new(Solver::Euler, sigmas);
        state
            .configure_low_res_start(plan.low_res_start().unwrap())
            .unwrap();
        let _ = Solver::Euler
            .boxed::<MlxLatentOps>()
            .sample_span(
                &MlxLatentOps,
                &FlowModelSampling::new(TimestepConvention::Sigma),
                &mut |x, _| Ok(x.clone()),
                noise,
                sigmas,
                42,
                plan.denoise_spans()[0].clone(),
                &mut state,
            )
            .unwrap();
        let retained = state.take_captured_primary_estimate(1).unwrap().latent;
        assert_eq!(
            retained.shape(),
            vec![1, (width / 16 * (height / 16)) as i32, 64]
        );
        assert_eq!(retained.dtype(), mlx_rs::Dtype::Float32);

        let estimate = low_res_start_report(&plan)
            .unwrap()
            .unwrap()
            .estimate_provenance;
        assert_eq!(estimate.evaluation_kind, EvaluationKind::GuidedPrimaryX0);
        assert_eq!(estimate.dtype, "f32");
        assert_eq!(
            estimate.retained_primary_estimate_bytes,
            retained.nbytes() as u64
        );
    }

    #[test]
    fn tier0_render_plan_and_low_res_start_conformance() {
        use mlx_gen::gen_core::{FeatureInapplicabilityCode, LowResStartSpec};

        let mut builder = mlx_gen::gen_core::ProviderRegistryBuilder::new();
        builder = crate::register_providers(builder);
        let registry = builder.build().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()))
            .with_offload_policy(OffloadPolicy::Sequential);

        let t2i_req = GenerationRequest {
            prompt: "a fox in the forest".into(),
            width: 1024,
            height: 1024,
            steps: Some(20),
            seed: Some(42),
            features: mlx_gen::gen_core::FeatureParams {
                low_res_start: Some(LowResStartSpec::new(7, Some(0.5))),
                ..Default::default()
            },
            ..Default::default()
        };
        let plan = registry
            .compile_render_plan(MODEL_ID, &spec, &t2i_req)
            .unwrap()
            .expect("qwen_image T2I low_res_start plan must compile");
        assert_eq!(plan.phase_output_size(0), (512, 512));
        assert_eq!(plan.phase_output_size(1), (1024, 1024));
        assert_eq!(plan.denoise_spans(), vec![0..7, 7..20]);

        let img2img_req = GenerationRequest {
            prompt: "a fox in the forest".into(),
            width: 1024,
            height: 1024,
            steps: Some(20),
            seed: Some(42),
            conditioning: vec![Conditioning::Reference {
                image: mlx_gen::Image {
                    width: 64,
                    height: 64,
                    pixels: vec![128; 64 * 64 * 3],
                },
                strength: Some(0.5),
            }],
            features: mlx_gen::gen_core::FeatureParams {
                low_res_start: Some(LowResStartSpec::new(4, Some(0.5))),
                ..Default::default()
            },
            ..Default::default()
        };
        let img2img_plan = registry
            .compile_render_plan(MODEL_ID, &spec, &img2img_req)
            .unwrap()
            .expect("qwen_image img2img low_res_start plan must compile");
        assert_eq!(img2img_plan.phase_output_size(0), (512, 512));
        assert_eq!(img2img_plan.phase_output_size(1), (1024, 1024));
        assert_eq!(img2img_plan.denoise_spans(), vec![0..4, 4..10]);

        let base_app = registry
            .route_feature_applicability(MODEL_ID)
            .expect("qwen_image applicability");
        assert!(base_app["low_res_start"].applicable);

        let edit_app = registry
            .route_feature_applicability(crate::model_edit::MODEL_ID)
            .expect("qwen_image_edit applicability");
        assert!(
            !edit_app["low_res_start"].applicable,
            "mlx qwen_image_edit must fail closed until runtime low_res_start is proven"
        );
        assert!(
            edit_app["low_res_start"].reasons.iter().any(|r| {
                r.code == FeatureInapplicabilityCode::ConditioningBoundaryProofMissing
            }),
            "mlx qwen_image_edit must report ConditioningBoundaryProofMissing: {:?}",
            edit_app["low_res_start"].reasons
        );

        let control_app = registry
            .route_feature_applicability(crate::model_control::MODEL_ID)
            .expect("qwen_image_control applicability");
        assert!(
            !control_app["low_res_start"].applicable,
            "mlx qwen_image_control must fail closed until runtime low_res_start is proven"
        );
        assert!(
            control_app["low_res_start"].reasons.iter().any(|r| {
                r.code == FeatureInapplicabilityCode::ConditioningBoundaryProofMissing
            }),
            "mlx qwen_image_control must report ConditioningBoundaryProofMissing: {:?}",
            control_app["low_res_start"].reasons
        );
    }
}
