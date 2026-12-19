//! # candle-gen-anima
//!
//! The **Anima** provider crate for [`candle-gen`](candle_gen) — the candle (Windows/CUDA) sibling of
//! `mlx-gen-anima` (epic 10512, sc-10525). Three variants share **one architecture** and differ only
//! in the DiT weights file:
//! - **`anima_base`** — the base model (30 steps, CFG 4.5),
//! - **`anima_aesthetic`** — the aesthetic fine-tune (30 steps, CFG 4.5),
//! - **`anima_turbo`** — the merged CFG-free few-step student (10 steps, CFG 1.0).
//!
//! ## Architecture (transcribed from the MLX port; no candle-transformers reference)
//! - **DiT** — the **Cosmos-Predict2** `CosmosTransformer3DModel` (28 layers, hidden 2048 = 16×128,
//!   patch `(1,2,2)`, adaLN-LoRA 256, 3-axis NTK RoPE `rope_scale (1,4,4)`, `concat_padding_mask` ⇒
//!   **17-channel** patch-embed input) — [`transformer::CosmosDiT`].
//! - **Text conditioner** — the **`AnimaTextConditioner`** (bundled under `{prefix}.llm_adapter.*`):
//!   `nn.Embedding(32128, 1024)` over T5 ids → 6 × [self-attn → cross-attn into Qwen3 states → GELU
//!   MLP] → out_proj + RMSNorm, right-padded to **512** — [`conditioner::AnimaTextConditioner`].
//! - **Text encoder** — **Qwen3-0.6B base** (`last_hidden_state`, GQA 16/8 handled with `repeat_kv`) —
//!   [`text_encoder::AnimaQwen3`].
//! - **VAE** — the **Qwen-Image** `AutoencoderKLQwenImage`, reusing [`vae::QwenVae`] (from
//!   `candle-gen-qwen-image`) via the original→diffusers key rename [`vae::convert_vae_key`].
//! - **Scheduler** — `FlowMatchEulerDiscreteScheduler` static `shift=3.0`, `sigmas = linspace(1, 1/N, N)`
//!   ([`pipeline::anima_sigmas`]); default solver the recommended `er_sde` (sc-10519), carried by the
//!   `441ecec` gen-core pin ([`pipeline::DEFAULT_SAMPLER`]).
//!
//! **`backend = "candle"`, `mac_only = false`** — this crate is what lets the manifest drop the
//! `macOnly: true` gate the MLX-only port carried (sc-10523 wires it worker-side).
//!
//! **Surface:** txt2img at the single-file dense checkpoint, with **LoRA/LoKr injection** (448 DiT + 60
//! conditioner targets folded at load, stacked + mixed, strict routing — [`adapters`]). Q4/Q8 candle
//! quant tiers are the counterpart of MLX sc-10517 (see the `quant` gap note in [`loader`]).

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_gen::candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_gen::candle_core::Tensor, ()>::Err(()));
};

pub mod adapt;
pub mod adapters;
pub mod conditioner;
pub mod config;
pub mod loader;
pub mod memory_strategy;
pub mod nn;
pub mod pipeline;
pub mod weight_plan;
// Per-step latent previews (epic 16948, sc-16953). Anima carries no fit of its own: it reuses the
// `candle-gen-qwen-image` QwenVae constants unchanged, because its VAE tensors are bit-identical to
// the file that fit was measured against. This module owns only the 5-D Cosmos → `[1, C, h, w]`
// layout adaptation.
pub mod preview;
pub mod rope;
pub mod text_encoder;
pub mod tokenizer;
pub mod training;
pub mod transformer;
pub mod vae;

pub use conditioner::AnimaTextConditioner;
pub use config::{ConditionerConfig, DitConfig, Qwen3Config, Variant, RES_MULTIPLE};
pub use loader::{detect_dit_prefix, AnimaComponents};
pub use pipeline::{anima_sigmas, AnimaPipeline, GenOptions, DEFAULT_SAMPLER};
pub use text_encoder::AnimaQwen3;
pub use transformer::{AnimaNag, CosmosDiT};
pub use vae::{load_vae, QwenVae};

use std::sync::Arc;

use candle_gen::candle_core::Device;
use candle_gen::gen_core::{
    self, GenerationOutput, GenerationRequest, Generator, LoadSpec, Modality, ModelDescriptor,
    Progress, Quant,
};

/// The candle quant tiers Anima advertises — Q4 + Q8 (the counterpart of MLX sc-10517). The DiT loads
/// packed (dequant-dense per step, CPU-capable); the conditioner / Qwen3 TE / VAE stay dense bf16.
const ANIMA_QUANTS: &[Quant] = &[Quant::Q4, Quant::Q8];

const MAX_COUNT: u32 = 8;
const RES_MIN: u32 = 512;
/// Above ~1920 px/side the Cosmos RoPE would index out of its trained range; `rope.rs` **rejects**
/// such a request rather than clamping. The shipped ceiling is 1536² (post-patch 96 < the 120-position
/// max_size), so the guard is unreachable via the normal path. See [`crate::rope`].
pub(crate) const RES_MAX: u32 = 1536;

/// Extra activation geometry of NAG on the Cosmos-Predict2 DiT text cross-attention: the 2048-wide
/// trunk with its 8192-wide MLP, the 512-token, 1024-wide conditioner output, and one token per 16
/// pixels (VAE ×8, patch 2). Mirrors `mlx-gen-anima`.
pub const ANIMA_NAG_WORKSPACE: gen_core::NagWorkspace = gen_core::NagWorkspace {
    hidden_size: 2048,
    intermediate_size: 8192,
    text_embedding_width: 1024,
    max_text_tokens: 512,
    max_edit_text_tokens: 512,
    activation_element_bytes: 4,
    image_patch_edge: 16,
};

/// NAG on an Anima variant: classifier-free guidance (the variant's default) must be off (1.0).
pub fn anima_nag_capability(variant: Variant) -> gen_core::NagCapability {
    gen_core::NagCapability::new(variant.default_guidance(), 1.0)
        .with_workspace(ANIMA_NAG_WORKSPACE)
}

/// Primary typed route declaration for a Candle Anima variant (`SW-6979`, `REG-1`).
pub(crate) fn route_for(variant: Variant) -> gen_core::RouteRecord {
    let (route_label, bindings) = match variant {
        Variant::Base => (
            "anima-base",
            gen_core::RouteBindings::generator(descriptor_base, load_base)
                .with_render_plan(|spec, req| compile_variant_plan(Variant::Base, spec, req))
                .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
                .with_memory_runtime_facts(memory_strategy::runtime_facts)
                .with_memory_registration(memory_strategy::BASE_MEMORY_REGISTRATION)
                .with_memory_execution_registration(BASE_MEMORY_EXECUTION),
        ),
        Variant::Aesthetic => (
            "anima-aesthetic",
            gen_core::RouteBindings::generator(descriptor_aesthetic, load_aesthetic)
                .with_render_plan(|spec, req| compile_variant_plan(Variant::Aesthetic, spec, req))
                .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
                .with_memory_runtime_facts(memory_strategy::runtime_facts)
                .with_memory_registration(memory_strategy::AESTHETIC_MEMORY_REGISTRATION)
                .with_memory_execution_registration(AESTHETIC_MEMORY_EXECUTION),
        ),
        Variant::Turbo => (
            "anima-turbo",
            gen_core::RouteBindings::generator(descriptor_turbo, load_turbo)
                .with_render_plan(|spec, req| compile_variant_plan(Variant::Turbo, spec, req))
                .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
                .with_memory_runtime_facts(memory_strategy::runtime_facts)
                .with_memory_registration(memory_strategy::TURBO_MEMORY_REGISTRATION)
                .with_memory_execution_registration(TURBO_MEMORY_EXECUTION),
        ),
    };

    gen_core::RouteRecord {
        route_id: variant.id(),
        family: "anima",
        backend: "candle",
        modality: Modality::Image,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new(
                    "qwen3_0_6b",
                    Some(512),
                )],
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                kinds: vec![],
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: true,
                modules: vec![],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                // Rectified-flow over the unified curated-sampler framework (epic 7114). The native
                // default (req.sampler == None) is the recommended er_sde solver; the full curated
                // menu is advertised.
                samplers: candle_gen::curated_sampler_names(),
                schedulers: candle_gen::curated_scheduler_names(),
                guidance_methods: vec![],
                supports_guidance: true,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                requires_sigma_shift: true,
                supports_h3_image_sampler: false,
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("cosmos_predict2_dit")
                    .with_low_res_start()
                    .with_nag(anima_nag_capability(variant)),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("qwen_vae"),
                output_latent_space: Some(&candle_gen::gen_core::QWEN_KREA_Z16_LATENT_SPACE),
                tiling_law: Some(&candle_gen::gen_core::QWEN_IMAGE_TILING_LAW),
                pixel_stride: Some(RES_MULTIPLE),
                token_width: Some(64),
                supports_diffusion_decoder: false,
                ..Default::default()
            },
            upsamplers: gen_core::UpsamplerSurface::default(),
            // LoRA/LoKr injection is wired (the candle counterpart of MLX sc-10521): every trained
            // adapter's 448 DiT + 60 conditioner targets fold at load, stacked + mixed, strict
            // routing (`adapters::apply_anima_adapters`). Weight-level fold, validated bit-exact on
            // CPU.
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::FusedMerge,
            )
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "anima-candle",
                "transformer",
                gen_core::adapter_routing::families::anima_alias_table(),
                true,
            )),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["qwen3_0_6b", "anima_conditioner"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["cosmos_predict2_dit"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["qwen_vae"],
                        false,
                    ),
                ],
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                // Q4 + Q8 (the candle counterpart of MLX sc-10517): the DiT packed-detects and runs
                // the dequant-dense forward (CPU-capable — NOT the CUDA-only int8 fast GEMM);
                // conditioner / Qwen3 TE / VAE stay dense bf16.
                supported_quants: ANIMA_QUANTS,
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::anima_weight_plan(&format!(
                    "{}_candle",
                    variant.id()
                ))),
                ..Default::default()
            },
            memory_contract: Some(memory_strategy::memory_contract_spec(route_label)),
            output: gen_core::OutputSurface {
                // Per-step latent previews: wired by sc-16953 for all three variants at once — they
                // share one render lane and differ only in the DiT weights file — and advertised
                // behind the source-verified bidirectional guard in `candle-gen-catalog` (sc-16951).
                preview: gen_core::PreviewSupport::LatentProjection,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: RES_MIN,
            max_size: RES_MAX,
            size_floor: gen_core::SizeFloor::RangeChecked,
            supported_steps: gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: MAX_COUNT,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(variant.default_steps()),
            guidance: Some(variant.default_guidance()),
            sampler: Some(DEFAULT_SAMPLER),
            schedule: None,
            shift: Some(config::SIGMA_SHIFT),
            strength: None,
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings,
    }
}

/// Build the descriptor for a variant, computed from `route_for`.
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

/// A loaded Anima generator: the cached descriptor + variant + lazily-built pipeline (mirrors the
/// candle-gen-qwen-image lazy component cache).
pub struct Anima {
    descriptor: ModelDescriptor,
    variant: Variant,
    device: Device,
    /// LoRA/LoKr adapters to bake onto the DiT + conditioner at pipeline build (empty for the plain
    /// model). Captured at load; folded lazily when the pipeline is first assembled.
    adapters: Vec<gen_core::AdapterSpec>,
    /// The physical numeric tier is derived from the loaded DiT header before any components are
    /// materialized; it is the generator-side admission identity.
    memory_tier: gen_core::MemoryNumericTier,
    /// The request-scoped owner keeps the warm resident pipeline correct after a staged request:
    /// staging evicts it, and a subsequent resident request rebuilds the exact same variant.
    residency: candle_gen::Residency<AnimaTextPhase, AnimaHeavyPhase>,
    armed_stream_window: Arc<std::sync::atomic::AtomicUsize>,
    memory_contract: Option<gen_core::MemoryProviderContract>,
    loaded_spec: LoadSpec,
}

enum AnimaTextPhase {
    Resident(Arc<AnimaPipeline>),
    Staged(Box<loader::AnimaConditioningComponents>),
}

enum AnimaHeavyPhase {
    Resident(Arc<AnimaPipeline>),
    Staged(Box<loader::AnimaRenderComponents>),
}

pub fn load_base(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    load_variant(spec, Variant::Base)
}
pub fn load_aesthetic(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    load_variant(spec, Variant::Aesthetic)
}
pub fn load_turbo(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    load_variant(spec, Variant::Turbo)
}

fn load_variant(spec: &LoadSpec, variant: Variant) -> gen_core::Result<Box<dyn Generator>> {
    let id = variant.id();
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{id}: candle Anima is txt2img only (no control / IP-adapter)"
        )));
    }
    // A Q4/Q8 tier is a **pre-packed** snapshot (the worker points `spec.weights` at it; the DiT
    // packed-detects it at load). LoRA/LoKr on a packed tier is now wired (sc-10640): the loader builds
    // the packed model and installs each adapter as a **forward-time residual** (`y = xW_packed +
    // scale·(xA)B`, epic 10043 prior art) rather than folding into the codes — so no rejection here. The
    // dense-checkpoint fold and the packed residual are both handled in `loader::AnimaComponents::load`
    // (a LoKr/LoHa on a packed tier still errors, in the loader — sc-10713).
    //
    // A requested Q4/Q8 tier MUST be an actually-packed checkpoint (u32 codes + `.scales`). Anima ships
    // no packed tier yet, and `lin()` packed-detects PER-TENSOR — so a `quantize = Q8` request against a
    // DENSE DiT would silently build bf16 and return success (a tier downgrade the caller never sees).
    // Assert the DiT is packed; otherwise reject naming the requested tier and what was found. Same
    // runtime-lie class as sc-10515 (advertising a tier the load can't honor).
    let physical_quant =
        loader::dit_quant_tier(&spec.weights, variant).map_err(gen_core::Error::from)?;
    match (spec.quantize, physical_quant) {
        (None, None) => {}
        (Some(requested), Some(actual)) if requested == actual => {}
        (Some(requested), None) => {
            return Err(gen_core::Error::Unsupported(format!(
                "{id}: {requested:?} tier requested but the DiT checkpoint is DENSE (no packed `.scales` tensors)"
            )));
        }
        (Some(requested), Some(actual)) => {
            return Err(gen_core::Error::Unsupported(format!(
                "{id}: {requested:?} tier requested but the physical DiT codes are {actual:?}"
            )));
        }
        (None, Some(actual)) => {
            return Err(gen_core::Error::Unsupported(format!(
                "{id}: physical DiT codes are {actual:?}, but LoadSpec selected the dense tier"
            )));
        }
    }
    let memory_tier = memory_strategy::resolved_numeric_tier(spec, physical_quant)?;
    // LoRA/LoKr adapters (`spec.adapters`) are accepted — folded onto the DiT + conditioner when the
    // pipeline is assembled (`adapters::apply_anima_adapters`).
    let root = spec.weights.clone();
    let device = candle_gen::default_device().map_err(gen_core::Error::from)?;
    let resident_root = root.clone();
    let resident_device = device.clone();
    let resident_adapters = spec.adapters.clone();
    let text_root = root.clone();
    let text_device = device.clone();
    let heavy_root = root.clone();
    let heavy_device = device.clone();
    let staged_adapters = spec.adapters.clone();
    let armed_stream_window = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let heavy_stream_window = armed_stream_window.clone();
    let residency = candle_gen::Residency::request_scoped_with_resident_cancelable(
        move |_| {
            let pipeline = AnimaPipeline::from_source(
                &resident_root,
                variant,
                &resident_device,
                &resident_adapters,
            )
            .map(Arc::new)?;
            Ok((
                AnimaTextPhase::Resident(pipeline.clone()),
                AnimaHeavyPhase::Resident(pipeline),
            ))
        },
        move |_, cancel| {
            candle_gen::check_cancel(cancel)?;
            if !staged_adapters.is_empty() {
                return Err(candle_gen::CandleError::Msg(
                    "anima: staged residency does not support adapter overlays".to_owned(),
                ));
            }
            loader::AnimaConditioningComponents::load(&text_root, variant, &text_device)
                .map(Box::new)
                .map(AnimaTextPhase::Staged)
        },
        move |_, _, cancel| {
            candle_gen::check_cancel(cancel)?;
            let window = heavy_stream_window.load(std::sync::atomic::Ordering::Acquire);
            let loaded = if window > 0 {
                loader::AnimaRenderComponents::load_streamed(
                    &heavy_root,
                    variant,
                    &heavy_device,
                    window,
                )?
            } else {
                loader::AnimaRenderComponents::load(&heavy_root, variant, &heavy_device)?
            };
            Ok(AnimaHeavyPhase::Staged(Box::new(loaded)))
        },
    );
    #[cfg(any(feature = "cuda", test))]
    let memory_contract = Some(memory_strategy::contract(id, spec)?);
    #[cfg(not(any(feature = "cuda", test)))]
    let memory_contract = None;
    Ok(Box::new(Anima {
        descriptor: descriptor_for(variant),
        variant,
        device,
        adapters: spec.adapters.clone(),
        memory_tier,
        residency,
        armed_stream_window,
        memory_contract,
        loaded_spec: spec.clone(),
    }))
}

impl Generator for Anima {
    fn generate_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        let plan = compile_trajectory_for(self.variant, req)?.bind_load(&self.loaded_spec);
        self.generate_planned_with_execution(req, &plan, None, None, on_progress)
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        self.memory_contract.as_ref()
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        self.memory_contract
            .as_ref()
            .map_or(gen_core::MemorySafetyDecision::Accept, |contract| {
                memory_strategy::loaded_safety_check(
                    gen_core::adapter_stack_identity(&self.adapters).as_deref(),
                    self.memory_tier,
                    contract,
                    context,
                )
            })
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        let Some(contract) = self.memory_contract.as_ref() else {
            return Ok(None);
        };
        let decision = self.memory_strategy_safety_check(context);
        memory_strategy::prepare_execution(
            self.descriptor.id,
            self.device.clone(),
            contract,
            context,
            decision,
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
        self.generate_with_report(req, on_progress)?
            .output
            .ok_or_else(|| {
                gen_core::Error::Msg(format!(
                    "{}: generation completed without output",
                    self.descriptor.id
                ))
            })
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let plan = compile_trajectory_for(self.variant, req)?.bind_load(&self.loaded_spec);
        self.generate_planned_with_memory_execution(req, &plan, None, None, on_progress)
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
        self.generate_planned_inner(req, plan, execution, observer, on_progress)
    }

    fn generate_planned_with_execution(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_planned_with_execution(
            self,
            req,
            plan,
            execution,
            observer,
            on_progress,
            || {
                candle_gen::execution::unobserved_adapters(
                    self.adapters.len(),
                    "candle-gen-anima/src/lib.rs",
                );
            },
        )
    }
}

impl Anima {
    fn generate_planned_inner(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&gen_core::RenderLoadBinding::from_spec(&self.loaded_spec))?;
        validate_request(&self.descriptor, req)?;
        let guidance = plan.guidance();
        candle_gen::execution::policy("anima/lib/guidance", format!("{guidance:?}").into());
        let nag = self.descriptor.capabilities.resolve_nag(req)?.cloned();
        // NAG replaces classifier-free guidance: its capability admits only guidance 1.0, where the
        // CFG blend is the conditional prediction, so the unconditional forward is not run.
        let cfg_on = nag.is_none() && (self.variant.uses_cfg() || guidance != 1.0);
        candle_gen::execution::policy("anima/lib/cfg_on", format!("{cfg_on:?}").into());
        let negative = req.negative_prompt.clone().unwrap_or_default();

        let effective_memory = execution
            .and_then(|exec| exec.effective_memory_for(req))
            .or(req.memory)
            .unwrap_or_default();
        let stage_residency = effective_memory.stage_residency;
        candle_gen::execution::policy(
            "anima/lib/stage_residency",
            format!("{stage_residency:?}").into(),
        );
        if stage_residency && !self.adapters.is_empty() {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: staged residency refuses LoRA/LoKr overlays because their conditioner and DiT loads are one atomic artifact",
                self.descriptor.id
            )));
        }
        let resolved_memory = memory_strategy::resolve_request_memory_options(
            self.descriptor.id,
            &effective_memory,
            !self.adapters.is_empty(),
        )?;
        let mut default_observer = match (observer.is_none(), execution) {
            (true, Some(exec)) => Some(
                exec.observer()
                    .with_decode_validator(memory_strategy::decode_validator(self.descriptor.id)),
            ),
            _ => None,
        };
        let active_observer: Option<&mut dyn gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn gen_core::PhaseObserver),
        };
        let run = gen_core::RenderRun::with_phase_observer(plan, &req.cancel, active_observer);
        struct StreamWindowGuard<'a>(&'a std::sync::atomic::AtomicUsize);
        impl Drop for StreamWindowGuard<'_> {
            fn drop(&mut self) {
                self.0.store(0, std::sync::atomic::Ordering::Release);
            }
        }
        self.armed_stream_window.store(
            resolved_memory.stream_window_size.unwrap_or(0),
            std::sync::atomic::Ordering::Release,
        );
        let _stream_guard = StreamWindowGuard(&self.armed_stream_window);
        let driver = self.residency.stage_driver(
            execution,
            memory_strategy::anima_component_lifetimes(),
            stage_residency,
            false,
        )?;
        let (images, adapter_reports) = driver.run_two_phase(
            &req.cancel,
            req.use_pid(),
            on_progress,
            |text| {
                run.begin_conditioning()
                    .map_err(candle_gen::CandleError::from)?;
                match text {
                    AnimaTextPhase::Resident(pipeline) => {
                        let cond = pipeline.encode_prompt(&req.prompt)?;
                        let uncond = cfg_on
                            .then(|| pipeline.encode_prompt(&negative))
                            .transpose()?;
                        let nag = nag
                            .as_ref()
                            .map(|config| {
                                Ok::<_, candle_gen::CandleError>(AnimaNag::new(
                                    pipeline.encode_prompt(&config.negative_prompt)?,
                                    config.clone(),
                                ))
                            })
                            .transpose()?;
                        Ok((cond, uncond, nag))
                    }
                    AnimaTextPhase::Staged(components) => {
                        let cond =
                            AnimaPipeline::encode_staged(components, &self.device, &req.prompt)?;
                        let uncond = cfg_on
                            .then(|| {
                                AnimaPipeline::encode_staged(components, &self.device, &negative)
                            })
                            .transpose()?;
                        let nag = nag
                            .as_ref()
                            .map(|config| {
                                Ok::<_, candle_gen::CandleError>(AnimaNag::new(
                                    AnimaPipeline::encode_staged(
                                        components,
                                        &self.device,
                                        &config.negative_prompt,
                                    )?,
                                    config.clone(),
                                ))
                            })
                            .transpose()?;
                        Ok((cond, uncond, nag))
                    }
                }
            },
            |_| {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                )
            },
            |heavy, (cond, uncond, nag_text), progress| {
                run.end_conditioning()
                    .map_err(candle_gen::CandleError::from)?;
                match heavy {
                    AnimaHeavyPhase::Resident(pipeline) => AnimaPipeline::render_encoded_planned(
                        pipeline.components(),
                        &self.device,
                        &run,
                        &cond,
                        uncond.as_ref(),
                        nag_text.as_ref(),
                        resolved_memory.decode_tiling.as_ref(),
                        resolved_memory.attn_scores_budget,
                        &req.preview,
                        &req.cancel,
                        progress,
                    )
                    .map(|images| {
                        (
                            images,
                            pipeline
                                .components()
                                .adapter_report
                                .as_ref()
                                .map_or_else(Vec::new, |report| report.per_adapter.clone()),
                        )
                    }),
                    AnimaHeavyPhase::Staged(components) => AnimaPipeline::render_encoded_planned(
                        components.as_ref(),
                        &self.device,
                        &run,
                        &cond,
                        uncond.as_ref(),
                        nag_text.as_ref(),
                        resolved_memory.decode_tiling.as_ref(),
                        resolved_memory.attn_scores_budget,
                        &req.preview,
                        &req.cancel,
                        progress,
                    )
                    .map(|images| (images, Vec::new())),
                }
            },
        )?;
        let mut report = gen_core::GenerationReport::from_output(GenerationOutput::Images(images));
        report.adapter_apply_reports = adapter_reports;
        let (dt_label, dt_bytes) = match self.memory_tier.precision {
            gen_core::Precision::Fp32 => ("f32", 4),
            gen_core::Precision::Bf16 => ("bf16", 2),
        };
        report.low_res_start =
            plan.low_res_start_execution_report(dt_label, dt_bytes, "base_dit")?;
        report.nag = nag
            .filter(|_| plan.executed_steps() > 0)
            .map(|config| config.execution_report(plan.executed_steps() as u32));
        Ok(report)
    }
}

/// Capability-driven request validation (testable without loaded weights): non-empty prompt, size a
/// multiple of 16, on top of the shared [`Capabilities::validate_request`] floor.
pub(crate) fn validate_request(
    desc: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<()> {
    let id = desc.id;
    if req.source_image.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{id}: source_image is not supported on this route"
        )));
    }
    if req.prompt.is_empty() {
        return Err(gen_core::Error::Msg(format!(
            "{id}: prompt must not be empty"
        )));
    }
    // Reject an explicit `steps: Some(0)` loudly: `anima_sigmas` clamps `steps.max(1)`, so a 0 silently
    // becomes a single-step render rather than the fast typed error its sibling bespoke lanes give
    // (`reject_zero_steps`, sc-9016, F-032; swept here by sc-11182, F-102). A `None` legitimately falls
    // through to `variant.default_steps()`.
    if req.steps == Some(0) {
        return Err(gen_core::Error::Msg(format!(
            "{id}: steps must be >= 1 (an explicit 0 renders a single step of undenoised noise)"
        )));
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
        return Err(gen_core::Error::Msg(format!(
            "{id}: a negative prompt requires guidance != 1.0"
        )));
    }
    if !req.width.is_multiple_of(RES_MULTIPLE) || !req.height.is_multiple_of(RES_MULTIPLE) {
        return Err(gen_core::Error::Msg(format!(
            "{id}: {}x{} must be a multiple of {RES_MULTIPLE}",
            req.width, req.height
        )));
    }
    if let Some(low_res) = &req.features.low_res_start {
        let sigmas = pipeline::resolved_sigmas(variant, req)?;
        low_res.resolve_for_descriptor(desc, req, sigmas.len().saturating_sub(1), RES_MULTIPLE)?;
    }
    Ok(())
}

/// Compile the weights-free Anima trajectory for `variant` and `req`.
pub fn compile_trajectory_for(
    variant: Variant,
    req: &GenerationRequest,
) -> gen_core::Result<gen_core::RenderPlan> {
    let descriptor = descriptor_for(variant);
    validate_request(&descriptor, req)?;
    let sigmas = pipeline::resolved_sigmas(variant, req)?;
    let executed_steps = sigmas.len().saturating_sub(1);
    let guidance = req.guidance.unwrap_or(variant.default_guidance());
    gen_core::RenderPlan::base_image(
        &descriptor,
        req,
        gen_core::render::PackedImagePass {
            pixel_stride: RES_MULTIPLE,
            token_width: 64,
            sampler: req.sampler.as_deref().unwrap_or(DEFAULT_SAMPLER),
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
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    let id = variant.id();
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{id}: candle Anima is txt2img only (no control / IP-adapter)"
        )));
    }
    if req.use_pid() {
        return Err(gen_core::Error::Unsupported(format!(
            "{id}: anima has no PiD decoder"
        )));
    }
    compile_trajectory_for(variant, req)
        .map(|plan| plan.bind_load(spec))
        .map(Some)
}

/// Add all Candle Anima providers to an explicit media registry builder via one-call
/// [`ProviderRegistryBuilder::register_route`](candle_gen::gen_core::ProviderRegistryBuilder::register_route)
/// (`SW-6979`, `REG-1`).
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    // Registration is unconditional: none of these surfaces needs a CUDA device to *construct*, and
    // gating them on `cuda` hid the whole memory-behavior seam from every CPU conformance config.
    registry
        .register_route(route_for(Variant::Base))
        .register_route(route_for(Variant::Aesthetic))
        .register_route(route_for(Variant::Turbo))
        .register_trainer(training::TRAINER_REGISTRATION)
}

/// Register the weights-free contracts on non-CUDA catalog builds and the executable contracts on
/// CUDA builds.  The three ids deliberately receive independent registrations: they share code but
/// have distinct checkpoint, tier, mode, and calibration identities.
pub fn register_memory_contract_surfaces(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_memory_strategy(memory_strategy::BASE_MEMORY_REGISTRATION)
        .register_memory_strategy(memory_strategy::AESTHETIC_MEMORY_REGISTRATION)
        .register_memory_strategy(memory_strategy::TURBO_MEMORY_REGISTRATION)
        .register_memory_execution(BASE_MEMORY_EXECUTION)
        .register_memory_execution(AESTHETIC_MEMORY_EXECUTION)
        .register_memory_execution(TURBO_MEMORY_EXECUTION)
}

const BASE_MEMORY_EXECUTION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: "anima_base",
        valid_fixtures: memory_strategy::registered_valid_fixture,
        prepare_execution: |spec, contract, context| {
            memory_strategy::registered_prepare_execution("anima_base", spec, contract, context)
        },
    };

const AESTHETIC_MEMORY_EXECUTION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: "anima_aesthetic",
        valid_fixtures: memory_strategy::registered_valid_fixture,
        prepare_execution: |spec, contract, context| {
            memory_strategy::registered_prepare_execution(
                "anima_aesthetic",
                spec,
                contract,
                context,
            )
        },
    };

const TURBO_MEMORY_EXECUTION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: "anima_turbo",
        valid_fixtures: memory_strategy::registered_valid_fixture,
        prepare_execution: |spec, contract, context| {
            memory_strategy::registered_prepare_execution("anima_turbo", spec, contract, context)
        },
    };

/// Build the complete explicit Candle Anima provider catalog.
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

        assert_eq!(explicit, ["anima_base", "anima_aesthetic", "anima_turbo"]);
    }

    /// The memory-behavior seam used to sit behind `#[cfg(feature = "cuda")]`, so registry-level
    /// lifecycle conformance never saw it on any CPU config. Nothing here needs a CUDA device to
    /// construct, so every build must register all three.
    #[test]
    fn every_route_registers_its_memory_execution_on_a_non_cuda_build() {
        let registry = super::provider_registry().unwrap();
        let registered: Vec<&str> = registry
            .memory_execution_registrations()
            .map(|registration| registration.provider_id)
            .collect();

        assert_eq!(
            registered,
            ["anima_base", "anima_aesthetic", "anima_turbo"],
            "registration must not require a CUDA device"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(w: u32, h: u32) -> GenerationRequest {
        GenerationRequest {
            prompt: "an anime girl with silver hair, detailed".into(),
            width: w,
            height: h,
            ..Default::default()
        }
    }

    #[test]
    fn three_variants_registered_as_candle() {
        let registry = crate::provider_registry().unwrap();
        let descriptors: Vec<_> = registry
            .generators()
            .map(|entry| (entry.descriptor)())
            .collect();
        assert_eq!(
            descriptors
                .iter()
                .map(|descriptor| descriptor.id)
                .collect::<Vec<_>>(),
            ["anima_base", "anima_aesthetic", "anima_turbo"]
        );
        assert!(descriptors
            .iter()
            .all(|descriptor| descriptor.family == "anima" && descriptor.backend == "candle"));
    }

    #[test]
    fn descriptors_surface() {
        let b = descriptor_base();
        assert_eq!(b.id, "anima_base");
        assert_eq!(b.backend, "candle");
        assert_eq!(b.modality, Modality::Image);
        assert!(b.capabilities.supports_guidance);
        assert!(b.capabilities.supports_negative_prompt);
        assert!(b.capabilities.requires_sigma_shift);
        // The candle port removes the Mac-only gate.
        assert!(!b.capabilities.mac_only);
        // LoRA/LoKr injection is wired; Q4/Q8 tiers are advertised (packed-detect, dequant-dense).
        assert!(b.capabilities.supports_lora && b.capabilities.supports_lokr);
        assert_eq!(b.capabilities.supported_quants, &[Quant::Q4, Quant::Q8]);
        assert_eq!(b.capabilities.min_size, 512);
        assert_eq!(b.capabilities.max_size, 1536);
        // Per-step latent previews are wired for ALL THREE variants at once (sc-16953): they share one
        // `pipeline::AnimaPipeline::generate` render lane and differ only in the DiT weights file, so
        // there is no configuration in which one emits and another does not. Asserted per id rather
        // than once, because per id is the claim `candle-gen-catalog`'s bidirectional guard checks
        // against the sources.
        for descriptor in [
            descriptor_base(),
            descriptor_aesthetic(),
            descriptor_turbo(),
        ] {
            assert!(
                descriptor.capabilities.supports_preview,
                "{} must advertise per-step latent previews",
                descriptor.id
            );
        }
        // Turbo is the CFG-free merged student.
        let t = descriptor_turbo();
        assert!(t.capabilities.supports_guidance);
        assert!(t.capabilities.supports_negative_prompt);
        // The default flow solver (er_sde on the 441ecec gen-core pin) is a real curated sampler.
        assert_eq!(pipeline::DEFAULT_SAMPLER, "er_sde");
        assert!(
            b.capabilities.samplers.contains(&pipeline::DEFAULT_SAMPLER),
            "er_sde advertised in the curated menu (441ecec gen-core pin carries the ErSde solver)"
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
                                                                                  // Explicit `steps: Some(0)` is rejected (sc-11182, F-102) — it would otherwise clamp to a
                                                                                  // silent 1-step render in `anima_sigmas`; `None` (the default) is fine.
        let zero_steps = GenerationRequest {
            steps: Some(0),
            ..req(1024, 1024)
        };
        let err = validate_request(&descriptor_base(), &zero_steps).unwrap_err();
        assert!(err.to_string().contains("steps must be >= 1"), "{err}");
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
    }

    /// Write the sibling `text_encoders/` + `vae/` shards every real split_files root carries. The
    /// memory contract prices them (sc-20785 review), so a fixture without them is not a root.
    fn write_sibling_components(root: &std::path::Path) {
        use candle_gen::candle_core::{DType, Device, Tensor};
        for relative in [loader::TEXT_ENCODER_FILE, loader::VAE_FILE] {
            let path = root.join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            let mut m = std::collections::HashMap::new();
            // The VAE is priced over the decode half `vae::load_vae` reads, so the fixture's one
            // tensor must live in that namespace.
            let key = if relative == loader::VAE_FILE {
                "decoder.head.2.weight"
            } else {
                "x.weight"
            };
            m.insert(
                key.to_string(),
                Tensor::zeros((2, 2), DType::F32, &Device::Cpu).unwrap(),
            );
            candle_gen::candle_core::safetensors::save(&m, &path).unwrap();
        }
    }

    /// Write a minimal **dense** DiT split_files layout (one anchor tensor, NO `.scales` codes) so the
    /// quant-guard can header-detect it as dense. Returns the split_files root.
    fn write_dense_split_files(tmp: &tempfile::TempDir) -> std::path::PathBuf {
        use candle_gen::candle_core::{DType, Device, Tensor};
        let root = tmp.path().join("anima_quant_guard");
        let dm = root.join("diffusion_models");
        std::fs::create_dir_all(&dm).unwrap();
        write_sibling_components(&root);
        let mut m = std::collections::HashMap::new();
        m.insert(
            "net.x_embedder.proj.1.weight".to_string(),
            Tensor::zeros((2, 2), DType::F32, &Device::Cpu).unwrap(),
        );
        candle_gen::candle_core::safetensors::save(&m, dm.join(Variant::Base.dit_filename()))
            .unwrap();
        root
    }

    /// Write a minimal physically self-describing packed DiT layout. The code/scales shapes encode
    /// the requested Q4 or Q8 width at the canonical group size 64.
    fn write_packed_split_files(tmp: &tempfile::TempDir, quant: Quant) -> std::path::PathBuf {
        use candle_gen::candle_core::{DType, Device, Tensor};
        let root = tmp.path().join(format!("anima_packed_guard_{quant:?}"));
        let dm = root.join("diffusion_models");
        std::fs::create_dir_all(&dm).unwrap();
        write_sibling_components(&root);
        let mut m = std::collections::HashMap::new();
        let packed_columns = match quant {
            Quant::Q4 => 8,
            Quant::Q8 => 16,
            Quant::Nvfp4 | Quant::Fp8Rowwise => unreachable!("Anima does not advertise NVFP4"),
        };
        // `[out, in·bits/32]` codes + `[out, in/64]` scales derive the physical bit width.
        m.insert(
            "net.x_embedder.proj.1.weight".to_string(),
            Tensor::zeros((2, packed_columns), DType::U32, &Device::Cpu).unwrap(),
        );
        m.insert(
            "net.x_embedder.proj.1.scales".to_string(),
            Tensor::zeros((2, 1), DType::F32, &Device::Cpu).unwrap(),
        );
        m.insert(
            "net.x_embedder.proj.1.biases".to_string(),
            Tensor::zeros((2, 1), DType::F32, &Device::Cpu).unwrap(),
        );
        candle_gen::candle_core::safetensors::save(&m, dm.join(Variant::Base.dit_filename()))
            .unwrap();
        root
    }

    #[test]
    fn load_accepts_lora_and_packed_combo_but_rejects_quant_on_dense() {
        let tmp = tempfile::tempdir().unwrap();
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        let root = write_dense_split_files(&tmp);
        let base = gen_core::WeightsSource::Dir(root.clone());
        let lora_spec = || {
            vec![AdapterSpec::new(
                "/lora.safetensors".into(),
                1.0,
                AdapterKind::Lora,
            )]
        };

        // A plain LoRA load SUCCEEDS (lazily built; the fold happens at first generate). Advertising the
        // capability and then rejecting at load would be a lie.
        assert!(load_base(&LoadSpec::new(base.clone()).with_adapters(lora_spec())).is_ok());

        // A Q4/Q8 request against a DENSE checkpoint must be REJECTED at load, not silently downgraded to
        // bf16 and returned Ok (the sc-10525 blocker: a tier the load can't honor). The message names the
        // requested tier and that the DiT is dense.
        for q in [Quant::Q4, Quant::Q8] {
            let err = load_base(&LoadSpec::new(base.clone()).with_quant(q))
                .err()
                .expect("Q-tier on a dense DiT must error");
            let gen_core::Error::Unsupported(msg) = &err else {
                panic!("expected Unsupported, got {err:?}");
            };
            assert!(
                msg.contains(&format!("{q:?}")) && msg.contains("DENSE"),
                "message must name the tier + dense: {msg}"
            );
        }

        // Q8 + LoRA against a DENSE checkpoint still errors — but for the **tier-mismatch** reason (Q8 on
        // a dense DiT), NOT a packed+adapter combo rejection. That combo rejection was REMOVED in sc-10640
        // (the combo is now wired via forward-time residuals); the guard that fires here is the same dense
        // tier-mismatch as the no-adapter case above, so the message names DENSE.
        let dense_combo = LoadSpec::new(base.clone())
            .with_quant(Quant::Q8)
            .with_adapters(lora_spec());
        let gen_core::Error::Unsupported(msg) = load_base(&dense_combo).err().expect("err") else {
            panic!("expected Unsupported");
        };
        assert!(
            msg.contains("DENSE"),
            "dense-tier mismatch (Q8 on dense), not a packed-combo rejection: {msg}"
        );

        // sc-10640: Q4/Q8 + LoRA on a **packed** checkpoint is now ACCEPTED at load (built lazily; the
        // residual install runs at first generate). This is exactly the combo that used to be rejected.
        let packed_root = write_packed_split_files(&tmp, Quant::Q8);
        let packed = gen_core::WeightsSource::Dir(packed_root.clone());
        assert!(
            load_base(
                &LoadSpec::new(packed)
                    .with_quant(Quant::Q8)
                    .with_adapters(lora_spec())
            )
            .is_ok(),
            "packed tier + LoRA must be accepted at load (sc-10640) — no combo rejection"
        );

        let q4_root = write_packed_split_files(&tmp, Quant::Q4);
        let mismatch = load_base(
            &LoadSpec::new(gen_core::WeightsSource::Dir(q4_root.clone())).with_quant(Quant::Q8),
        )
        .err()
        .expect("Q8 request must reject physical Q4 codes");
        assert!(
            mismatch.to_string().contains("physical DiT codes are Q4"),
            "expected physical tier mismatch, got: {mismatch}"
        );

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&packed_root);
        let _ = std::fs::remove_dir_all(&q4_root);
    }

    /// The pipeline handle must be `Send + Sync` so the denoise can run outside the cache lock
    /// (sc-10608). `Anima` is `Sync` (required by the `Generator` bound), its cache is
    /// `Mutex<Option<Arc<AnimaPipeline>>>`, and `Mutex<Option<Arc<T>>>` is only `Sync` when
    /// `T: Send + Sync`. A change that made `AnimaPipeline` non-`Sync` would break `Anima: Sync` — this
    /// static assertion fails to compile first, with a clear pointer to the reason.
    #[test]
    fn pipeline_handle_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Arc<AnimaPipeline>>();
        assert_send_sync::<Anima>();
    }

    /// Exercise Anima's actual production lifecycle owner, rather than the removed `cached` stand-in.
    /// The sequence proves warm → staged → warm rebuilding, text-before-heavy ordering, and that
    /// cancellation/error exits leave the owner usable for the next admitted request.
    #[test]
    fn residency_warm_staged_warm_and_failed_requests_leave_no_poisoned_cache() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Mutex;

        let events = Arc::new(Mutex::new(Vec::new()));
        let warm_loads = Arc::new(AtomicUsize::new(0));
        let text_loads = Arc::new(AtomicUsize::new(0));
        let heavy_loads = Arc::new(AtomicUsize::new(0));
        let residency = candle_gen::Residency::request_scoped_with_resident_cancelable(
            {
                let events = Arc::clone(&events);
                let warm_loads = Arc::clone(&warm_loads);
                move |_| {
                    warm_loads.fetch_add(1, Ordering::SeqCst);
                    candle_gen::lock_recover(&events).push("warm-load");
                    Ok::<_, candle_gen::CandleError>((10u8, 20u16))
                }
            },
            {
                let events = Arc::clone(&events);
                let text_loads = Arc::clone(&text_loads);
                move |_, cancel| {
                    candle_gen::check_cancel(cancel)?;
                    text_loads.fetch_add(1, Ordering::SeqCst);
                    candle_gen::lock_recover(&events).push("text-load");
                    Ok::<_, candle_gen::CandleError>(30u8)
                }
            },
            {
                let events = Arc::clone(&events);
                let heavy_loads = Arc::clone(&heavy_loads);
                move |_, _, cancel| {
                    candle_gen::check_cancel(cancel)?;
                    heavy_loads.fetch_add(1, Ordering::SeqCst);
                    candle_gen::lock_recover(&events).push("heavy-load");
                    Ok::<_, candle_gen::CandleError>(40u16)
                }
            },
        );
        let run = |staged: bool, fail_encode: bool, cancel: &gen_core::CancelFlag| {
            residency
                .stage_driver(
                    None,
                    memory_strategy::anima_component_lifetimes(),
                    staged,
                    false,
                )?
                .run_two_phase(
                    cancel,
                    false,
                    &mut |_| {},
                    |text| {
                        candle_gen::lock_recover(&events).push("encode");
                        if fail_encode {
                            Err(candle_gen::CandleError::Msg(
                                "synthetic encode failure".to_owned(),
                            ))
                        } else {
                            Ok(*text)
                        }
                    },
                    |_| {
                        candle_gen::lock_recover(&events).push("synchronize");
                        Ok(())
                    },
                    |heavy, text, _| {
                        candle_gen::lock_recover(&events).push("render");
                        Ok::<_, candle_gen::CandleError>(u32::from(*heavy) + u32::from(text))
                    },
                )
        };

        let live = gen_core::CancelFlag::new();
        assert_eq!(run(false, false, &live).unwrap(), 30);
        assert_eq!(run(true, false, &live).unwrap(), 70);
        assert_eq!(run(false, false, &live).unwrap(), 30);
        assert_eq!(
            warm_loads.load(Ordering::SeqCst),
            2,
            "staged evicts and the next warm request rebuilds"
        );
        assert_eq!(text_loads.load(Ordering::SeqCst), 1);
        assert_eq!(heavy_loads.load(Ordering::SeqCst), 1);
        assert_eq!(
            *candle_gen::lock_recover(&events),
            [
                "warm-load",
                "encode",
                "render",
                "text-load",
                "encode",
                "synchronize",
                "heavy-load",
                "render",
                "warm-load",
                "encode",
                "render"
            ],
            "staged request must encode and synchronize before heavy materialization"
        );

        let cancelled = gen_core::CancelFlag::new();
        cancelled.cancel();
        assert!(run(true, false, &cancelled).is_err());
        assert!(
            run(true, true, &live).is_err(),
            "error path must release the lifecycle owner"
        );
        assert_eq!(
            run(false, false, &live).unwrap(),
            30,
            "warm request recovers after cancellation/error"
        );
    }

    #[test]
    fn memory_scope_binds_request_axes_and_retries_failed_cleanup_only_on_drop() {
        use gen_core::{GenerationPhase, MemoryRunOutcome};
        use std::cell::Cell;
        use std::rc::Rc;

        let spec = LoadSpec::new(gen_core::WeightsSource::Dir("/anima".into()));
        let contract = memory_strategy::weights_free_contract("anima_base", &spec).unwrap();
        let context = memory_strategy::registered_valid_fixture(
            &spec,
            &contract,
            gen_core::MemoryStrategy::StagedResidency,
        )
        .unwrap()
        .pop()
        .unwrap()
        .context;
        let cleanup_calls = Rc::new(Cell::new(0));
        let cleanup_calls_for_scope = Rc::clone(&cleanup_calls);
        let mut handle = memory_strategy::prepare_execution_with_cleanup(
            "anima_base",
            Device::Cpu,
            &contract,
            &context,
            move |_| {
                let calls = cleanup_calls_for_scope.get() + 1;
                cleanup_calls_for_scope.set(calls);
                (calls > 1)
                    .then_some(())
                    .ok_or_else(|| gen_core::Error::Msg("injected synchronize failure".to_owned()))
            },
        )
        .unwrap()
        .expect("anima execution handle");
        let exact = || gen_core::MemoryBehaviorFixture::new(context.clone()).request;
        let mut admitted = exact();
        handle.apply_to_request(&mut admitted).unwrap();

        let mut pid = exact();
        pid.features.pid = Some(candle_gen::gen_core::PidParams::enabled());
        assert!(handle.apply_to_request(&mut pid).is_err());
        let mut phases = exact();
        phases.features.phases = Some(vec![GenerationPhase {
            steps: 1,
            guidance: None,
            adapters: Vec::new(),
        }]);
        assert!(handle.apply_to_request(&mut phases).is_err());
        let mut empty_phases = exact();
        empty_phases.features.phases = Some(Vec::new());
        assert!(handle.apply_to_request(&mut empty_phases).is_err());
        let mut conditioning = exact();
        conditioning
            .conditioning
            .push(gen_core::Conditioning::Reference {
                image: gen_core::Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0, 0, 0],
                },
                strength: None,
            });
        assert!(handle.apply_to_request(&mut conditioning).is_err());

        assert!(handle
            .finish(MemoryRunOutcome::Error {
                message: "synthetic request failure".to_owned(),
            })
            .is_err());
        assert!(handle.apply_to_request(&mut exact()).is_err());
        assert!(handle.finish(MemoryRunOutcome::Complete).is_err());
        assert_eq!(
            cleanup_calls.get(),
            1,
            "failed finish must not retry cleanup inline"
        );
        drop(handle);
        assert_eq!(
            cleanup_calls.get(),
            2,
            "drop retries the pending synchronize cleanup"
        );
    }

    #[test]
    fn sw6945_candle_anima_render_plan_and_low_res_start_conformance() {
        use candle_gen::gen_core::{GenerationRequest, LoadSpec, LowResStartSpec, WeightsSource};

        let registry = provider_registry().unwrap();
        let all_features = registry.all_route_feature_applicability();
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        for id in ["anima_base", "anima_aesthetic", "anima_turbo"] {
            assert!(all_features[id]["low_res_start"].applicable);
            let req = GenerationRequest {
                prompt: "an anime character".into(),
                width: 1024,
                height: 1024,
                steps: Some(6),
                seed: Some(19),
                features: candle_gen::gen_core::FeatureParams {
                    low_res_start: Some(LowResStartSpec::new(3, Some(0.5))),
                    ..Default::default()
                },
                ..Default::default()
            };
            let plan = registry
                .compile_render_plan(id, &spec, &req)
                .unwrap()
                .expect("anima render plan");
            assert_eq!(plan.denoise_spans(), vec![0..3, 3..6]);
            assert_eq!(plan.phase_output_size(0), (512, 512));
            assert_eq!(plan.phase_output_size(1), (1024, 1024));
        }
    }

    /// Every Anima variant guides its DiT text cross-attention with NAG once CFG is off (guidance
    /// 1.0, Turbo's default); CFG, PAG and an inactive setting never reach the NAG path.
    #[test]
    fn anima_variants_declare_nag_with_cfg_off() {
        let guided = |guidance: Option<f32>| GenerationRequest {
            guidance,
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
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
            let default_guidance = guided(None);
            assert_eq!(
                descriptor
                    .capabilities
                    .resolve_nag(&default_guidance)
                    .is_ok(),
                variant == Variant::Turbo,
                "{}",
                descriptor.id
            );
            let mut pag = guided(Some(1.0));
            pag.features.pag = Some(gen_core::PagConfig {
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
