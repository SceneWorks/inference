//! sc-3194: the `Generator` registration that wires SenseNova-U1's image modes into the mlx-gen
//! provider registry as **`sensenova_u1_8b`**.
//!
//! The `Generator` contract emits images, so the image-producing modes route through one
//! [`Generator::generate`] dispatch: **T2I** (no conditioning → [`T2iModel::generate`]) and
//! **image-edit / Character Studio** (a [`Conditioning::Reference`]/[`Conditioning::MultiReference`] →
//! [`T2iModel::it2i_generate`]). The generic request maps as: `guidance` → text `cfg_scale`,
//! `true_cfg` → image `img_cfg_scale` (edit ≈ 1.0, character ≈ 1.5), `scheduler_shift` →
//! `timestep_shift`, `steps`/`seed`/`width`/`height` as given.
//!
//! VQA ([`T2iModel::vqa`], text out) and interleave / Document Studio
//! ([`T2iModel::interleave_gen`], text + images) cannot be expressed by [`GenerationOutput`]
//! (`Images`/`Video` only), so they are consumed by the SceneWorks worker through those public
//! [`T2iModel`] methods directly — the registry path here covers exactly the image-generation
//! surface. `spec.quantize` (Q4/Q8) quantizes the backbone decoder stack (sc-3193).
//!
//! A **second** id, `sensenova_u1_8b_fast` (sc-3192), shares this loader: its [`load_fast`] merges
//! the 8-step distill LoRA into the dense generation path before any quantization, and its
//! generator applies the distilled defaults (`cfg_scale=1.0`, `num_steps=8`). Registering it under
//! a distinct id makes the merge part of the model cache key — the worker caches by id, so the
//! merged variant can never be served for the base id (and vice versa) even though they share the
//! same on-disk base weights. User-supplied LoRAs stay rejected for both ids (`supports_lora=false`,
//! matching the torch adapter); the distill LoRA is a curated property of the fast variant, not a
//! user adapter.

use mlx_rs::ops::divide;
use mlx_rs::Array;

use mlx_gen::gen_core::reject_unknown_components;
use mlx_gen::image::{decoded_to_image, resize_bicubic_u8};
use mlx_gen::{
    default_seed, gen_core, Conditioning, ConditioningKind, Error, GenerationOutput,
    GenerationRequest, Generator, Image, LoadSpec, Modality, ModelDescriptor, Precision, Progress,
    Quant, Result, WeightsSource,
};

use crate::config::NeoChatConfig;
use crate::distill::{resolve_distill_lora, DISTILL_MERGED_MARKER};
use crate::loader::{check_coverage, load_raw_with_companion};
use crate::qwen3::NagGuide;
use crate::t2i::{request_phase_bounds, StepReporter, T2iModel, T2iOptions};
use crate::text::load_tokenizer;
use gen_core_family::sensenova_u1::sensenova_u1_nag_capability;
use mlx_gen::weights::Weights;

pub const MODEL_ID: &str = "sensenova_u1_8b";
/// The 8-step distilled variant (sc-3192): same base weights with the distill LoRA merged in.
pub const MODEL_ID_FAST: &str = "sensenova_u1_8b_fast";

const DEFAULT_STEPS: u32 = 50;
const DEFAULT_GUIDANCE: f32 = 4.0;
/// Distilled defaults (`docs/base_vs_distill.md`): 8 NFE at CFG 1.0 (guidance off).
const DEFAULT_STEPS_FAST: u32 = 8;
const DEFAULT_GUIDANCE_FAST: f32 = 1.0;
const DEFAULT_TIMESTEP_SHIFT: f32 = 3.0;
/// Cell = patch·merge: every side must be a multiple of this (the patchify grid). Exposed as the
/// pinned-engine stride SceneWorks ties each advertised SenseNova image bucket to (sc-12612).
/// `validate_dims_and_steps` enforces exactly this value, so the const cannot drift from the check.
pub const CELL: u32 = 32;
/// Tokenizer-level sentinels owned by the internal image-prefix builder. Letting user text inject
/// one would corrupt the token/grid relationship that the understanding path derives.
const RESERVED_IMAGE_MARKERS: [&str; 3] = ["<IMG_CONTEXT>", "<img>", "</img>"];

/// Resolve the request's image-guidance scale for the reference-conditioned it2i path. Keeping this
/// seam explicit prevents `true_cfg` from being advertised while accidentally dropping it before
/// [`T2iModel::it2i_generate`].
fn image_cfg_scale(req: &GenerationRequest) -> f32 {
    req.true_cfg.unwrap_or(1.0)
}

fn route_for(id: &'static str) -> gen_core::RouteRecord {
    let is_fast = id == MODEL_ID_FAST;
    let bindings = if is_fast {
        gen_core::RouteBindings::generator(descriptor_fast, |spec| {
            load_fast(spec).map_err(Into::into)
        })
        .with_footprint(component_footprint)
        .with_memory_registration(FAST_MEMORY_REGISTRATION)
        .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
        .with_memory_load_validation(crate::memory_strategy::validate_load_contract)
        .with_memory_execution_registration(FAST_MEMORY_EXECUTION)
    } else {
        gen_core::RouteBindings::generator(descriptor, |spec| load(spec).map_err(Into::into))
            .with_footprint(component_footprint)
            .with_memory_registration(QUALITY_MEMORY_REGISTRATION)
            .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
            .with_memory_load_validation(crate::memory_strategy::validate_load_contract)
            .with_memory_execution_registration(QUALITY_MEMORY_EXECUTION)
            .with_activation_memory(crate::QUALITY_ACTIVATION_MEMORY_REGISTRATION.anchor)
    };
    gen_core::RouteRecord {
        route_id: id,
        family: "sensenova-u1",
        backend: "mlx",
        modality: Modality::Image,
        mac_only: true,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new(
                    "qwen3_mot_understanding",
                    None,
                )],
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                kinds: vec![
                    ConditioningKind::Reference,
                    ConditioningKind::MultiReference,
                ],
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: false,
                modules: vec!["neo_vision_embedder"],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: Vec::new(),
                schedulers: Vec::new(),
                guidance_methods: Vec::new(),
                supports_guidance: true,
                supports_true_cfg: true,
                supports_cfg_interval: false,
                requires_sigma_shift: true,
                supports_h3_image_sampler: false,
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("sensenova_u1_8b_mot")
                    .with_nag(sensenova_u1_nag_capability(id == MODEL_ID_FAST)),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: None,
                output_latent_space: None,
                pixel_stride: Some(CELL),
                token_width: None,
                supports_diffusion_decoder: false,
                ..Default::default()
            },
            upsamplers: gen_core::UpsamplerSurface::default(),
            adapters: gen_core::AdapterSurface::unsupported(),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![gen_core::ResidencyPhaseNode::new(
                    gen_core::ResidencyPhaseKind::Denoise,
                    ["sensenova_u1_8b_mot"],
                    false,
                )],
                supports_sequential_offload: false,
                supports_kv_cache: true,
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
                plan: Some(crate::weight_plan::sensenova_weight_plan(id)),
                ..Default::default()
            },
            memory_contract: Some(crate::memory_strategy::memory_contract_spec(id)),
            output: gen_core::OutputSurface {
                preview: gen_core::PreviewSupport::Unsupported,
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
            steps: Some(if is_fast {
                DEFAULT_STEPS_FAST
            } else {
                DEFAULT_STEPS
            }),
            guidance: Some(if is_fast {
                DEFAULT_GUIDANCE_FAST
            } else {
                DEFAULT_GUIDANCE
            }),
            sampler: None,
            schedule: None,
            shift: Some(DEFAULT_TIMESTEP_SHIFT),
            strength: None,
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings,
    }
}

/// Primary typed route declaration for SenseNova-U1 Quality (`REG-1`, `AP5`).
pub(crate) fn route_quality() -> gen_core::RouteRecord {
    route_for(MODEL_ID)
}

/// Primary typed route declaration for SenseNova-U1 Fast (`REG-1`, `AP5`).
pub(crate) fn route_fast() -> gen_core::RouteRecord {
    route_for(MODEL_ID_FAST)
}

fn descriptor_for(id: &'static str) -> ModelDescriptor {
    route_for(id).compute_descriptor()
}

pub fn descriptor() -> ModelDescriptor {
    descriptor_for(MODEL_ID)
}

/// The descriptor for the 8-step distilled variant. Identical capabilities to the base — only the
/// id and the generation defaults (applied in `SenseNova::options`) differ.
pub fn descriptor_fast() -> ModelDescriptor {
    descriptor_for(MODEL_ID_FAST)
}

/// A loaded SenseNova-U1 generator: the unified [`T2iModel`] + tokenizer + cached descriptor.
pub struct SenseNova {
    descriptor: ModelDescriptor,
    tokenizer: mlx_gen::tokenizer::TextTokenizer,
    model: T2iModel,
    config: NeoChatConfig,
    /// The 8-step distilled variant — selects the distilled generation defaults (8 NFE, CFG 1.0).
    fast: bool,
    memory_strategy: gen_core::MemoryProviderContract,
    loaded_quant: Option<Quant>,
    document_numeric_policy: Option<serde_json::Value>,
    pinned_artifact: Option<crate::memory_strategy::PinnedArtifact>,
}

fn guard_pinned_artifact<T>(
    artifact: Option<&crate::memory_strategy::PinnedArtifact>,
    operation: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if let Some(artifact) = artifact {
        artifact
            .ensure_unchanged()
            .map_err(|error| Error::Msg(error.to_string()))?;
    }
    let result = operation();
    if let Some(artifact) = artifact {
        // Always run the post-check, including after a generation error. A mutation error takes
        // precedence so no output (or misleading earlier failure) can escape a changed artifact.
        artifact
            .ensure_unchanged()
            .map_err(|error| Error::Msg(error.to_string()))?;
    }
    result
}

impl SenseNova {
    /// Execute a worker-owned VQA/interleave operation under the same before/after artifact guard
    /// as registry generation. The post-check also runs on cancellation and ordinary errors, and a
    /// crossed artifact mutation takes precedence over a stale result.
    fn with_runtime<T>(
        &self,
        operation: impl FnOnce(&T2iModel, &mlx_gen::tokenizer::TextTokenizer) -> Result<T>,
    ) -> Result<T> {
        guard_pinned_artifact(self.pinned_artifact.as_ref(), || {
            operation(&self.model, &self.tokenizer)
        })
    }

    fn validate_direct_request(
        &self,
        context: &gen_core::MemoryRunContext,
        actual_mode: gen_core::MemoryMode,
        request: &GenerationRequest,
        actual_reference_count: usize,
    ) -> Result<()> {
        refuse_direct_nag(request)?;
        let actual_reference_count = u32::try_from(actual_reference_count)
            .map_err(|_| Error::Msg("sensenova: too many direct image references".into()))?;
        if request.image_reference_count() != actual_reference_count {
            return Err(Error::Msg(format!(
                "sensenova: request declares {} image references but direct execution received {actual_reference_count}",
                request.image_reference_count()
            )));
        }
        Ok(crate::memory_strategy::validate_direct_operation_identity(
            self.descriptor.id,
            context,
            &actual_mode,
            gen_core::MemoryGeometry {
                width: request.width,
                height: request.height,
                batch: request.count,
                frames: request.frames.unwrap_or(context.geometry.frames),
                reference_count: actual_reference_count,
            },
        )?)
    }

    fn apply_request_memory(request: &GenerationRequest, options: &mut T2iOptions) {
        let memory = request.memory;
        options.attention_score_budget = memory
            .filter(|memory| memory.chunk_attention)
            .and_then(|memory| memory.attention_chunk_size);
        options.transformer_window_size = memory
            .filter(|memory| memory.stream_transformer_blocks)
            .and_then(|memory| memory.transformer_window_size);
    }

    fn finish_direct_execution<T>(
        handle: &mut gen_core::MemoryRunHandle<'_>,
        result: Result<T>,
    ) -> Result<T> {
        let outcome = match &result {
            Ok(_) => gen_core::MemoryRunOutcome::Complete,
            Err(Error::Canceled) => gen_core::MemoryRunOutcome::Canceled,
            Err(error) => gen_core::MemoryRunOutcome::Error {
                message: error.to_string(),
            },
        };
        handle.finish(outcome)?;
        result
    }

    fn run_direct_execution<T>(
        handle: &mut gen_core::MemoryRunHandle<'_>,
        request: &mut GenerationRequest,
        operation: impl FnOnce(&GenerationRequest) -> Result<T>,
    ) -> Result<T> {
        let result = handle
            .apply_to_request(request)
            .map_err(Error::from)
            .and_then(|()| operation(request));
        Self::finish_direct_execution(handle, result)
    }

    fn prepare_direct_execution(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> Result<gen_core::MemoryRunHandle<'_>> {
        crate::memory_strategy::prepare_execution(
            self.descriptor.id,
            &self.memory_strategy,
            self.loaded_quant,
            context,
            mlx_gen::request_scope::MlxScopeCleanup::Device,
        )?
        .ok_or_else(|| {
            Error::Msg(
                "sensenova: admitted direct route produced no memory execution handle".into(),
            )
        })
    }

    /// Run VQA under the exact admitted request. The concrete operation and configured options stay
    /// inside this provider-owned method, and the request scope is finished exactly once.
    #[allow(clippy::too_many_arguments)]
    pub fn run_vqa(
        &self,
        context: &gen_core::MemoryRunContext,
        request: GenerationRequest,
        question: &str,
        images: &[Array],
        max_new_tokens: usize,
        sampler: crate::runtime::Sampler,
        options: T2iOptions,
        cancel: Option<&gen_core::CancelFlag>,
    ) -> Result<String> {
        self.run_vqa_with_progress(
            context,
            request,
            question,
            images,
            max_new_tokens,
            sampler,
            options,
            cancel,
            &mut |_| {},
        )
    }

    /// Progress-capable sibling preserving the original entry point.
    /// Run the admitted operation and return facts captured from that same completed attempt.
    /// Errors/cancellation drop the scope; retries cannot read a prior attempt's report.
    #[allow(clippy::too_many_arguments)]
    pub fn run_vqa_with_execution_report(
        &self,
        context: &gen_core::MemoryRunContext,
        request: GenerationRequest,
        question: &str,
        images: &[Array],
        max_new_tokens: usize,
        sampler: crate::runtime::Sampler,
        options: T2iOptions,
        cancel: Option<&gen_core::CancelFlag>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(String, mlx_llm::core_llm::ExecutionIdentity)> {
        let scope = mlx_llm::core_llm::token_execution::TokenExecutionScope::new();
        if let Some(policy) = &self.document_numeric_policy {
            scope.observe_numeric_policy(policy.clone());
        }
        let output = self.run_vqa_with_progress(
            context,
            request,
            question,
            images,
            max_new_tokens,
            sampler,
            options,
            cancel,
            &mut |event| {
                mlx_llm::core_llm::token_execution::without_observations(|| on_progress(event))
            },
        )?;
        if cancel.is_some_and(|cancel| cancel.is_cancelled()) {
            return Err(Error::Canceled);
        }
        let execution = scope.finish_document(
            self.descriptor.id,
            "mlx",
            serde_json::json!({"format":"text","trim_whitespace":true,"think_mode":false}),
        );
        execution
            .validate(self.descriptor.id, "mlx", 1)
            .map_err(|error| Error::Msg(error.to_string()))?;
        Ok((output, execution))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_vqa_with_progress(
        &self,
        context: &gen_core::MemoryRunContext,
        mut request: GenerationRequest,
        question: &str,
        images: &[Array],
        max_new_tokens: usize,
        sampler: crate::runtime::Sampler,
        mut options: T2iOptions,
        cancel: Option<&gen_core::CancelFlag>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<String> {
        self.validate_direct_request(
            context,
            gen_core::MemoryMode::Other("vqa".into()),
            &request,
            images.len(),
        )?;
        let mut handle = self.prepare_direct_execution(context)?;
        Self::run_direct_execution(&mut handle, &mut request, |request| {
            Self::apply_request_memory(request, &mut options);
            self.with_runtime(|model, tokenizer| {
                model.vqa_with_options_and_progress(
                    tokenizer,
                    question,
                    images,
                    max_new_tokens,
                    sampler,
                    &options,
                    cancel,
                    on_progress,
                )
            })
        })
    }

    /// Run Document Studio interleave under the exact admitted request and lifecycle scope.
    /// Run the admitted operation and return facts captured from that same completed attempt.
    /// Errors/cancellation drop the scope; retries cannot read a prior attempt's report.
    #[allow(clippy::too_many_arguments)]
    pub fn run_interleave_with_execution_report(
        &self,
        context: &gen_core::MemoryRunContext,
        request: GenerationRequest,
        prompt: &str,
        input_images: &[Array],
        width: i32,
        height: i32,
        options: T2iOptions,
        system_message: &str,
        max_new_tokens: usize,
        max_images: usize,
        init_noises: Option<&[Array]>,
        cancel: &gen_core::CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(
        crate::t2i::InterleaveOutput,
        mlx_llm::core_llm::ExecutionIdentity,
    )> {
        let scope = mlx_llm::core_llm::token_execution::TokenExecutionScope::new();
        if let Some(policy) = &self.document_numeric_policy {
            scope.observe_numeric_policy(policy.clone());
        }
        let output = self.run_interleave(
            context,
            request,
            prompt,
            input_images,
            width,
            height,
            options,
            system_message,
            max_new_tokens,
            max_images,
            init_noises,
            cancel,
            &mut |event| {
                mlx_llm::core_llm::token_execution::without_observations(|| on_progress(event))
            },
        )?;
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let execution = scope.finish_document(self.descriptor.id, "mlx", serde_json::json!({"format":"interleaved_document","image_encoding":"model_space_rgb_nchw","image_dtypes":output.images.iter().map(|image| format!("{:?}",image.dtype())).collect::<Vec<_>>(),"image_count":output.images.len(),"image_shapes":output.images.iter().map(|image| image.shape()).collect::<Vec<_>>()}));
        execution
            .validate(self.descriptor.id, "mlx", 1)
            .map_err(|error| Error::Msg(error.to_string()))?;
        Ok((output, execution))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_interleave_with_conditional_plan(
        &self,
        context: &gen_core::MemoryRunContext,
        mut request: GenerationRequest,
        prompt: &str,
        input_images: &[Array],
        width: i32,
        height: i32,
        mut options: T2iOptions,
        system_message: &str,
        max_new_tokens: usize,
        max_images: usize,
        init_noises: Option<&[Array]>,
        precompiled_plan: Option<(
            &gen_core::render::conditional::ConditionalInput,
            &gen_core::render::conditional::ConditionalPlan,
        )>,
        ceilings: Option<gen_core::render::conditional::ConditionalCeilings>,
        cancel: &gen_core::CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(
        crate::t2i::InterleaveOutput,
        gen_core::render::conditional::ConditionalReceipt,
    )> {
        let width_u32 = u32::try_from(width).map_err(|_| {
            Error::Msg(format!(
                "sensenova: interleave width must be non-negative, got {width}"
            ))
        })?;
        let height_u32 = u32::try_from(height).map_err(|_| {
            Error::Msg(format!(
                "sensenova: interleave height must be non-negative, got {height}"
            ))
        })?;
        if let Some(precompiled) = precompiled_plan {
            crate::t2i::validate_precompiled_interleave_request(
                self.descriptor.id,
                width_u32,
                height_u32,
                options.seed,
                input_images.len(),
                max_new_tokens,
                max_images,
                options.num_steps,
                precompiled,
                ceilings.as_ref(),
            )?;
        }
        validate_interleave_count(&request, max_images)?;
        if request.width != width_u32 || request.height != height_u32 {
            return Err(Error::Msg(format!(
                "sensenova: interleave execution {width}x{height} does not match request {}x{}",
                request.width, request.height
            )));
        }
        self.validate_direct_request(
            context,
            gen_core::MemoryMode::Other("interleave".into()),
            &request,
            input_images.len(),
        )?;
        let mut handle = self.prepare_direct_execution(context)?;
        Self::run_direct_execution(&mut handle, &mut request, |request| {
            Self::apply_request_memory(request, &mut options);
            self.with_runtime(|model, tokenizer| {
                model.interleave_gen_for_provider_with_conditional_receipt(
                    self.descriptor.id,
                    tokenizer,
                    prompt,
                    input_images,
                    width,
                    height,
                    &options,
                    system_message,
                    max_new_tokens,
                    max_images,
                    init_noises,
                    precompiled_plan,
                    ceilings,
                    cancel,
                    on_progress,
                )
            })
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_interleave(
        &self,
        context: &gen_core::MemoryRunContext,
        request: GenerationRequest,
        prompt: &str,
        input_images: &[Array],
        width: i32,
        height: i32,
        options: T2iOptions,
        system_message: &str,
        max_new_tokens: usize,
        max_images: usize,
        init_noises: Option<&[Array]>,
        cancel: &gen_core::CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<crate::t2i::InterleaveOutput> {
        self.run_interleave_with_conditional_plan(
            context,
            request,
            prompt,
            input_images,
            width,
            height,
            options,
            system_message,
            max_new_tokens,
            max_images,
            init_noises,
            None,
            None,
            cancel,
            on_progress,
        )
        .map(|(out, _receipt)| out)
    }

    pub fn memory_contract(&self) -> &gen_core::MemoryProviderContract {
        &self.memory_strategy
    }
}

fn validate_interleave_count(request: &GenerationRequest, max_images: usize) -> Result<()> {
    if !(1..=10).contains(&max_images) || request.count != max_images as u32 {
        return Err(Error::Msg(format!(
            "sensenova: interleave max_images must be 1..=10 and exactly match admitted request count (max_images={max_images}, count={})",
            request.count
        )));
    }
    Ok(())
}

/// Construct the base [`SenseNova`] (`sensenova_u1_8b`) from a [`LoadSpec`]. `spec.weights` must be a
/// [`WeightsSource::Dir`] pointing at a `sensenova/SenseNova-U1-8B-MoT` snapshot. Weights load dense
/// at their on-disk dtype (bf16); `spec.quantize` (Q4/Q8) then quantizes the backbone decoder stack
/// (sc-3193).
pub fn load(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    Ok(Box::new(load_runtime(spec)?))
}

/// Typed loader for worker-owned VQA/interleave routes. It preserves the exact registry loader's
/// artifact pin, quantization, provider contract, and cache identity instead of constructing a
/// second bespoke runtime beside the registered provider.
pub fn load_runtime(spec: &LoadSpec) -> Result<SenseNova> {
    load_inner(spec, false)
}

/// Construct the 8-step distilled [`SenseNova`] (`sensenova_u1_8b_fast`, sc-3192), plus the distilled
/// generation defaults. Two tier shapes load here:
/// - a **dense base snapshot** (no [`DISTILL_MERGED_MARKER`]): the distill LoRA is resolved by
///   [`resolve_distill_lora`] from the caller-supplied `distill_lora` component (else the co-located
///   snapshot file — no env / HF-cache fallback, sc-13664) and merged into the dense generation path
///   **before** any quantization — the original sc-3192 path; and
/// - a **pre-merged turnkey** (sc-8775: the packed q4/q8 or dense bf16 fast tiers built by
///   [`crate::convert::prequantize_fast_turnkey`], marked with [`DISTILL_MERGED_MARKER`]): the merge
///   is already baked into the on-disk weights, so the loader skips it (a packed tier cannot re-merge
///   — its base is quantized). Either way the distilled 8-NFE / CFG-1.0 defaults apply.
pub fn load_fast(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    Ok(Box::new(load_runtime_fast(spec)?))
}

pub fn load_runtime_fast(spec: &LoadSpec) -> Result<SenseNova> {
    load_inner(spec, true)
}

fn load_inner(spec: &LoadSpec, fast: bool) -> Result<SenseNova> {
    let id = if fast { MODEL_ID_FAST } else { MODEL_ID };
    crate::memory_strategy::validate_load_contract(id, spec)?;
    crate::memory_strategy::validate_resolved_artifact_binding(spec)?;
    crate::memory_strategy::validate_artifact_tier(spec)?;
    if spec.precision != Precision::Bf16 {
        return Err(Error::Msg(format!(
            "{id}: only dense bf16 is wired (drop the precision override)"
        )));
    }
    // User-supplied LoRAs are unsupported on both ids (the distill LoRA is merged internally by the
    // fast loader, not stacked via `spec.adapters`).
    if !spec.adapters.is_empty() {
        return Err(Error::Msg(format!(
            "{id}: user-supplied adapters are not supported (supports_lora=false)"
        )));
    }
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p,
        WeightsSource::File(_) => {
            return Err(Error::Msg(format!(
                "{id} expects a snapshot directory, not a single .safetensors file"
            )))
        }
    };
    // Named-component contract (sc-13658/sc-13664): the fast variant reads the `distill_lora`
    // component; the base id reads none. Reject any unrecognized component key up front.
    let known: &[&str] = if fast {
        &[crate::memory_strategy::DISTILL_LORA_COMPONENT]
    } else {
        &[]
    };
    reject_unknown_components(spec, known, id)?;
    // Resolve (and existence-check) the distill LoRA path for a dense-base fast tier *before* the heavy
    // config/weights I/O, so a missing LoRA fails fast at load with an actionable, `distill_lora`-named
    // error (sc-13664: from the caller-supplied component or the co-located snapshot file — never an
    // env side-channel or the HF cache). A **pre-merged** turnkey tier (`DISTILL_MERGED_MARKER`
    // present, sc-8775) bakes the merge in and needs no LoRA, so it is exempt — which is exactly why the
    // fast descriptor does NOT declare `required_components: &["distill_lora"]` (that would be a false
    // universal requirement that broke the pre-merged tier).
    let distill_lora_path = if fast && !root.join(DISTILL_MERGED_MARKER).exists() {
        Some(resolve_distill_lora(
            spec.components
                .get(crate::memory_strategy::DISTILL_LORA_COMPONENT),
            root,
        )?)
    } else {
        None
    };
    let cfg = NeoChatConfig::from_dir(root)?;
    // A single-file artifact is verified once and then becomes the source of truth for the initial
    // load, calibration identity, and every deferred Gen window. Sharded/multi-file layouts
    // retain the historical eager directory loader but truthfully do not advertise rung 4.
    let pinned_artifact = crate::memory_strategy::verified_artifact_with_companion(
        spec,
        distill_lora_path.as_deref(),
    );
    let weights = if let Some(artifact) = pinned_artifact.as_ref() {
        mlx_gen::gen_core::__model_input_choose!(
            artifact.open_weights(),
            mlx_gen::gen_core::model_input_proof::with_model_weight_purpose(
                if distill_lora_path.is_some() {
                    "sensenova/runtime-base/merge-planned"
                } else {
                    "sensenova/runtime-base/no-runtime-merge"
                },
                || artifact.open_weights(),
            )
        )?
    } else {
        mlx_gen::gen_core::__model_input_choose!(
            load_raw_with_companion(root, distill_lora_path.as_deref()),
            mlx_gen::gen_core::model_input_proof::with_model_weight_purpose(
                if distill_lora_path.is_some() {
                    "sensenova/runtime-base/merge-planned"
                } else {
                    "sensenova/runtime-base/no-runtime-merge"
                },
                || load_raw_with_companion(root, distill_lora_path.as_deref()),
            )
        )?
    };
    // F-137: diff the checkpoint against the canonical key set before building modules (the loader
    // module doc promised this validation). Missing keys still fail via `require` with the exact
    // name during `from_weights`; this additionally rejects extra/renamed tensors that would
    // otherwise load silently with whatever subset matches.
    check_coverage(weights.keys(), &cfg).require_no_unexpected(id)?;
    let deferred_gen = distill_lora_path.is_none()
        && crate::memory_strategy::can_stream_gen_with_artifact(id, spec, pinned_artifact.as_ref());
    let mut model = if deferred_gen {
        T2iModel::from_weights_deferred(
            &weights,
            &cfg,
            pinned_artifact
                .clone()
                .expect("streamable artifact is pinned"),
            spec.quantize,
        )?
    } else {
        // A fast dense-base load needs a runtime LoRA merge into all generation blocks. Keep that
        // exact path eager; the contract refuses rung 4 until the artifact is a pre-merged turnkey.
        T2iModel::from_weights(&weights, &cfg)?
    };
    // Materialize at load, before the LoRA merge and `quantize` (sc-24245; see
    // `mlx_gen_qwen_image::loader::load_transformer_with`). The deferred build never reads the
    // generation-path block bodies, so they stay lazy for the Gen block stream.
    weights.materialize_accessed()?;
    // The fast variant merges the 8-step distill LoRA into the dense generation path — UNLESS the
    // tier is a **pre-merged** turnkey (sc-8775: the packed/dense fast tiers bake the merge in at
    // convert time and drop `DISTILL_MERGED_MARKER`). A pre-merged tier must NOT re-merge: for a
    // packed tier `from_weights` already built quantized Linears, and `merge_dense_delta` errors on a
    // quantized base — so the marker is what lets the distilled fast defaults ride a packed tier. When
    // there is no marker (a dense base snapshot), merge at load as before. The merge MUST precede
    // quantization; assert full coverage (`7·layers` gen-path projections + the 2 FM-head Linears) so
    // a stale/mismatched LoRA fails loudly rather than silently merging a subset. (Pointing the fast
    // id at a *packed base* tier — no marker — stays a loud `merge_dense_delta` "base is quantized"
    // error, never a silent double-merge or half-load.)
    if let Some(lora_path) = distill_lora_path {
        let lora = mlx_gen::gen_core::__model_input_choose!(
            Weights::from_file(&lora_path),
            mlx_gen::gen_core::model_input_proof::with_model_weight_purpose(
                "sensenova/runtime-distill",
                || Weights::from_file(&lora_path),
            )
        )?;
        let applied = model.merge_distill_lora(&lora)?;
        // The merge is lazy: read the LoRA factors now, before `quantize`/the first forward (sc-24245).
        lora.materialize_accessed()?;
        let expected = cfg.llm.num_hidden_layers * 7 + 2;
        if applied != expected {
            return Err(Error::Msg(format!(
                "{id}: distill LoRA merged {applied} targets, expected {expected} \
                 (7·{} gen-path linears + 2 fm_head) — wrong LoRA file?",
                cfg.llm.num_hidden_layers
            )));
        }
    }
    // Q4/Q8 quantize the backbone decoder stack after the dense load (sc-3193). For the fast variant
    // the distill LoRA is already merged, so quantization sees the distilled weights.
    if let Some(q) = spec.quantize {
        model.quantize(q.bits())?;
    }
    let tokenizer = load_tokenizer(root)?;
    Ok(SenseNova {
        descriptor: descriptor_for(id),
        tokenizer,
        model,
        config: cfg,
        fast,
        memory_strategy: crate::memory_strategy::validated_memory_strategy_contract_with_artifact(
            id,
            spec,
            pinned_artifact.as_ref(),
        )?,
        loaded_quant: spec.quantize,
        document_numeric_policy: crate::memory_strategy::resolved_artifact_tier(spec)
            .ok()
            .map(|artifact_tier| {
                serde_json::json!({
                    "artifact_tier": format!("{artifact_tier:?}"),
                    "load_time_quantization": format!("{:?}", spec.quantize),
                    "compute_precision": "bf16",
                    "device": "metal"
                })
            }),
        pinned_artifact,
    })
}

impl SenseNova {
    /// Collect the reference images (`Reference` + `MultiReference`) as preprocessed
    /// `[3,H,W]`-in-`[0,1]` arrays for [`T2iModel::it2i_generate`]. Empty ⇒ T2I.
    fn references(&self, req: &GenerationRequest) -> Result<Vec<Array>> {
        let mut out = Vec::new();
        for c in &req.conditioning {
            match c {
                Conditioning::Reference { image, .. } => out.push(image_to_chw01(image)?),
                Conditioning::MultiReference { images } => {
                    for image in images {
                        out.push(image_to_chw01(image)?);
                    }
                }
                _ => {}
            }
        }
        Ok(out)
    }

    fn options(&self, req: &GenerationRequest, seed: u64) -> T2iOptions {
        // The distilled variant defaults to 8 NFE at CFG 1.0; the base to 50 NFE at CFG 4.0. An
        // explicit request value always wins.
        let (def_steps, def_guidance) = if self.fast {
            (DEFAULT_STEPS_FAST, DEFAULT_GUIDANCE_FAST)
        } else {
            (DEFAULT_STEPS, DEFAULT_GUIDANCE)
        };
        T2iOptions {
            cfg_scale: req.guidance.unwrap_or(def_guidance),
            img_cfg_scale: image_cfg_scale(req),
            num_steps: req.steps.unwrap_or(def_steps) as usize,
            timestep_shift: self
                .config
                .inference_timestep_shift(req.scheduler_shift, DEFAULT_TIMESTEP_SHIFT),
            seed,
            attention_score_budget: req
                .memory
                .filter(|memory| memory.chunk_attention)
                .and_then(|memory| memory.attention_chunk_size),
            transformer_window_size: req
                .memory
                .filter(|memory| memory.stream_transformer_blocks)
                .and_then(|memory| memory.transformer_window_size),
            calibration_stream_fault: req.memory.is_some_and(|memory| {
                memory.calibration_fault_harness_authorized
                    && memory.calibration_error_phase == Some(gen_core::MemoryPhase::Denoise)
            }),
            ..Default::default()
        }
    }
}

impl Generator for SenseNova {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    /// The negative prefix holds the whole negative prompt (the query is never truncated) and every
    /// source image at the size `image_to_chw01` encodes it, so both are priced per request
    /// rather than at the text cap. The same shared law as the Candle twin.
    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        gen_core_family::sensenova_u1::request_nag_workspace_bytes(
            &self.descriptor.capabilities,
            req,
        )
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        // Use the descriptor's own id so the base and `_fast` variants attribute rejections to the
        // right model (F-143).
        let id = self.descriptor.id;
        self.descriptor.capabilities.validate_request(id, req)?;
        validate_reserved_image_markers(id, req).map_err(gen_core::Error::from)?;
        validate_dims_and_steps(id, req).map_err(Into::into)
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

    /// The report `generate_observed` built, NAG receipt included, like the Candle twin. The trait
    /// default would rebuild a bare report from `generate`'s output and drop the receipt.
    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        mlx_gen::image_execution::without_capture(|| self.generate_observed(req, on_progress))
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        Some(&self.memory_strategy)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        crate::memory_strategy::safety_check(&self.memory_strategy, self.loaded_quant, context)
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        crate::memory_strategy::prepare_execution(
            self.descriptor.id,
            &self.memory_strategy,
            self.loaded_quant,
            context,
            mlx_gen::request_scope::MlxScopeCleanup::Device,
        )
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
            self.descriptor(),
            &req.cancel,
            || {
                mlx_gen::image_execution::policy_debug(
                    "SenseNova.loaded_quant",
                    &self.loaded_quant,
                );
                let mut progress =
                    |event| mlx_gen::image_execution::without_capture(|| on_progress(event));
                self.generate_observed(req, &mut progress)
            },
        )
    }
}

impl SenseNova {
    fn generate_observed(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        guard_pinned_artifact(self.pinned_artifact.as_ref(), || {
            self.generate_impl(req, on_progress)
        })
        .map_err(Into::into)
    }
}

impl SenseNova {
    /// The rich-`Result` body behind [`Generator::generate`]. Kept on the crate's own
    /// [`mlx_gen::Error`] so the `?` operator lifts both `mlx_rs` device exceptions and the
    /// family helpers transparently; the trait wrapper bridges the tail into [`gen_core::Error`]
    /// (epic 3720).
    fn generate_impl(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<gen_core::GenerationReport> {
        self.validate(req)?;
        // Resolved from the declared capability before any encode; `None` is the ordinary path,
        // unchanged.
        let resolved_nag = self.descriptor.capabilities.resolve_nag(req)?;
        mlx_gen::image_execution::policy_debug("sensenova.nag", &resolved_nag);
        let references = self.references(req)?;
        let base_seed = req.seed.unwrap_or_else(default_seed);
        let (w, h) = (req.width as i32, req.height as i32);
        let steps = self.options(req, base_seed).num_steps as u32;
        // The NAG negative prefix: ONE prefill of the negative prompt (with the same source
        // images) per render, laid out against the image block every image of the render uses.
        let negative_prefix = match resolved_nag {
            Some(config) => {
                let opts = self.options(req, base_seed);
                Some(gen_core::with_prompt_encoding(on_progress, || {
                    self.model.negative_prefix(
                        &self.tokenizer,
                        &req.prompt,
                        &config.negative_prompt,
                        &references,
                        &opts,
                        Some(&req.cancel),
                    )
                })?)
            }
            None => None,
        };
        let nag = negative_prefix
            .as_ref()
            .zip(resolved_nag)
            .map(|(prefix, config)| NagGuide { prefix, config });

        let mut images = Vec::with_capacity(req.count as usize);
        for i in 0..req.count {
            // Check the worker's cancel flag between images too (a 50-step 8B run is multi-minute;
            // the per-step check lives in the denoise loop via the StepReporter). F-128.
            if req.cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
            let opts = self.options(req, base_seed.wrapping_add(i as u64));
            // Thread cancellation + per-step progress into the denoise loop. Progress now reports the
            // denoise step (Kolors/SDXL semantics), not the image index as the old single tick did.
            // The request's two phase boundaries are opened once each — by the first image's loop
            // and the last image's loop — not once per image (sc-22738).
            let (opens_denoise, opens_decode) = request_phase_bounds(i, req.count);
            let reporter = StepReporter::new(&req.cancel, on_progress)
                .with_phase_bounds(opens_denoise, opens_decode)
                .with_prompt_encoding();
            let out = mlx_gen::image_execution::with_primary_seed(opts.seed, || -> Result<_> {
                Ok(if references.is_empty() {
                    self.model.generate_guided(
                        &self.tokenizer,
                        &req.prompt,
                        w,
                        h,
                        &opts,
                        None,
                        Some(reporter),
                        nag,
                    )?
                } else {
                    self.model.it2i_generate_guided(
                        &self.tokenizer,
                        &req.prompt,
                        &references,
                        w,
                        h,
                        &opts,
                        None,
                        Some(reporter),
                        nag,
                    )?
                })
            })?;
            images.push(decoded_to_image(&out.image)?);
        }
        let mut report = gen_core::GenerationReport::from_output(GenerationOutput::Images(images));
        report.nag = resolved_nag.map(|nag| nag.execution_report(steps));
        Ok(report)
    }
}

/// VQA and interleave run outside the image routes' NAG capability. The shared policy decides, with
/// no capability: an active NAG request is refused (never run unguided), and an inactive one
/// (`phi` or `alpha` 0) is the ordinary path, as on every route.
fn refuse_direct_nag(request: &GenerationRequest) -> Result<()> {
    gen_core::resolve_nag(None, request.features.nag.as_ref(), None, &[], false)
        .map(|_| ())
        .map_err(|error| match error {
            gen_core::NagPolicyError::Unsupported => Error::Unsupported(
                "sensenova: NAG guides only the image routes; VQA and interleave do not support it"
                    .into(),
            ),
            gen_core::NagPolicyError::Invalid(message) => Error::Msg(message.into()),
        })
}

/// Reject internal image-prefix sentinels before text reaches the token/grid expansion path.
/// `<image>` remains the public placeholder and is deliberately not included here. The prompt is
/// always checked. The NAG negative prompt is built into the same condition query, but only when
/// NAG is active: `phi` or `alpha` 0 is the exact NAG-off bypass and never encodes the stored
/// negative, so it is not refused for one. For requests that already passed capability validation
/// (the shared NAG resolution), which is what makes [`GenerationRequest::active_nag`] sound.
fn validate_reserved_image_markers(id: &str, req: &GenerationRequest) -> Result<()> {
    if let Some(marker) = RESERVED_IMAGE_MARKERS
        .iter()
        .find(|marker| req.prompt.contains(**marker))
    {
        return Err(Error::Unsupported(format!(
            "{id}: prompt contains reserved internal image marker {marker}"
        )));
    }
    if let Some(marker) = req.active_nag().and_then(|nag| {
        RESERVED_IMAGE_MARKERS
            .iter()
            .find(|marker| nag.negative_prompt.contains(**marker))
    }) {
        return Err(Error::Unsupported(format!(
            "{id}: NAG negative prompt contains reserved internal image marker {marker}"
        )));
    }
    Ok(())
}

/// Request-boundary checks beyond the capability surface: reference-only image guidance, 32-pixel
/// alignment per side, and a positive step count. Factored out so it can be unit-tested without
/// loaded weights. `id` is the rejecting model's descriptor id (base or `_fast`) so the error
/// attributes to the right variant (F-143).
fn validate_dims_and_steps(id: &str, req: &GenerationRequest) -> Result<()> {
    if req.true_cfg.is_some()
        && !req
            .conditioning
            .iter()
            .any(|conditioning| match conditioning {
                Conditioning::Reference { .. } => true,
                Conditioning::MultiReference { images } => !images.is_empty(),
                _ => false,
            })
    {
        return Err(Error::Unsupported(format!(
            "{id}: true_cfg is image guidance and requires Reference or non-empty MultiReference \
             conditioning"
        )));
    }
    if !req.width.is_multiple_of(CELL) || !req.height.is_multiple_of(CELL) {
        return Err(Error::Msg(format!(
            "{id}: {}x{} must be a multiple of {CELL} per side",
            req.width, req.height
        )));
    }
    // `steps == 0` builds an empty denoise trajectory, so `generate`/`it2i_generate`/`interleave_gen`
    // panic on `.last().expect("at least one step")` (F-125). Reject it at the boundary; `None` falls
    // back to the variant default.
    if req.steps == Some(0) {
        return Err(Error::Msg(format!("{id}: steps must be >= 1")));
    }
    Ok(())
}

/// Decode an [`Image`] (RGB8 HWC) to a `[3,H,W]` f32 tensor in `[0,1]`, smart-resized to a
/// 32-aligned bucket within `[512², 2048²]` pixels (the reference `load_image_native`): the shared
/// [`gen_core_family::sensenova_u1::source_image_size`], the one the NAG price reads.
fn image_to_chw01(img: &Image) -> Result<Array> {
    let (in_w, in_h) = (img.width as i32, img.height as i32);
    let (out_h, out_w) = gen_core_family::sensenova_u1::source_image_size(img.width, img.height)?;
    // Resize (bicubic, PIL-faithful) → f32 HWC in [0,255].
    let hwc = resize_bicubic_u8(
        &img.pixels,
        in_h as usize,
        in_w as usize,
        out_h as usize,
        out_w as usize,
    )?;
    let hwc = Array::from_slice(&hwc, &[out_h, out_w, 3]);
    let chw = hwc.transpose_axes(&[2, 0, 1])?; // HWC → CHW
    divide(&chw, Array::from_f32(255.0)).map_err(Error::from)
}

// The registration constants bridge the crate's rich `Result` into backend-neutral
// `gen_core::Result`. The 8-step
// distilled variant (sc-3192) registers under `descriptor_fast`. `impl Generator` stays
// hand-written because `validate` attributes rejections to the per-variant descriptor id (F-143).
/// Per-component on-disk footprint (sc-10894) for the MLX fit-gate. SenseNova-U1 (NEO-Unify) is a single
/// FLAT sharded checkpoint: the text, vision, and generation paths are INTERLEAVED in the same tensors
/// (the dual-path `_mot_gen` layout — see [`crate::loader`]), so there is NO separable text encoder to
/// stage. Report the whole checkpoint as the heavy component (`text_encoder = 0`) — an honest
/// "`Sequential` residency buys nothing here" (staged peak == resident peak) rather than a fabricated
/// split. sensenova's descriptor sets `supports_sequential_offload: false` — the capability bit the
/// worker's fit-gate keys on — so the sequential path is never taken; this only makes that explicit.
pub(crate) fn component_footprint(
    spec: &mlx_gen::LoadSpec,
) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
    let root = match &spec.weights {
        mlx_gen::WeightsSource::Dir(p) => p.clone(),
        mlx_gen::WeightsSource::File(_) => {
            return Err(mlx_gen::gen_core::Error::Msg(
                "sensenova footprint requires a snapshot directory".to_owned(),
            ))
        }
    };
    Ok(mlx_gen::PerComponentBytes {
        text_encoder: 0,
        dit: mlx_gen::safetensors_dir_bytes(&root),
        vae: 0,
    })
}

pub const QUALITY_MEMORY_REGISTRATION: mlx_gen::gen_core::MemoryRegistration =
    mlx_gen::gen_core::MemoryRegistration {
        provider_id: MODEL_ID,
        contract: |spec| crate::memory_strategy::memory_strategy_contract(MODEL_ID, spec),
        safety_check: crate::memory_strategy::registered_safety_check,
    };

pub const FAST_MEMORY_REGISTRATION: mlx_gen::gen_core::MemoryRegistration =
    mlx_gen::gen_core::MemoryRegistration {
        provider_id: MODEL_ID_FAST,
        contract: |spec| crate::memory_strategy::memory_strategy_contract(MODEL_ID_FAST, spec),
        safety_check: crate::memory_strategy::registered_safety_check,
    };

pub const QUALITY_MEMORY_EXECUTION: mlx_gen::gen_core::MemoryExecutionRegistration =
    mlx_gen::gen_core::MemoryExecutionRegistration {
        provider_id: MODEL_ID,
        valid_fixtures: crate::memory_strategy::registered_valid_fixture,
        prepare_execution: |spec, contract, context| {
            crate::memory_strategy::registered_prepare_execution(MODEL_ID, spec, contract, context)
        },
    };

pub const FAST_MEMORY_EXECUTION: mlx_gen::gen_core::MemoryExecutionRegistration =
    mlx_gen::gen_core::MemoryExecutionRegistration {
        provider_id: MODEL_ID_FAST,
        valid_fixtures: crate::memory_strategy::registered_valid_fixture,
        prepare_execution: |spec, contract, context| {
            crate::memory_strategy::registered_prepare_execution(
                MODEL_ID_FAST,
                spec,
                contract,
                context,
            )
        },
    };
#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    fn test_direct_execution_handle(
        reject_apply: bool,
        configured: Rc<Cell<usize>>,
        outcomes: Rc<RefCell<Vec<gen_core::MemoryRunOutcome>>>,
    ) -> gen_core::MemoryRunHandle<'static> {
        let spec = LoadSpec::new(WeightsSource::Dir("/sc-27307-absent".into()));
        let contract = crate::memory_strategy::memory_strategy_contract(MODEL_ID, &spec).unwrap();
        let context = gen_core::MemoryRunContext {
            selection: contract
                .representative_selection(
                    gen_core::MemoryStrategy::Resident,
                    gen_core::MemoryNumericTier {
                        precision: Precision::Bf16,
                        quant: None,
                        component_precision_floors: &[],
                    },
                    false,
                )
                .unwrap(),
            optimization_authority: gen_core::MemoryOptimizationAuthority::Resident,
            calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
            calibration_fingerprint: String::new(),
            load_shape: contract.load_shape,
            mode: gen_core::MemoryMode::TextToImage,
            has_reference: false,
            use_pid: false,
            has_phases: false,
            geometry: gen_core::MemoryGeometry {
                width: 1024,
                height: 1024,
                batch: 1,
                frames: 1,
                reference_count: 0,
            },
            reference_resources: None,
            overlay: None,
            budget: gen_core::MemoryBudget {
                total_bytes: 8 << 30,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 1 << 30,
            cache_state: gen_core::MemoryCacheState::Cold,
            evidence_revision: "direct-execution-test".to_owned(),
            low_res_start: None,
        };
        let mut execution =
            gen_core::PreparedMemoryExecution::from_contract(&contract, &context).unwrap();
        execution.memory = Some(gen_core::GenerationMemory {
            chunk_attention: true,
            attention_chunk_size: Some(123),
            ..Default::default()
        });
        let guard = gen_core::FnExecutionGuard::with_hooks(
            MODEL_ID,
            move |_, _| {
                configured.set(configured.get() + 1);
                if reject_apply {
                    Err(gen_core::Error::Unsupported("crossed request".into()))
                } else {
                    Ok(())
                }
            },
            move |outcome| {
                let mut recorded = outcomes.borrow_mut();
                if !recorded.is_empty() {
                    return Err(gen_core::Error::Msg("finished twice".into()));
                }
                recorded.push(outcome);
                Ok(())
            },
        );
        gen_core::MemoryRunHandle::new(execution, guard)
    }

    #[test]
    fn typed_direct_scope_configures_and_finishes_every_terminal_outcome_once() {
        let configured = Rc::new(Cell::new(0));
        let outcomes = Rc::new(RefCell::new(Vec::new()));
        let mut complete =
            test_direct_execution_handle(false, configured.clone(), outcomes.clone());
        let mut request = GenerationRequest::default();
        let value = SenseNova::run_direct_execution(&mut complete, &mut request, |configured| {
            assert_eq!(
                configured
                    .memory
                    .and_then(|memory| memory.attention_chunk_size),
                Some(123)
            );
            Ok(7)
        })
        .unwrap();
        assert_eq!(value, 7);
        assert_eq!(configured.get(), 1);
        assert_eq!(*outcomes.borrow(), [gen_core::MemoryRunOutcome::Complete]);

        let canceled_outcomes = Rc::new(RefCell::new(Vec::new()));
        let mut canceled =
            test_direct_execution_handle(false, Rc::new(Cell::new(0)), canceled_outcomes.clone());
        let result: Result<()> = SenseNova::run_direct_execution(
            &mut canceled,
            &mut GenerationRequest::default(),
            |_| Err(Error::Canceled),
        );
        assert!(matches!(result, Err(Error::Canceled)));
        assert_eq!(
            *canceled_outcomes.borrow(),
            [gen_core::MemoryRunOutcome::Canceled]
        );

        let failed_outcomes = Rc::new(RefCell::new(Vec::new()));
        let mut failed =
            test_direct_execution_handle(false, Rc::new(Cell::new(0)), failed_outcomes.clone());
        let result: Result<()> =
            SenseNova::run_direct_execution(&mut failed, &mut GenerationRequest::default(), |_| {
                Err(Error::Msg("operation failed".into()))
            });
        assert!(result.is_err());
        assert!(matches!(
            failed_outcomes.borrow().as_slice(),
            [gen_core::MemoryRunOutcome::Error { message }] if message == "operation failed"
        ));

        let crossed_configured = Rc::new(Cell::new(0));
        let crossed_outcomes = Rc::new(RefCell::new(Vec::new()));
        let mut crossed = test_direct_execution_handle(
            true,
            crossed_configured.clone(),
            crossed_outcomes.clone(),
        );
        let mut called = false;
        let result: Result<()> = SenseNova::run_direct_execution(
            &mut crossed,
            &mut GenerationRequest::default(),
            |_| {
                called = true;
                Ok(())
            },
        );
        assert!(result.is_err());
        assert!(!called);
        assert_eq!(crossed_configured.get(), 1);
        assert!(matches!(
            crossed_outcomes.borrow().as_slice(),
            [gen_core::MemoryRunOutcome::Error { .. }]
        ));
    }

    #[test]
    fn interleave_output_count_is_exactly_admission_bound() {
        let request = GenerationRequest {
            count: 4,
            ..Default::default()
        };
        assert!(validate_interleave_count(&request, 4).is_ok());
        for crossed in [0, 3, 5, 11] {
            assert!(validate_interleave_count(&request, crossed).is_err());
        }
    }

    #[test]
    fn request_guard_reports_post_materialization_mutation_even_after_operation_error() {
        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp.path().to_path_buf();
        let path = root.join("model.safetensors");
        std::fs::write(&path, [0_u8; 8]).unwrap();
        let artifact = crate::memory_strategy::PinnedArtifact::verify_file(&path).unwrap();
        let result: Result<()> = guard_pinned_artifact(Some(&artifact), || {
            let replacement = root.join("replacement.safetensors");
            std::fs::write(&replacement, [1_u8; 8]).unwrap();
            std::fs::rename(replacement, &path).unwrap();
            Err(Error::Msg("earlier generation failure".to_owned()))
        });
        let error = result.unwrap_err().to_string();
        assert!(error.contains("replaced or mutated"), "got: {error}");
        assert!(
            !error.contains("earlier generation failure"),
            "got: {error}"
        );
    }

    #[test]
    fn descriptor_is_sensenova() {
        let d = descriptor();
        assert_eq!(d.id, "sensenova_u1_8b");
        assert_eq!(d.modality, Modality::Image);
        assert!(d.capabilities.accepts(ConditioningKind::Reference));
        assert!(d.capabilities.accepts(ConditioningKind::MultiReference));
        assert!(d.capabilities.supports_guidance);
        assert!(d.capabilities.supports_true_cfg);
    }

    /// SW-7520: both ids advertise the shared SenseNova NAG capability (the Candle twin's value);
    /// the base id's default text guidance (4.0) is CFG on and refused, guidance 1.0 resolves,
    /// image CFG is refused, phi 0 resolves to the ordinary path, a reserved marker in the negative
    /// prompt is refused, and VQA / interleave refuse NAG with a typed reason.
    #[test]
    fn descriptors_advertise_sensenova_nag_and_refuse_cfg() {
        let nag = gen_core::NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        for (desc, fast) in [(descriptor(), false), (descriptor_fast(), true)] {
            assert_eq!(
                desc.capabilities.nag,
                Some(gen_core_family::sensenova_u1::sensenova_u1_nag_capability(
                    fast
                ))
            );
            let caps = &desc.capabilities;
            let request = |guidance: Option<f32>, true_cfg: Option<f32>| GenerationRequest {
                prompt: "a red fox".into(),
                width: 512,
                height: 512,
                guidance,
                true_cfg,
                conditioning: vec![Conditioning::Reference {
                    image: Image::default(),
                    strength: None,
                }],
                features: gen_core::FeatureParams {
                    nag: Some(nag.clone()),
                    ..Default::default()
                },
                ..Default::default()
            };
            assert_eq!(caps.resolve_nag(&request(None, None)).is_ok(), fast);
            assert_eq!(
                caps.resolve_nag(&request(Some(1.0), None)).unwrap(),
                Some(&nag)
            );
            assert!(caps.resolve_nag(&request(Some(1.0), Some(1.5))).is_err());
            assert!(caps.resolve_nag(&request(Some(2.0), None)).is_err());
            let mut off = request(Some(1.0), None);
            off.features.nag.as_mut().unwrap().phi = 0.0;
            assert!(caps.resolve_nag(&off).unwrap().is_none());
            assert!(desc
                .capabilities
                .validate_request(desc.id, &request(Some(1.0), None))
                .is_ok());

            let mut marked = request(Some(1.0), None);
            marked.features.nag.as_mut().unwrap().negative_prompt = "x <img> y".into();
            assert!(matches!(
                validate_reserved_image_markers(desc.id, &marked),
                Err(Error::Unsupported(message)) if message.contains("NAG negative prompt")
            ));
            assert!(validate_reserved_image_markers(desc.id, &request(Some(1.0), None)).is_ok());
            assert!(matches!(
                refuse_direct_nag(&request(Some(1.0), None)),
                Err(Error::Unsupported(_))
            ));
            // Inactive NAG is the ordinary path there too, like every route without the capability.
            assert!(refuse_direct_nag(&off).is_ok());
            assert!(refuse_direct_nag(&GenerationRequest::default()).is_ok());
        }
    }

    /// SW-7522: the provider's `request_nag_workspace_bytes` is the shared SenseNova law over its
    /// descriptor, which reads the size [`image_to_chw01`] encodes each source at. The generator
    /// itself needs weights to build, so this prices through the descriptor the override passes.
    #[test]
    fn nag_workspace_prices_source_rows_in_the_negative_prefix() {
        use gen_core_family::sensenova_u1::{
            request_nag_workspace_bytes, source_image_size, NAG_MAX_TEXT_TOKENS,
            NAG_REFERENCE_TOKENS, SENSENOVA_U1_NAG_WORKSPACE,
        };
        assert_eq!(CELL, gen_core_family::sensenova_u1::CELL);
        let source = |side: u32| Image {
            width: side,
            height: side,
            pixels: vec![96; (side * side * 3) as usize],
        };
        let request = |sources: Vec<Image>, nag: Option<gen_core::NagConfig>| {
            let mut req = GenerationRequest {
                prompt: "make it night".into(),
                width: 1024,
                height: 1024,
                count: 1,
                guidance: Some(1.0),
                ..Default::default()
            };
            if !sources.is_empty() {
                req.conditioning = vec![Conditioning::MultiReference { images: sources }];
            }
            req.features.nag = nag;
            req
        };
        let active = gen_core::NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        let text = u64::from(NAG_MAX_TEXT_TOKENS);
        let law = |caption: u64| {
            SENSENOVA_U1_NAG_WORKSPACE
                .incremental_workspace_bytes(1024, 1024, 1, caption, caption, 0)
        };
        for desc in [descriptor(), descriptor_fast()] {
            let caps = &desc.capabilities;
            let two = request(vec![source(2048), source(2048)], Some(active.clone()));
            assert_eq!(
                request_nag_workspace_bytes(caps, &two).unwrap(),
                Some(law(text + 2 * u64::from(NAG_REFERENCE_TOKENS)))
            );
            let small = request(vec![source(64)], Some(active.clone()));
            assert_eq!(
                request_nag_workspace_bytes(caps, &small).unwrap(),
                Some(law(text + 16 * 16 + 16))
            );
            for inactive in [
                None,
                Some(gen_core::NagConfig {
                    phi: 0.0,
                    ..active.clone()
                }),
                Some(gen_core::NagConfig {
                    alpha: 0.0,
                    ..active.clone()
                }),
            ] {
                let req = request(vec![source(2048)], inactive);
                assert_eq!(request_nag_workspace_bytes(caps, &req).unwrap(), None);
            }
            let t2i = request(Vec::new(), Some(active.clone()));
            let default = gen_core::nag_request_workspace_bytes(
                caps,
                &t2i,
                gen_core::NagRequestShape::of(&t2i),
            )
            .unwrap();
            assert!(default.is_some());
            assert_eq!(request_nag_workspace_bytes(caps, &t2i).unwrap(), default);
            // The negative query is never truncated: a 2000-byte negative prices the template
            // and its 2000 rows in the negative branch, above the 1024-row price.
            let long = gen_core::NagConfig {
                negative_prompt: "blurry, ".repeat(250),
                ..active.clone()
            };
            let negative = gen_core_family::sensenova_u1::QUERY_TEMPLATE_TOKENS + 2000;
            assert!(negative > text);
            assert_eq!(
                request_nag_workspace_bytes(caps, &request(Vec::new(), Some(long))).unwrap(),
                Some(
                    SENSENOVA_U1_NAG_WORKSPACE
                        .incremental_workspace_bytes(1024, 1024, 1, text, negative, 0)
                )
            );
        }
        // The encode resizes a 64² source to the 512² floor the price reads.
        let encoded = image_to_chw01(&source(64)).unwrap();
        assert_eq!(encoded.shape(), &[3, 512, 512]);
        assert_eq!(source_image_size(64, 64).unwrap(), (512, 512));
    }

    /// A reserved marker in the stored NAG negative prompt is refused only when NAG is active.
    /// `phi` 0 or `alpha` 0 is the exact NAG-off bypass: the negative is never encoded, so the
    /// request is admitted as the ordinary path. The positive prompt is checked either way. Pure
    /// admission (capability floor + marker check, the order `validate` runs them); no weights.
    #[test]
    fn reserved_markers_in_nag_negative_are_refused_only_when_nag_is_active() {
        for desc in [descriptor(), descriptor_fast()] {
            for marker in RESERVED_IMAGE_MARKERS {
                let request = |phi: f32, alpha: f32, prompt: &str| GenerationRequest {
                    prompt: prompt.into(),
                    width: 512,
                    height: 512,
                    guidance: Some(1.0),
                    conditioning: vec![Conditioning::Reference {
                        image: Image::default(),
                        strength: None,
                    }],
                    features: gen_core::FeatureParams {
                        nag: Some(gen_core::NagConfig {
                            negative_prompt: format!("blurry {marker} text"),
                            phi,
                            alpha,
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                    ..Default::default()
                };
                let admit = |req: &GenerationRequest| -> gen_core::Result<()> {
                    desc.capabilities.validate_request(desc.id, req)?;
                    validate_reserved_image_markers(desc.id, req).map_err(Into::into)
                };
                let active = gen_core::NagConfig::default();
                for (phi, alpha) in [(0.0, active.alpha), (active.phi, 0.0)] {
                    let off = request(phi, alpha, "a red fox");
                    assert!(off.active_nag().is_none());
                    admit(&off).unwrap_or_else(|e| {
                        panic!(
                            "{}: NAG off (phi {phi}, alpha {alpha}) with {marker}: {e}",
                            desc.id
                        )
                    });
                    // NAG off does not relax the positive prompt.
                    let positive = request(phi, alpha, &format!("a {marker} fox"));
                    assert!(matches!(
                        admit(&positive),
                        Err(gen_core::Error::Unsupported(message))
                            if message == format!(
                                "{}: prompt contains reserved internal image marker {marker}",
                                desc.id
                            )
                    ));
                }
                let on = request(active.phi, active.alpha, "a red fox");
                assert!(on.active_nag().is_some());
                assert!(matches!(
                    admit(&on),
                    Err(gen_core::Error::Unsupported(message))
                        if message == format!(
                            "{}: NAG negative prompt contains reserved internal image marker {marker}",
                            desc.id
                        )
                ));
            }
        }
    }

    #[test]
    fn true_cfg_is_reference_image_guidance_not_text_cfg() {
        let request = GenerationRequest {
            prompt: "turn this into a watercolor".into(),
            true_cfg: Some(1.75),
            conditioning: vec![Conditioning::Reference {
                image: Image::default(),
                strength: None,
            }],
            ..Default::default()
        };
        assert_eq!(
            image_cfg_scale(&request),
            1.75,
            "request.true_cfg must reach T2iOptions.img_cfg_scale verbatim"
        );
        assert!(validate_dims_and_steps(MODEL_ID, &request).is_ok());

        let no_reference = GenerationRequest {
            conditioning: vec![],
            ..request.clone()
        };
        let error = validate_dims_and_steps(MODEL_ID, &no_reference)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("requires Reference"),
            "true_cfg on txt2img would otherwise be silently ignored: {error}"
        );

        let empty_multi = GenerationRequest {
            conditioning: vec![Conditioning::MultiReference { images: vec![] }],
            ..request
        };
        assert!(
            validate_dims_and_steps(MODEL_ID, &empty_multi).is_err(),
            "an empty MultiReference does not create the image-guidance branch"
        );
        assert_eq!(
            image_cfg_scale(&GenerationRequest::default()),
            1.0,
            "unset true_cfg preserves the reference path's neutral image-guidance scale"
        );
    }

    #[test]
    fn descriptor_fast_differs_only_in_id() {
        let base = descriptor();
        let fast = descriptor_fast();
        assert_eq!(fast.id, "sensenova_u1_8b_fast");
        assert_ne!(fast.id, base.id);
        // Same capability surface as the base — only the id (and the generation defaults) differ.
        assert_eq!(fast.family, base.family);
        assert_eq!(fast.modality, base.modality);
        assert_eq!(
            fast.capabilities.supports_guidance,
            base.capabilities.supports_guidance
        );
        assert_eq!(
            fast.capabilities.supports_true_cfg,
            base.capabilities.supports_true_cfg
        );
        assert!(fast.capabilities.accepts(ConditioningKind::Reference));
        assert!(fast.capabilities.accepts(ConditioningKind::MultiReference));
        assert!(!fast.capabilities.supports_lora);
        assert_eq!(fast.capabilities.max_size, base.capabilities.max_size);
    }

    #[test]
    fn registered_in_registry() {
        // The explicit family catalog contains both ids.
        let ids: Vec<&str> = crate::provider_registry()
            .unwrap()
            .generators()
            .copied()
            .map(|r| (r.descriptor)().id)
            .collect();
        assert!(ids.contains(&MODEL_ID), "{MODEL_ID} not registered");
        assert!(
            ids.contains(&MODEL_ID_FAST),
            "{MODEL_ID_FAST} not registered"
        );
    }

    #[test]
    fn load_rejects_single_file() {
        let spec = LoadSpec::new(WeightsSource::File("/tmp/x.safetensors".into()));
        assert!(load(&spec).is_err());
        // The fast loader rejects a single file the same way (before touching the LoRA).
        assert!(load_fast(&spec).is_err());
    }

    /// sc-13664: the fast loader resolves its distill LoRA from caller-supplied paths only (the
    /// `distill_lora` component, else the co-located snapshot file) — no `$SENSENOVA_DISTILL_LORA`, no
    /// HF-cache scan. A dense-base fast load with neither staged fails **at load** (fail-fast, before
    /// the config/weights I/O) with an actionable error naming the component. Weights-free:
    /// `/nonexistent` has no marker and no co-located LoRA.
    #[test]
    fn fast_load_requires_distill_lora_path() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let err = load_fast(&spec).err().expect("err").to_string();
        assert!(err.contains("distill_lora"), "got: {err}");
        assert!(!err.contains("SENSENOVA_DISTILL_LORA"), "got: {err}");
    }

    /// sc-13664: a staged-but-nonexistent `distill_lora` component errors at load naming the component
    /// (not a bare later I/O error); a `Dir` staged where a `.safetensors` file is required is rejected.
    #[test]
    fn fast_load_validates_distill_lora_component() {
        let missing = LoadSpec::new(WeightsSource::Dir("/nonexistent".into())).with_component(
            "distill_lora",
            WeightsSource::File("/nope/lora.safetensors".into()),
        );
        let err = load_fast(&missing).err().expect("err").to_string();
        assert!(err.contains("distill_lora"), "got: {err}");
        assert!(err.contains("does not exist"), "got: {err}");

        let as_dir = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()))
            .with_component("distill_lora", WeightsSource::Dir("/some/dir".into()));
        let err = load_fast(&as_dir).err().expect("err").to_string();
        assert!(err.contains("distill_lora"), "got: {err}");
    }

    /// sc-13658/sc-13664: an unrecognized component key is rejected at load (typed `Unsupported`).
    #[test]
    fn fast_load_rejects_unknown_component() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into())).with_component(
            "bogus_component",
            WeightsSource::File("/x.safetensors".into()),
        );
        assert!(matches!(
            load_fast(&spec).err().expect("err"),
            Error::Unsupported(_)
        ));
    }

    #[test]
    fn both_loaders_reject_user_adapters() {
        // `supports_lora=false` on both ids; the distill LoRA is merged internally by `load_fast`,
        // never supplied via `spec.adapters`.
        let mut spec = LoadSpec::new(WeightsSource::Dir("/tmp/does-not-exist".into()));
        spec.adapters = vec![mlx_gen::AdapterSpec::new(
            "/tmp/some.safetensors".into(),
            1.0,
            mlx_gen::AdapterKind::Lora,
        )];
        let msg = |r: Result<Box<dyn Generator>>| match r {
            Err(e) => e.to_string(),
            Ok(_) => panic!("expected an error rejecting adapters"),
        };
        assert!(msg(load(&spec)).contains("adapters"));
        assert!(msg(load_fast(&spec)).contains("adapters"));
    }

    #[test]
    fn validate_rejects_unaligned_size() {
        let d = descriptor();
        let req = GenerationRequest {
            width: 300,
            height: 256,
            ..Default::default()
        };
        // Capability floor passes (in range) but the 32-alignment check rejects 300.
        assert!(d.capabilities.validate_request(MODEL_ID, &req).is_ok());
        assert!(!300u32.is_multiple_of(CELL));
        let err = validate_dims_and_steps(MODEL_ID, &req)
            .unwrap_err()
            .to_string();
        assert!(err.contains("multiple of"), "got: {err}");
        // F-143: the rejecting model's own id is in the message, so the fast variant attributes the
        // error to `sensenova_u1_8b_fast`, not the hardcoded base id.
        let fast_err = validate_dims_and_steps(MODEL_ID_FAST, &req)
            .unwrap_err()
            .to_string();
        assert!(
            fast_err.contains(MODEL_ID_FAST),
            "fast id should appear: {fast_err}"
        );

        // sc-12612: `CELL` is the pinned stride SceneWorks ties every advertised SenseNova bucket to.
        // Pin the value and mutation-check that a size which is a multiple of 16 but not CELL (32) is
        // still rejected with the stride error, and an on-stride size passes.
        assert_eq!(CELL, 32);
        let off_stride = validate_dims_and_steps(
            MODEL_ID,
            &GenerationRequest {
                width: 1040, // 65×16 — a multiple of 16 but not CELL
                height: 512,
                ..Default::default()
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            off_stride.contains("multiple of 32"),
            "expected the stride error, got: {off_stride}"
        );
        assert!(validate_dims_and_steps(
            MODEL_ID,
            &GenerationRequest {
                width: 1024, // 32×32 — on-stride
                height: 512,
                ..Default::default()
            },
        )
        .is_ok());
    }

    #[test]
    fn reserved_image_markers_are_typed_refusals_for_text_and_image_requests() {
        for conditioning in [
            vec![],
            vec![Conditioning::Reference {
                image: Image::default(),
                strength: None,
            }],
        ] {
            for marker in RESERVED_IMAGE_MARKERS {
                let request = GenerationRequest {
                    prompt: format!("preserve the literal {marker} label"),
                    width: 512,
                    height: 512,
                    conditioning: conditioning.clone(),
                    ..Default::default()
                };
                let err: gen_core::Error = validate_reserved_image_markers(MODEL_ID, &request)
                    .expect_err("reserved tokenizer markers must never reach the position builder")
                    .into();
                assert!(matches!(err, gen_core::Error::Unsupported(_)));
                assert_eq!(
                    err.to_string(),
                    format!(
                        "unsupported: {MODEL_ID}: prompt contains reserved internal image marker {marker}"
                    )
                );
            }
        }

        // `<image>` is the public interleave placeholder. It must survive admission so the
        // existing synthetic it2i/VQA parity fixtures can expand it to the matching vision spans.
        let public_marker = GenerationRequest {
            prompt: "compare this <image> with the description".into(),
            width: 512,
            height: 512,
            conditioning: vec![Conditioning::Reference {
                image: Image::default(),
                strength: None,
            }],
            ..Default::default()
        };
        assert!(validate_reserved_image_markers(MODEL_ID, &public_marker).is_ok());
    }

    #[test]
    fn validate_rejects_zero_steps() {
        // F-125: `steps == 0` builds an empty denoise trajectory → `.expect("at least one step")`
        // panic. Reject at the boundary; `None` and any positive count pass.
        let bad = GenerationRequest {
            width: 512,
            height: 512,
            steps: Some(0),
            ..Default::default()
        };
        let err = validate_dims_and_steps(MODEL_ID, &bad)
            .unwrap_err()
            .to_string();
        assert!(err.contains("steps must be >= 1"), "got: {err}");

        for steps in [None, Some(1), Some(50)] {
            let ok = GenerationRequest {
                width: 512,
                height: 512,
                steps,
                ..Default::default()
            };
            assert!(
                validate_dims_and_steps(MODEL_ID, &ok).is_ok(),
                "steps={steps:?}"
            );
        }
    }
}
