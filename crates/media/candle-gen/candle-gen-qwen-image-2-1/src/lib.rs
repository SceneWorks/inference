//! # candle-gen-qwen-image-2-1
//!
//! The **Qwen-Image 2.1** provider crate for [`candle-gen`](candle_gen) (sc-24109) — the candle
//! (Windows/CUDA) sibling of `mlx-gen-qwen-image-2-1` (sc-24108) and a native port of the frozen
//! upstream `QwenImage21Pipeline`: Qwen3-VL-8B text conditioning, the 32-layer single-stream
//! block-causal DiT, the resolution-shifted flow-match Euler schedule, and the 64-channel / 16×
//! **RGBA** autoencoder — registered as the distinct engine id [`MODEL_ID`] (`qwen_image_2_1`).
//! It is **not** a checkpoint alias of the 2512 `candle-gen-qwen-image` crate: the DiT
//! (single-stream, shared modulation, block-causal joint sequence, unpatched 64-ch latents), the
//! text tower (Qwen3-VL, last-layer pre-norm hidden states) and the VAE (4-channel in/out, 16×
//! spatial, learned-shortcut-free residual up/down) are all new architectures.
//!
//! ## Frozen upstream
//!
//! Every numeric leaf mirrors the pinned sources recorded in [`UPSTREAM_HF_REVISION`],
//! [`UPSTREAM_DIFFUSERS_REVISION`] and [`UPSTREAM_GITHUB_REVISION`] (see `UPSTREAM.md`); the parity
//! fixtures this crate's tests read are the **same** committed `.safetensors` the MLX twin reads
//! (`crates/media/mlx-gen/mlx-gen-qwen-image-2-1/tests/fixtures/`, produced by
//! `crates/media/mlx-gen/tools/dump_qwen21_*.py` from those exact revisions), so both backends are
//! held to one numeric reference. The weights are distributed under the **Qwen Research License**
//! (research/evaluation only) — [`UPSTREAM_LICENSE_NOTICE`] is the attribution the licence requires
//! every derived bundle to carry (`NOTICE`).
//!
//! ## What ships in this story
//!
//! Text-to-image at the seven upstream presets (any 32-px-multiple size in range), steps, seed,
//! true-CFG guidance with a negative prompt, seeded determinism, progress + cancellation through
//! the shared `run_flow_sampler` contract, and Resident/Sequential residency. The VAE decodes RGBA
//! ([`QwenImage21Vae::decode_rgba`]), and the request's `output_channels` selects what
//! reaches the caller: `Rgb` (the default) composites that decode over white
//! ([`pipeline::rgba_to_rgb_over_white`]) and emits an `Image`, while `Rgba` emits the
//! four-channel decode unflattened as an `RgbaImage` with straight alpha (sc-24111). There is
//! ONE decode either way — upstream has no transparency flag, always decodes four channels,
//! and leaves *whether* a render is transparent to the prompt; see `UPSTREAM.md`.
//! A request asking for `GenerationMemory::tile_vae_decode` gets the **bounded** decode
//! ([`QwenImage21Vae::decode_rgba_tiled`]): the decoder's global head runs once and only the
//! up-sampling tail — where the 144-channel full-resolution spike lives — is tiled and
//! trapezoidally blended, over the one [`VaeTiling::QWEN_IMAGE_2_1`] geometry gen-core declares for
//! both engines.
//!
//! Reference conditioning (sc-24110) rides the **same** upstream call: `Conditioning::Reference`
//! and `Conditioning::MultiReference` are flattened, in request order, into one ordered list of
//! one to ten condition images, which reach the Qwen3-VL vision tower (via [`mod@reference`] and
//! [`text_encoder::QwenImage21TextEncoder::encode_conditioning`]) as well as the VAE (via
//! [`pipeline::encode_references`]). Upstream has no mask tensor and performs no inpainting, so
//! `Conditioning::Mask` is deliberately unadvertised and refused with the workaround named — see
//! `UPSTREAM.md`.
//!
//! Adapters (sc-24157): LoRA and PEFT-stamped LoKr stack as forward-time additive residuals over
//! the DiT's projections on every tier (dense bf16 and packed q8/q4), each at its own strength;
//! LyCORIS LoHa folds into the dense weights on the bf16 tier and is a typed refusal on a packed
//! one. See [`mod@adapters`].
//!
//! Training (sc-24160): the text-to-image LoRA/LoKr trainer [`QwenImage21Trainer`], registered as
//! trainer id [`TRAINER_ID`] (`qwen_image_2_1`) — staged caption/latent caching, a snapshot-derived
//! memory preflight, optional per-block gradient checkpointing, checkpoints + resume, previews, and
//! adapters that load back strictly through [`mod@adapters`] with the MLX trainer's key layout. See
//! [`mod@training`].
//!
//! Turbo (sc-25901): the distilled `Qwen/Qwen-Image-2.1-Turbo` checkpoint is a **second engine
//! id**, [`TURBO_MODEL_ID`] (`qwen_image_2_1_turbo`), served by the same code. It shares the base
//! transformer config, presets and licence; what differs is the schedule, which is the sigma list
//! the snapshot itself saves (`model_index.json` `sample_sigmas`, [`SavedSigmaSchedule`]) rather than
//! one derived from the resolution — see [`scheduler::resample_saved_sigmas`], [`descriptor_turbo`] and
//! `UPSTREAM.md`. Each snapshot under the other id is a typed refusal
//! ([`loader::check_snapshot_variant`]).
//!
//! ## Deliberate differences from the MLX twin
//!
//! * `backend = "candle"`, `mac_only = false`.
//! * **No on-the-fly Q4/Q8.** MLX quantizes the DiT's Linears at load (`spec.quantize`); candle has
//!   no affine-quantize-at-load path, so [`load`] refuses `LoadSpec::quantize` with a typed
//!   `Unsupported` and the descriptor advertises no `supported_quants`. A snapshot that is
//!   **already** an MLX-packed tier still loads: every DiT Linear goes through
//!   `candle_gen::quant::AdaptLinear::linear_detect_gs`, the same packed-detect seam
//!   `candle-gen-qwen-image` uses.
//! * Noise is drawn from the shared launch-portable CPU `StdRng` (`candle_gen::seed`), not MLX's
//!   RNG, so a seed reproduces within a backend but not across the two.
//! * The Qwen3 decoder block is ported here rather than reused from `candle-gen-z-image` (whose
//!   copy is a private module pinned to Z-Image's layer[-2] / `model.` conventions); the MLX twin
//!   could reuse `mlx_gen_z_image::text_encoder::EncoderLayer` because that one is public and
//!   convention-free.
//!
//! [`QwenImage21Vae::decode_rgba`]: crate::vae::QwenImage21Vae::decode_rgba
//! [`QwenImage21Vae::decode_rgba_tiled`]: crate::vae::QwenImage21Vae::decode_rgba_tiled
//! [`VaeTiling::QWEN_IMAGE_2_1`]: candle_gen::gen_core::tiling::VaeTiling::QWEN_IMAGE_2_1

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_core::Tensor, ()>::Err(()));
};

use std::path::Path;
use std::sync::Mutex;

use candle_core::{Device, Tensor};
use candle_gen::attention::AttentionPlan;
use candle_gen::gen_core::nag::NagTextShift;
use candle_gen::gen_core::{
    self, Capabilities, GenerationOutput, GenerationRequest, Generator, LoadSpec, Modality,
    ModelDescriptor, OutputChannels, Precision, Progress, Quant, SizeFloor,
};
use candle_gen::residency::Residency;
use candle_gen::{CandleError as Error, Result};
use gen_core_family::qwen_image_2_1::nag::{
    prompt_row_limit, qwen_image_2_1_nag_capability, qwen_image_2_1_request_nag_workspace_bytes,
};
use gen_core_family::qwen_image_2_1::pag::{
    qwen_image_2_1_pag_capability, qwen_image_2_1_turbo_pag_capability,
};
use gen_core_tokenizer::TextTokenizer;

pub mod adapters;
pub mod config;
pub mod loader;
pub mod memory_strategy;
pub mod pipeline;
pub mod quant;
pub mod reference;
pub mod scheduler;
pub mod text_encoder;
pub mod training;
pub mod transformer;
pub mod vae;
pub mod weight_plan;

/// Hugging Face repository the production snapshot layout is frozen from.
pub const UPSTREAM_HF_REPO: &str = "Qwen/Qwen-Image-2.1";
/// Pinned `Qwen/Qwen-Image-2.1` revision (weights, configs, tokenizer, scheduler config).
pub const UPSTREAM_HF_REVISION: &str = "790c92633540aa0cb11d9abf19eb46d861714758";
/// GitHub repository carrying the upstream presets, defaults and prompt-rewrite tooling.
pub const UPSTREAM_GITHUB_REPO: &str = "QwenLM/Qwen-Image-2.1";
/// Pinned `QwenLM/Qwen-Image-2.1` commit (README presets / 40-step default / RGBA prompt form).
pub const UPSTREAM_GITHUB_REVISION: &str = "fb7ae1d1f9611cd91524d03c53c5246b36ac8577";
/// Pinned `huggingface/diffusers` commit whose `QwenImage21Pipeline`,
/// `QwenImage21Transformer2DModel`, `AutoencoderKLQwenImage21` and
/// `FlowMatchEulerDiscreteScheduler` are the numeric reference for every port here.
pub const UPSTREAM_DIFFUSERS_REVISION: &str = "8b3c707ebd3ec4881f4190cf42931da07eaf3b65";
/// Licence the pinned weights are distributed under.
pub const UPSTREAM_LICENSE: &str = "Qwen Research License Agreement (research/evaluation only)";
/// The attribution notice the Qwen Research License §3(c) requires in every distributed copy.
pub const UPSTREAM_LICENSE_NOTICE: &str = "Qwen is licensed under the Qwen RESEARCH LICENSE \
    AGREEMENT, Copyright (c) 2026 Hangzhou Tongyi Laboratory Technology Co., Ltd. All Rights \
    Reserved.";

pub use config::{
    ConfigFile, SavedSigmaSchedule, SchedulerConfig, SizePreset, TextEncoderConfig,
    TransformerConfig, VaeConfig, Variant, VisionConfig, DEFAULT_STEPS, DEFAULT_TRUE_CFG,
    IMAGE_TOKENS_PER_SLOT, MAX_REFERENCE_IMAGES, OUTPUT_RESOLUTION, PRESETS, SIZE_MULTIPLE,
    SYSTEM_PROMPT, VAE_SCALE_FACTOR, VISION_MERGE_SIZE, VISION_PATCH_SIZE,
};
pub use loader::{
    check_snapshot_variant, load_saved_sigma_schedule, load_scheduler_config, load_text_encoder,
    load_tokenizer, load_transformer, load_transformer_block_streamed, load_vae,
    load_vision_config,
};
pub use memory_strategy::{admission_geometry, AdmissionGeometry};
pub use pipeline::{
    create_noise, decode_rgb, decode_rgba, decode_tiling, denoise, denoise_reported,
    denoise_reported_with_nag, denoise_reported_with_pag, denoise_reported_with_pag_and_run,
    encode_prompt, encode_references, joint_branch, joint_images, joint_layout,
    missing_vision_tower, pack_latents, prepare_conditioning_references, rgba_to_rgb_over_white,
    text_rows, unpack_latents, DenoiseInputs, DenoiseReport, EvaluationPath, JointBranch,
    KvCacheMode, KvCachePath, ModelEvaluation, PromptBranch, ReferenceConditioning, DECODE_OVERLAP,
    DECODE_TILE_EDGE,
};
pub use quant::{Tier, GROUP_SIZE};
pub use reference::{
    calculate_dimensions, collect_references, prepare_reference, prepare_references,
    reference_derived_size, reference_fit, reference_target_size, validate_reference_count,
    PreparedReference,
};
pub use text_encoder::{
    image_pad_token_id, prompt_template, prompt_template_ti2i, system_prefix,
    system_prompt_drop_count, QwenImage21TextEncoder, TextConditioning, IMAGE_PAD_TOKEN,
};
pub use training::{QwenImage21Trainer, ADAPTER_PROVENANCE, TRAINER_ID};
pub use transformer::{
    nag_cached_prefix_layout, JointLayout, NagGuide, NegativePrefix, PrefixKvCache,
    QwenImage21Transformer, Segment, BLOCK_ADAPTER_TARGETS, GLOBAL_ADAPTER_TARGETS,
};
pub use vae::QwenImage21Vae;

/// Registry id for Qwen-Image 2.1 (the SceneWorks worker's `payload.model`).
pub const MODEL_ID: &str = "qwen_image_2_1";
/// Registry id for Qwen-Image 2.1 **Turbo** (sc-25901) — the distilled checkpoint, served by the
/// same code over the sigma list its own snapshot saves. See [`descriptor_turbo`].
pub const TURBO_MODEL_ID: &str = "qwen_image_2_1_turbo";
/// Hugging Face repository the Turbo snapshot layout is frozen from.
pub const UPSTREAM_TURBO_HF_REPO: &str = "Qwen/Qwen-Image-2.1-Turbo";
/// Pinned `Qwen/Qwen-Image-2.1-Turbo` revision. Its `transformer/config.json`, presets and licence
/// are the base repository's; it differs in `model_index.json` (`sample_sigmas`), in
/// `scheduler/scheduler_config.json` (static, unshifted), and in two storage details the loaders
/// already absorb (a bf16 VAE, a single-file text tower).
pub const UPSTREAM_TURBO_HF_REVISION: &str = "fc13ba1986fcb905854dc8de2f52eee395f49b5b";
/// `huggingface/diffusers` commit that taught `QwenImage21Pipeline` to sample over a snapshot's
/// saved `sample_sigmas` (PR 14950) — the reference for the Turbo schedule.
pub const UPSTREAM_TURBO_DIFFUSERS_REVISION: &str = "da1d3829cf08d4f329b526d89e17cc035c049d8d";
/// Descriptor family — distinct from the 2512 crate's `qwen-image`.
pub const FAMILY: &str = "qwen-image-2-1";

/// The label the family's shared code (transformer, quant, reference, adapters, memory pricing)
/// starts its refusals with: the base engine id's.
const BASE_LABEL: &str = "qwen_image_2_1: ";

/// E3 (sc-25909) — **a refusal reached through engine id `id` names `id`**, one rule on both
/// backends (the MLX twin's `model::label_message`). The family's shared code labels its refusals
/// with the base id (it serves both and is not told which); every public entry point of a
/// Turbo-id object — the generator's load, `validate`, `generate`, `generate_with_report` and
/// request scope, and the Turbo memory registration's contract — rewrites a leading
/// `qwen_image_2_1: ` to `qwen_image_2_1_turbo: ` on the way out. A base-id refusal, and a
/// message that does not start with the base label, passes through unchanged.
pub(crate) fn label_message(id: &str, message: String) -> String {
    if id == TURBO_MODEL_ID {
        if let Some(rest) = message.strip_prefix(BASE_LABEL) {
            return format!("{id}: {rest}");
        }
    }
    message
}

/// [`label_message`] over gen-core's error type.
pub(crate) fn labelled(id: &str, error: gen_core::Error) -> gen_core::Error {
    match error {
        gen_core::Error::Msg(message) => gen_core::Error::Msg(label_message(id, message)),
        gen_core::Error::Unsupported(message) => {
            gen_core::Error::Unsupported(label_message(id, message))
        }
        gen_core::Error::GeometryRefused {
            reason,
            requested_width,
            requested_height,
            alternative,
        } => gen_core::Error::GeometryRefused {
            reason: label_message(id, reason),
            requested_width,
            requested_height,
            alternative,
        },
        gen_core::Error::WholeJobWorkRefused(mut refusal) => {
            refusal.detail = label_message(id, refusal.detail);
            gen_core::Error::WholeJobWorkRefused(refusal)
        }
        other => other,
    }
}
/// Smallest side upstream's pipeline can render: one vision slot (a 2×2 latent) at 16 px/token.
pub const MIN_SIZE: u32 = 32;

/// Qwen-Image 2.1's identity + capabilities — constructible without loading weights.
pub fn descriptor() -> ModelDescriptor {
    descriptor_for(Variant::Base)
}

/// Qwen-Image 2.1 **Turbo**'s identity + capabilities (sc-25901). Field for field the base
/// descriptor under [`TURBO_MODEL_ID`]: one architecture, so one capability surface.
///
/// What differs is not expressible on a descriptor and lives in the request defaults instead: a
/// request omitting `steps` runs one step per sigma the snapshot saves (eight for the pinned
/// revision) rather than [`DEFAULT_STEPS`], and the step floor is 1 rather than 2 (there is no
/// terminal stretch to divide by). True CFG defaults off on both ids ([`DEFAULT_TRUE_CFG`]) and
/// still engages with a negative prompt and a scale above 1.
pub fn descriptor_turbo() -> ModelDescriptor {
    descriptor_for(Variant::Turbo)
}

/// Primary typed route declaration for a Candle Qwen-Image 2.1 variant (`REG-1`, `AP5`).
pub(crate) fn route_for(variant: Variant) -> gen_core::RouteRecord {
    let max_size = PRESETS
        .iter()
        .map(|p| p.width.max(p.height))
        .max()
        .unwrap_or(2048);
    let (dit_id, pag, default_steps, bindings) = match variant {
        Variant::Base => (
            "qwen_image_2_1_dit",
            qwen_image_2_1_pag_capability(),
            DEFAULT_STEPS,
            gen_core::RouteBindings::generator(descriptor, load)
                .with_render_plan(compile_render_plan)
                .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
                .with_memory_registration(memory_strategy::MEMORY_REGISTRATION)
                .with_memory_execution_registration(
                    memory_strategy::memory_execution_registration(),
                ),
        ),
        Variant::Turbo => (
            "qwen_image_2_1_turbo_dit",
            qwen_image_2_1_turbo_pag_capability(),
            8,
            gen_core::RouteBindings::generator(descriptor_turbo, load_turbo)
                .with_render_plan(compile_render_plan_turbo)
                .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
                .with_memory_registration(memory_strategy::TURBO_MEMORY_REGISTRATION)
                .with_memory_execution_registration(
                    memory_strategy::turbo_memory_execution_registration(),
                ),
        ),
    };
    gen_core::RouteRecord {
        route_id: variant.id(),
        family: FAMILY,
        backend: "candle",
        modality: Modality::Image,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new("qwen3_vl", None)],
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                kinds: vec![
                    gen_core::ConditioningKind::Reference,
                    gen_core::ConditioningKind::ReferenceRgba,
                    gen_core::ConditioningKind::MultiReference,
                ],
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: true,
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: candle_gen::curated_sampler_names(),
                schedulers: candle_gen::curated_scheduler_names(),
                supports_guidance: true,
                supports_true_cfg: true,
                requires_sigma_shift: true,
                ..Default::default()
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new(dit_id)
                    .with_low_res_start()
                    .with_pag(pag)
                    .with_nag(qwen_image_2_1_nag_capability()),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("qwen_image_2_1_z64_vae"),
                output_latent_space: Some(&gen_core::QWEN_IMAGE_2_1_Z64_LATENT_SPACE),
                tiling_law: Some(&gen_core::QWEN_IMAGE_2_1_TILING_LAW),
                pixel_stride: Some(VAE_SCALE_FACTOR),
                token_width: Some(TransformerConfig::production().in_channels as u32),
                ..Default::default()
            },
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::ForwardResidual,
            )
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "qwen-image-2-1-candle",
                "transformer",
                gen_core::adapter_routing::families::qwen_image_2_1_alias_table(),
                true,
            )),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["qwen3_vl"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        [dit_id],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["qwen_image_2_1_z64_vae"],
                        false,
                    ),
                ],
                supports_sequential_offload: true,
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[Quant::Q4, Quant::Q8],
                plan: Some(weight_plan::qwen_image_2_1_weight_plan(variant.id())),
                ..Default::default()
            },
            output: gen_core::OutputSurface {
                preview: gen_core::PreviewSupport::Unsupported,
                supports_hdr: false,
                supports_alpha_output: true,
            },
            execution: gen_core::ExecutionSurface {
                prefix_kv_cache: gen_core::PrefixKvCacheDomain::Modes(
                    memory_strategy::PREFIX_KV_CACHE_MODES.to_vec(),
                ),
                ..gen_core::ExecutionSurface::default()
            },
            memory_contract: Some(memory_strategy::memory_contract_spec(variant)),
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: MIN_SIZE,
            max_size,
            size_floor: SizeFloor::RangeCheckedOnGrid {
                multiple: SIZE_MULTIPLE,
            },
            supported_steps: gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: 8,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(default_steps),
            guidance: Some(DEFAULT_TRUE_CFG),
            sampler: Some("euler"),
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings,
    }
}

fn descriptor_for(variant: Variant) -> ModelDescriptor {
    route_for(variant).compute_descriptor()
}

/// The heavy render-phase components — everything but the text encoder.
pub(crate) struct Heavy {
    transformer: QwenImage21Transformer,
    vae: QwenImage21Vae,
}

/// A loaded Qwen-Image 2.1 generator.
pub struct QwenImage21 {
    descriptor: ModelDescriptor,
    variant: Variant,
    tokenizer: TextTokenizer,
    /// Tokens of the system-role prefix the conditioning drops, derived from the tokenizer.
    drop_count: usize,
    schedule: Schedule,
    device: Device,
    residency: Residency<QwenImage21TextEncoder, Heavy>,
    lifecycle: Mutex<()>,
    /// The spec this generator was loaded from — the tier and residency policy the shared
    /// memory-strategy seam checks a request selection against (sc-24114).
    spec: LoadSpec,
    /// The loaded memory contract ([`memory_strategy::memory_strategy_contract`] over the snapshot
    /// on disk), published through [`Generator::memory_strategy_contract`] so the SceneWorks
    /// worker's optimized selections reach this generator instead of the trait's
    /// "has not adopted the shared memory-strategy contract" default.
    memory_strategy: gen_core::MemoryProviderContract,
}

/// The one refusal both Qwen-Image 2.1 backends raise for a `LoadSpec::precision` override. The
/// wording is shared with `mlx_gen_qwen_image_2_1::model::PRECISION_OVERRIDE_REFUSAL` by literal
/// (the two provider crates cannot share a symbol without routing it through gen-core); the tests
/// on both sides pin this exact text so the two cannot drift.
pub const PRECISION_OVERRIDE_REFUSAL: &str = "qwen_image_2_1: components load at the backend's \
    own compute dtype (the checkpoint's bf16 on MLX, CUDA and Metal; f32 on the candle CPU lane); \
    drop the precision override";

/// The one refusal both backends raise for a `LoadSpec::quantize` that is not an affine tier —
/// shared wording, see [`PRECISION_OVERRIDE_REFUSAL`].
pub fn non_affine_quant_refusal(quant: Quant) -> String {
    format!("qwen_image_2_1: {quant:?} is not a Qwen-Image 2.1 affine tier (Q4/Q8)")
}

/// Reject every overlay this route does not wire, with a typed, actionable error.
pub(crate) fn validate_load_spec(spec: &LoadSpec) -> gen_core::Result<()> {
    gen_core::reject_unknown_components(spec, &[], MODEL_ID)?;
    if spec.precision != Precision::Bf16 {
        return Err(gen_core::Error::Unsupported(
            PRECISION_OVERRIDE_REFUSAL.into(),
        ));
    }
    if let Some(quant) = spec.quantize {
        if !matches!(quant, Quant::Q4 | Quant::Q8) {
            return Err(gen_core::Error::Unsupported(non_affine_quant_refusal(
                quant,
            )));
        }
    }
    if spec.text_encoder.is_some() {
        return Err(gen_core::Error::Unsupported(
            "qwen_image_2_1: the Qwen3-VL text encoder is loaded from the snapshot's own \
             text_encoder/; LoadSpec::text_encoder substitution is not advertised"
                .into(),
        ));
    }
    // `spec.quantize` is a TIER SELECTOR here, resolved against the snapshot on disk: it matches a
    // pre-quantized tier (loaded packed, no quantization pass), or it is refused. A dense snapshot
    // with a Q4/Q8 request is still the same typed `Unsupported` — candle cannot produce that tier
    // itself. See `crate::quant::resolve_requested_tier`.
    if let gen_core::WeightsSource::Dir(root) = &spec.weights {
        crate::quant::resolve_requested_tier(root, spec.quantize)?;
    } else if spec.quantize.is_some() {
        return Err(gen_core::Error::Unsupported(
            "qwen_image_2_1: candle has no on-the-fly Q4/Q8 quantization; provision an \
             already-packed snapshot instead"
                .into(),
        ));
    }
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(
            "qwen_image_2_1: control / IP-adapter overlays are not wired (the reference/edit \
             route takes ordered condition images, not a control overlay)"
                .into(),
        ));
    }
    if spec.identity.is_some() {
        return Err(gen_core::Error::Unsupported(
            "qwen_image_2_1: identity weights are not wired".into(),
        ));
    }
    Ok(())
}

/// Construct a [`QwenImage21`] from a [`LoadSpec`] whose `weights` is a `Qwen/Qwen-Image-2.1`
/// snapshot directory (see [`loader`]). `Resident` (the default) holds every component warm;
/// `Sequential` loads the text encoder, encodes, drops it, then loads the DiT + VAE — bounding
/// peak memory to `max(text encoder, DiT + VAE)`.
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    load_variant(spec, Variant::Base)
}

/// Construct the **Turbo** generator ([`TURBO_MODEL_ID`], sc-25901) from a
/// `Qwen/Qwen-Image-2.1-Turbo` snapshot directory. Everything [`load`] says holds; the schedule is
/// read from the snapshot ([`loader::load_saved_sigma_schedule`]) instead of derived from the
/// resolution.
pub fn load_turbo(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    load_variant(spec, Variant::Turbo)
}

/// The denoise schedule a loaded generator runs — which of the two the snapshot carries is the
/// whole difference between the registered ids.
#[derive(Clone, Debug, PartialEq)]
pub enum Schedule {
    /// Base: derived per request from the resolution ([`scheduler::sigmas`]).
    Shifted(SchedulerConfig),
    /// Turbo: the snapshot's saved sigma list ([`scheduler::resample_saved_sigmas`]).
    Saved(SavedSigmaSchedule),
}

impl Schedule {
    /// Frozen production schedule for weights-free `RenderPlan` compilation.
    pub fn production(variant: Variant) -> Self {
        match variant {
            Variant::Base => Self::Shifted(SchedulerConfig::production()),
            Variant::Turbo => Self::Saved(SavedSigmaSchedule {
                sample_sigmas: vec![
                    1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568,
                ],
                num_train_timesteps: 1000,
            }),
        }
    }

    pub fn load(variant: Variant, root: &Path) -> Result<Self> {
        loader::check_snapshot_variant(variant, root)?;
        match variant {
            Variant::Base => loader::load_scheduler_config(root).map(Self::Shifted),
            Variant::Turbo => loader::load_saved_sigma_schedule(root).map(Self::Saved),
        }
    }

    pub fn default_steps(&self) -> u32 {
        match self {
            Self::Shifted(_) => DEFAULT_STEPS,
            Self::Saved(saved) => saved.default_steps(),
        }
    }
}

fn load_variant(spec: &LoadSpec, variant: Variant) -> gen_core::Result<Box<dyn Generator>> {
    load_variant_unlabelled(spec, variant).map_err(|error| labelled(variant.id(), error))
}

fn load_variant_unlabelled(
    spec: &LoadSpec,
    variant: Variant,
) -> gen_core::Result<Box<dyn Generator>> {
    validate_load_spec(spec)?;
    let root = loader::snapshot_root(&spec.weights)?;
    // Before anything is read: a base snapshot under the Turbo id (or the reverse) is a typed
    // refusal naming the mismatch, not a render over the wrong schedule.
    let schedule = Schedule::load(variant, root)?;
    let device = candle_gen::default_device()?;
    let tokenizer = loader::load_tokenizer(root)?;
    let drop_count = system_prompt_drop_count(&tokenizer)?;
    // The loaded contract is priced from the snapshot on disk BEFORE any weight is read, so a
    // tier/request disagreement is the same refusal whether it is asked for through `load` or
    // through the memory registration.
    //
    // It is also the adapter admission: pricing the stack runs `adapters::plan` (the weight-free
    // preflight, safetensors headers only), so a LoHa on a packed tier, a key that reaches no DiT
    // projection and a mis-oriented factor are refused here on EVERY offload policy — under
    // `Sequential` the DiT (and so `adapters::install`) is deferred to the first render, so without
    // this a bad adapter would pass `load` and fail mid-generate.
    let memory_strategy = memory_strategy::memory_strategy_contract(variant.id(), spec)?;
    let residency = build_residency(spec, &device)?;
    Ok(Box::new(QwenImage21 {
        descriptor: descriptor_for(variant),
        variant,
        tokenizer,
        drop_count,
        schedule,
        device,
        residency,
        lifecycle: Mutex::new(()),
        spec: spec.clone(),
        memory_strategy,
    }))
}

fn build_residency(
    spec: &LoadSpec,
    device: &Device,
) -> Result<Residency<QwenImage21TextEncoder, Heavy>> {
    let text_spec = spec.clone();
    let text_device = device.clone();
    let heavy_spec = spec.clone();
    let heavy_device = device.clone();
    Residency::from_policy(
        spec.offload_policy,
        move || loader::load_text_encoder(loader::snapshot_root(&text_spec.weights)?, &text_device),
        move |_use_pid| load_heavy(&heavy_spec, &heavy_device),
    )
}

fn load_heavy(spec: &LoadSpec, device: &Device) -> Result<Heavy> {
    let root: &Path = loader::snapshot_root(&spec.weights)?;
    let mut transformer = if memory_strategy::is_streamable_spec(spec) {
        loader::load_transformer_block_streamed(root, device)?
    } else {
        loader::load_transformer(root, device)?
    };
    // One install for every route: T2I, and the 1-10 reference edit, all denoise through this DiT.
    if !spec.adapters.is_empty() {
        let tier = quant::resolve_requested_tier(root, spec.quantize)?;
        adapters::install(&mut transformer, &spec.adapters, tier, device)?;
    }
    let vae = loader::load_vae(root, device)?;
    Ok(Heavy { transformer, vae })
}

/// Bind a component's loaded compute storage to the attempt that actually runs it. The sampler's
/// f32 noise and velocity tensors do not describe the text encoder, DiT, or VAE arithmetic.
fn observe_component_compute(component: &str, device: &Device, dtype: candle_core::DType) {
    candle_gen::execution::runtime(device, dtype);
    candle_gen::execution::policy(
        &format!("qwen21/{component}_compute"),
        serde_json::json!({
            "device": format!("{:?}", device.location()),
            "dtype": format!("{dtype:?}"),
        }),
    );
}

/// Use the completed denoise loop's path and live footprint, including the reason a priced cache
/// was shed. The requested mode cannot attest whether the loop actually cached its prefix.
fn observe_prefix_kv_cache(
    denoise: &DenoiseReport,
    overflow: Option<gen_core::PrefixKvCacheOverflow>,
) -> gen_core::PrefixKvCacheReport {
    let report = gen_core::PrefixKvCacheReport {
        path: match denoise.kv_cache {
            KvCachePath::Cached => gen_core::PrefixKvCacheMode::Cached,
            KvCachePath::Prefill => gen_core::PrefixKvCacheMode::Prefill,
        },
        cache_bytes: denoise.kv_cache_bytes as u64,
        overflow,
    };
    candle_gen::execution::policy(
        "qwen21/prefix_kv_cache",
        serde_json::json!({
            "path": report.path.label(),
            "cache_bytes": report.cache_bytes,
            "overflow": report.overflow.map(|overflow| serde_json::json!({
                "actual_bytes": overflow.actual_bytes,
                "priced_bytes": overflow.priced_bytes,
            })),
        }),
    );
    report
}

impl Generator for QwenImage21 {
    fn generate_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_with(self, req, on_progress, || {
            candle_gen::execution::unobserved_adapters(
                self.spec.adapters.len(),
                "candle-gen-qwen-image-2-1/src/lib.rs",
            );
        })
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    /// The registered contract, priced from the loaded snapshot — the same one
    /// [`memory_strategy::MEMORY_REGISTRATION`] builds for this spec.
    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        Some(&self.memory_strategy)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        memory_strategy::safety_check(&self.spec, &self.memory_strategy, context)
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        let safety = self.memory_strategy_safety_check(context);
        candle_gen::request_scope::admit(safety)?;
        memory_strategy::prepare_admitted_execution(
            self.variant.id(),
            self.device.clone(),
            &self.memory_strategy,
            context,
        )
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        validate_request_with_schedule(
            self.variant,
            &self.descriptor.capabilities,
            &self.schedule,
            req,
        )
        .map_err(|error| labelled(self.variant.id(), error.into()))
    }

    /// The NAG negative prefix holds the negative prompt and every reference's fitted rows, with
    /// their K/V in every block: priced by the shared Qwen-Image 2.1 law over the same
    /// `reference_target_size` fit the encode runs, not the text bound alone. Each prompt's text
    /// rows are capped at what this generator's encode keeps: the tokenizer's
    /// [`loader::MAX_PROMPT_TOKENS`] less the system prefix it drops.
    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        qwen_image_2_1_request_nag_workspace_bytes(
            &self.descriptor.capabilities,
            req,
            prompt_row_limit(loader::MAX_PROMPT_TOKENS, self.drop_count),
        )
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        let report = self.generate_with_report(req, on_progress)?;
        report.output.ok_or_else(|| {
            gen_core::Error::Msg(format!(
                "{}: the render produced no output",
                self.descriptor.id
            ))
        })
    }

    /// The render plus which prefix-KV-cache path it ran and the bytes its caches held
    /// (`GenerationReport::prefix_kv_cache`, sc-25905) — the primary implementation;
    /// [`Self::generate`] is this without the report.
    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        if let Some(plan) = compile_trajectory_for(self.variant, &self.schedule, req)? {
            let plan = plan.bind_load(&self.spec);
            return self.generate_planned_with_memory_execution(
                req,
                &plan,
                None,
                None,
                on_progress,
            );
        }
        self.generate_impl(req, None, None, on_progress)
            .map_err(|error| labelled(self.variant.id(), error.into()))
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
            exec.validate_admitted_request(req)
                .map_err(|error| labelled(self.variant.id(), error))?;
        }
        self.check_planned_request(req, plan)?;
        let mut default_observer = match (observer.is_none(), execution) {
            (true, Some(exec)) => Some(exec.observer().with_decode_validator(
                memory_strategy::qwen21_decode_validator(self.variant.id()),
            )),
            _ => None,
        };
        let active_observer: Option<&mut dyn gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn gen_core::PhaseObserver),
        };
        let run = gen_core::RenderRun::with_phase_observer(plan, &req.cancel, active_observer);
        self.finish_planned_report(
            plan,
            self.generate_impl(req, Some(&run), execution, on_progress),
        )
    }

    fn generate_planned_with_execution(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_planned_with_execution(
            self,
            req,
            plan,
            execution,
            observer,
            on_progress,
            || {
                candle_gen::execution::unobserved_adapters(
                    self.spec.adapters.len(),
                    "candle-gen-qwen-image-2-1/src/lib.rs",
                );
            },
        )
    }
}

/// The resolved run parameters of one request.
pub(crate) struct RunParams {
    pub(crate) true_cfg: f32,
    pub(crate) use_negative: bool,
    pub(crate) base_seed: u64,
    pub(crate) sigmas: Vec<f32>,
}

pub(crate) fn resolve_run_params(
    scheduler: &SchedulerConfig,
    req: &GenerationRequest,
) -> Result<RunParams> {
    let steps = req.steps.unwrap_or(DEFAULT_STEPS) as usize;
    let tokens = scheduler::image_tokens(req.width, req.height);
    let native = scheduler::sigmas(scheduler, steps, tokens)?;
    let mu = scheduler::mu_for_tokens(scheduler, tokens) as f32;
    let sigmas = candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        mu,
        steps,
        &native,
    )?;
    Ok(run_params_over(sigmas, req))
}

/// The Turbo id's run parameters (sc-25901): the schedule comes from the snapshot's saved sigmas
/// ([`scheduler::resample_saved_sigmas`]) — as saved when the request omits `steps` or asks for exactly the
/// saved count, resampled otherwise — with no `mu` shift and no terminal stretch.
///
/// The curated `scheduler` axis stays live through the same [`candle_gen::resolve_flow_schedule`]
/// seam the base id uses, at `mu = 0` (the scheduler config is `shift: 1.0`, and `ln 1 = 0`):
/// `None`, an unknown name and a native alias run the saved/resampled list; a curated name
/// (`karras`, `beta`, …) **replaces** it with that scheduler's own unshifted ramp at the same step
/// count, which is off the sigmas the checkpoint was distilled over.
pub(crate) fn resolve_turbo_run_params(
    schedule: &SavedSigmaSchedule,
    req: &GenerationRequest,
) -> Result<RunParams> {
    let steps = req.steps.unwrap_or(schedule.default_steps()) as usize;
    let native = scheduler::resample_saved_sigmas(&schedule.sample_sigmas, steps)?;
    let sigmas = candle_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        0.0,
        steps,
        &native,
    )?;
    Ok(run_params_over(sigmas, req))
}

/// The schedule-independent half of the run parameters, shared by both ids.
fn run_params_over(sigmas: Vec<f32>, req: &GenerationRequest) -> RunParams {
    // `true_cfg_scale`: honour a caller-supplied `true_cfg`, then `guidance`, then the upstream
    // default (off). Guidance engages only with a negative prompt, as upstream's `do_true_cfg`.
    let true_cfg = req.true_cfg.or(req.guidance).unwrap_or(DEFAULT_TRUE_CFG);
    let has_negative = req
        .negative_prompt
        .as_deref()
        .is_some_and(|n| !n.trim().is_empty());
    let use_negative = true_cfg > 1.0 && has_negative;
    candle_gen::execution::f32_policy("qwen21/true_cfg", if use_negative { true_cfg } else { 1.0 });
    candle_gen::execution::policy("qwen21/negative_branch", use_negative.into());
    RunParams {
        true_cfg,
        use_negative,
        base_seed: req.seed.unwrap_or_else(gen_core::default_seed),
        sigmas,
    }
}

/// Whether one request runs staged: the request's admitted `GenerationMemory::stage_residency`
/// (written by the memory-strategy scope) OR a `Sequential` load policy. Mirrors the MLX twin.
pub(crate) fn stage_residency_for(spec: &LoadSpec, req: &GenerationRequest) -> bool {
    req.memory.is_some_and(|memory| memory.stage_residency)
        || spec.offload_policy == gen_core::OffloadPolicy::Sequential
}

impl QwenImage21 {
    fn check_planned_request(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
    ) -> gen_core::Result<()> {
        plan.check_request(&self.descriptor, req)
            .map_err(|error| labelled(self.variant.id(), error))?;
        plan.check_load(&gen_core::RenderLoadBinding::from_spec(&self.spec))
            .map_err(|error| labelled(self.variant.id(), error))?;
        Ok(())
    }

    fn finish_planned_report(
        &self,
        plan: &gen_core::RenderPlan,
        result: Result<gen_core::GenerationReport>,
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let mut report = result.map_err(|error| labelled(self.variant.id(), error.into()))?;
        let slot_cfg = if self.spec.adapters.is_empty() {
            "base_dit"
        } else {
            "base_dit+adapters"
        };
        report.low_res_start = plan
            .low_res_start_execution_report("f32", 4, slot_cfg)
            .map_err(|error| labelled(self.variant.id(), error))?;
        Ok(report)
    }

    fn record_pag_policy(resolved_pag: Option<&candle_gen::gen_core::PagResolved>) {
        candle_gen::execution::policy(
            "qwen21/pag",
            serde_json::to_value(resolved_pag).unwrap_or(serde_json::Value::Null),
        );
    }

    fn generate_impl(
        &self,
        req: &GenerationRequest,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<gen_core::GenerationReport> {
        let (report_res, step_cache) =
            candle_gen::step_cache::with_step_cache(req.step_cache, || {
                self.generate_impl_inner(req, run, execution, on_progress)
            });
        let mut report = report_res?;
        report.step_cache = step_cache;
        Ok(report)
    }

    fn generate_impl_inner(
        &self,
        req: &GenerationRequest,
        run: Option<&gen_core::RenderRun<'_, '_>>,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<gen_core::GenerationReport> {
        let effective_memory = execution
            .and_then(|exec| exec.effective_memory_for(req))
            .or(req.memory);
        let merged_req;
        let req = if effective_memory != req.memory {
            merged_req = {
                let mut cloned = req.clone();
                cloned.memory = effective_memory;
                cloned
            };
            &merged_req
        } else {
            req
        };
        self.validate(req)?;
        let resolved_pag = self
            .descriptor
            .capabilities
            .resolve_pag(self.variant.id(), req)?;
        Self::record_pag_policy(resolved_pag.as_ref());
        // Resolved before any encode or weight access; `None` is the ordinary path, unchanged.
        let resolved_nag = self.descriptor.capabilities.resolve_nag(req)?;
        candle_gen::execution::policy(
            "qwen21/nag",
            serde_json::to_value(resolved_nag).unwrap_or(serde_json::Value::Null),
        );
        let mut params = match &self.schedule {
            Schedule::Shifted(scheduler) => resolve_run_params(scheduler, req)?,
            Schedule::Saved(schedule) => resolve_turbo_run_params(schedule, req)?,
        };
        if let Some(run) = run {
            params.base_seed = run.plan().base_seed();
        }
        let actual_steps = params.sigmas.len().saturating_sub(1) as u32;
        candle_gen::execution::policy(
            "qwen21_cfg",
            serde_json::json!({"true_cfg_bits":params.true_cfg.to_bits(),"negative":params.use_negative}),
        );
        let tiling = crate::pipeline::decode_tiling(req);
        let attention_budget = memory_strategy::attention_budget_for(req);
        candle_gen::execution::policy(
            "qwen21/attention_budget",
            format!("{attention_budget:?}").into(),
        );
        let drop = self.drop_count;
        let device = self.device.clone();
        let _lifecycle = candle_gen::lock_recover(&self.lifecycle);
        // Staged residency is a per-request execution decision (sc-24114): the shared worker
        // selects it through the memory-strategy scope, which writes `GenerationMemory` onto the
        // request. A `Sequential` load policy stages every request whatever the request says, so
        // the two are OR'd — a request can stage a warm-loaded generator, never un-stage a
        // sequential one.
        let stage_residency = stage_residency_for(&self.spec, req);
        candle_gen::execution::policy(
            "qwen-image-2-1/lib/stage_residency",
            format!("{stage_residency:?}").into(),
        );
        let (phase0_w, phase0_h) = run
            .map(|r| r.plan().phase_output_size(0))
            .unwrap_or((req.width, req.height));
        // sc-25905: the prefix KV cache is a request selection; unset is the prefill path.
        let kv_cache = memory_strategy::prefix_kv_cache_for(req);
        // What the denoise loops did, written as they run (one report per image; they agree).
        let mut ran: Option<gen_core::PrefixKvCacheReport> = None;
        let mut warnings = Vec::new();
        let driver = self.residency.stage_driver(
            execution,
            memory_strategy::qwen21_component_lifetimes(),
            stage_residency,
            false,
        )?;
        let output = driver.run_two_phase(
            &req.cancel,
            false,
            on_progress,
            |te: &QwenImage21TextEncoder| {
                observe_component_compute("text_encoder", te.device(), te.dtype());
                // The ordered reference list, host-preprocessed against the snapshot's own
                // Qwen3-VL processor geometry, encoded into one joint branch per CFG side.
                // Empty ⇒ the text-to-image route, unchanged.
                if let Some(run) = run {
                    run.encode(|| {
                        assemble_reference_branches(
                            te,
                            &self.tokenizer,
                            req,
                            drop,
                            params.use_negative,
                        )
                    })
                } else {
                    assemble_reference_branches(te, &self.tokenizer, req, drop, params.use_negative)
                }
            },
            |_| Ok(()),
            |heavy, branches, on_progress| {
                observe_component_compute(
                    "dit",
                    heavy.transformer.device(),
                    heavy.transformer.compute_dtype(),
                );
                observe_component_compute("vae", heavy.vae.device(), heavy.vae.compute_dtype());
                let ReferenceBranches {
                    pos,
                    neg,
                    references,
                } = branches;
                let channels = heavy.transformer.config().in_channels;
                let transformer_window = memory_strategy::resolve_window_size(
                    req,
                    &self.memory_strategy,
                    heavy.transformer.num_blocks(),
                )?;
                candle_gen::execution::policy(
                    "qwen21/transformer_window",
                    format!("{transformer_window:?}").into(),
                );
                // A selection this checkpoint cannot honour is refused, never run as the other
                // mode: the cache is only valid on a `causal_condition` model (both released
                // checkpoints are), and a caller that priced a cached render must not be handed a
                // prefill one in silence.
                // NAG replaces true CFG: `neg` is then the NAG negative branch, which becomes a
                // negative prefix rather than a second denoise branch.
                let (neg, nag_branch) = match resolved_nag {
                    Some(_) => (None, neg),
                    None => (neg, None),
                };
                if kv_cache.is_cached() && !heavy.transformer.config().causal_condition {
                    return Err(Error::Unsupported(format!(
                        "{}: prefix_kv_cache=cached was selected, but this checkpoint is not \
                         `causal_condition` and has no prefix to cache. Select prefill, or leave \
                         memory.prefix_kv_cache unset.",
                        self.descriptor.id
                    )));
                }
                // sc-25905: a cached render is held to what it was priced at. The real prefix is
                // known only now (tokenized prompt rows, fitted reference grids), so the caches
                // this request would hold are computed from the real layouts at the model's own
                // compute dtype and compared with the priced figure — the same arithmetic over
                // the published bounds at the build's priced width. Past it, the request runs
                // prefill: never cached above its price, never a failed render.
                let overflow = if kv_cache.is_cached() {
                    let mut prefixes = vec![pos.layout.prefix_len() as u64];
                    // The NAG negative prefix is held in both modes and priced by the route's
                    // NAG workspace, not by the cache.
                    prefixes.extend(neg.as_ref().map(|neg| neg.layout.prefix_len() as u64));
                    memory_strategy::prefix_kv_cache_overflow(
                        heavy.transformer.config(),
                        heavy.transformer.compute_dtype(),
                        &prefixes,
                        req.memory_reference_count(),
                        memory_strategy::image_tokens(req.width, req.height),
                    )
                } else {
                    None
                };
                if let Some(overflow) = overflow {
                    warnings.push(gen_core::GenerationWarning {
                        code: memory_strategy::PREFIX_KV_CACHE_OVERFLOW_WARNING.to_owned(),
                        message: format!(
                            "{}: prefix_kv_cache=cached was selected, but this request's caches \
                             would hold {} bytes against the {} bytes priced for it (the prompt \
                             or a reference exceeds the priced prefix bound, or the generator \
                             runs on a wider device than was priced); rendering prefill",
                            self.descriptor.id, overflow.actual_bytes, overflow.priced_bytes
                        ),
                    });
                }
                let loop_mode = if kv_cache.is_cached() && overflow.is_none() {
                    KvCacheMode::On
                } else {
                    KvCacheMode::Off
                };
                // The condition latents: both branches share one reference encode, but a
                // different prompt is a different text length, hence two layouts.
                let reference_latents =
                    crate::pipeline::encode_references(&heavy.vae, &references)?;
                let conditioned = !references.is_empty();
                // The NAG negative prefix: ONE text pass of the negative prompt and the same
                // references, laid out against the positive target, held for every image and step.
                let negative_prefix = match &nag_branch {
                    Some(negative) => {
                        let frame_shift = NagTextShift::keep_positive(
                            pos.layout.target_frame() as usize,
                            negative.layout.target_frame() as usize,
                        );
                        let references: Vec<&Tensor> = reference_latents.iter().collect();
                        Some(heavy.transformer.extract_negative_prefix(
                            &negative.text,
                            &references,
                            &negative.layout,
                            frame_shift,
                            AttentionPlan::budgeted(attention_budget).with_cancel(&req.cancel),
                            transformer_window,
                            &req.cancel,
                        )?)
                    }
                    None => None,
                };
                let nag_guide = negative_prefix
                    .as_ref()
                    .zip(resolved_nag)
                    .map(|(prefix, config)| NagGuide { prefix, config });
                if let Some(run) = run {
                    run.begin_rendering()?;
                }
                // ONE decode per image either way — upstream always decodes four channels and
                // has no transparency flag — so this branch chooses only whether the alpha is
                // carried (`Rgba`) or applied over white (`Rgb`, the default). The latents,
                // the denoise and the VAE call are identical.
                let rgba_out = req.output_channels == OutputChannels::Rgba;
                let mut images = Vec::with_capacity(if rgba_out { 0 } else { req.count as usize });
                let mut rgba_images =
                    Vec::with_capacity(if rgba_out { req.count as usize } else { 0 });
                for i in 0..req.count {
                    if let Some(run) = run {
                        run.reset_image_denoise_phases();
                    }
                    let seed = candle_gen::image_seed(params.base_seed, i);
                    if run.is_none() {
                        candle_gen::execution::draw("image_initial_noise", seed, i as usize);
                    }
                    let latents = create_noise(seed, phase0_w, phase0_h, channels, &device)?;
                    let mut report = DenoiseReport::default();
                    let latents = pipeline::denoise_reported_with_pag_run_and_memory(
                        DenoiseInputs {
                            transformer: &heavy.transformer,
                            sigmas: &params.sigmas,
                            latents,
                            prompt_embeds: &pos.text,
                            negative_embeds: neg.as_ref().map(|neg| &neg.text),
                            true_cfg_scale: params.true_cfg,
                            width: req.width,
                            height: req.height,
                            sampler: req.sampler.as_deref(),
                            seed,
                            cancel: &req.cancel,
                            references: conditioned.then(|| ReferenceConditioning {
                                latents: &reference_latents,
                                layout: &pos.layout,
                                negative_layout: neg.as_ref().map(|neg| &neg.layout),
                            }),
                            // The one switch (sc-25904), driven by the request's selection
                            // (sc-25905): `Off` is the prefill path, byte-for-byte.
                            kv_cache: loop_mode,
                        },
                        resolved_pag.as_ref(),
                        nag_guide,
                        run,
                        attention_budget,
                        transformer_window,
                        &mut report,
                        on_progress,
                    )?;
                    if let Some(run) = run {
                        run.finish_image_denoise_phases()?;
                    }
                    ran = Some(observe_prefix_kv_cache(&report, overflow));
                    on_progress(Progress::Decoding);
                    if req.cancel.is_cancelled() {
                        return Err(Error::Canceled);
                    }
                    let mut decode_body = || -> Result<()> {
                        if rgba_out {
                            rgba_images.push(decode_rgba(
                                &heavy.vae,
                                &latents,
                                req.width,
                                req.height,
                                tiling.as_ref(),
                                Some(&req.cancel),
                            )?);
                        } else {
                            images.push(decode_rgb(
                                &heavy.vae,
                                &latents,
                                req.width,
                                req.height,
                                tiling.as_ref(),
                                Some(&req.cancel),
                            )?);
                        }
                        Ok(())
                    };
                    if let Some(run) = run {
                        run.decode_phase(decode_body)?;
                    } else {
                        decode_body()?;
                    }
                }
                if let Some(run) = run {
                    run.finish_rendering();
                }
                if rgba_out {
                    Ok(GenerationOutput::ImagesRgba(rgba_images))
                } else {
                    Ok(GenerationOutput::Images(images))
                }
            },
        )?;
        Ok(gen_core::GenerationReport {
            output: Some(output),
            artifacts: None,
            warnings,
            prefix_kv_cache: ran,
            pag: resolved_pag
                .as_ref()
                .map(|p| p.execution_report(actual_steps)),
            nag: resolved_nag.map(|nag| nag.execution_report(actual_steps)),
            low_res_start: None,
            edit_regions: Vec::new(),
            chained_denoise: None,
            step_cache: None,
            adapter_apply_reports: Vec::new(),
            family_report: None,
        })
    }
}

/// The text side of one render request, assembled while the text encoder is resident: the
/// prepared ordered references and one [`JointBranch`] per CFG side (`neg` only when the run uses
/// a negative branch).
pub(crate) struct ReferenceBranches {
    pub(crate) pos: JointBranch,
    pub(crate) neg: Option<JointBranch>,
    pub(crate) references: Vec<PreparedReference>,
}

/// The render path's text-side assembly (sc-24110, factored out by sc-24162): the request's ordered
/// references ([`collect_references`]) host-preprocessed against the tower's own Qwen3-VL geometry
/// ([`pipeline::prepare_conditioning_references`]), each prompt encoded by
/// [`QwenImage21TextEncoder::encode_conditioning`] (the image-conditioned template with vision
/// tokens when references are present), then [`pipeline::joint_branch`] at the request's size.
///
/// Factored out of `generate` so the edit trainer's equivalence test compares against the code
/// the render path actually runs, not a re-implementation of it.
///
/// `neg` is encoded from [`GenerationRequest::negative_conditioning_prompt`]: the NAG negative
/// prompt when NAG is active, otherwise the CFG one when `use_negative`. Each branch is encoded
/// with the same references, so the negative prefix sees them exactly as the positive one does.
pub(crate) fn assemble_reference_branches(
    te: &QwenImage21TextEncoder,
    tokenizer: &TextTokenizer,
    req: &GenerationRequest,
    drop: usize,
    use_negative: bool,
) -> Result<ReferenceBranches> {
    let images = collect_references(req)?;
    let references = pipeline::prepare_conditioning_references(te, &images)?;
    let branch = |prompt: &str| -> Result<JointBranch> {
        let conditioning = te.encode_conditioning(tokenizer, prompt, drop, &references)?;
        pipeline::joint_branch(&conditioning, &references, req.width, req.height)
    };
    let pos = branch(&req.prompt)?;
    let neg = req
        .negative_conditioning_prompt(use_negative)
        .map(branch)
        .transpose()?;
    Ok(ReferenceBranches {
        pos,
        neg,
        references,
    })
}

/// Capability-driven request validation: the shared floor (count, size range + 32-px grid,
/// negative/guidance support, sampler/scheduler membership, finiteness) plus the family's own
/// `steps >= 2` (the terminal-sigma stretch is undefined at one step).
#[cfg(test)]
pub(crate) fn validate_request(caps: &Capabilities, req: &GenerationRequest) -> Result<()> {
    validate_request_for(Variant::Base, caps, req)
}

/// [`validate_request`] for either registered id. The one variant-specific rule is the step floor:
/// the base schedule's terminal stretch is undefined at one step, while the Turbo schedule has no
/// stretch and resamples to any count from 1 (the shared floor already refuses an explicit 0).
#[cfg(test)]
pub(crate) fn validate_request_for(
    variant: Variant,
    caps: &Capabilities,
    req: &GenerationRequest,
) -> Result<()> {
    validate_request_with_schedule(variant, caps, &Schedule::production(variant), req)
}

pub(crate) fn validate_request_with_schedule(
    variant: Variant,
    caps: &Capabilities,
    schedule: &Schedule,
    req: &GenerationRequest,
) -> Result<()> {
    // The reference list first, so a caller sees the actionable message (the `Mask` workaround,
    // the one-to-ten window) rather than the shared floor's generic "unsupported conditioning",
    // and so a bad count is refused before any weight is touched. Mirrors the MLX twin.
    crate::reference::collect_references(req)?;
    caps.validate_request(variant.id(), req)?;
    if req.prompt.trim().is_empty() && req.negative_prompt.is_none() {
        // Upstream renders an empty prompt as a single space; accept it, but a whitespace-only
        // prompt with nothing else is almost certainly a caller bug, so say so.
        return Err(Error::Msg(
            "qwen_image_2_1: the prompt is empty (upstream would condition on a single space)"
                .into(),
        ));
    }
    if let (Variant::Base, Some(steps)) = (variant, req.steps) {
        if steps < 2 {
            return Err(Error::Msg(format!(
                "qwen_image_2_1: steps must be >= 2 (got {steps}); the terminal-sigma stretch is undefined at one step"
            )));
        }
    }
    if let Some(low_res) = &req.features.low_res_start {
        if !req.conditioning.is_empty() {
            return Err(Error::Unsupported(format!(
                "{}: low_res_start conflicts with pass-0 reference/edit conditioning",
                variant.id()
            )));
        }
        let desc = descriptor_for(variant);
        let executed_steps = req.steps.unwrap_or(schedule.default_steps()) as usize;
        low_res.resolve_for_descriptor(&desc, req, executed_steps, VAE_SCALE_FACTOR)?;
    }
    Ok(())
}

pub fn compile_trajectory_for(
    variant: Variant,
    schedule: &Schedule,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    let desc = descriptor_for(variant);
    validate_request_with_schedule(variant, &desc.capabilities, schedule, req)
        .map_err(|error| labelled(variant.id(), error.into()))?;
    if req
        .conditioning
        .iter()
        .any(|c| matches!(c, gen_core::Conditioning::ReferenceRgba { .. }))
    {
        return Ok(None);
    }
    let params = match schedule {
        Schedule::Shifted(scheduler) => resolve_run_params(scheduler, req),
        Schedule::Saved(saved) => resolve_turbo_run_params(saved, req),
    }
    .map_err(|error| labelled(variant.id(), error.into()))?;
    let solver = gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());
    let executed_steps = params.sigmas.len().saturating_sub(1);
    let pass = gen_core::render::PackedImagePass {
        pixel_stride: VAE_SCALE_FACTOR,
        token_width: TransformerConfig::production().in_channels as u32,
        sampler: solver.name(),
        guidance: if params.use_negative {
            params.true_cfg
        } else {
            1.0
        },
        sigmas: params.sigmas,
        executed_steps,
        capture_sigma: 0.0,
    };
    let plan = if req.conditioning.is_empty() {
        gen_core::RenderPlan::base_image(&desc, req, pass)?
    } else {
        gen_core::RenderPlan::packed_image_trajectory(&desc, req, pass)?
    };
    Ok(Some(plan))
}

pub(crate) fn validate_plan_load_spec(variant: Variant, spec: &LoadSpec) -> gen_core::Result<()> {
    gen_core::reject_unknown_components(spec, &[], variant.id())?;
    if spec.precision != Precision::Bf16 {
        return Err(gen_core::Error::Unsupported(
            PRECISION_OVERRIDE_REFUSAL.into(),
        ));
    }
    if let Some(quant) = spec.quantize {
        if !matches!(quant, Quant::Q4 | Quant::Q8) {
            return Err(gen_core::Error::Unsupported(non_affine_quant_refusal(
                quant,
            )));
        }
    }
    if spec.text_encoder.is_some() {
        return Err(gen_core::Error::Unsupported(
            "qwen_image_2_1: the Qwen3-VL text encoder is loaded from the snapshot's own \
             text_encoder/; LoadSpec::text_encoder substitution is not advertised"
                .into(),
        ));
    }
    if matches!(spec.weights, gen_core::WeightsSource::File(_)) {
        return Err(gen_core::Error::Msg(
            "qwen_image_2_1 expects a snapshot directory, not a single file".into(),
        ));
    }
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(
            "qwen_image_2_1: control / IP-adapter overlays are not wired (the reference/edit \
             route takes ordered condition images, not a control overlay)"
                .into(),
        ));
    }
    if spec.identity.is_some() {
        return Err(gen_core::Error::Unsupported(
            "qwen_image_2_1: identity weights are not wired".into(),
        ));
    }
    Ok(())
}

fn resolve_plan_schedule(variant: Variant, spec: &LoadSpec) -> gen_core::Result<Schedule> {
    let root = loader::snapshot_root(&spec.weights)
        .map_err(|error| labelled(variant.id(), error.into()))?;
    if root.exists() {
        Schedule::load(variant, root).map_err(|error| labelled(variant.id(), error.into()))
    } else {
        Ok(Schedule::production(variant))
    }
}

pub fn compile_render_plan(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    validate_plan_load_spec(Variant::Base, spec)
        .map_err(|error| labelled(Variant::Base.id(), error))?;
    let schedule = resolve_plan_schedule(Variant::Base, spec)?;
    compile_trajectory_for(Variant::Base, &schedule, req)
        .map(|opt| opt.map(|plan| plan.bind_load(spec)))
}

pub fn compile_render_plan_turbo(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    validate_plan_load_spec(Variant::Turbo, spec)
        .map_err(|error| labelled(Variant::Turbo.id(), error))?;
    let schedule = resolve_plan_schedule(Variant::Turbo, spec)?;
    compile_trajectory_for(Variant::Turbo, &schedule, req)
        .map(|opt| opt.map(|plan| plan.bind_load(spec)))
}

pub const RENDER_PLAN_REGISTRATION: gen_core::RenderPlanRegistration =
    gen_core::RenderPlanRegistration {
        provider_id: MODEL_ID,
        compile: compile_render_plan,
    };

pub const TURBO_RENDER_PLAN_REGISTRATION: gen_core::RenderPlanRegistration =
    gen_core::RenderPlanRegistration {
        provider_id: TURBO_MODEL_ID,
        compile: compile_render_plan_turbo,
    };

/// Add the Candle Qwen-Image 2.1 generators — base and Turbo (sc-25901) — and the base id's
/// LoRA/LoKr trainer (sc-24160) to an explicit media registry builder via one-call
/// [`ProviderRegistryBuilder::register_route`](candle_gen::gen_core::ProviderRegistryBuilder::register_route)
/// (`SW-6979`, `REG-1`).
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_route(route_for(Variant::Base))
        .register_route(route_for(Variant::Turbo))
        .register_trainer(training::TRAINER_REGISTRATION)
}

/// The shared-ladder registrations (sc-24112). Split out the way the sibling Candle providers do so
/// a CUDA-less catalog build can append the contract surface to a registry that already carries the
/// generator, without registering it twice.
pub fn register_memory_contract_surfaces(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_memory_strategy(memory_strategy::MEMORY_REGISTRATION)
        .register_memory_execution(memory_strategy::memory_execution_registration())
        .register_memory_strategy(memory_strategy::TURBO_MEMORY_REGISTRATION)
        .register_memory_execution(memory_strategy::turbo_memory_execution_registration())
}

/// Build the complete explicit Candle Qwen-Image 2.1 provider catalog.
pub fn provider_registry() -> candle_gen::gen_core::Result<candle_gen::gen_core::ProviderRegistry> {
    register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new()).build()
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{OffloadPolicy, WeightsSource};

    #[test]
    fn component_compute_precision_is_distinct_from_f32_sampler_storage() {
        fn captured_policy(component_dtype: candle_core::DType) -> serde_json::Value {
            let attempt = candle_gen::execution::Attempt::begin();
            candle_gen::execution::rng_scheme("qwen21-test-seeded-noise");
            candle_gen::execution::draw("image_initial_noise", 7, 0);
            candle_gen::execution::schedule("euler", &[1.0, 0.0], "Flow");
            candle_gen::execution::runtime(&Device::Cpu, candle_core::DType::F32);
            for component in ["text_encoder", "dit", "vae"] {
                observe_component_compute(component, &Device::Cpu, component_dtype);
            }
            let output = GenerationOutput::Images(vec![gen_core::Image {
                width: 1,
                height: 1,
                pixels: vec![0; 3],
            }]);
            let gen_core::generator::ExecutionIdentity::Resolved { identity } =
                attempt.finish_image(&descriptor(), &output)
            else {
                panic!("component observations should complete the weights-free report");
            };
            let gen_core::generator::ExecutionFact::Resolved { value } = identity.quality_policy
            else {
                panic!("quality policy should be resolved");
            };
            value
        }

        let f32 = captured_policy(candle_core::DType::F32);
        let bf16 = captured_policy(candle_core::DType::BF16);
        for component in ["text_encoder", "dit", "vae"] {
            let key = format!("qwen21/{component}_compute");
            assert_eq!(f32["operations"][&key][0]["value"]["dtype"], "F32");
            assert_eq!(bf16["operations"][&key][0]["value"]["dtype"], "BF16");
        }
        assert_eq!(bf16["compute"][0]["dtype"], "F32");
        assert_eq!(bf16["compute"][1]["dtype"], "BF16");
        assert_ne!(f32, bf16);
    }

    #[test]
    fn completed_prefix_cache_observation_distinguishes_prefill_cached_and_overflow() {
        fn captured(
            path: KvCachePath,
            bytes: usize,
            overflow: Option<gen_core::PrefixKvCacheOverflow>,
        ) -> (gen_core::PrefixKvCacheReport, serde_json::Value) {
            let attempt = candle_gen::execution::Attempt::begin();
            candle_gen::execution::rng_scheme("qwen21-test-seeded-noise");
            candle_gen::execution::draw("image_initial_noise", 7, 0);
            candle_gen::execution::schedule("euler", &[1.0, 0.0], "Flow");
            candle_gen::execution::runtime(&Device::Cpu, candle_core::DType::F32);
            let report = observe_prefix_kv_cache(
                &DenoiseReport {
                    kv_cache: path,
                    kv_cache_bytes: bytes,
                    ..DenoiseReport::default()
                },
                overflow,
            );
            let output = GenerationOutput::Images(vec![gen_core::Image {
                width: 1,
                height: 1,
                pixels: vec![0; 3],
            }]);
            let gen_core::generator::ExecutionIdentity::Resolved { identity } =
                attempt.finish_image(&descriptor(), &output)
            else {
                panic!("completed cache facts should resolve the weights-free report");
            };
            let gen_core::generator::ExecutionFact::Resolved { value } = identity.quality_policy
            else {
                panic!("quality policy should be resolved");
            };
            (
                report,
                value["operations"]["qwen21/prefix_kv_cache"][0]["value"].clone(),
            )
        }

        let (prefill, prefill_fact) = captured(KvCachePath::Prefill, 0, None);
        let (cached, cached_fact) = captured(KvCachePath::Cached, 4096, None);
        let overflow = gen_core::PrefixKvCacheOverflow {
            actual_bytes: 8192,
            priced_bytes: 4096,
        };
        let (fallback, fallback_fact) = captured(KvCachePath::Prefill, 0, Some(overflow));

        assert_eq!(prefill.path, gen_core::PrefixKvCacheMode::Prefill);
        assert_eq!(
            prefill_fact,
            serde_json::json!({"path":"prefill","cache_bytes":0,"overflow":null})
        );
        assert_eq!(cached.path, gen_core::PrefixKvCacheMode::Cached);
        assert_eq!(
            cached_fact,
            serde_json::json!({"path":"cached","cache_bytes":4096,"overflow":null})
        );
        assert_eq!(fallback.path, gen_core::PrefixKvCacheMode::Prefill);
        assert_eq!(fallback.overflow, Some(overflow));
        assert_eq!(
            fallback_fact,
            serde_json::json!({
                "path":"prefill","cache_bytes":0,
                "overflow":{"actual_bytes":8192,"priced_bytes":4096}
            })
        );
        assert_ne!(prefill_fact, cached_fact);
        assert_ne!(prefill_fact, fallback_fact);
    }

    fn req(width: u32, height: u32) -> GenerationRequest {
        GenerationRequest {
            prompt: "a red fox".into(),
            width,
            height,
            ..Default::default()
        }
    }

    #[test]
    fn frozen_revisions_are_full_shas() {
        for sha in [
            UPSTREAM_HF_REVISION,
            UPSTREAM_GITHUB_REVISION,
            UPSTREAM_DIFFUSERS_REVISION,
        ] {
            assert_eq!(sha.len(), 40);
            assert!(sha.chars().all(|c| c.is_ascii_hexdigit()));
        }
        assert!(UPSTREAM_LICENSE_NOTICE.contains("Qwen RESEARCH LICENSE AGREEMENT"));
    }

    /// The two load-spec refusals both backends share **by literal** (sc-24114): the exact text
    /// is pinned here and, character for character, in `mlx_gen_qwen_image_2_1::model`'s tests,
    /// so the wording cannot drift on either side without one of the two pins going red. Both are
    /// the typed `Unsupported`, not `Msg`.
    #[test]
    fn precision_and_non_affine_quant_refusals_share_the_mlx_wording() {
        assert_eq!(
            PRECISION_OVERRIDE_REFUSAL,
            "qwen_image_2_1: components load at the backend's own compute dtype (the checkpoint's \
             bf16 on MLX, CUDA and Metal; f32 on the candle CPU lane); drop the precision override"
        );
        assert_eq!(
            non_affine_quant_refusal(Quant::Nvfp4),
            "qwen_image_2_1: Nvfp4 is not a Qwen-Image 2.1 affine tier (Q4/Q8)"
        );

        let spec = LoadSpec::new(WeightsSource::Dir("/qwen-image-2-1".into()));
        let mut fp32 = spec.clone();
        fp32.precision = Precision::Fp32;
        match validate_load_spec(&fp32) {
            Err(gen_core::Error::Unsupported(message)) => {
                assert_eq!(message, PRECISION_OVERRIDE_REFUSAL);
            }
            other => panic!("a precision override must be a typed Unsupported, got {other:?}"),
        }
        match validate_load_spec(&spec.with_quant(Quant::Nvfp4)) {
            Err(gen_core::Error::Unsupported(message)) => {
                assert_eq!(message, non_affine_quant_refusal(Quant::Nvfp4));
            }
            other => panic!("a non-affine tier must be a typed Unsupported, got {other:?}"),
        }
    }

    /// A request stages when the memory-strategy scope said so OR the load policy is
    /// `Sequential`; a plain request on a `Resident` load does not.
    ///
    /// *Mutation that reds this:* dropping either arm of the `||` in `stage_residency_for`.
    #[test]
    fn stage_residency_is_the_request_selection_or_the_sequential_policy() {
        use candle_gen::gen_core::GenerationMemory;

        let resident = LoadSpec::new(WeightsSource::Dir("/qwen-image-2-1".into()));
        let sequential = resident
            .clone()
            .with_offload_policy(OffloadPolicy::Sequential);
        let plain = req(64, 64);
        let mut staged = req(64, 64);
        staged.memory = Some(GenerationMemory {
            stage_residency: true,
            ..Default::default()
        });
        let mut unstaged = req(64, 64);
        unstaged.memory = Some(GenerationMemory::default());

        assert!(!stage_residency_for(&resident, &plain));
        assert!(!stage_residency_for(&resident, &unstaged));
        assert!(stage_residency_for(&resident, &staged));
        assert!(stage_residency_for(&sequential, &plain));
        assert!(stage_residency_for(&sequential, &staged));
    }

    #[test]
    fn explicit_catalog_has_stable_surface() {
        let registry = provider_registry().unwrap();
        let ids: Vec<_> = registry
            .generators()
            .map(|registration| (registration.descriptor)().id)
            .collect();
        assert_eq!(ids, ["qwen_image_2_1", "qwen_image_2_1_turbo"]);
        assert!(registry.descriptor_conformance_errors().is_empty());
        let executions: Vec<_> = registry
            .memory_execution_registrations()
            .map(|registration| registration.provider_id)
            .collect();
        assert_eq!(executions, ["qwen_image_2_1", "qwen_image_2_1_turbo"]);
        // The trainer stays on the base id only (sc-25901): a distilled checkpoint is not a
        // training base.
        let trainers: Vec<_> = registry.trainers().map(|r| (r.descriptor)().id).collect();
        assert_eq!(trainers, ["qwen_image_2_1"]);
    }

    /// The Turbo descriptor is the base descriptor under its own id — nothing else moves.
    ///
    /// *Mutation that reds this:* giving `descriptor_for(Variant::Turbo)` any capability the base
    /// does not have (or dropping one), or registering it under the base id.
    #[test]
    fn the_turbo_descriptor_is_the_base_descriptor_under_its_own_id() {
        let (base, turbo) = (descriptor(), descriptor_turbo());
        assert_eq!(base.id, "qwen_image_2_1");
        assert_eq!(turbo.id, "qwen_image_2_1_turbo");
        assert_eq!(Variant::from_id(turbo.id), Some(Variant::Turbo));
        assert_eq!(Variant::from_id(base.id), Some(Variant::Base));
        assert_eq!(Variant::from_id("qwen_image"), None);
        assert_eq!(
            base.capabilities.pag,
            Some(crate::qwen_image_2_1_pag_capability())
        );
        assert_eq!(
            turbo.capabilities.pag,
            Some(crate::qwen_image_2_1_turbo_pag_capability())
        );
        let mut renamed = turbo.clone();
        renamed.id = base.id;
        renamed.capabilities.pag = base.capabilities.pag.clone();
        assert_eq!(format!("{renamed:?}"), format!("{base:?}"));
        assert!(gen_core::registry::model_descriptor_errors(&turbo).is_empty());
        for sha in [
            UPSTREAM_TURBO_HF_REVISION,
            UPSTREAM_TURBO_DIFFUSERS_REVISION,
        ] {
            assert_eq!(sha.len(), 40);
            assert!(sha.chars().all(|c| c.is_ascii_hexdigit()));
        }
    }

    fn turbo_schedule() -> SavedSigmaSchedule {
        SavedSigmaSchedule::from_values(
            &serde_json::json!({
                "_class_name": "QwenImage21Pipeline",
                "sample_sigmas": [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]
            }),
            // `Qwen/Qwen-Image-2.1-Turbo` @ UPSTREAM_TURBO_HF_REVISION, the keys that differ from
            // the base config plus the ones the reader judges.
            &serde_json::json!({
                "num_train_timesteps": 1000, "shift": 1.0, "shift_terminal": null,
                "time_shift_type": "exponential", "use_dynamic_shifting": false,
                "use_karras_sigmas": false
            }),
        )
        .unwrap()
    }

    /// The Turbo defaults: a request omitting `steps` runs the saved list (one step per saved
    /// sigma) with guidance off; `steps` stays a live knob that resamples; a negative prompt plus a
    /// scale above 1 still engages true CFG.
    ///
    /// *Mutations that red this:* defaulting `steps` to [`DEFAULT_STEPS`]; passing the base `mu`
    /// (or any non-zero one) through a native-alias scheduler name; routing through
    /// [`resolve_run_params`].
    #[test]
    fn turbo_run_params_follow_the_saved_schedule() {
        let schedule = turbo_schedule();
        assert_eq!(schedule.default_steps(), 8);
        let saved: Vec<f32> = [
            1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0,
        ]
        .into_iter()
        .map(|s: f64| s as f32)
        .collect();

        let p = resolve_turbo_run_params(&schedule, &req(2048, 2048)).unwrap();
        assert_eq!(p.sigmas, saved, "steps unset");
        assert_eq!(p.true_cfg, 1.0);
        assert!(!p.use_negative);

        let mut r = req(2048, 2048);
        r.steps = Some(8);
        assert_eq!(
            resolve_turbo_run_params(&schedule, &r).unwrap().sigmas,
            saved
        );
        // The schedule is resolution-independent: no `mu` reaches it.
        let mut small = req(32, 32);
        small.steps = Some(8);
        assert_eq!(
            resolve_turbo_run_params(&schedule, &small).unwrap().sigmas,
            saved
        );

        r.steps = Some(12);
        let p = resolve_turbo_run_params(&schedule, &r).unwrap();
        assert_eq!(p.sigmas.len(), 13);
        assert_eq!(
            p.sigmas,
            scheduler::resample_saved_sigmas(&schedule.sample_sigmas, 12).unwrap()
        );
        r.steps = Some(1);
        assert_eq!(
            resolve_turbo_run_params(&schedule, &r).unwrap().sigmas,
            [1.0, 0.0]
        );

        r.steps = None;
        r.negative_prompt = Some("blurry".into());
        r.true_cfg = Some(2.5);
        let p = resolve_turbo_run_params(&schedule, &r).unwrap();
        assert!(p.use_negative);
        assert_eq!(p.true_cfg, 2.5);
        assert_eq!(p.sigmas, saved, "guidance never moves the schedule");
    }

    /// The curated scheduler axis on Turbo: a native alias or an unknown name keeps the saved
    /// list; a curated name replaces it with that scheduler's own ramp at the same step count.
    #[test]
    fn a_curated_scheduler_replaces_the_saved_turbo_list_and_a_native_one_keeps_it() {
        let schedule = turbo_schedule();
        let saved = resolve_turbo_run_params(&schedule, &req(2048, 2048))
            .unwrap()
            .sigmas;
        for native in ["flow_match", "flow_match_euler", "not-a-scheduler"] {
            let mut r = req(2048, 2048);
            r.scheduler = Some(native.into());
            assert_eq!(
                resolve_turbo_run_params(&schedule, &r).unwrap().sigmas,
                saved,
                "{native}"
            );
        }
        for curated in candle_gen::curated_scheduler_names() {
            let mut r = req(2048, 2048);
            r.scheduler = Some(curated.into());
            let got = resolve_turbo_run_params(&schedule, &r).unwrap().sigmas;
            assert_eq!(got.len(), 9, "{curated}: still eight steps");
            assert_eq!(*got.last().unwrap(), 0.0, "{curated}");
            assert_ne!(got, saved, "{curated} is its own ramp, not the saved list");
            // ...and it is the unshifted (`mu = 0`) ramp, not the base id's resolution-shifted one.
            assert_eq!(
                got,
                candle_gen::resolve_flow_schedule(Some(curated), 0.0, 8, &saved),
                "{curated}"
            );
        }
    }

    /// The step floor is the one request rule that differs: 1 on Turbo, 2 on base.
    #[test]
    fn one_step_is_a_turbo_request_and_still_a_base_refusal() {
        let caps = descriptor_turbo().capabilities;
        let mut r = req(2048, 2048);
        r.steps = Some(1);
        assert!(validate_request_for(Variant::Turbo, &caps, &r).is_ok());
        let err = validate_request_for(Variant::Base, &caps, &r)
            .unwrap_err()
            .to_string();
        assert!(err.contains("steps must be >= 2"), "{err}");
        r.steps = Some(0);
        let err = validate_request_for(Variant::Turbo, &caps, &r)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("qwen_image_2_1_turbo: steps must be >= 1"),
            "{err}"
        );
        r.steps = None;
        r.width = 1000;
        assert!(validate_request_for(Variant::Turbo, &caps, &r).is_err());
    }

    #[test]
    fn descriptor_is_distinct_from_the_2512_route() {
        let d = descriptor();
        assert_eq!(d.id, "qwen_image_2_1");
        assert_eq!(d.family, "qwen-image-2-1");
        assert_eq!(d.backend, "candle");
        assert_eq!(d.modality, Modality::Image);
        assert_eq!(d.capabilities.max_size, 2752);
        assert_eq!(d.capabilities.min_size, 32);
        assert_eq!(
            d.capabilities.size_floor,
            SizeFloor::RangeCheckedOnGrid { multiple: 32 }
        );
        assert!(d.capabilities.supports_true_cfg);
        assert!(!d.capabilities.mac_only);
        assert_eq!(
            d.capabilities.conditioning,
            vec![
                gen_core::ConditioningKind::Reference,
                gen_core::ConditioningKind::ReferenceRgba,
                gen_core::ConditioningKind::MultiReference,
            ],
            "the reference/edit route is the same upstream call as text-to-image, and a \
             transparent reference is an ordinary reference that kept its alpha (sc-24111)"
        );
        assert!(
            d.capabilities.supports_alpha_output,
            "the VAE is four-channel on every route behind this descriptor (sc-24111)"
        );
        assert!(
            !d.capabilities.accepts(gen_core::ConditioningKind::Mask),
            "upstream has no mask input; a mask travels as an ordinary extra reference"
        );
        assert_eq!(d.denoiser_output_latent_space.map(|s| s.channels), Some(64));
        assert!(gen_core::registry::model_descriptor_errors(&d).is_empty());
    }

    #[test]
    fn every_preset_validates_and_off_grid_sizes_do_not() {
        let caps = descriptor().capabilities;
        for p in PRESETS {
            assert!(
                validate_request(&caps, &req(p.width, p.height)).is_ok(),
                "{}",
                p.ratio
            );
        }
        let err = validate_request(&caps, &req(1000, 1024))
            .unwrap_err()
            .to_string();
        assert!(err.contains("32"), "{err}");
        assert!(validate_request(&caps, &req(4096, 4096)).is_err());
        assert!(validate_request(&caps, &req(32, 32)).is_ok());
    }

    #[test]
    fn steps_below_two_and_empty_prompts_are_refused() {
        let caps = descriptor().capabilities;
        let mut r = req(2048, 2048);
        r.steps = Some(1);
        let err = validate_request(&caps, &r).unwrap_err().to_string();
        assert!(err.contains("steps must be >= 2"), "{err}");
        r.steps = Some(2);
        assert!(validate_request(&caps, &r).is_ok());
        r.prompt = "   ".into();
        let err = validate_request(&caps, &r).unwrap_err().to_string();
        assert!(err.contains("prompt is empty"), "{err}");
    }

    #[test]
    fn reference_shapes_are_refused_at_validate_before_any_weight_loads() {
        use candle_gen::gen_core::{Conditioning, Image};

        let caps = descriptor().capabilities;
        let image = |n: u32| Image {
            width: n,
            height: n,
            pixels: vec![0; (n * n * 3) as usize],
        };
        let mut r = req(2048, 2048);
        assert!(
            validate_request(&caps, &r).is_ok(),
            "no conditioning is T2I"
        );

        r.conditioning = vec![Conditioning::MultiReference {
            images: (0..11).map(|_| image(8)).collect(),
        }];
        let err = validate_request(&caps, &r).unwrap_err().to_string();
        assert!(err.contains("at most 10"), "{err}");

        // The `Mask` refusal must be this route's actionable message, not the shared floor's
        // generic "unsupported conditioning" — which is why the reference check runs first.
        r.conditioning = vec![Conditioning::Mask { image: image(8) }];
        let err = validate_request(&caps, &r).unwrap_err().to_string();
        assert!(err.contains("no mask input"), "{err}");
        assert!(err.contains("extra reference"), "{err}");

        r.conditioning = vec![Conditioning::MultiReference {
            images: (0..10).map(|_| image(8)).collect(),
        }];
        assert!(
            validate_request(&caps, &r).is_ok(),
            "ten references is the documented boundary"
        );
    }

    #[test]
    fn run_params_follow_upstream_defaults() {
        let s = SchedulerConfig::production();
        let p = resolve_run_params(&s, &req(2048, 2048)).unwrap();
        assert_eq!(p.sigmas.len(), 41, "40 default steps + the trailing 0");
        assert_eq!(p.true_cfg, 1.0);
        assert!(!p.use_negative);
        let mut r = req(2048, 2048);
        r.negative_prompt = Some("blurry".into());
        r.guidance = Some(3.0);
        let p = resolve_run_params(&s, &r).unwrap();
        assert!(p.use_negative);
        assert_eq!(p.true_cfg, 3.0);
        r.true_cfg = Some(1.0);
        let p = resolve_run_params(&s, &r).unwrap();
        assert!(
            !p.use_negative,
            "true_cfg 1.0 disables guidance even with a negative"
        );
    }

    #[test]
    fn load_rejects_single_file_and_unwired_overlays() {
        let err = load(&LoadSpec::new(WeightsSource::File(
            "/tmp/q.safetensors".into(),
        )))
        .err()
        .expect("a single file is refused")
        .to_string();
        assert!(err.contains("snapshot directory"), "{err}");
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()))
            .with_text_encoder(WeightsSource::Dir("/elsewhere".into()));
        let err = load(&spec)
            .err()
            .expect("substitution is refused")
            .to_string();
        assert!(err.contains("text_encoder"), "{err}");
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into())).with_quant(Quant::Q8);
        let err = load(&spec).err().expect("quantize is refused").to_string();
        assert!(err.contains("on-the-fly"), "{err}");
        assert!(
            load(
                &LoadSpec::new(WeightsSource::Dir("/nonexistent".into()))
                    .with_offload_policy(OffloadPolicy::Sequential)
            )
            .is_err(),
            "a missing snapshot fails at the tokenizer, for both policies"
        );
    }
}

#[cfg(test)]
mod execution_policy_tests {
    use super::*;
    #[test]
    fn execution_cfg_records_effective_negative_gating() {
        let report = |true_cfg, guidance, negative: Option<&str>| {
            candle_gen::testkit::execution_policy(|| {
                run_params_over(
                    vec![1.0, 0.0],
                    &GenerationRequest {
                        true_cfg,
                        guidance,
                        negative_prompt: negative.map(str::to_owned),
                        seed: Some(7),
                        ..Default::default()
                    },
                );
            })
        };
        assert_eq!(report(None, None, None), report(Some(7.0), None, None));
        assert_eq!(
            report(Some(4.0), Some(9.0), Some("negative")),
            report(None, Some(4.0), Some("negative"))
        );
        assert_ne!(
            report(Some(4.0), None, Some("negative")),
            report(Some(5.0), None, Some("negative"))
        );
    }

    /// SW-7520: both ids advertise the shared NAG capability; it resolves with CFG off (unset or
    /// 1.0), refuses true CFG and PAG with typed reasons, phi 0 resolves to the ordinary path, and
    /// the NAG negative prompt (not the CFG one) is the negative text that gets encoded.
    #[test]
    fn descriptors_advertise_qwen21_nag_and_refuse_cfg_and_pag() {
        let nag = candle_gen::gen_core::NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        for desc in [descriptor(), descriptor_turbo()] {
            let caps = &desc.capabilities;
            assert_eq!(caps.nag, Some(qwen_image_2_1_nag_capability()));
            let request = |guidance, true_cfg, pag_scale: f32| GenerationRequest {
                prompt: "a red fox".into(),
                negative_prompt: Some("cfg negative".into()),
                guidance,
                true_cfg,
                features: candle_gen::gen_core::FeatureParams {
                    nag: Some(nag.clone()),
                    pag: (pag_scale > 0.0).then(|| candle_gen::gen_core::PagConfig {
                        scale: pag_scale,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..Default::default()
            };
            let on = request(None, None, 0.0);
            assert!(validate_request(caps, &on).is_ok());
            assert_eq!(caps.resolve_nag(&on).unwrap(), Some(&nag));
            assert_eq!(on.negative_conditioning_prompt(false), Some("blurry"));
            assert!(caps
                .resolve_nag(&request(Some(1.0), Some(1.0), 0.0))
                .unwrap()
                .is_some());
            // CFG on and active PAG are invalid NAG requests, typed by the shared policy.
            for refused in [request(None, Some(4.0), 0.0), request(Some(4.0), None, 0.0)] {
                let result = caps.resolve_nag(&refused);
                assert!(
                    matches!(&result, Err(candle_gen::gen_core::Error::Msg(m)) if m.contains("CFG off")),
                    "{result:?}"
                );
            }
            let with_pag = request(None, None, 2.0);
            let result = caps.resolve_nag(&with_pag);
            assert!(
                matches!(&result, Err(candle_gen::gen_core::Error::Msg(m)) if m.contains("PAG")),
                "{result:?}"
            );
            let mut off = on.clone();
            off.features.nag.as_mut().unwrap().phi = 0.0;
            assert!(caps.resolve_nag(&off).unwrap().is_none());
            // Without active NAG and with CFG off, no negative text is encoded.
            assert_eq!(off.negative_conditioning_prompt(false), None);
        }
    }

    /// The price `Generator::request_nag_workspace_bytes` returns, over each id's own descriptor
    /// (the generator itself needs a snapshot on disk): inactive NAG is free, text-to-image is the
    /// shared default, and a reference adds its fitted rows to the packed references and to the
    /// retained negative prefix.
    #[test]
    fn nag_workspace_prices_the_negative_prefix_references() {
        use candle_gen::gen_core::{nag_request_workspace_bytes, Conditioning, NagRequestShape};
        use gen_core_family::qwen_image_2_1::nag::NAG_MAX_TEXT_TOKENS;
        let nag = candle_gen::gen_core::NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        let request = |conditioning: Vec<Conditioning>, nag| {
            let mut req = GenerationRequest {
                prompt: "a red fox".into(),
                width: 1024,
                height: 1024,
                conditioning,
                ..Default::default()
            };
            req.features.nag = nag;
            req
        };
        let reference = Conditioning::Reference {
            image: candle_gen::gen_core::Image {
                width: 819,
                height: 5,
                pixels: vec![0; 819 * 5 * 3],
            },
            strength: None,
        };
        // An illustrative system-prefix drop; a loaded generator derives its own from the tokenizer.
        let limit = prompt_row_limit(loader::MAX_PROMPT_TOKENS, 13);
        for desc in [descriptor(), descriptor_turbo()] {
            let caps = &desc.capabilities;
            let price = |req: &GenerationRequest| {
                qwen_image_2_1_request_nag_workspace_bytes(caps, req, limit).unwrap()
            };
            assert_eq!(price(&request(vec![reference.clone()], None)), None);
            let t2i = request(vec![], Some(nag.clone()));
            assert_eq!(
                price(&t2i),
                nag_request_workspace_bytes(caps, &t2i, NagRequestShape::of(&t2i)).unwrap()
            );
            let edit = request(vec![reference.clone()], Some(nag.clone()));
            let text = u64::from(NAG_MAX_TEXT_TOKENS);
            let exact = NagRequestShape::of(&edit)
                .with_positive_tokens(text)
                .with_reference_tokens(4920)
                .with_negative_tokens(text + 4920);
            assert_eq!(
                price(&edit),
                nag_request_workspace_bytes(caps, &edit, exact).unwrap()
            );
            assert!(
                price(&edit).unwrap()
                    > nag_request_workspace_bytes(caps, &edit, NagRequestShape::of(&edit))
                        .unwrap()
                        .unwrap()
            );
            // A 3000-byte NAG negative keeps ~3000 rows (template, one reference group, caption).
            let mut long = nag.clone();
            long.negative_prompt = "a".repeat(3000);
            let long_edit = request(vec![reference.clone()], Some(long));
            let exact = NagRequestShape::of(&long_edit)
                .with_positive_tokens(text)
                .with_reference_tokens(4920)
                .with_negative_tokens(19 + 10 + 3000 + 4920);
            assert_eq!(
                price(&long_edit),
                nag_request_workspace_bytes(caps, &long_edit, exact).unwrap()
            );
        }
    }

    /// The trait-level override on a generator loaded from the committed tiny snapshot under
    /// `Sequential` (no component is materialized before a render): it prices each prompt's text
    /// rows against its own encode limit, `MAX_PROMPT_TOKENS` less the tokenizer's own system
    /// prefix drop. Inactive NAG is `None`, a short prompt is the 1024-row floor, a ~3000-byte
    /// negative its own ~3000 rows, and an overlong prompt and negative the truncation limit.
    #[test]
    fn loaded_generator_prices_nag_text_rows_at_its_own_encode_limit() {
        use candle_gen::gen_core::{
            nag_request_workspace_bytes, NagRequestShape, OffloadPolicy, WeightsSource,
        };
        let tiny = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-qwen-image-2-1/tests/fixtures/tiny-snapshot");
        let spec = LoadSpec::new(WeightsSource::Dir(tiny.clone()))
            .with_offload_policy(OffloadPolicy::Sequential);
        let generator = load(&spec).expect("the tiny snapshot loads deferred");
        let drop = system_prompt_drop_count(&loader::load_tokenizer(&tiny).unwrap()).unwrap();
        assert!(drop > 0);
        let limit = prompt_row_limit(loader::MAX_PROMPT_TOKENS, drop);
        assert_eq!(limit, (4096 - drop) as u64);
        let caps = &generator.descriptor().capabilities;
        let request = |prompt: &str, negative: &str| {
            let mut req = GenerationRequest {
                prompt: prompt.into(),
                width: 1024,
                height: 1024,
                ..Default::default()
            };
            req.features.nag = Some(candle_gen::gen_core::NagConfig {
                negative_prompt: negative.into(),
                ..Default::default()
            });
            req
        };
        let shape = |req: &GenerationRequest, positive: u64, negative: u64| {
            nag_request_workspace_bytes(
                caps,
                req,
                NagRequestShape::of(req)
                    .with_positive_tokens(positive)
                    .with_reference_tokens(0)
                    .with_negative_tokens(negative),
            )
            .unwrap()
        };

        let mut off = request("a red fox", "blurry");
        off.features.nag.as_mut().unwrap().phi = 0.0;
        assert_eq!(generator.request_nag_workspace_bytes(&off).unwrap(), None);
        off.features.nag = None;
        assert_eq!(generator.request_nag_workspace_bytes(&off).unwrap(), None);

        let short = request("a red fox", "blurry");
        assert_eq!(
            generator.request_nag_workspace_bytes(&short).unwrap(),
            shape(&short, 1024, 1024)
        );
        let long = request("a red fox", &"a".repeat(3000));
        assert_eq!(
            generator.request_nag_workspace_bytes(&long).unwrap(),
            shape(&long, 1024, 3019)
        );
        let overlong = request(&"x".repeat(50_000), &"y".repeat(50_000));
        assert_eq!(
            generator.request_nag_workspace_bytes(&overlong).unwrap(),
            shape(&overlong, limit, limit)
        );
    }

    #[test]
    fn descriptors_advertise_qwen21_pag_and_validate_bounds() {
        let base = descriptor();
        let turbo = descriptor_turbo();
        assert_eq!(
            base.capabilities.pag,
            Some(crate::qwen_image_2_1_pag_capability())
        );
        assert_eq!(
            turbo.capabilities.pag,
            Some(crate::qwen_image_2_1_turbo_pag_capability())
        );
        let zero = GenerationRequest {
            prompt: "a red fox".into(),
            features: candle_gen::gen_core::FeatureParams {
                pag: Some(candle_gen::gen_core::PagConfig {
                    scale: 0.0,
                    layers: Some(vec![16]),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(validate_request(&base.capabilities, &zero).is_ok());
        assert!(candle_gen::gen_core::resolve_pag(
            base.capabilities.pag.as_ref(),
            MODEL_ID,
            zero.effective_pag().unwrap()
        )
        .unwrap()
        .is_none());

        let oob = GenerationRequest {
            prompt: "a red fox".into(),
            features: candle_gen::gen_core::FeatureParams {
                pag: Some(candle_gen::gen_core::PagConfig {
                    scale: 0.0,
                    layers: Some(vec![32]),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(validate_request(&turbo.capabilities, &oob).is_err());

        let resolved_turbo = candle_gen::gen_core::resolve_pag(
            turbo.capabilities.pag.as_ref(),
            TURBO_MODEL_ID,
            Some(&candle_gen::gen_core::PagConfig {
                scale: 1.2,
                ..Default::default()
            }),
        )
        .unwrap()
        .unwrap();
        assert_eq!(resolved_turbo.active_steps(8), 6);
        resolved_turbo
            .execution_report(8)
            .validate_with_capability(turbo.capabilities.pag.as_ref().unwrap())
            .unwrap();
    }

    #[test]
    fn execution_pag_policy_captures_full_resolved_config() {
        let cap = descriptor().capabilities.pag.unwrap();
        let resolve = |cfg| {
            candle_gen::gen_core::resolve_pag(Some(&cap), MODEL_ID, Some(&cfg))
                .unwrap()
                .unwrap()
        };
        let a = resolve(candle_gen::gen_core::PagConfig {
            scale: 1.5,
            layers: Some(vec![16]),
            start: Some(0.1),
            stop: Some(0.8),
            adaptive_scale: Some(0.2),
        });
        let b = resolve(candle_gen::gen_core::PagConfig {
            scale: 1.5,
            layers: Some(vec![17]),
            start: Some(0.2),
            stop: Some(0.9),
            adaptive_scale: Some(0.4),
        });
        let record = |p: Option<&candle_gen::gen_core::PagResolved>| {
            candle_gen::testkit::execution_policy(|| {
                QwenImage21::record_pag_policy(p);
            })
        };
        let policy_a = record(Some(&a));
        let policy_b = record(Some(&b));
        assert_ne!(policy_a, policy_b);
        assert_ne!(policy_a, record(None));
        let gen_core::generator::ExecutionFact::Resolved { value } =
            &policy_a.resolved().unwrap().quality_policy
        else {
            panic!("resolved PAG policy fact expected");
        };
        let recorded = &value["operations"]["qwen21/pag"][0]["value"];
        assert_eq!(recorded, &serde_json::to_value(&a).unwrap());
    }

    #[test]
    fn tier0_render_plan_and_low_res_start_conformance() {
        use candle_gen::gen_core::{Conditioning, Image, LowResStartSpec, WeightsSource};

        let base_desc = descriptor();
        let turbo_desc = descriptor_turbo();
        assert!(base_desc.capabilities.supports_low_res_start);
        assert!(turbo_desc.capabilities.supports_low_res_start);

        let spec = LoadSpec::new(WeightsSource::Dir(std::path::PathBuf::from(
            "/tmp/qwen-image-2-1",
        )));
        let base_req = GenerationRequest {
            prompt: "a red fox".into(),
            width: 1024,
            height: 1024,
            steps: Some(20),
            features: candle_gen::gen_core::FeatureParams {
                low_res_start: Some(LowResStartSpec::new(6, Some(0.5))),
                ..Default::default()
            },
            ..Default::default()
        };
        let base_plan = compile_render_plan(&spec, &base_req)
            .expect("base plan compiles")
            .expect("some base plan");
        assert_eq!(base_plan.phase_output_size(0), (512, 512));
        assert_eq!(base_plan.phase_output_size(1), (1024, 1024));
        assert_eq!(base_plan.denoise_spans(), vec![0..6, 6..20]);

        let turbo_req = GenerationRequest {
            prompt: "a red fox".into(),
            width: 1024,
            height: 1024,
            steps: Some(8),
            features: candle_gen::gen_core::FeatureParams {
                low_res_start: Some(LowResStartSpec::new(3, Some(0.5))),
                ..Default::default()
            },
            ..Default::default()
        };
        let turbo_plan = compile_render_plan_turbo(&spec, &turbo_req)
            .expect("turbo plan compiles")
            .expect("some turbo plan");
        assert_eq!(turbo_plan.phase_output_size(0), (512, 512));
        assert_eq!(turbo_plan.phase_output_size(1), (1024, 1024));
        assert_eq!(turbo_plan.denoise_spans(), vec![0..3, 3..8]);

        // Reference / edit conditioning must refuse low_res_start with typed Unsupported.
        let edit_req = GenerationRequest {
            conditioning: vec![Conditioning::Reference {
                image: Image {
                    width: 64,
                    height: 64,
                    pixels: vec![128; 64 * 64 * 3],
                },
                strength: None,
            }],
            ..base_req
        };
        assert!(matches!(
            compile_render_plan(&spec, &edit_req),
            Err(gen_core::Error::Unsupported(_))
        ));
        assert!(matches!(
            compile_render_plan_turbo(&spec, &edit_req),
            Err(gen_core::Error::Unsupported(_))
        ));

        // When `spec.weights` points at an existing snapshot directory, `compile_render_plan`
        // honors its saved `model_index.json` / `scheduler/scheduler_config.json` metadata.
        let registry = crate::provider_registry().expect("qwen21 provider registry");
        let turbo_dir = tempfile::tempdir().unwrap();
        std::fs::write(
            turbo_dir.path().join("model_index.json"),
            r#"{"sample_sigmas": [1.0, 0.75, 0.5, 0.25]}"#,
        )
        .unwrap();
        let turbo_snapshot_spec = LoadSpec::new(WeightsSource::Dir(turbo_dir.path().to_path_buf()));
        let default_turbo_req = GenerationRequest {
            prompt: "a red fox".into(),
            width: 1024,
            height: 1024,
            steps: None,
            ..Default::default()
        };
        let turbo_snapshot_plan = registry
            .compile_render_plan(TURBO_MODEL_ID, &turbo_snapshot_spec, &default_turbo_req)
            .expect("compile turbo plan from snapshot metadata")
            .expect("some turbo plan");
        assert_eq!(turbo_snapshot_plan.executed_steps(), 4);
        assert_eq!(
            turbo_snapshot_plan.denoise_sigmas(),
            &[1.0, 0.75, 0.5, 0.25, 0.0]
        );
        assert!(matches!(
            registry.compile_render_plan(MODEL_ID, &turbo_snapshot_spec, &default_turbo_req),
            Err(gen_core::Error::Unsupported(_))
        ));

        let base_dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(base_dir.path().join("scheduler")).unwrap();
        std::fs::write(
            base_dir
                .path()
                .join("scheduler")
                .join("scheduler_config.json"),
            r#"{
                "base_image_seq_len": 256,
                "base_shift": 0.9,
                "invert_sigmas": false,
                "max_image_seq_len": 8192,
                "max_shift": 1.4,
                "num_train_timesteps": 1000,
                "shift": 1.0,
                "shift_terminal": 0.05,
                "time_shift_type": "exponential",
                "use_beta_sigmas": false,
                "use_dynamic_shifting": true,
                "use_exponential_sigmas": false,
                "use_karras_sigmas": false
            }"#,
        )
        .unwrap();
        let base_snapshot_spec = LoadSpec::new(WeightsSource::Dir(base_dir.path().to_path_buf()));
        let base_snapshot_plan = registry
            .compile_render_plan(MODEL_ID, &base_snapshot_spec, &default_turbo_req)
            .expect("compile base plan from snapshot scheduler_config.json")
            .expect("some base plan");
        let default_base_plan = registry
            .compile_render_plan(MODEL_ID, &spec, &default_turbo_req)
            .expect("compile default base plan")
            .expect("some default base plan");
        assert_ne!(
            base_snapshot_plan.denoise_sigmas(),
            default_base_plan.denoise_sigmas()
        );
        assert!(matches!(
            registry.compile_render_plan(TURBO_MODEL_ID, &base_snapshot_spec, &default_turbo_req),
            Err(gen_core::Error::Unsupported(_))
        ));
    }

    #[test]
    fn labelled_rewrites_whole_job_work_refused_detail_for_turbo() {
        let limits = gen_core::WholeJobWorkLimits::v1();
        let refusal = gen_core::WholeJobWorkRefusal::exceeded(
            &limits,
            gen_core::WholeJobWorkIssueCode::WholeJobExecutedStepsExceeded,
            "executed_outer_steps",
            20_000,
            limits.max_executed_outer_steps,
            format!("{MODEL_ID}: executed outer steps 20000 exceeds cap"),
        );

        let turbo_err = labelled(
            TURBO_MODEL_ID,
            gen_core::Error::WholeJobWorkRefused(refusal.clone()),
        );
        let turbo_refusal = turbo_err
            .whole_job_work_refusal()
            .expect("must preserve WholeJobWorkRefused variant");
        assert!(
            turbo_refusal
                .detail
                .starts_with(&format!("{TURBO_MODEL_ID}: ")),
            "expected turbo label prefix, got: {}",
            turbo_refusal.detail
        );
        assert_eq!(
            turbo_refusal.code,
            gen_core::WholeJobWorkIssueCode::WholeJobExecutedStepsExceeded
        );

        let base_passthrough = labelled(MODEL_ID, gen_core::Error::WholeJobWorkRefused(refusal));
        let base_refusal = base_passthrough
            .whole_job_work_refusal()
            .expect("must preserve WholeJobWorkRefused variant");
        assert!(
            base_refusal.detail.starts_with(&format!("{MODEL_ID}: ")),
            "base id must pass through unchanged: {}",
            base_refusal.detail
        );
    }
}
