//! # candle-gen-krea
//!
//! The **Krea 2** provider crate for [`candle-gen`](candle_gen) — the candle (Windows/CUDA) sibling of
//! `mlx-gen-krea`. Registers two generator ids over **one architecture** (only the DiT weights differ,
//! distilled vs base — the Boogu base/turbo precedent):
//!
//! * **`krea_2_turbo`** — the user-facing text-to-image model: a 12B **dense single-stream**
//!   rectified-flow / v-param DiT (28 gated single-stream blocks, hidden 6144, GQA 48Q/12KV, head_dim
//!   128, SwiGLU 16384, 3-axis interleaved RoPE `[32,48,48]`, `DoubleSharedModulation`, and a
//!   `text_fusion` front-end that aggregates the 12 selected Qwen3-VL hidden layers) driven by a
//!   Qwen3-VL-4B condition encoder and the Qwen-Image VAE. TDM-distilled few-step (8 steps),
//!   **CFG-free** (guidance inert), up to 4096 pixels per side, including img2img refinement.
//! * **`krea_2_raw`** (sc-9994 / epic 9992) — the undistilled 12B base run as a **full classifier-free
//!   guidance** generator: a real guidance scale + optional user negative prompt, 52 steps, resolution-
//!   dynamic mu ([`pipeline::render_base`]). The SAME id is also the Krea LoRA *training* base (Path 1:
//!   one id, both roles — generator + trainer registries). Two DiT forwards/step (cond vs uncond).
//!
//! **Reuse:** the VAE is `candle_gen_qwen_image::vae::QwenVae` (the exact `AutoencoderKLQwenImage`
//! Qwen-Image ships — per-channel `latents_mean`/`latents_std` de-norm) — reused verbatim, as
//! `mlx-gen-krea` reuses `mlx-gen-qwen-image`'s `QwenVae`. The Qwen3-VL-4B condition encoder
//! ([`text_encoder`]), the single-stream DiT ([`transformer`]), and the rectified-flow sampler
//! ([`schedule`]) are ported here.
//!
//! `backend = "candle"`, `mac_only = false`. Apache-2.0; Krea 2 Community License (non-commercial use
//! satisfies it). The packed q4/q8/bf16 turnkey loads per-tier via `loader::linear_detect` (sc-9411);
//! the descriptor advertises `supported_quants: [Q4, Q8, Nvfp4]` so the worker can select both
//! packed turnkey tiers and native NVIDIA Kitchen NVFP4 checkpoints
//! (sc-9607). Packed loads retain file-backed converted sidecars: writable snapshots cache beside the
//! component, while read-only snapshots use the configurable per-user external cache (sc-16587). A
//! complete valid warm cache is read without taking its preparation lock; operators should budget
//! roughly one additional packed-projection copy in whichever cache location is selected.

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_gen::candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_gen::candle_core::Tensor, ()>::Err(()));
};

pub mod adapters;
pub mod config;
pub mod convert;
mod edit_region;
#[doc(hidden)]
pub use edit_region::DIAG;
pub mod loader;
/// Multi-phase Krea denoise primitive (epic 13879, sc-13887 — the candle mirror of mlx-gen-krea's
/// sc-13884). Pure host-side decomposition of an ordered phase list over ONE shared sigma schedule.
pub mod multiphase;
pub mod native_mapping;
/// The NVFP4 precision seam for the Krea 2 DiT trunk (sc-12110, epic 11037) — the epic's SC#1/SC#2
/// validation vehicle. See [`nvfp4_dit`].
pub mod nvfp4_dit;
pub mod pipeline;
/// Krea's per-step latent preview seam (epic 16948, sc-16950) — the projector closure every render
/// route hands [`candle_gen::run_flow_sampler`], over the **reused** epic-16624 QwenVae fit.
mod preview;
pub mod quant;
pub mod schedule;
pub mod text_encoder;
pub mod tokenizer;
pub mod transformer;
pub mod vae;
pub mod vision;
pub mod w4a8_tier;
pub mod weight_plan;

// The candle Krea LoRA/LoKr trainer (sc-7577), running directly on the unified `Krea2Transformer`.
// Private (reached through the explicit family registry by id, like the SDXL/Z-Image trainers).
mod training;

// The pose-ControlNet control branch (sc-8460 spike / sc-8462, epic 8459): a trainable N-block side
// branch over the frozen DiT with zero-init per-block residual injection. Public so the spike's
// trainer/inference example binaries can drive it; the worker route is a later story.
pub mod control;

// The callable control-branch trainer (sc-8462): the spike CLI's training loop lifted into a
// reusable `ControlTrainer` so the ControlNet Training Studio worker driver (epic 10159 B2) can
// drive a run and stream its progress. Kept gen-core-neutral for the later MLX training lane.
pub mod control_train;

// The gen_core `Trainer` adapter for Krea pose-ControlNet (sc-10163, epic 10159 B2): registers
// `krea_2_control` so the studio drives control-branch training through the same `load_trainer` path
// LoRA uses. Private and reached through the explicit family registry by id.
mod control_trainer;

// The Krea 2 Turbo pose-ControlNet **inference** provider (sc-8464, epic 8459): loads a trained
// control-branch overlay on the frozen Turbo base and renders a pose-conditioned image. The
// deployable form of the sc-8460 spike inference harness; the worker `KreaControl` route calls it.
pub mod control_provider;
mod control_registry;

// Shared test-only tiny-DiT fixture (training + control tests).
#[cfg(test)]
mod testfix;

pub use adapters::{
    fold_diff_patch, install_additive, merge_adapters, merge_into_weights, phase_adapter_memory,
    AdditiveReport, MergeReport, PhaseAdapterMemory,
};
pub use config::Krea2Config;
pub use control_provider::{
    load_control_from_native_dit_file, Krea2Control, Krea2ControlPaths, Krea2ControlRequest,
    DEFAULT_CONTROL_SCALE,
};
// The resident aggregate. It splits internally into `pipeline::KreaText` (tokenizer + Qwen3-VL-4B TE)
// and `pipeline::KreaHeavy` (DiT + VAE + optional PiD) so the `Sequential` path can drop the first
// before the second loads (epic 10765 Phase 1c, sc-12089) — but both halves stay `pub(crate)`: every
// operation on them is crate-private, so exporting them would add two opaque, unusable types to this
// crate's compatibility surface. (The mlx-gen-krea twins are exported because those carry public
// methods; ours carry none.)
// The NVFP4 seam (sc-12110): the plan/probe/report surface a validation harness drives.
pub use nvfp4_dit::{
    summarize, ActProbe, ActRecord, BlockLeaf, DenseReason, DitPlan, ExecutionRole, KreaSite,
    LayerRole, LayerSparsitySummary, Nvfp4Capability, Nvfp4Quant, Nvfp4Report,
};
pub use pipeline::Components;
pub use schedule::{krea_sigmas, turbo_sigmas, TURBO_MU, TURBO_STEPS};
pub use text_encoder::{KreaTeConfig, KreaTextEncoder};
pub use tokenizer::KreaTokenizer;
pub use transformer::{Krea2Transformer, KREA_ATTN_CHUNK_BUDGET};
pub use vae::{load_vae, QwenVae, QwenVaeEncoder};

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::{Device, Tensor};
#[cfg(test)]
use candle_gen::gen_core::OffloadPolicy;
use candle_gen::gen_core::{
    self, AdapterSpec, Conditioning, ConditioningKind, GenerationOutput, GenerationRequest,
    Generator, Image, LoadSpec, Modality, ModelDescriptor, Progress, Quant, WeightsSource,
    BASE_SNAPSHOT_COMPONENT, KREA_CONVROT_DIT_COMPONENT,
};

/// Registry id for the Krea 2 Turbo text-to-image variant. Matches the SceneWorks worker's
/// `payload.model` and the manifest `engine_id` (sc-7572).
pub const KREA_2_TURBO_ID: &str = "krea_2_turbo";

/// Qwen3-VL-4B conditioning architecture shared by every Krea 2 route.
pub const TOKENIZER_CONTRACT: gen_core::EncoderTokenizerContract =
    gen_core::EncoderTokenizerContract {
        family: "qwen3_vl",
        binding: gen_core::EncoderTokenizerBinding::RetainBase,
        artifact_candidates: &["tokenizer/tokenizer.json"],
        required_tokens: &[
            gen_core::EncoderRequiredToken {
                role: "qwen_endoftext",
                literal: "<|endoftext|>",
                id: 151_643,
                config_field: Some("bos_token_id"),
            },
            gen_core::EncoderRequiredToken {
                role: "qwen_im_start",
                literal: "<|im_start|>",
                id: 151_644,
                config_field: None,
            },
            gen_core::EncoderRequiredToken {
                role: "qwen_im_end",
                literal: "<|im_end|>",
                id: 151_645,
                config_field: Some("eos_token_id"),
            },
            gen_core::EncoderRequiredToken {
                role: "qwen_vision_start",
                literal: "<|vision_start|>",
                id: 151_652,
                config_field: Some("vision_start_token_id"),
            },
            gen_core::EncoderRequiredToken {
                role: "qwen_vision_end",
                literal: "<|vision_end|>",
                id: 151_653,
                config_field: Some("vision_end_token_id"),
            },
            gen_core::EncoderRequiredToken {
                role: "qwen_image_pad",
                literal: "<|image_pad|>",
                id: 151_655,
                config_field: Some("image_token_id"),
            },
        ],
    };

pub const PROMPT_EXECUTIONS: &[gen_core::EncoderPromptExecutionContract] = &[
    gen_core::EncoderPromptExecutionContract {
        purpose: "krea_t2i",
        template: gen_core::EncoderPromptTemplate::KreaQwen3Vl,
        add_special_tokens: false,
        length: gen_core::EncoderPromptLengthPolicy::RejectAbove { max_tokens: 1024 },
        padding: gen_core::EncoderPromptPadding::None,
        prefix_trim: 34,
    },
    gen_core::EncoderPromptExecutionContract {
        purpose: "krea_edit",
        template: gen_core::EncoderPromptTemplate::KreaQwen3VlEdit,
        add_special_tokens: false,
        length: gen_core::EncoderPromptLengthPolicy::RejectAbove { max_tokens: 8192 },
        padding: gen_core::EncoderPromptPadding::None,
        prefix_trim: 34,
    },
];

pub const ENCODER_CONTRACT: gen_core::EncoderContract = gen_core::EncoderContract {
    architecture: "qwen3_vl_text",
    hidden_size: 2560,
    intermediate_size: 9728,
    num_hidden_layers: 36,
    num_attention_heads: 32,
    num_key_value_heads: 8,
    head_dim: 128,
    vocab_size: 151_936,
    output_width: 2560,
    loaded_hidden_layers: 35,
    requires_final_norm: false,
    requires_lm_head: false,
    hidden_activation: "silu",
    attention_dropout: gen_core::EncoderConfigFloat::new(0.0),
    rms_norm_eps: gen_core::EncoderConfigFloat::new(1e-6),
    qk_norm_eps: Some(gen_core::EncoderConfigFloat::new(1e-6)),
    rope_theta: gen_core::EncoderConfigFloat::new(5_000_000.0),
    max_position_embeddings: 262_144,
    attention_bias: gen_core::EncoderConfigBool::Required(false),
    tie_word_embeddings: gen_core::EncoderConfigBool::Required(true),
    tokenizer: TOKENIZER_CONTRACT,
    prompt_executions: PROMPT_EXECUTIONS,
    bos_token_id: Some(151_643),
    eos_token_id: Some(151_645),
    image_token_id: Some(151_655),
    vision_start_token_id: Some(151_652),
    vision_end_token_id: Some(151_653),
    mrope_section: &[24, 20, 20],
    mrope_interleaved: Some(true),
    selected_hidden_layers: &[2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35],
    packing: Some(gen_core::EncoderPackingContract {
        group_size: 64,
        pack_embedding: false,
        pack_lm_head: false,
        supports_file: false,
    }),
    dense_storage_dtype_probe: Some("language_model.layers.0.input_layernorm.weight"),
};

pub const VISION_ENCODER_CONTRACT: gen_core::VisionEncoderContract =
    gen_core::VisionEncoderContract {
        architecture: gen_core::VisionEncoderArchitecture::Qwen3Vl,
        hidden_size: 1024,
        intermediate_size: 4096,
        num_hidden_layers: 24,
        num_attention_heads: 16,
        output_width: 2560,
        hidden_activation: "gelu_pytorch_tanh",
        rope_theta: gen_core::EncoderConfigFloat::new(10_000.0),
        normalization_eps: gen_core::EncoderConfigFloat::new(1e-6),
        patch_size: 16,
        temporal_patch_size: 2,
        spatial_merge_size: 2,
        in_channels: 3,
        num_position_embeddings: Some(2304),
        deepstack_visual_indexes: &[5, 11, 17],
        window_size: None,
        full_attention_block_indexes: &[],
    };

/// Registry id for the undistilled **Raw** full-CFG text-to-image variant (sc-9994 / epic 9992). The
/// SAME string as the Krea LoRA *trainer* base (`crate::training::KREA_2_RAW_ID`) — Path 1 makes one id
/// both the training base and a first-class generator; the trainer + generator live in separate
/// registries so the shared id never collides. Matches the worker `payload.model` + manifest `engine_id`.
pub const KREA_2_RAW_ID: &str = "krea_2_raw";

/// Registry id for the **image-edit** variant (epic 10871 / sc-11085). Kontext-style instruction edit
/// over one or two source references (image 1 (required) + image 2 (optional), either can be a person)
/// on the undistilled full-CFG
/// base. The engine (pipeline `render_edit` + edit components) landed via #416 but was unreachable
/// through the `Generator` seam until this id was registered — the candle mirror of the mlx-gen #693
/// `krea_2_edit` seam. Matches the worker `payload.model` + manifest `engine_id`.
pub const KREA_2_EDIT_ID: &str = "krea_2_edit";

/// Registered surface tag for the **distilled Turbo image-edit** (`krea_2_turbo_edit`, sc-11640).
/// The CFG-free distilled edit shares [`pipeline::render_edit`] with the Raw edit and passes
/// `distilled = true`, so the route uses Turbo's few-step schedule and reports its own surface in
/// PiD decode-seam errors (sc-11197).
pub const KREA_2_TURBO_EDIT_ID: &str = "krea_2_turbo_edit";
/// Content identity for the CUDA resident/staged and ladder calibration harness.
pub const RESIDENCY_CALIBRATION_FINGERPRINT: &str = "krea-cuda-residency-ladder-v1";
/// Provider contract identity for the Krea Turbo five-rung phase curves — the **measured q4 cell**.
///
/// sc-22735 (epic sc-22723 E1/E4). This string used to be published by `krea_2_turbo` at all three
/// artifact tiers, so a bf16 or q8 turbo capture would have been filed under the same key as the
/// only turbo record that exists. SceneWorks' `config/memory-anchors.json` holds exactly one turbo
/// anchor — `krea_2_turbo:candle:q4` — recorded against this exact string, so it is preserved
/// byte-identical and is now reachable only from the q4 arm of
/// [`krea_turbo_production_calibration_fingerprint`]. bf16 and q8 get their own keys.
pub const TURBO_MEMORY_CALIBRATION_FINGERPRINT: &str = "krea-turbo-cuda-phase-curves-v1";
/// Provider contract identity for the Krea pose-control direct calibration.
pub const CONTROL_MEMORY_CALIBRATION_FINGERPRINT: &str = "sc-16013-krea-control-direct-1024-v1";

/// patch_size(2)·vae_downsample(8) = 16 — patchify requires latent dims divisible by this. Exposed as
/// the pinned-engine stride SceneWorks ties each advertised Krea image bucket to (sc-12612), mirroring
/// `wan::config::SIZE_MULTIPLE_14B`; the control provider imports this same crate-root const so no copy
/// can drift from the check.
pub const SIZE_MULTIPLE: u32 = 16;
/// Resolution bounds (W/H), including the img2img second pass used by Hires.fix. The preset
/// ladder stops at 2048, but the dynamically shaped DiT and tiled Qwen VAE also serve 4K refinement.
const RES_MIN: u32 = 256;
const RES_MAX: u32 = 4096;
/// Max images per request (the image-model standard, shared with the other families).
const MAX_COUNT: u32 = 8;

enum KreaTextPhase {
    Resident,
    Sequential(Box<pipeline::KreaText>),
}

enum KreaHeavyPhase {
    Resident(Box<ResidentKrea>),
    Sequential(Box<pipeline::ResidencyHeavy>),
}

enum KreaEncoded {
    Resident,
    Sequential(pipeline::ResidencyContext),
    Edit(pipeline::EditContext),
    /// Multi-phase Raw contexts (epic 13879, sc-13887), encoded on the `Sequential` path before the text
    /// phase drops: the positive (conditional) context always, plus the unconditional (negative) context
    /// iff any phase uses CFG. The `Resident` path encodes these inside the heavy branch from the warm
    /// text phase, so it stays on the [`KreaEncoded::Resident`] marker instead.
    MultiPhase {
        context: Tensor,
        negative: Option<Tensor>,
    },
}

struct ResidentKrea {
    components: Arc<Components>,
    root: PathBuf,
    device: Device,
    edit_components: Mutex<Option<Arc<pipeline::EditComponents>>>,
    img2img_encoder: Mutex<Option<Arc<QwenVaeEncoder>>>,
}

impl ResidentKrea {
    fn edit_components(&self) -> candle_gen::Result<Arc<pipeline::EditComponents>> {
        candle_gen::cached(&self.edit_components, || {
            Ok(Arc::new(pipeline::load_edit_components(
                &self.root,
                &self.device,
            )?))
        })
    }

    fn img2img_encoder(&self) -> candle_gen::Result<Arc<QwenVaeEncoder>> {
        candle_gen::cached(&self.img2img_encoder, || {
            Ok(Arc::new(crate::vae::load_vae_encoder(
                &self.root,
                &self.device,
            )?))
        })
    }
}

/// A Krea 2 generator whose shared residency value exclusively owns the warm components or deferred
/// phase loaders.
pub struct KreaGenerator {
    descriptor: ModelDescriptor,
    device: Device,
    loaded_quant: Option<Quant>,
    /// Load-time folding request for the companion text encoder. This differs from
    /// `loaded_quant`: an already-packed companion reports the effective tier but must be loaded
    /// directly on the compute device instead of entering the dense CPU-fold path.
    text_load_quant: Option<Quant>,
    #[cfg(any(feature = "cuda", test))]
    memory_contract: Option<gen_core::MemoryProviderContract>,
    residency: candle_gen::Residency<KreaTextPhase, KreaHeavyPhase>,
    /// The snapshot root retained for the request-staged component loaders.
    root: PathBuf,
    /// Exact text-encoder source validated at construction, retained for request-staged reloads.
    text_encoder_source: gen_core::ValidatedEncoderSource,
    /// Imported native DiT source, when `LoadSpec::weights` was a single file. Pinned once at
    /// generator construction and retained across resident, sequential, streamed, and multi-phase
    /// materialization so no later request can silently adopt a replacement at the same path.
    native_dit: Option<gen_core::PinnedWeightsFile>,
    /// Default load-time adapters and the ordered slot namespace of each phase.
    adapters: Vec<AdapterSpec>,
    /// A merge-only diff patch cannot be disabled by a per-phase residual selection.
    has_diff_patch: bool,
    /// Prepared File identities retained for lazy/sequential adapter, PiD, component, and imported
    /// primary reopens. The cache key and every later provider read consume these same tokens.
    file_pin_spec: LoadSpec,
    /// The consumer-facing end of the checkpoint-facts handoff (sc-21484 follow-up). The other end
    /// is a clone held by the residency load closures, which publish into it from
    /// [`pipeline::load_native_dit_at_dtype`] — the one place that holds the
    /// [`loader::Weights`] the shared logical-weight reader compiled a plan for.
    ///
    /// It is **empty until the first materialization** and stays empty forever on a directory
    /// source, which is exactly what `Generator::checkpoint_weight_facts` returning `None` means:
    /// this load produced no compiled plan (or has not read anything yet), never "the source stores
    /// nothing quantized".
    checkpoint_facts: gen_core::CheckpointFactsSink,
    /// Engine options fixed at load ([`load_with_options`]).
    engine: KreaEngineOptions,
}

/// Load-time engine options of a Krea 2 generator ([`load_with_options`]). The default is the
/// historical engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KreaEngineOptions {
    /// SW-6131: `Some(pv)` runs the DiT's single-stream block attention through the opt-in
    /// SageAttention-style INT8 QK kernel (CUDA sm_80+; lossy) with `pv` as its `P·V` mode —
    /// `PvPrecision::ValueDtype` (16-bit `P·V`, the accurate one) or `PvPrecision::Int8`
    /// (comfy-kitchen's INT8 `P·V`) — instead of FlashAttention. Calls the kernel cannot serve keep
    /// FlashAttention / the budgeted path, counted in
    /// `candle_gen::AttentionPathCounts::int8_refusals`. `None`, the default, is off (epic E2).
    ///
    /// SW-6132: the same kernel is also one shared, job-level opt-in for every model
    /// (`candle_gen::set_lossy_attention`, which a product worker sets per job); this engine option
    /// scopes it to the DiT's single-stream blocks and wins over the job switch for those calls.
    pub int8_attention: Option<candle_gen::fused_attention::PvPrecision>,
}

pub(crate) fn krea_component_lifetimes() -> gen_core::ComponentLifetimes {
    gen_core::ComponentLifetimes::from_residency_surface(&route_turbo().structure.residency)
}

#[cfg(test)]
fn krea_generation_memory(
    contract: &gen_core::MemoryProviderContract,
    selection: gen_core::MemorySelection,
) -> Option<gen_core::GenerationMemory> {
    contract.generation_memory(&selection)
}

fn provider_id_static(provider_id: &str) -> gen_core::Result<&'static str> {
    match provider_id {
        KREA_2_TURBO_ID => Ok(KREA_2_TURBO_ID),
        KREA_2_RAW_ID => Ok(KREA_2_RAW_ID),
        KREA_2_EDIT_ID => Ok(KREA_2_EDIT_ID),
        KREA_2_TURBO_EDIT_ID => Ok(KREA_2_TURBO_EDIT_ID),
        KREA_2_TURBO_CONTROL_ID => Ok(KREA_2_TURBO_CONTROL_ID),
        _ => Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: no Krea memory route is registered"
        ))),
    }
}

fn krea_decode_validator(
    provider_id: &'static str,
) -> impl Fn(bool, u32, u32) -> gen_core::Result<()> + 'static {
    move |_use_pid, tile_edge, overlap| {
        if matches!(
            provider_id,
            KREA_2_RAW_ID | KREA_2_EDIT_ID | KREA_2_TURBO_EDIT_ID
        ) {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: bounded decode is not implemented"
            )));
        }
        candle_gen::request_scope::validate_r2_decode_domain_with_overlaps(
            provider_id,
            &gen_core::QWEN_IMAGE_TILING_LAW,
            SUPPORTED_DECODE_TILE_EDGES,
            SUPPORTED_DECODE_OVERLAPS,
            Some(tile_edge),
            Some(overlap),
        )
    }
}

fn validate_krea_conditioning_and_flags(
    provider_id: &str,
    expected_reference_count: u32,
    expected_mode: &gen_core::MemoryMode,
    expected_use_pid: bool,
    expected_has_phases: bool,
    produced_reference: Option<(gen_core::MemoryGeometry, gen_core::ProducedReference)>,
    request: &GenerationRequest,
) -> gen_core::Result<()> {
    if let Some((refiner_geometry, refiner_reference)) = produced_reference {
        let reference_matches = matches!(
            request.conditioning.as_slice(),
            [Conditioning::Reference { image, strength }] if
                (image.width, image.height) == (refiner_reference.width, refiner_reference.height)
                && strength.map(f32::to_bits) == refiner_reference.strength.map(f32::to_bits)
        );
        if !reference_matches
            || (request.width, request.height) != (refiner_geometry.width, refiner_geometry.height)
            || request.source_image.is_some()
            || request.features.low_res_start.is_some()
            || request.count != 1
        {
            return Err(gen_core::Error::Unsupported(
                "Krea Turbo request does not match its admitted produced reference".into(),
            ));
        }
    }
    let reference_count =
        if provider_id == KREA_2_TURBO_CONTROL_ID {
            match request.conditioning.as_slice() {
                [Conditioning::Control {
                    kind: gen_core::ControlKind::Pose,
                    ..
                }] => 1,
                _ => {
                    return Err(gen_core::Error::Unsupported(format!(
                    "{provider_id}: request conditioning does not match the admitted pose-control \
                     memory route (exactly one pose control image)"
                )))
                }
            }
        } else {
            request.conditioning.iter().try_fold(0_u32, |count, item| {
                let additional =
                    match item {
                        Conditioning::Reference { .. } => 1,
                        Conditioning::MultiReference { images } => u32::try_from(images.len())
                            .map_err(|_| {
                                gen_core::Error::Unsupported(
                                    "krea: reference count exceeds the typed memory-route domain"
                                        .to_owned(),
                                )
                            })?,
                        _ => return Err(gen_core::Error::Unsupported(
                            "krea: request conditioning does not match the admitted memory route"
                                .to_owned(),
                        )),
                    };
                count.checked_add(additional).ok_or_else(|| {
                    gen_core::Error::Unsupported(
                        "krea: reference count exceeds the typed memory-route domain".to_owned(),
                    )
                })
            })?
        };
    if reference_count != expected_reference_count
        || request.features.phases.is_some() != expected_has_phases
        || request.use_pid() != expected_use_pid
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: request mode/reference/PiD/phase shape does not match the admitted {} r{expected_reference_count} pid={expected_use_pid} phases={expected_has_phases} memory route",
            expected_mode.as_key(),
        )));
    }
    Ok(())
}

pub(crate) fn prepare_krea_execution(
    provider_id: &'static str,
    device: Device,
    contract: &gen_core::MemoryProviderContract,
    context: &gen_core::MemoryRunContext,
    produced_reference: Option<(gen_core::MemoryGeometry, gen_core::ProducedReference)>,
) -> gen_core::Result<gen_core::MemoryRunHandle<'static>> {
    let expected_reference_count = context.geometry.reference_count;
    let expected_mode = context.mode.clone();
    let expected_use_pid = context.use_pid;
    let expected_has_phases = context.has_phases;
    let plan = candle_gen::request_scope::CandleExecutionPlan::from_contract(
        provider_id,
        device,
        contract,
        context,
    )?
    .with_component_lifetimes(Some(krea_component_lifetimes()))
    .with_transformer_blocks(Krea2Config::turbo().num_layers)?
    .with_request_validator(move |request| {
        validate_krea_conditioning_and_flags(
            provider_id,
            expected_reference_count,
            &expected_mode,
            expected_use_pid,
            expected_has_phases,
            produced_reference,
            request,
        )
    });
    Ok(plan.into_handle())
}

#[cfg(any(feature = "cuda", test))]
struct KreaProducedReferenceObserver<'a> {
    pass: usize,
    geometry: gen_core::MemoryGeometry,
    inner: Option<&'a mut dyn gen_core::PhaseObserver>,
}

#[cfg(any(feature = "cuda", test))]
impl gen_core::PhaseObserver for KreaProducedReferenceObserver<'_> {
    fn on_enter_phase(
        &mut self,
        phase: gen_core::MemoryPhase,
        identity: &gen_core::render::RenderPhaseIdentity,
    ) -> gen_core::Result<()> {
        if identity.pass != self.pass || identity.phase != 0 || identity.geometry != self.geometry {
            return Err(gen_core::Error::Unsupported(
                "Krea Turbo render phase does not match its admitted produced-reference pass"
                    .into(),
            ));
        }
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_enter_phase(phase, identity)?;
        }
        Ok(())
    }

    fn on_enter_video_phase(
        &mut self,
        identity: &gen_core::render::RenderPhaseIdentity,
        latent_frames: u32,
    ) -> gen_core::Result<()> {
        if identity.pass != self.pass || identity.phase != 0 || identity.geometry != self.geometry {
            return Err(gen_core::Error::Unsupported(
                "Krea Turbo render phase does not match its admitted produced-reference pass"
                    .into(),
            ));
        }
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_enter_video_phase(identity, latent_frames)?;
        }
        Ok(())
    }

    fn on_leave_phase(&mut self, phase: gen_core::MemoryPhase) -> gen_core::Result<()> {
        if let Some(inner) = self.inner.as_deref_mut() {
            inner.on_leave_phase(phase)?;
        }
        Ok(())
    }

    fn on_configure_decode(
        &mut self,
        _tile_edge: u32,
        _overlap: u32,
        _geometry: gen_core::MemoryGeometry,
    ) -> gen_core::Result<()> {
        Err(gen_core::Error::Unsupported(format!(
            "{KREA_2_TURBO_ID}: bounded decode is not implemented"
        )))
    }

    fn on_configure_attention(&mut self, _chunk_size: u32) -> gen_core::Result<()> {
        Err(gen_core::Error::Unsupported(format!(
            "{KREA_2_TURBO_ID}: bounded attention is not implemented"
        )))
    }

    fn on_materialize_transformer_window(
        &mut self,
        _first_block: u32,
        _block_count: u32,
    ) -> gen_core::Result<()> {
        Err(gen_core::Error::Unsupported(format!(
            "{KREA_2_TURBO_ID}: bounded transformer residency is not implemented"
        )))
    }
}

/// The shared ladder → this provider's per-request execution controls.
///
/// SC-15805: the cumulative default is **contract-owned and defeasible**, so ask
/// [`gen_core::MemoryProviderContract::engages`] which rungs the selection engages instead of
/// hardcoding the cost order in a `match`. A hardcoded `tile_vae_decode: true` on the rung-3 and
/// rung-4 arms is the same hazard as a `>=` comparison in different syntax — it turns a lever on
/// underneath a provider that has not declared that rung `Implemented`. Krea Turbo's contract
/// declares every rung `Implemented`, so the two agree exactly today; this is a consistency fix,
/// not a behavior change.
/// The rung-4 windows this provider will execute — the same list
/// `krea_turbo_memory_strategy_contract` publishes as `transformer_window_sizes`.
///
/// One entry, deliberately. SC-16154 re-measured the post-SC-16096 sidecar path on CUDA with 12
/// balanced interleaved samples per window (95.6 GiB RTX PRO 6000 Blackwell, device 0):
///
/// | window | median step | full min–max spread | paired mean delta vs 1 (95% CI) |
/// |---:|---:|---:|---:|
/// | 1 | 2.0423 s | 1.6311–2.3491 s | reference |
/// | 2 | 2.0027 s | 1.6234–2.4844 s | +0.0416 s (-0.0984–+0.1817) |
/// | 4 | 1.9914 s | 1.6957–2.4211 s | -0.0091 s (-0.1403–+0.1222) |
/// | 8 | 1.8468 s | 1.7265–2.2018 s | -0.0651 s (-0.2120–+0.0818) |
/// | 15 | 1.9286 s | 1.7662–2.4683 s | +0.0193 s (-0.1461–+0.1847) |
/// | 30 | 2.0813 s | 1.7697–2.6964 s | +0.1911 s (+0.0298–+0.3524) |
///
/// Paired time is flat through window 15 (every interval includes zero) and increasing at window 30
/// (+191 ms, interval excludes zero); the median-time fit is +2.0 ms/block. Even window 8's apparent
/// -9.6% median is unresolved by its paired interval. Peak is linear at
/// `107.9·window + 153.4 MiB`, so no wider window buys a demonstrated speedup while every one spends
/// more VRAM. Rung 4 is selected only for a caller already short of VRAM; publish only the
/// minimum-peak window. See
/// [`crate::transformer::DEFAULT_TRANSFORMER_WINDOW`].
///
/// NOT cfg-gated, unlike the contract that publishes it: `generate` re-validates the window on every
/// build, and the streamed trunk itself is not cuda-only (it runs on CPU in the parity tests).
const SUPPORTED_TRANSFORMER_WINDOWS: &[u32] = &[1];
const SUPPORTED_DECODE_TILE_EDGES: &[u32] = &[512];
const SUPPORTED_DECODE_OVERLAPS: &[u32] = &[128];
const SUPPORTED_ATTENTION_CHUNK_SIZES: &[u32] = &[pipeline::CONSTRAINED_ATTN_SCORES_BUDGET as u32];

fn validate_memory_parameters(
    id: &str,
    memory: gen_core::GenerationMemory,
) -> gen_core::Result<()> {
    for (name, value, engaged, allowed) in [
        (
            "decode_tile_edge",
            memory.decode_tile_edge,
            memory.tile_vae_decode,
            SUPPORTED_DECODE_TILE_EDGES,
        ),
        (
            "decode_overlap",
            memory.decode_overlap,
            memory.tile_vae_decode,
            SUPPORTED_DECODE_OVERLAPS,
        ),
        (
            "attention_chunk_size",
            memory.attention_chunk_size,
            memory.chunk_attention,
            SUPPORTED_ATTENTION_CHUNK_SIZES,
        ),
    ] {
        if value.is_some() && !engaged {
            return Err(gen_core::Error::Unsupported(format!(
                "{id}: {name} is present but its owning memory-strategy rung is not engaged"
            )));
        }
        if let Some(value) = value {
            if !allowed.contains(&value) {
                return Err(gen_core::Error::Unsupported(format!(
                    "{id}: {name}={value} is outside the published candidates {allowed:?}"
                )));
            }
        }
    }
    Ok(())
}

fn validate_krea_memory_route(
    provider_id: &str,
    context: &gen_core::MemoryRunContext,
) -> gen_core::Result<()> {
    let references = context.geometry.reference_count;
    let plain_overlay = context.overlay.is_none();
    let supported = match provider_id {
        KREA_2_TURBO_ID => {
            context.mode == gen_core::MemoryMode::TextToImage
                && references == 0
                && !context.use_pid
                && !context.has_phases
                && plain_overlay
        }
        KREA_2_RAW_ID => {
            plain_overlay
                && ((!context.has_phases
                    && matches!(
                        (&context.mode, references),
                        (gen_core::MemoryMode::TextToImage, 0)
                            | (gen_core::MemoryMode::ImageToImage, 1)
                    ))
                    || (context.has_phases
                        && context.mode == gen_core::MemoryMode::TextToImage
                        && references == 0
                        && !context.use_pid))
        }
        KREA_2_EDIT_ID | KREA_2_TURBO_EDIT_ID => {
            context.mode == gen_core::MemoryMode::Edit
                && matches!(references, 1 | 2)
                && !context.has_phases
                && plain_overlay
        }
        "krea_2_turbo_control" => {
            context.mode == gen_core::MemoryMode::ImageToImage
                && references == 1
                && !context.use_pid
                && !context.has_phases
                && context.overlay.as_deref() == Some("pose-control")
        }
        _ => false,
    };
    if supported {
        Ok(())
    } else {
        Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: memory route does not support mode={} references={references} pid={} phases={} overlay={:?}",
            context.mode.as_key(),
            context.use_pid,
            context.has_phases,
            context.overlay,
        )))
    }
}

impl Generator for KreaGenerator {
    fn generate_with_execution_report(
        &self,
        req: &candle_gen::gen_core::GenerationRequest,
        on_progress: &mut dyn FnMut(candle_gen::gen_core::Progress),
    ) -> candle_gen::gen_core::Result<candle_gen::gen_core::generator::CompletedGeneration> {
        candle_gen::execution::capture_with(self, req, on_progress, || self.observe_loaded())
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn retained_component_state(
        &self,
    ) -> gen_core::Result<Option<gen_core::generator::GeneratorComponentResidency>> {
        use gen_core::generator::GeneratorComponentResidency;
        if !self.is_imported_turbo() {
            return Ok(None);
        }
        let state = self
            .residency
            .with_resident_parts(|text, heavy| match (text, heavy) {
                (KreaTextPhase::Resident, KreaHeavyPhase::Resident(resident)) => {
                    GeneratorComponentResidency {
                        base_components: true,
                        reference_encoder: candle_gen::lock_recover(&resident.img2img_encoder)
                            .is_some(),
                    }
                }
                _ => GeneratorComponentResidency::default(),
            })?;
        Ok(Some(state.unwrap_or_default()))
    }

    /// The three correlated facts about the checkpoint this generator loaded (sc-21484 follow-up).
    ///
    /// Krea's single-file native import route publishes here from the shared logical-weight reader;
    /// the directory and packed-tier routes have no compiled plan and leave this `None`. Because
    /// Krea residency is lazy, this is also `None` between construction and the first
    /// materialization — there is no measured receipt to report before anything has been read.
    fn checkpoint_weight_facts(&self) -> Option<gen_core::CheckpointWeightFacts> {
        self.checkpoint_facts.facts()
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        #[cfg(any(feature = "cuda", test))]
        {
            self.memory_contract.as_ref()
        }
        #[cfg(not(any(feature = "cuda", test)))]
        {
            None
        }
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        let Some(contract) = self.memory_strategy_contract() else {
            return gen_core::MemorySafetyDecision::Accept;
        };
        krea_memory_strategy_safety_check(contract, self.loaded_quant, context)
    }

    fn prepare_memory_execution(
        &self,
        request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        #[cfg(any(feature = "cuda", test))]
        {
            let Some(contract) = self.memory_strategy_contract() else {
                return Ok(None);
            };
            if self.descriptor.id == KREA_2_TURBO_ID {
                if let Some(plan) = plan.filter(|plan| plan.produced_reference().is_some()) {
                    let (contract, geometry, reference) =
                        self.validate_imported_turbo_refine_context(request, plan, context)?;
                    return prepare_krea_execution(
                        self.descriptor.id,
                        self.device.clone(),
                        contract,
                        context,
                        Some((geometry, reference)),
                    )
                    .map(Some);
                }
            }
            if let gen_core::MemorySafetyDecision::Reject { reason } =
                self.memory_strategy_safety_check(context)
            {
                return Err(gen_core::Error::Unsupported(reason));
            }
            prepare_krea_execution(
                self.descriptor.id,
                self.device.clone(),
                contract,
                context,
                None,
            )
            .map(Some)
        }
        #[cfg(not(any(feature = "cuda", test)))]
        {
            let _ = (request, context, plan);
            Ok(None)
        }
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        validate_krea_request(&self.descriptor, req)
    }

    fn request_nag_workspace_bytes(
        &self,
        req: &GenerationRequest,
    ) -> gen_core::Result<Option<u64>> {
        krea_request_nag_workspace_bytes(&self.descriptor, req)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.generate_with_report(req, on_progress).map(|report| {
            report
                .output
                .expect("Krea image generation always produces GenerationOutput")
        })
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        self.validate(req)?;
        let plan = if req.features.phases.is_some() {
            Some(pipeline::compile_multiphase_plan(
                &self.descriptor,
                &self.file_pin_spec,
                req,
            )?)
        } else if self.descriptor.id == KREA_2_TURBO_ID {
            Some(pipeline::compile_turbo_plan(&self.descriptor, req, None)?)
        } else if self.descriptor.id == KREA_2_RAW_ID && raw_single_phase_plan_required(req) {
            Some(pipeline::compile_raw_single_phase_plan(
                &self.descriptor,
                req,
                None,
            )?)
        } else {
            None
        };
        self.render(req, plan.as_ref(), None, None, on_progress)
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
        let has_admission = execution.is_some() || observer.is_some();
        self.generate_planned_checked(req, plan, execution, observer, has_admission, on_progress)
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
            || self.observe_loaded(),
        )
    }
}

/// The sampler state and its clean estimate are f32 whatever dtype the DiT computes in.
fn low_res_start_report(
    plan: &gen_core::RenderPlan,
) -> gen_core::Result<Option<gen_core::LowResStartExecutionReport>> {
    plan.low_res_start_execution_report("f32", 4, "base_dit")
}

/// What an active NAG request adds above the route's NAG-off peak. The edit routes ground both
/// captions on every reference's vision pads, so they price those captions and the packed references
/// through [`gen_core_family::krea_edit`] with the edit encode's own vision-token law; the other
/// routes read the shared default, which already bounds their text captions at the canvas.
fn krea_request_nag_workspace_bytes(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<Option<u64>> {
    if !is_edit_route(descriptor.id) {
        return gen_core::nag_request_workspace_bytes(
            &descriptor.capabilities,
            req,
            gen_core::NagRequestShape::of(req),
        );
    }
    gen_core_family::krea_edit::edit_request_nag_workspace_bytes(
        &descriptor.capabilities,
        req,
        |image| {
            vision::reference_vision_tokens(image.width as usize, image.height as usize)
                .map(|tokens| tokens as u64)
                .map_err(|error| gen_core::Error::Msg(format!("{}: {error}", descriptor.id)))
        },
    )
}

fn validate_krea_request(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<()> {
    let id = descriptor.id;
    if req.prompt.trim().is_empty() {
        return Err(gen_core::Error::Msg(format!(
            "{id}: prompt must not be empty"
        )));
    }
    // Multi-phase is Raw-only: refuse it on the other variants by naming the variant that supports
    // it, before the shared capability floor's generic "not supported by this model" refusal.
    if id != KREA_2_RAW_ID {
        validate_phases(id, req)?;
    }
    descriptor.capabilities.validate_request(id, req)?;
    if let Some(low_res) = &req.features.low_res_start {
        // The reference latent start is encoded at the output geometry only.
        if !req.conditioning.is_empty() || req.source_image.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{id}: low_res_start is text-to-image only"
            )));
        }
        let steps = req.steps.unwrap_or(TURBO_STEPS as u32) as usize;
        // Any switch step the shared resolver admits (1 <= k < steps) runs: a late switch can leave
        // a faint outline of the low-resolution layout, which is the user's call to try.
        low_res.resolve_for_descriptor(descriptor, req, steps, SIZE_MULTIPLE)?;
    }
    if !request_uses_cfg(id, req)
        && req
            .negative_prompt
            .as_ref()
            .is_some_and(|text| !text.trim().is_empty())
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{id}: a negative prompt requires nonzero CFG"
        )));
    }
    if req.steps == Some(0) {
        return Err(gen_core::Error::Msg(format!("{id}: steps must be >= 1")));
    }
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(gen_core::Error::Msg(format!(
            "{id}: width/height must be multiples of {SIZE_MULTIPLE} (got {}x{})",
            req.width, req.height
        )));
    }
    // The Edit variant needs 1..=2 source references (image 1, then image 2). The capability floor
    // above accepts a single `Reference` on Turbo/Raw (img2img latent-init) but rejects a
    // MultiReference there; only `krea_2_edit` advertises both, so resolve + count-check here.
    if matches!(id, KREA_2_EDIT_ID | KREA_2_TURBO_EDIT_ID) {
        resolve_edit_references(req)?;
    }
    // Multi-phase denoise (epic 13879, sc-13887): Raw-only, from pure noise, ≥1-step phases. The
    // per-phase adapter-index bounds are checked at generate (they need the loaded adapter count).
    validate_phases(id, req)?;
    Ok(())
}

impl KreaGenerator {
    fn generate_planned_checked(
        &self,
        req: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        has_admission: bool,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        self.validate(req)?;
        plan.check_request(&self.descriptor, req)?;
        match (
            self.descriptor.id,
            req.features.phases.is_some(),
            plan.adapter_phases().is_empty(),
        ) {
            (KREA_2_TURBO_ID, false, true) | (KREA_2_RAW_ID, true, false) => {
                plan.check_load_spec(&self.file_pin_spec)?;
            }
            (KREA_2_RAW_ID, false, true) if raw_single_phase_plan_required(req) => {
                plan.check_load_spec(&self.file_pin_spec)?;
            }
            _ => {
                return Err(gen_core::Error::Unsupported(
                    "Candle Krea planned execution supports ordinary Turbo and ordinary or multi-phase Raw"
                        .into(),
                ));
            }
        }
        #[cfg(any(feature = "cuda", test))]
        if self.is_imported_turbo() && plan.produced_reference().is_some() && !has_admission {
            return Err(gen_core::Error::Unsupported(
                "imported Krea Turbo refinement requires an admitted planned request scope".into(),
            ));
        }
        #[cfg(not(any(feature = "cuda", test)))]
        let _ = has_admission;
        self.render(req, Some(plan), execution, observer, on_progress)
    }

    fn is_imported_turbo(&self) -> bool {
        self.descriptor.id == KREA_2_TURBO_ID
            && (self.native_dit.is_some() || is_convrot_import(&self.file_pin_spec))
    }

    #[cfg(any(feature = "cuda", test))]
    fn validate_imported_turbo_refine_context<'a>(
        &'a self,
        request: &GenerationRequest,
        plan: &gen_core::RenderPlan,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::Result<(
        &'a gen_core::MemoryProviderContract,
        gen_core::MemoryGeometry,
        gen_core::ProducedReference,
    )> {
        self.validate(request)?;
        plan.check_request(&self.descriptor, request)?;
        plan.check_load_spec(&self.file_pin_spec)?;
        let reference = plan.produced_reference().ok_or_else(|| {
            gen_core::Error::Unsupported("Krea Turbo refinement needs a produced reference".into())
        })?;
        let (width, height) = plan.output_size();
        let geometry = gen_core::MemoryGeometry {
            width,
            height,
            batch: 1,
            frames: 1,
            reference_count: 1,
        };
        let contract = self.memory_strategy_contract().ok_or_else(|| {
            gen_core::Error::Unsupported(
                "Krea Turbo refinement has no admitted memory contract".into(),
            )
        })?;
        let route_gate = || {
            if !self.is_imported_turbo()
                || plan.pass_index() != 1
                || reference.from_pass != 0
                || plan.image_count() != 1
                || request.frames.unwrap_or(1) != 1
                || (reference.width, reference.height) != (width, height)
                || context.selection.strategy != gen_core::MemoryStrategy::Resident
                || context.selection.parameters != gen_core::MemoryStrategyParameters::default()
                || context.optimization_authority != gen_core::MemoryOptimizationAuthority::Resident
                || context.load_shape != contract.load_shape
                || context.mode != gen_core::MemoryMode::ImageToImage
                || context.geometry != geometry
                || context.use_pid
                || request.use_pid()
                || context.has_phases
                || request.features.phases.is_some()
                || context.low_res_start.is_some()
                || context.overlay.is_some()
            {
                return Err(gen_core::Error::Unsupported(
                    "Krea Turbo refinement requires the exact resident imported Hires pass".into(),
                ));
            }
            Ok(())
        };
        if let gen_core::MemorySafetyDecision::Reject { reason } =
            gen_core::standard_memory_strategy_safety_check(
                contract,
                context,
                Some(gen_core::MemoryNumericTier {
                    precision: gen_core::Precision::Bf16,
                    quant: self.loaded_quant,
                    component_precision_floors: &[],
                }),
                Some(&route_gate),
            )
        {
            return Err(gen_core::Error::Unsupported(reason));
        }
        Ok((contract, geometry, reference))
    }

    fn observe_loaded(&self) {
        candle_gen::execution::unobserved_adapters(
            self.adapters.len(),
            "candle-gen-krea/src/lib.rs",
        );
        candle_gen::execution::policy(
            "loaded/loaded_quant",
            format!("{:?}", self.loaded_quant).into(),
        );
    }

    fn render(
        &self,
        req: &GenerationRequest,
        plan: Option<&gen_core::RenderPlan>,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        candle_gen::execution::policy(
            "krea/engine/int8_attention",
            format!("{:?}", self.engine.int8_attention).into(),
        );
        transformer::with_dit_int8_attention(self.engine.int8_attention, || {
            self.render_inner(req, plan, execution, observer, on_progress)
        })
    }

    fn render_inner(
        &self,
        req: &GenerationRequest,
        plan: Option<&gen_core::RenderPlan>,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::GenerationReport> {
        let merged_req;
        let req = match execution {
            Some(exec) if exec.effective_memory_for(req) != req.memory => {
                merged_req = {
                    let mut cloned = req.clone();
                    cloned.memory = exec.effective_memory_for(req);
                    cloned
                };
                &merged_req
            }
            _ => req,
        };
        if let Some(memory) = req.memory {
            validate_memory_parameters(self.descriptor.id, memory)?;
        }
        if req
            .memory
            .is_some_and(|memory| memory.stream_transformer_blocks)
            && !self.adapters.is_empty()
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: streamed transformer residency does not support load-time LoRA/LoKr or \
                 diff-patch adapters",
                self.descriptor.id
            )));
        }
        // Loud-reject a multi-phase request on a diff-patch model (sc-13887): its baked `.diff` delta
        // can't be toggled off per phase, so it would silently corrupt "base-only" phases.
        ensure_multiphase_allowed_for(self.descriptor.id, self.has_diff_patch, req)?;
        let resolved_nag = self.descriptor.capabilities.resolve_nag(req)?;
        let resolved_pag = self
            .descriptor
            .capabilities
            .resolve_pag(self.descriptor.id, req)?;
        candle_gen::execution::policy("krea/pipeline/pag", format!("{resolved_pag:?}").into());
        if let Some(spec) = &req.features.edit_region {
            candle_gen::execution::policy("krea/pipeline/edit_region", format!("{spec:?}").into());
        }
        let mut edit_regions = Vec::new();

        let raw = self.descriptor.id == KREA_2_RAW_ID;
        let turbo_edit = self.descriptor.id == KREA_2_TURBO_EDIT_ID;
        let edit = self.descriptor.id == KREA_2_EDIT_ID || turbo_edit;
        let edit_references: Vec<Image> = if edit {
            resolve_edit_references(req)?.into_iter().cloned().collect()
        } else {
            Vec::new()
        };
        let reference = img2img_reference(req);
        let mut default_observer = match (observer.is_none(), execution) {
            (true, Some(exec)) => Some(
                exec.observer()
                    .with_decode_validator(krea_decode_validator(self.descriptor.id)),
            ),
            _ => None,
        };
        let base_observer: Option<&mut dyn gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn gen_core::PhaseObserver),
        };
        #[cfg(any(feature = "cuda", test))]
        let mut produced_observer = plan.and_then(|plan| {
            plan.produced_reference()
                .map(|_| KreaProducedReferenceObserver {
                    pass: plan.pass_index(),
                    geometry: gen_core::MemoryGeometry {
                        width: plan.output_size().0,
                        height: plan.output_size().1,
                        batch: req.count,
                        frames: req.frames.unwrap_or(1),
                        reference_count: req.memory_reference_count(),
                    },
                    inner: None,
                })
        });
        #[cfg(any(feature = "cuda", test))]
        let active_observer: Option<&mut dyn gen_core::PhaseObserver> =
            match produced_observer.as_mut() {
                Some(refiner_obs) => {
                    refiner_obs.inner = base_observer;
                    Some(refiner_obs as &mut dyn gen_core::PhaseObserver)
                }
                None => base_observer,
            };
        #[cfg(not(any(feature = "cuda", test)))]
        let active_observer = base_observer;
        let run = plan.map(|plan| {
            gen_core::RenderRun::with_phase_observer(plan, &req.cancel, active_observer)
        });
        let turbo = run
            .as_ref()
            .filter(|_| self.descriptor.id == KREA_2_TURBO_ID);
        let raw_single = run.as_ref().filter(|r| {
            self.descriptor.id == KREA_2_RAW_ID && r.plan().adapter_phases().is_empty()
        });
        let multiphase = run
            .as_ref()
            .filter(|run| !run.plan().adapter_phases().is_empty());

        let has_higher_rung_controls = req.memory.as_ref().is_some_and(|memory| {
            gen_core::GenerationMemory {
                stage_residency: false,
                ..*memory
            } != gen_core::GenerationMemory::default()
        });
        if has_higher_rung_controls {
            let memory = req
                .memory
                .as_ref()
                .expect("higher-rung controls require a GenerationMemory block");
            // A request that is already cancelled must stop before capability checks or any
            // request-scoped component transition. This preserves the cancellation contract for
            // every descriptor, including variants that do not support the selected memory rung.
            candle_gen::check_cancel(&req.cancel)?;
            if self.native_dit.is_some() {
                validate_native_file_transformer_request(
                    self.descriptor.id,
                    &self.file_pin_spec,
                    *memory,
                )?;
            }
            if !matches!(self.descriptor.id, KREA_2_TURBO_ID | KREA_2_RAW_ID)
                || !self.descriptor.capabilities.supports_sequential_offload
                || reference.is_some()
                || req.features.phases.is_some()
                || req.use_pid()
            {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: per-generation memory adaptation is supported only for native-VAE, \
                     ordinary Turbo/Raw single-phase text-to-image requests",
                    self.descriptor.id
                )));
            }
            // SC-15792: re-validate the rung-4 window here, not only in `PhaseObserver`.
            // `materialize_transformer_window` guards the calibration lifecycle, but this arm is
            // reachable with a hand-built `GenerationMemory` without a prepared observer — and since
            // the window is now genuinely honoured, an out-of-domain value would execute a schedule
            // the provider never declared. gen-core's rule for these fields is that an unsupported
            // value is "a typed rejection rather than a silently different execution than the
            // selector chose"; before the window was plumbed the same request silently ran 1.
            if let Some(window) = memory.transformer_window_size {
                if !SUPPORTED_TRANSFORMER_WINDOWS.contains(&window) {
                    return Err(gen_core::Error::Unsupported(format!(
                        "{}: transformer residency window is fixed at {:?}, got {window}",
                        self.descriptor.id, SUPPORTED_TRANSFORMER_WINDOWS
                    )));
                }
            }
            let run = turbo.or(raw_single).ok_or_else(|| {
                gen_core::Error::Unsupported(format!(
                    "{}: optimized single-phase generation requires its compiled render plan",
                    self.descriptor.id
                ))
            })?;
            // Keep Krea's established text → DiT → VAE phase bodies disjoint. The shared owner
            // contributes the request-scoped warm-cache transition; this pipeline retains the
            // three-stage execution needed by every cumulative memory rung.
            let images = self.residency.run_exclusive_staged(&req.cancel, || {
                self.file_pin_spec.read_files_unchanged(
                    self.file_pin_spec.file_source_paths(),
                    || {
                        pipeline::render_three_stage_with_native_route(
                            self.descriptor.id,
                            raw,
                            &self.root,
                            &self.text_encoder_source,
                            self.native_dit.as_ref(),
                            &self.device,
                            &self.adapters,
                            pipeline::NativeFileQuantization {
                                transformer: self.loaded_quant,
                                text_encoder: self.text_load_quant,
                            },
                            req,
                            run,
                            on_progress,
                            &self.checkpoint_facts,
                        )
                    },
                )
            })?;
            let pag_report = resolved_pag
                .as_ref()
                .map(|pag| pag.execution_report(run.plan().executed_steps() as u32));
            let mut report =
                gen_core::GenerationReport::from_output(GenerationOutput::Images(images));
            report.nag = resolved_nag
                .filter(|_| run.plan().executed_steps() > 0)
                .map(|nag| nag.execution_report(run.plan().executed_steps() as u32));
            report.pag = pag_report;
            report.low_res_start = low_res_start_report(run.plan())?;
            return Ok(report);
        }

        let encode_multiphase = |run: &gen_core::RenderRun<'_, '_>, text: &pipeline::KreaText| {
            candle_gen::synchronize_result(
                &self.device,
                pipeline::encode_multiphase_contexts(
                    text,
                    req,
                    run.plan().adapter_phases_need_negative(),
                ),
            )
        };

        let stage_residency = req
            .memory
            .as_ref()
            .is_some_and(|memory| memory.stage_residency);
        let synchronize = |result| candle_gen::synchronize_result(&self.device, result);
        // Resident text phases are markers; their warm pipeline encodes in the render closure.
        // Suppress the shared marker's no-work event, then forward the actual encode boundary.
        let deferred_encoding =
            std::cell::Cell::new(!stage_residency && !self.residency.is_sequential());
        let mut progress = |event| {
            if !matches!(
                event,
                Progress::Loading(gen_core::LoadPhase::EncodingPrompt)
                    | Progress::PromptEncodingComplete
            ) || !deferred_encoding.get()
            {
                on_progress(event);
            }
        };
        let driver = self.residency.stage_driver(
            execution,
            krea_component_lifetimes(),
            stage_residency,
            false,
        )?;
        let images = driver.run_two_phase_with_prepare(
            &req.cancel,
            req.use_pid(),
            &mut progress,
            |_| {
                if let Some(run) = turbo.or(raw_single) {
                    run.begin_conditioning()?;
                }
                Ok(())
            },
            |text, ()| match text {
                // Multi-phase: the `Resident` path encodes in the heavy branch from the warm text phase
                // (stays on the `Resident` marker); the `Sequential` path must encode here, before the
                // text phase drops.
                KreaTextPhase::Resident if multiphase.is_some() => Ok(KreaEncoded::Resident),
                KreaTextPhase::Sequential(text) if multiphase.is_some() => {
                    let run = multiphase.expect("phase run exists in this arm");
                    let (context, negative) = run.encode(|| encode_multiphase(run, text))?;
                    Ok(KreaEncoded::MultiPhase { context, negative })
                }
                KreaTextPhase::Resident => Ok(KreaEncoded::Resident),
                KreaTextPhase::Sequential(text) if edit => {
                    Ok(KreaEncoded::Edit(pipeline::encode_edit_context(
                        text,
                        req,
                        &edit_references,
                        turbo_edit,
                        &self.device,
                    )?))
                }
                KreaTextPhase::Sequential(text) => Ok(KreaEncoded::Sequential(
                    pipeline::encode_residency(text, raw, req)?,
                )),
            },
            // Fence text work before the staged loader frees it. The Turbo scope stays open
            // through the heavy/VAE handoff and closes once the DiT context and reference are ready.
            |_| {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
                )
            },
            |heavy, encoded, on_progress| match (heavy, encoded) {
                // Both physical residencies evaluate the exact DiT already selected by the
                // loader. Only the borrowed request phase selection changes across evaluations.
                (
                    KreaHeavyPhase::Sequential(heavy),
                    KreaEncoded::MultiPhase { context, negative },
                ) => {
                    let run = multiphase.expect("phase encoding requires a run");
                    self.file_pin_spec.read_files_unchanged(
                        self.file_pin_spec.file_source_paths(),
                        || {
                            synchronize(pipeline::render_multiphase(
                                heavy.heavy(),
                                run,
                                &context,
                                negative.as_ref(),
                                req,
                                on_progress,
                            ))
                        },
                    )
                }
                (KreaHeavyPhase::Resident(resident), KreaEncoded::Resident)
                    if multiphase.is_some() =>
                {
                    let run = multiphase.expect("phase run exists in this arm");
                    deferred_encoding.set(false);
                    let comps = &resident.components;
                    let (context, negative) = run.encode(|| {
                        gen_core::with_prompt_encoding(on_progress, || {
                            encode_multiphase(run, comps.text())
                        })
                    })?;
                    self.file_pin_spec.read_files_unchanged(
                        self.file_pin_spec.file_source_paths(),
                        || {
                            synchronize(pipeline::render_multiphase(
                                &comps.heavy,
                                run,
                                &context,
                                negative.as_ref(),
                                req,
                                on_progress,
                            ))
                        },
                    )
                }
                (KreaHeavyPhase::Sequential(heavy), KreaEncoded::Edit(context)) => {
                    synchronize(pipeline::render_edit_residency(
                        heavy,
                        context,
                        req,
                        &edit_references,
                        &self.device,
                        &mut edit_regions,
                        on_progress,
                    ))
                }
                (KreaHeavyPhase::Sequential(heavy), KreaEncoded::Sequential(context)) => {
                    synchronize(pipeline::render_residency(
                        heavy,
                        context,
                        req,
                        reference,
                        &self.device,
                        turbo.or(raw_single),
                        on_progress,
                    ))
                }
                (KreaHeavyPhase::Resident(resident), KreaEncoded::Resident) => {
                    deferred_encoding.set(false);
                    let comps = &resident.components;
                    let result = if edit {
                        let edit = resident.edit_components()?;
                        pipeline::render_edit(
                            comps,
                            &edit,
                            req,
                            &edit_references,
                            turbo_edit,
                            &self.device,
                            &mut edit_regions,
                            on_progress,
                        )
                    } else if raw {
                        if let Some((reference, strength)) = reference {
                            let vae_encoder = resident.img2img_encoder()?;
                            pipeline::render_base_img2img_with_run(
                                comps,
                                &vae_encoder,
                                req,
                                reference,
                                strength,
                                &self.device,
                                raw_single,
                                on_progress,
                            )
                        } else {
                            pipeline::render_base_with_run(
                                comps,
                                req,
                                &self.device,
                                raw_single,
                                on_progress,
                            )
                        }
                    } else {
                        let encoder = reference.map(|_| resident.img2img_encoder()).transpose()?;
                        let source = reference.zip(encoder.as_deref()).map(
                            |((image, strength), encoder)| pipeline::TurboReference {
                                encoder,
                                image,
                                strength,
                            },
                        );
                        pipeline::render_turbo(comps, source, req, &self.device, turbo, on_progress)
                    };
                    synchronize(result)
                }
                _ => unreachable!("residency phase variants are constructed in matching pairs"),
            },
        )?;
        let executed_steps = if resolved_pag.is_some() || resolved_nag.is_some() {
            if let Some(plan) = plan {
                plan.executed_steps() as u32
            } else {
                let strength = if edit {
                    None
                } else {
                    reference.map(|(_, strength)| strength)
                };
                pipeline::executed_steps_for_request(raw || (edit && !turbo_edit), strength, req)?
            }
        } else {
            0
        };
        let pag_report = resolved_pag.as_ref().map(|pag| match plan {
            Some(plan) if !plan.adapter_phases().is_empty() => pag.execution_report_for_prefix(
                executed_steps,
                plan.sigmas().len().saturating_sub(1) as u32,
            ),
            _ => pag.execution_report(executed_steps),
        });
        let mut report = gen_core::GenerationReport::from_output(GenerationOutput::Images(images));
        report.nag = resolved_nag
            .filter(|_| executed_steps > 0)
            .map(|nag| nag.execution_report(executed_steps));
        report.pag = pag_report;
        report.edit_regions = edit_regions;
        if let Some(plan) = plan {
            report.low_res_start = low_res_start_report(plan)?;
        }
        Ok(report)
    }
}

/// Curated Perturbed-Attention Guidance capability for 8-step CFG-free Krea 2 Turbo / Turbo Edit
/// (`num_blocks = 28`, mid-stack single-stream block `[14]`, gentle `[0.0, 0.75)` window, SW-7176).
pub fn turbo_pag_capability() -> gen_core::PagCapability {
    gen_core::PagCapability {
        num_blocks: 28,
        block_domain: std::borrow::Cow::Borrowed("single_stream_blocks"),
        default_layers: vec![14],
        default_start: 0.0,
        default_stop: 0.75,
        recommended_scale: 1.2,
        max_scale: gen_core::DEFAULT_PAG_MAX_SCALE,
    }
}

/// Curated Perturbed-Attention Guidance capability for undistilled Krea 2 Raw / Raw Edit
/// (`num_blocks = 28`, mid-stack single-stream block `[14]`, full `[0.0, 1.0]` window, SW-7176).
pub fn raw_pag_capability() -> gen_core::PagCapability {
    gen_core::PagCapability {
        num_blocks: 28,
        block_domain: std::borrow::Cow::Borrowed("single_stream_blocks"),
        default_layers: vec![14],
        default_start: 0.0,
        default_stop: 1.0,
        recommended_scale: 1.5,
        max_scale: gen_core::DEFAULT_PAG_MAX_SCALE,
    }
}

/// Primary typed route declaration for Candle Krea 2 Turbo (`SW-6979`, `REG-1`).
pub(crate) fn route_turbo() -> gen_core::RouteRecord {
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut bindings = gen_core::RouteBindings::generator(descriptor, load)
        .with_render_plan(compile_turbo_render_plan)
        .with_snapshot_architecture(krea_request_scoped_snapshot_architecture)
        .with_memory_load_validation(krea_turbo_validate_load)
        .with_memory_runtime_facts(krea_turbo_runtime_facts);
    #[cfg(feature = "cuda")]
    {
        bindings = bindings
            .with_memory_registration(TURBO_MEMORY_REGISTRATION)
            .with_memory_execution_registration(TURBO_MEMORY_EXECUTION);
    }

    gen_core::RouteRecord {
        route_id: KREA_2_TURBO_ID,
        family: "krea_2",
        backend: "candle",
        modality: Modality::Image,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new("qwen3_vl_4b", None)],
                encoder_contract: Some(ENCODER_CONTRACT),
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                // Turbo img2img reference-guided latent-init (sc-10134, epic 8588): a single
                // `Conditioning::Reference { image, strength }` seeds the denoise from the
                // VAE-encoded reference (`pipeline::render_img2img`).
                kinds: vec![ConditioningKind::Reference],
                control_kinds: None,
                pass0_requirement: gen_core::Pass0ConditioningRequirement::NoiseStartSupported,
                supports_negative_prompt: true,
                modules: vec![],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: candle_gen::curated_sampler_names(),
                schedulers: candle_gen::curated_scheduler_names(),
                guidance_methods: vec![],
                supports_guidance: true,
                supports_true_cfg: false,
                supports_cfg_interval: false,
                requires_sigma_shift: false,
                supports_h3_image_sampler: false,
            },
            denoiser: gen_core::ModelBinding::family_model(
                gen_core::FamilyModelSpec::new("krea2_dit")
                    .with_low_res_start()
                    .with_pag(turbo_pag_capability())
                    .with_nag(
                        gen_core::NagCapability::new(0.0, 0.0)
                            .with_workspace(gen_core_family::KREA_NAG_WORKSPACE),
                    ),
            ),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("qwen_vae"),
                output_latent_space: Some(&candle_gen::gen_core::QWEN_KREA_Z16_LATENT_SPACE),
                tiling_law: Some(&candle_gen::gen_core::QWEN_IMAGE_TILING_LAW),
                pixel_stride: Some(SIZE_MULTIPLE),
                token_width: Some(64),
                supports_diffusion_decoder: false,
                ..Default::default()
            },
            upsamplers: gen_core::UpsamplerSurface::default(),
            adapters: gen_core::AdapterSurface::lora_and_lokr(
                gen_core::AdapterInstallPolicy::FusedMerge,
            )
            .with_routing(gen_core::CanonicalAdapterRouting::new(
                "krea-candle",
                "transformer",
                gen_core::adapter_routing::families::krea_alias_table(),
                true,
            )),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["qwen3_vl_4b"],
                        true,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["krea2_dit"],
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
                supported_quants: &[Quant::Q4, Quant::Q8, Quant::Nvfp4],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::krea_weight_plan()),
                ..Default::default()
            },
            output: gen_core::OutputSurface {
                preview: gen_core::PreviewSupport::LatentProjection,
                supports_hdr: false,
                supports_alpha_output: false,
            },
            memory_contract: Some(krea_turbo_memory_contract_spec()),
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
            steps: Some(TURBO_STEPS as u32),
            guidance: Some(0.0),
            sampler: Some("euler"),
            schedule: None,
            shift: Some(TURBO_MU as f32),
            strength: None,
            dimensions: Some((1024, 1024)),
            ..Default::default()
        },
        bindings,
    }
}

/// Primary typed route declaration for Candle Krea 2 Raw (`SW-6979`, `REG-1`).
pub(crate) fn route_raw() -> gen_core::RouteRecord {
    let mut route = route_turbo();
    route.route_id = KREA_2_RAW_ID;
    route.structure.denoiser = gen_core::ModelBinding::family_model(
        gen_core::FamilyModelSpec::new("krea2_dit")
            .with_multiphase_denoise()
            .with_pag(raw_pag_capability())
            .with_nag(
                gen_core::NagCapability::new(pipeline::RAW_GUIDANCE, 0.0)
                    .with_workspace(gen_core_family::KREA_NAG_WORKSPACE),
            ),
    );
    route.structure.memory_contract = Some(krea_raw_memory_contract_spec());
    route.defaults.steps = Some(pipeline::RAW_STEPS as u32);
    route.defaults.guidance = Some(pipeline::RAW_GUIDANCE);
    route.defaults.shift = None;
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut bindings = gen_core::RouteBindings::generator(raw_descriptor, load_raw)
        .with_multiphase_render_plan(compile_raw_render_plan)
        .with_snapshot_architecture(krea_request_scoped_snapshot_architecture)
        .with_memory_load_validation(krea_request_scoped_validate_load)
        .with_memory_runtime_facts(krea_request_scoped_runtime_facts);
    #[cfg(feature = "cuda")]
    {
        bindings = bindings
            .with_memory_registration(RAW_MEMORY_REGISTRATION)
            .with_memory_execution_registration(RAW_MEMORY_EXECUTION);
    }
    route.bindings = bindings;
    route
}

/// Primary typed route declaration for Candle Krea 2 Edit (`SW-6979`, `REG-1`).
pub(crate) fn route_edit() -> gen_core::RouteRecord {
    let mut route = route_raw();
    route.route_id = KREA_2_EDIT_ID;
    route.structure.conditioning.kinds = vec![
        ConditioningKind::Reference,
        ConditioningKind::MultiReference,
    ];
    route.structure.conditioning.pass0_requirement =
        gen_core::Pass0ConditioningRequirement::RequiresEdit;
    route.structure.denoiser = gen_core::ModelBinding::family_model(
        gen_core::FamilyModelSpec::new("krea2_dit")
            .with_pag(raw_pag_capability())
            .with_nag(
                gen_core::NagCapability::new(pipeline::RAW_GUIDANCE, 0.0)
                    .with_workspace(gen_core_family::KREA_NAG_WORKSPACE),
            )
            .with_edit_region(),
    );
    route.structure.memory_contract = Some(krea_request_scoped_memory_contract_spec("krea-2-edit"));
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut bindings = gen_core::RouteBindings::generator(edit_descriptor, load_edit)
        .with_snapshot_architecture(krea_request_scoped_snapshot_architecture)
        .with_memory_load_validation(krea_request_scoped_validate_load)
        .with_memory_runtime_facts(krea_request_scoped_runtime_facts);
    #[cfg(feature = "cuda")]
    {
        bindings = bindings
            .with_memory_registration(EDIT_MEMORY_REGISTRATION)
            .with_memory_execution_registration(EDIT_MEMORY_EXECUTION);
    }
    route.bindings = bindings;
    route
}

/// Primary typed route declaration for Candle Krea 2 Turbo Edit (`SW-6979`, `REG-1`).
pub(crate) fn route_turbo_edit() -> gen_core::RouteRecord {
    let mut route = route_edit();
    route.route_id = KREA_2_TURBO_EDIT_ID;
    route.structure.denoiser = gen_core::ModelBinding::family_model(
        gen_core::FamilyModelSpec::new("krea2_dit")
            .with_pag(turbo_pag_capability())
            .with_nag(
                gen_core::NagCapability::new(0.0, 0.0)
                    .with_workspace(gen_core_family::KREA_NAG_WORKSPACE),
            )
            .with_edit_region(),
    );
    route.structure.memory_contract = Some(krea_request_scoped_memory_contract_spec(
        "krea-2-turbo-edit",
    ));
    route.defaults.steps = Some(TURBO_STEPS as u32);
    route.defaults.guidance = Some(0.0);
    route.defaults.shift = Some(TURBO_MU as f32);
    #[cfg_attr(not(feature = "cuda"), allow(unused_mut))]
    let mut bindings = gen_core::RouteBindings::generator(turbo_edit_descriptor, load_turbo_edit)
        .with_snapshot_architecture(krea_request_scoped_snapshot_architecture)
        .with_memory_load_validation(krea_request_scoped_validate_load)
        .with_memory_runtime_facts(krea_request_scoped_runtime_facts);
    #[cfg(feature = "cuda")]
    {
        bindings = bindings
            .with_memory_registration(TURBO_EDIT_MEMORY_REGISTRATION)
            .with_memory_execution_registration(TURBO_EDIT_MEMORY_EXECUTION);
    }
    route.bindings = bindings;
    route
}

fn route_for_request_scoped_id(provider_id: &str) -> gen_core::Result<gen_core::RouteRecord> {
    match provider_id {
        KREA_2_RAW_ID => Ok(route_raw()),
        KREA_2_EDIT_ID => Ok(route_edit()),
        KREA_2_TURBO_EDIT_ID => Ok(route_turbo_edit()),
        _ => Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: no Krea request-scoped structural memory contract is registered"
        ))),
    }
}

/// Krea 2 Turbo identity + capabilities, computed from `route_turbo`.
pub fn descriptor() -> ModelDescriptor {
    route_turbo().compute_descriptor()
}

/// Krea 2 **Raw** identity + capabilities, computed from `route_raw`.
pub fn raw_descriptor() -> ModelDescriptor {
    route_raw().compute_descriptor()
}

/// Krea 2 **Edit** identity + capabilities, computed from `route_edit`.
pub fn edit_descriptor() -> ModelDescriptor {
    route_edit().compute_descriptor()
}

/// Krea 2 **Turbo Edit** identity + capabilities, computed from `route_turbo_edit`.
pub fn turbo_edit_descriptor() -> ModelDescriptor {
    route_turbo_edit().compute_descriptor()
}

/// Whether the resolved request enables classifier-free guidance (`guidance != 0.0`) for `id`,
/// matching `resolve_request` / `render_*` across all four Krea 2 variants and multi-phase Raw.
fn request_uses_cfg(id: &str, req: &GenerationRequest) -> bool {
    let default_guidance = if matches!(id, KREA_2_RAW_ID | KREA_2_EDIT_ID) {
        pipeline::RAW_GUIDANCE
    } else {
        0.0
    };
    let effective_guidance = req.guidance.unwrap_or(default_guidance);
    match req.features.phases.as_deref() {
        Some(phases) if id == KREA_2_RAW_ID && !phases.is_empty() => phases
            .iter()
            .any(|phase| pipeline::krea_uses_cfg(phase.guidance.unwrap_or(effective_guidance))),
        _ => pipeline::krea_uses_cfg(effective_guidance),
    }
}

/// The img2img reference + strength: the first [`Conditioning::Reference`] in the request, if any. Both
/// Turbo (`render_img2img`, sc-10134) and Raw (`render_base_img2img`, sc-10226) advertise only `Reference`
/// (no MultiReference), so at most one is present; `None` ⇒ plain txt2img (CFG-free Turbo / full-CFG Raw).
/// `strength` is the optional per-reference img2img fidelity the worker threads from `advanced.strength`.
/// Pure so it is unit-testable without weights.
fn img2img_reference(req: &GenerationRequest) -> Option<(&Image, Option<f32>)> {
    req.conditioning.iter().find_map(|c| match c {
        Conditioning::Reference { image, strength } => Some((image, *strength)),
        _ => None,
    })
}

/// The image-edit source references, in fixed order (image 1, then image 2; sc-10878) —
/// collected from both [`Conditioning::Reference`] (a single source) and [`Conditioning::MultiReference`]
/// (two sources). At least one and at most [`pipeline::MAX_EDIT_REFERENCES`] is required; zero or more
/// than the cap is an error. Borrows from `req.conditioning`; the generate path clones the resolved set
/// into the owned `&[Image]` the pipeline consumes. Pure so it is unit-testable without weights.
fn resolve_edit_references(req: &GenerationRequest) -> gen_core::Result<Vec<&Image>> {
    let reference_strength = req.conditioning.iter().any(|c| {
        matches!(
            c,
            Conditioning::Reference {
                strength: Some(_),
                ..
            }
        )
    });
    if req.strength.is_some() || reference_strength {
        return Err(gen_core::Error::Msg(format!(
            "{KREA_2_EDIT_ID}: strength is not supported for edit conditioning; use {KREA_2_RAW_ID} for img2img strength"
        )));
    }
    let mut refs: Vec<&Image> = Vec::new();
    for c in &req.conditioning {
        match c {
            Conditioning::Reference { image, .. } => refs.push(image),
            Conditioning::MultiReference { images } => refs.extend(images.iter()),
            _ => {} // the capability floor already rejects the other conditioning kinds.
        }
    }
    if refs.is_empty() {
        return Err(gen_core::Error::Msg(format!(
            "{KREA_2_EDIT_ID}: an instruction edit requires at least one source reference image \
             (image 1, then image 2)"
        )));
    }
    if refs.len() > pipeline::MAX_EDIT_REFERENCES {
        return Err(gen_core::Error::Msg(format!(
            "{KREA_2_EDIT_ID}: at most {} references are supported (image 1, then image \
             2); got {}",
            pipeline::MAX_EDIT_REFERENCES,
            refs.len()
        )));
    }
    Ok(refs)
}

/// Multi-phase request validation (epic 13879, sc-13887 — the candle mirror of mlx-gen-krea's sc-13884).
/// Multi-phase is the **Raw t2i** variant only: an ordered phase list run from pure noise over ONE global
/// schedule, each phase a contiguous step slice with its own guidance (per-phase CFG on/off) AND its own
/// adapter set (per-phase LoRA/LoKr toggling — the "N steps Raw + M steps Raw+turbo-LoRA" workflow).
/// Rejects, loudly:
/// - phases on any non-Raw variant (Turbo is CFG-free single-phase; edit is out of scope);
/// - phases combined with reference/edit conditioning or the PiD decoder (t2i-from-noise only in v1);
/// - an empty phase list or a 0-step phase (a malformed trajectory).
///
/// Per-phase **adapter index bounds** (against the model's loaded adapter set) are checked at `generate`
/// time by [`multiphase::resolve_phases`] (the count isn't on the descriptor). A no-op when `req.phases`
/// is `None` (the ordinary single-phase render).
fn validate_phases(id: &str, req: &GenerationRequest) -> gen_core::Result<()> {
    let Some(phases) = req.features.phases.as_ref() else {
        return Ok(());
    };
    if id != KREA_2_RAW_ID {
        return Err(gen_core::Error::Unsupported(format!(
            "{id}: multi-phase denoise (phases) is supported on {KREA_2_RAW_ID} only"
        )));
    }
    if phases.is_empty() {
        return Err(gen_core::Error::Msg(format!(
            "{id}: phases must contain at least one phase"
        )));
    }
    if !req.conditioning.is_empty() {
        return Err(gen_core::Error::Msg(format!(
            "{id}: multi-phase denoise renders from pure noise — reference/edit conditioning is not \
             supported (sc-13887 v1)"
        )));
    }
    if req.use_pid() {
        return Err(gen_core::Error::Msg(format!(
            "{id}: multi-phase denoise does not support the PiD decoder yet (sc-13887 follow-on)"
        )));
    }
    for (i, ph) in phases.iter().enumerate() {
        if ph.steps == 0 {
            return Err(gen_core::Error::Msg(format!(
                "{id}: phase {i} must run at least one step"
            )));
        }
    }
    Ok(())
}

/// Reject a multi-phase (`phases`) request on a model loaded with a **diff-patch** adapter (sc-13887).
/// The per-phase adapter toggle clears + re-installs low-rank residuals on a job-local DiT, but a
/// `.diff`/`.diff_b` diff-patch delta folds irreversibly into the dense base at load (`W += δ`) — the
/// job-local DiT loaded from that snapshot inherits it and [`transformer::Krea2Transformer::clear_adapters`]
/// cannot undo it, so a "base-only" phase would silently carry the diff-patch (a wrong render, no error).
/// Turn that silent-wrong into a loud reject. Low-rank LoRA/LoKr adapters — including the epic's rank-64
/// turbo LoRA — toggle cleanly and are allowed. Factored as a free fn (id + the load-time flag) so the
/// reject is unit-testable without a loaded model. A no-op when `req.phases` is `None` or the model has
/// no diff-patch adapter.
fn ensure_multiphase_allowed_for(
    id: &str,
    has_diff_patch: bool,
    req: &GenerationRequest,
) -> gen_core::Result<()> {
    if req.features.phases.is_some() && has_diff_patch {
        return Err(gen_core::Error::Unsupported(format!(
            "{id}: multi-phase denoise is not supported on a model loaded with a diff-patch \
             (.diff/.diff_b) adapter — a diff-patch folds irreversibly into the base weights at load \
             and cannot be toggled off for a base-only phase; load a low-rank LoRA/LoKr adapter for \
             multi-phase"
        )));
    }
    Ok(())
}

/// sc-9300 ConvRot selection: decode whether a [`LoadSpec`] selects the community INT8-ConvRot DiT
/// consume path, returning the DiT single-file checkpoint when it does. ConvRot has its own named
/// component so [`LoadSpec::text_encoder`] means the text encoder uniformly across every provider.
fn convrot_selector(spec: &LoadSpec, id: &str) -> gen_core::Result<Option<PathBuf>> {
    match spec.components.get(KREA_CONVROT_DIT_COMPONENT) {
        Some(WeightsSource::File(p)) => Ok(Some(p.clone())),
        Some(WeightsSource::Dir(_)) => Err(gen_core::Error::Msg(format!(
            "candle {id}: component {KREA_CONVROT_DIT_COMPONENT} must be a single .safetensors file \
             (WeightsSource::File), not a directory"
        ))),
        None => Ok(None),
    }
}

fn is_convrot_import(spec: &LoadSpec) -> bool {
    matches!(&spec.weights, WeightsSource::Dir(_))
        && matches!(
            spec.components.get(KREA_CONVROT_DIT_COMPONENT),
            Some(WeightsSource::File(_))
        )
}

fn resolved_base_and_native(
    spec: &LoadSpec,
    id: &str,
) -> gen_core::Result<(PathBuf, Option<gen_core::PinnedWeightsFile>)> {
    match &spec.weights {
        WeightsSource::Dir(path) => Ok((path.clone(), None)),
        WeightsSource::File(_) => Ok((
            gen_core::require_base_snapshot(spec, id)?.to_path_buf(),
            Some(
                spec.weights_file_pin()?
                    .expect("File weights must resolve to a pin"),
            ),
        )),
    }
}

type ValidatedKreaLoad = (
    PathBuf,
    Option<gen_core::PinnedWeightsFile>,
    Option<PathBuf>,
    Option<Quant>,
    gen_core::ValidatedEncoderSource,
);

/// Static/load-source validation shared by generator construction and the registered memory
/// contract. Keeping this as the one File-spec gate prevents a contract from accepting a composition
/// the production loader later rejects (or advertising facts for fields the loader silently ignores).
fn validate_load_spec(spec: &LoadSpec, id: &str) -> gen_core::Result<ValidatedKreaLoad> {
    spec.validate_prepared_file_pins()?;
    gen_core::reject_unknown_components(
        spec,
        &[BASE_SNAPSHOT_COMPONENT, KREA_CONVROT_DIT_COMPONENT],
        id,
    )?;
    let (root, native_dit) = resolved_base_and_native(spec, id)?;
    if spec.identity.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "candle {id}: Krea providers do not accept identity fields"
        )));
    }
    // sc-9300 seam: select the community **INT8-ConvRot** DiT consume path when the spec carries a
    // ConvRot DiT single-file checkpoint. The canonical Krea 2 snapshot (`spec.weights`, a `Dir`) still
    // supplies the tokenizer / Qwen3-VL TE / Qwen-Image VAE / config + all non-quantized surface, and
    // only the DiT weights are taken from the int8 checkpoint (`pipeline::load_components_convrot`,
    // which enforces the sm_89 compute-cap floor). The provider-specific component avoids overloading
    // the shared encoder seam. `None` here selects the dense/packed snapshot path below.
    let convrot_dit = convrot_selector(spec, id)?;
    if native_dit.is_some() && convrot_dit.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "candle {}: primary imported DiT and {KREA_CONVROT_DIT_COMPONENT} are mutually exclusive",
            id
        )));
    }
    let loaded_quant = actual_quant_tier(spec, id)?;
    let text_encoder_source = ENCODER_CONTRACT.source_for_load(spec, &root)?;
    let builtin_text_encoder = WeightsSource::Dir(root.join("text_encoder"));
    let expected_text_encoder_bits =
        gen_core::text_encoder_packed_quant_bits(&builtin_text_encoder)?;
    if let Some(bits) = text_encoder_source.load_time_quant_bits(expected_text_encoder_bits, id)? {
        return Err(gen_core::Error::Unsupported(format!(
            "candle {id} requires a selected text encoder already packed at Q{bits}; this provider does not repack a dense Krea encoder on the fly"
        )));
    }
    // LoRA/LoKr adapters are accepted and merged into the DiT at first `generate` (sc-7836); the merge
    // (`adapters::merge_into_weights`) is lazy, so a nonexistent adapter path still loads here.
    //
    // sc-9607: `spec.quantize` (Q4/Q8) is ACCEPTED and no-ops — the resolved per-tier turnkey is
    // already MLX-packed and `loader::linear_detect` builds each `QLinear::Quantized` straight from the
    // packed parts (sc-9411), composing with the adapter overlay (an adapter-merged projection stays
    // dense and takes priority). No on-the-fly quant pass runs; the requested quant is recipe-only.
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "candle {} does not support ControlNet / IP-Adapter overlays",
            id
        )));
    }
    // PiD still cannot compose with the DiT-only ConvRot artifact. LoRA/LoKr ride as forward-time
    // residuals over the int8 base, preserving the checkpoint's packed/rotated representation.
    if convrot_dit.is_some() && spec.pid.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "candle {}: the INT8-ConvRot DiT path does not support a PiD decoder overlay",
            id
        )));
    }
    Ok((
        root,
        native_dit,
        convrot_dit,
        loaded_quant,
        text_encoder_source,
    ))
}

/// Physical eligibility for the registered native-File block loader.
///
/// This deliberately does not consult the public memory contract: File rung-4 evidence remains
/// Missing, while an explicit adapter-free Sequential + Deferred load can still exercise the pinned
/// native stream path. Candle cannot replay adapters onto streamed blocks, so every adapter form —
/// including diff-patches — stays excluded.
///
/// A [`ResidentOnlyNativeTier`] (native **W4A8**, SW-6135, and Kitchen **NVFP4**) is excluded
/// too: its packed projections construct whole (`W4A8Linear` / `Nvfp4Linear`) and have no
/// block-window materialization (the streamed trunk is limited to the baseline packed/dense path),
/// so its DiT loads resident inside the sequential heavy phase instead. This is what keeps an
/// ordinary adapter-free Sequential + Deferred load of either tier (the advertised
/// `StagedResidency` rung) from being implicitly routed into a stream the loader must refuse after
/// conditioning. The header classification runs last, so it is read only for an otherwise eligible
/// File load.
fn native_file_streamable(provider_id: &str, spec: &LoadSpec) -> bool {
    provider_id == KREA_2_TURBO_ID
        && matches!(spec.offload_policy, gen_core::OffloadPolicy::Sequential)
        && matches!(
            spec.load_shape,
            gen_core::LoadShape::DeferredMaterialization
        )
        && spec.quantize.is_none()
        && spec.adapters.is_empty()
        && matches!(
            &spec.weights,
            WeightsSource::File(path) if resident_only_native_tier(path).is_none()
        )
}

/// A native single-file tier whose packed projections construct whole and have no transformer
/// block-window form, so its DiT always loads resident (the loader refuses `stream_blocks` for it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResidentOnlyNativeTier {
    /// Delegated W4A8 projections served by `W4A8Linear` (SW-6135).
    W4A8,
    /// Kitchen NVFP4 projections served by `Nvfp4Linear` (sc-21483).
    KitchenNvfp4,
}

impl ResidentOnlyNativeTier {
    fn label(self) -> &'static str {
        match self {
            Self::W4A8 => "W4A8",
            Self::KitchenNvfp4 => "Kitchen NVFP4",
        }
    }
}

/// Classify a native single file in **one header pass** (tensor headers, the small `.comfy_quant`
/// payloads and the file-level quantization metadata; no weight data) by the same authorities the
/// loader uses: the shared W4A8 delegation, then the compiled codec plan's `nvfp4-v1` rows (NVFP4
/// is a plan fact, never a dtype guess, sc-20651/sc-21482). Codec ids depend on neither residency
/// nor declared logical shapes, so the plan is compiled dense over the base shapes. Unreadable or
/// unplannable reads as `None` here; the loader surfaces the real error.
fn resident_only_native_tier(path: &std::path::Path) -> Option<ResidentOnlyNativeTier> {
    let headers = gen_core::safetensors_path_tensor_headers(path).ok()?;
    let descriptors = gen_core::read_safetensors_tensor_payloads(
        path,
        |h| h.name.ends_with(".comfy_quant"),
        gen_core::w4a8_int8::MAX_DESCRIPTOR_BYTES as u64,
    )
    .ok()?;
    let delegation = gen_core::w4a8_int8::delegate_projections(&headers, &descriptors).ok()?;
    if !delegation.is_empty() {
        return Some(ResidentOnlyNativeTier::W4A8);
    }
    let metadata = gen_core::safetensors_path_quantization_metadata(path).ok()?;
    let prefix = loader::detect_native_prefix_from_keys(headers.iter().map(|h| h.name.as_str()));
    let mapping = crate::native_mapping::KreaNativeToDiffusersMapping::new(
        &prefix,
        crate::native_mapping::DeclaredLogicalShapes::from_base(None),
    );
    let plan = gen_core::checkpoint_codec::compile_logical_weight_plan_with_metadata(
        &headers,
        &descriptors,
        metadata.as_deref(),
        &mapping,
        candle_gen::logical_weights::baseline_codec_registry(),
        &candle_gen::logical_weights::CandleCodecResidency::DENSE,
    )
    .ok()?;
    plan.tensors
        .iter()
        .any(|t| t.codec_id == gen_core::checkpoint_codec::NVFP4_CODEC.codec_id)
        .then_some(ResidentOnlyNativeTier::KitchenNvfp4)
}

fn validate_native_file_transformer_request(
    provider_id: &str,
    spec: &LoadSpec,
    memory: gen_core::GenerationMemory,
) -> gen_core::Result<()> {
    if !matches!(spec.weights, WeightsSource::File(_)) {
        return Ok(());
    }
    let has_owned_parameter =
        memory.transformer_window_size.is_some() || memory.transformer_window_component.is_some();
    if has_owned_parameter && !memory.stream_transformer_blocks {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: transformer_window_size and transformer_window_component require \
             stream_transformer_blocks=true"
        )));
    }
    if !memory.stream_transformer_blocks {
        return Ok(());
    }
    // SW-6135: explicitly requested block streaming of a resident-only native tier (W4A8, Kitchen
    // NVFP4) is refused here, at request admission and before any conditioning, with its own
    // reason (the generic eligibility text below would blame the load shape).
    if let WeightsSource::File(path) = &spec.weights {
        if let Some(tier) = resident_only_native_tier(path) {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: a native {} transformer loads resident; its packed projections \
                 have no transformer block-streaming form (stream_transformer_blocks=true is \
                 unsupported for this tier)",
                tier.label()
            )));
        }
    }
    if !native_file_streamable(provider_id, spec) {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: imported File transformer streaming requires the Turbo text-to-image \
             route and an adapter-free Sequential + DeferredMaterialization load"
        )));
    }
    let component = memory.transformer_window_component.unwrap_or_default();
    if component != gen_core::TransformerComponent::Dit {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: imported File transformer streaming owns the DiT component only; \
             requested {component:?}"
        )));
    }
    let window = memory
        .transformer_window_size
        .unwrap_or(SUPPORTED_TRANSFORMER_WINDOWS[0]);
    if !SUPPORTED_TRANSFORMER_WINDOWS.contains(&window) {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: transformer residency window is fixed at \
             {SUPPORTED_TRANSFORMER_WINDOWS:?}, got {window}"
        )));
    }
    Ok(())
}

fn build(spec: &LoadSpec, descriptor: ModelDescriptor) -> gen_core::Result<Box<dyn Generator>> {
    build_with_options(spec, descriptor, KreaEngineOptions::default())
}

fn build_with_options(
    spec: &LoadSpec,
    descriptor: ModelDescriptor,
    engine: KreaEngineOptions,
) -> gen_core::Result<Box<dyn Generator>> {
    // sc-21483: refuse an adapter-bearing load against a descriptor that does not advertise adapter
    // support — the shape an imported-model route takes when its binding declares
    // `inherit_adapters = false` (the registry withdraws `supports_lora`/`supports_lokr` from the
    // route's descriptor). Refusing here is the difference between a typed capability error and a
    // silently un-adapted render. It runs BEFORE the load-source validation because the answer does
    // not depend on the weights: the caller asked for something this route cannot do at all.
    gen_core::reject_unsupported_adapters(
        descriptor.id,
        &descriptor.capabilities,
        spec.adapters.len(),
    )?;
    let (root, native_dit, convrot_dit, loaded_quant, text_encoder_source) =
        validate_load_spec(spec, descriptor.id)?;
    #[cfg(any(feature = "cuda", test))]
    let memory_contract = match descriptor.id {
        KREA_2_TURBO_ID => Some(validated_krea_turbo_memory_strategy_contract(spec)?),
        KREA_2_RAW_ID | KREA_2_EDIT_ID | KREA_2_TURBO_EDIT_ID => Some(
            validated_krea_request_scoped_memory_strategy_contract(descriptor.id, spec)?,
        ),
        _ => None,
    };
    // Folded diff patches intentionally never get a runtime selection bank.
    let has_diff_patch = spec.read_prepared_files_unchanged(|| {
        Ok::<_, gen_core::Error>(crate::adapters::any_diff_patch(&spec.adapters))
    })?;
    let phase_adapters = descriptor.capabilities.supports_phases && !has_diff_patch;
    let device = candle_gen::default_device()?;
    let resident_root = root.clone();
    let resident_device = device.clone();
    let resident_adapters = spec.adapters.clone();
    let resident_pid = spec.pid.clone();
    let resident_convrot = convrot_dit.clone();
    let resident_native = native_dit.clone();
    let resident_file_spec = spec.clone();
    let native_quant = native_dit.as_ref().and(spec.quantize);
    let resident_text_encoder = text_encoder_source.clone();
    let text_root = root.clone();
    let text_device = device.clone();
    let request_text_encoder = text_encoder_source.clone();
    let heavy_root = root.clone();
    let heavy_device = device.clone();
    let heavy_adapters = spec.adapters.clone();
    let heavy_pid = spec.pid.clone();
    // sc-12425: the sequential heavy phase must know whether to load the int8-ConvRot DiT (from the
    // single file) or the snapshot's dense/packed `transformer/`. Absent this the sequential path loaded
    // `root/transformer` unconditionally — the wrong DiT for a ConvRot request — which is why ConvRot
    // previously bypassed staged residency rather than dropping its 15.6 GB f32 TE.
    let heavy_convrot = convrot_dit.clone();
    let heavy_native = native_dit.clone();
    let heavy_file_spec = spec.clone();
    // A packed companion snapshot must load its text encoder directly on the compute device. The
    // CPU-stage fold path is only for a dense companion: QLinear's packed `quantize_onto` is
    // intentionally idempotent and therefore cannot migrate an already-packed CPU base.
    let text_quant = text_encoder_quant_tier(spec, descriptor.id)?;
    let heavy_quant = native_quant;
    // Keep physical execution separate from evidence publication. The File contract below remains
    // rung-4 Missing, but an explicit eligible load arms the retained native pin for real block
    // windows rather than silently falling back to an eager DiT.
    let native_streamable = native_file_streamable(descriptor.id, spec);
    // The checkpoint-facts handoff (sc-21484 follow-up). One sink, three holders: the resident
    // closure, the sequential heavy closure, and the generator itself. Residency is lazy, so the
    // clones must be minted here — the generator is constructed long before either closure runs.
    let checkpoint_facts = gen_core::CheckpointFactsSink::new();
    let resident_facts = checkpoint_facts.clone();
    let heavy_facts = checkpoint_facts.clone();
    let residency = candle_gen::Residency::request_scoped_with_resident_cancelable(
        move |_| {
            let adapters = pipeline::AdapterLoad {
                specs: &resident_adapters,
                phase_source: phase_adapters.then_some(&resident_file_spec),
            };
            let components = resident_file_spec.read_files_unchanged(
                resident_file_spec.file_source_paths(),
                || match (resident_native.as_ref(), resident_convrot.as_ref()) {
                    (Some(native_dit), None) => {
                        pipeline::load_components_native_registry_with_encoder(
                            &resident_root,
                            &resident_text_encoder,
                            native_dit,
                            &resident_device,
                            adapters,
                            native_quant,
                            text_quant,
                            resident_pid.as_ref(),
                            &resident_facts,
                        )
                    }
                    (None, Some(convrot_dit)) => pipeline::load_components_convrot_with_encoder(
                        &resident_root,
                        &resident_text_encoder,
                        convrot_dit,
                        &resident_device,
                        adapters,
                    ),
                    (None, None) => pipeline::load_components_with_encoder(
                        &resident_root,
                        &resident_text_encoder,
                        &resident_device,
                        adapters,
                        resident_pid.as_ref(),
                    ),
                    (Some(_), Some(_)) => {
                        unreachable!("mutually exclusive source forms")
                    }
                },
            )?;
            Ok((
                KreaTextPhase::Resident,
                KreaHeavyPhase::Resident(Box::new(ResidentKrea {
                    components: Arc::new(components),
                    root: resident_root.clone(),
                    device: resident_device.clone(),
                    edit_components: Mutex::new(None),
                    img2img_encoder: Mutex::new(None),
                })),
            ))
        },
        move |_, cancel| {
            let text = match text_quant {
                Some(quant) => pipeline::load_text_quantized_for_request(
                    &text_root,
                    &request_text_encoder,
                    &text_device,
                    cancel,
                    quant,
                )?,
                None => pipeline::load_text_for_request_with_source(
                    &text_root,
                    &request_text_encoder,
                    &text_device,
                    cancel,
                )?,
            };
            Ok(KreaTextPhase::Sequential(Box::new(text)))
        },
        move |use_pid, _, cancel| {
            let adapters = pipeline::AdapterLoad {
                specs: &heavy_adapters,
                phase_source: phase_adapters.then_some(&heavy_file_spec),
            };
            let heavy = heavy_file_spec.read_files_unchanged(
                heavy_file_spec.file_source_paths(),
                || match (heavy_native.as_ref(), heavy_convrot.as_ref()) {
                    (Some(native_dit), None) => {
                        candle_gen::check_cancel(cancel)?;
                        let heavy = pipeline::load_residency_heavy_native_registry(
                            &heavy_root,
                            native_dit,
                            &heavy_device,
                            adapters,
                            heavy_quant,
                            pipeline::PidLoad {
                                spec: heavy_pid.as_ref(),
                                enabled: use_pid,
                            },
                            native_streamable,
                            &heavy_facts,
                        )?;
                        candle_gen::check_cancel(cancel)?;
                        Ok(heavy)
                    }
                    // ConvRot: the int8 DiT from the single file + additive adapters + VAE (PiD is
                    // still rejected for this lane, sc-9300; LoRA/LoKr install as residuals over the
                    // frozen int8 base since sc-18477). The TE was already loaded, encoded, and dropped
                    // by the text phase, so this loads into that freed pool — the whole point of going
                    // sequential here.
                    (None, Some(convrot_dit)) => {
                        candle_gen::check_cancel(cancel)?;
                        let heavy = pipeline::load_residency_heavy_convrot(
                            &heavy_root,
                            convrot_dit,
                            &heavy_device,
                            adapters,
                        )?;
                        candle_gen::check_cancel(cancel)?;
                        Ok(heavy)
                    }
                    (None, None) => pipeline::load_residency_heavy_for_request(
                        &heavy_root,
                        &heavy_device,
                        adapters,
                        heavy_pid.as_ref(),
                        use_pid,
                        cancel,
                    ),
                    (Some(_), Some(_)) => unreachable!("mutually exclusive source forms"),
                },
            )?;
            Ok(KreaHeavyPhase::Sequential(Box::new(heavy)))
        },
    );
    Ok(Box::new(KreaGenerator {
        descriptor,
        device,
        loaded_quant,
        text_load_quant: text_quant,
        #[cfg(any(feature = "cuda", test))]
        memory_contract,
        residency,
        root,
        text_encoder_source,
        native_dit,
        has_diff_patch,
        adapters: spec.adapters.clone(),
        file_pin_spec: spec.clone(),
        checkpoint_facts,
        engine,
    }))
}

/// Construct a lazy candle Krea 2 **Turbo** generator. `spec.weights` must be a [`WeightsSource::Dir`]
/// pointing at a candle-readable (bf16) Krea 2 snapshot (`transformer/ text_encoder/ vae/ tokenizer/`).
///
/// **INT8-ConvRot (sc-9300).** To load the community int8-quantized DiT instead of the snapshot's dense
/// `transformer/`, pass the ConvRot DiT single-file checkpoint as
/// `spec.components[KREA_CONVROT_DIT_COMPONENT] = WeightsSource::File(convrot_dit.safetensors)` while keeping
/// `spec.weights = WeightsSource::Dir(canonical_snapshot)` (which supplies the tokenizer / TE / VAE /
/// config). The ConvRot path enforces the sm_89 compute-cap floor, applies LoRA/LoKr additively over the
/// frozen int8 DiT, and does not combine with PiD overlays.
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    build(spec, descriptor())
}

/// [`load`] (Krea 2 **Turbo**) with explicit [`KreaEngineOptions`] — the opt-in surface for the
/// INT8 QK attention engine option (SW-6131). `KreaEngineOptions::default()` is exactly [`load`].
pub fn load_with_options(
    spec: &LoadSpec,
    options: KreaEngineOptions,
) -> gen_core::Result<Box<dyn Generator>> {
    build_with_options(spec, descriptor(), options)
}

/// Construct a lazy candle Krea 2 **Raw** generator (`krea_2_raw`, sc-9994 / epic 9992). Identical
/// snapshot assembly to [`load`] — the Raw + Turbo turnkeys share the exact architecture / weight layout
/// (only distilled-vs-base DiT weights differ), so one `build` serves both — but stores the CFG-capable
/// [`raw_descriptor`] so `generate` runs the full-CFG [`pipeline::render_base`] path. Accepts the same
/// LoRA/LoKr, PiD, and packed-quant surface as Turbo; ConvRot supports low-rank adapters but still
/// rejects PiD, while ControlNet/IP overlays remain outside this registered base generator.
pub fn load_raw(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    build(spec, raw_descriptor())
}

/// Construct a lazy candle Krea 2 **Edit** generator (`krea_2_edit`, epic 10871 / sc-11085). Identical
/// snapshot assembly to [`load`] / [`load_raw`] — one `build` serves all three ids — but stores the
/// [`edit_descriptor`] so `generate` routes the reference-conditioned [`pipeline::render_edit`] path and
/// lazily loads the edit-only components (VAE encoder + vision tower). The edit LoRA rides the shared
/// `spec.adapters` merge path, exactly like a Raw-trained adapter on the txt2img ids.
pub fn load_edit(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    build(spec, edit_descriptor())
}

pub fn load_turbo_edit(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    build(spec, turbo_edit_descriptor())
}

/// Build a Krea 2 generator from a **community single-file DiT checkpoint** (sc-14022, epic 14015 S0b) —
/// the candle sibling of `mlx-gen-krea::load_from_native_dit_file`, and the candle out-of-registry pattern
/// z-image's `load_from_comfyui_components` established. `dit_file` is a ComfyUI-exported dense-bf16 or
/// descriptor-validated plain-int8 Krea 2 DiT stored under native-mmdit keys (typically namespaced
/// beneath `model.diffusion_model.`, e.g. `kreamania_variant5`/`variant4`); `base_snapshot_dir` is a
/// **resident turnkey** snapshot
/// (`transformer/ text_encoder/ vae/ tokenizer/`) supplying the shared Qwen3-VL text-encoder, Qwen-Image
/// VAE, tokenizer, and the DiT architecture config the single file omits.
///
/// The DiT is read from the single file and, through [`loader::Weights::from_native_file`], remapped
/// native→diffusers with `convrot` **OFF**. Dense weights pass through; plain int8 reconstructs
/// `W = codes.i8 * weight_scale` per row. Neither is corrupted by a rotation that was never applied. It is
/// coverage/bijection + shape validated ([`convert::validate_native_transformer`], fail-closed on any
/// unmapped/missing/foreign key) before assembly; the TE / VAE / tokenizer load from `base_snapshot_dir`
/// exactly as [`load`] does. The result renders through the same provider pipeline as a snapshot load.
/// `descriptor` selects the surface — Turbo [`descriptor()`] is the natural default (variant5 is a
/// distilled-Turbo dense merge).
///
/// `adapters` is the caller-selected user stack. Dense and plain-int8 native DiTs use the same
/// canonical Krea target names as the snapshot route: diff-patches fold before assembly and
/// LoRA/LoKr residuals install additively, with per-selected-file apply-or-reject.
///
/// This routes through the equivalent File [`LoadSpec`] and the crate-private `build` rather than
/// assembling a bespoke resident generator, so the caller gets the FULL registered surface —
/// including the pinned-file validation and the native `Sequential` block-streaming route that
/// `native_file_streamable` admits — instead of being pinned to warm-`Resident`.
pub fn load_from_native_dit_file(
    dit_file: impl AsRef<std::path::Path>,
    base_snapshot_dir: impl AsRef<std::path::Path>,
    adapters: &[AdapterSpec],
    descriptor: ModelDescriptor,
) -> gen_core::Result<Box<dyn Generator>> {
    let mut spec = LoadSpec::new(WeightsSource::File(dit_file.as_ref().to_path_buf()))
        .with_component(
            BASE_SNAPSHOT_COMPONENT,
            WeightsSource::Dir(base_snapshot_dir.as_ref().to_path_buf()),
        )
        .with_adapters(adapters.to_vec());
    spec.prepare_file_sources()?;
    build(&spec, descriptor)
}

/// Activation dtype every Krea route computes the DiT in. `pipeline.rs` pins `DIT_DTYPE =
/// DType::BF16` for the dense, packed and convrot loads alike, so this is the provider's real
/// activation width rather than a memory-model literal.
const ACTIVATION_DTYPE: candle_gen::candle_core::DType = candle_gen::candle_core::DType::BF16;

/// Snapshot-read architecture axes shared by every Krea 2 route (epic SC-22657, E2).
///
/// The DiT axes come from the **same** configuration the loader builds its model from:
/// [`crate::config::Krea2Config::from_snapshot`] parses `<root>/transformer/config.json`
/// (`num_attention_heads`, `attention_head_dim`, `num_layers`) plus `<root>/model_index.json`
/// (`patch_size`), falling back per field to the published [`config::Krea2Config::turbo`] reference
/// exactly as the loader does. Reading the axes back off that struct therefore publishes what the
/// pipeline will actually execute — a snapshot whose config disagrees with the reference publishes
/// what it says, and nothing is inferred from the model id.
///
/// Krea 2 is a **dense single-stream** DiT: `num_layers` is the whole trunk (there is no
/// double/single split to add together), and `hidden_size` is *derived* as
/// `num_attention_heads · attention_head_dim`, so `attention_head_dim` is already the per-head
/// width and needs no divisibility check.
///
/// The decoder axes are the reused Qwen-Image `AutoencoderKLQwenImage` constants
/// ([`vae::VAE_CHANNELS`], [`vae::VAE_COMPRESSION`]) rather than JSON: the loader constructs that
/// VAE from code, so `<root>/vae/config.json` is not what runs and must not be read here.
///
/// A weights-free contract — the registry's sentinel surface path, a single-file import, or a
/// snapshot whose transformer config cannot be parsed — publishes
/// `MemoryArchitectureFacts::default()`.
/// The materialized Krea snapshot this spec loads its config, tokenizer, TE and VAE from.
///
/// `spec.weights` on the snapshot routes, and the `BASE_SNAPSHOT_COMPONENT` directory on the
/// single-file import routes — which is exactly what [`resolved_base_and_native`] resolves for the
/// loader, restated here without the `id`-keyed validation so the weights-free surface stays quiet.
///
/// SC-22667 (E2): reading only `spec.weights` published `MemoryArchitectureFacts::default()` for
/// every `load_from_native_dit_file` load, even though that route hands the loader a resident
/// turnkey snapshot precisely *because* the single file omits the DiT architecture config — the
/// axes are read from disk on that route, they were simply read from a directory this function was
/// not looking at.
fn materialized_snapshot_root(spec: &LoadSpec) -> Option<&std::path::Path> {
    candle_gen::architecture_facts::snapshot_root(spec).or_else(|| {
        match spec.components.get(BASE_SNAPSHOT_COMPONENT) {
            Some(WeightsSource::Dir(root)) if root.is_dir() => Some(root.as_path()),
            _ => None,
        }
    })
}

fn architecture_facts(spec: &LoadSpec) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    let Some(root) = materialized_snapshot_root(spec) else {
        return gen_core::MemoryArchitectureFacts::default();
    };
    let Ok(config) = crate::config::Krea2Config::from_snapshot(root) else {
        return gen_core::MemoryArchitectureFacts::default();
    };
    gen_core::MemoryArchitectureFacts {
        attention_heads: af::declared(config.num_attention_heads),
        head_dim: af::declared(config.attention_head_dim),
        transformer_blocks: af::declared(config.num_layers),
        patch_size: af::declared(config.patch_size),
        latent_channels: af::declared(crate::vae::VAE_CHANNELS as usize),
        vae_spatial_scale: af::declared(crate::vae::VAE_COMPRESSION as usize),
        // Structurally absent: Krea drives the Qwen-Image VAE collapsed to a single frame on the
        // image path, so there is no frames-per-latent axis to declare (absent is `None`, never 0).
        vae_temporal_scale: None,
        activation_dtype_width: af::dtype_width(ACTIVATION_DTYPE),
        attention_score_budget_elements: Some(candle_gen::ATTN_SCORES_BUDGET as u64),
    }
}

/// The `language_model` tensor `pipeline::load_te_weights` probes to decide the TE **store** dtype
/// (sc-12828): bf16 when the snapshot ships bf16, else an f32 store with no silent truncation.
const TE_STORE_PROBE: &str = "language_model.layers.0.input_layernorm.weight";

/// Bytes per element of the DiT's load dtype (`pipeline::DIT_DTYPE = DType::BF16`).
const DIT_WIDTH: u64 = 2;

/// Bytes per element of the autoencoder's load dtype — `vae::vae_varbuilder` opens the reused
/// Qwen-Image VAE at `DType::F32` (decode-precision-sensitive), from a checkpoint that ships bf16.
const VAE_WIDTH: u64 = 4;

/// Bytes per element of the Edit-only Qwen3-VL vision tower's load dtype (SC-22667 review):
/// `vision::load_vision_tower_from_source` opens it at [`candle_gen::qwen3_vl::VISION_DTYPE`] = `DType::F32`
/// unconditionally — **not** at the TE store width, which is 2 whenever the snapshot ships bf16. A
/// test pins this constant to that dtype.
const VISION_WIDTH: u64 = 4;

/// Bytes per element of the text encoder on the **control** route: `control_provider::load_control_text`
/// opens `Weights::from_dir(.., DType::F32)`, not the bf16-probed store the generation pipeline uses.
const CONTROL_TE_WIDTH: u64 = 4;

const KREA_2_TURBO_CONTROL_ID: &str = "krea_2_turbo_control";

fn is_edit_route(provider_id: &str) -> bool {
    matches!(provider_id, KREA_2_EDIT_ID | KREA_2_TURBO_EDIT_ID)
}

fn is_control_route(provider_id: &str) -> bool {
    provider_id == KREA_2_TURBO_CONTROL_ID
}

/// The `vae/` tensors only `QwenVaeEncoder::new` reads: the `encoder.*` subtree and its
/// `quant_conv`. `QwenVae::new` (decode) reads `post_quant_conv` and `decoder.*`; the prefix test is
/// anchored so `post_quant_conv` cannot match it.
fn vae_tensor_is_encoder_only(name: &str) -> bool {
    name.starts_with("encoder.") || name.starts_with("quant_conv.")
}

/// Whether `provider_id`'s heavy phase materializes the Qwen-Image VAE **encoder** alongside the
/// decoder — every Krea route does, on the load shapes that matter (SC-22667 review):
///
/// * the Edit routes VAE-encode their references (`pipeline::load_edit_components`, `lib.rs`'s
///   `img2img_encoder`);
/// * the control route builds `QwenVaeEncoder::new` eagerly in `load_control_heavy`
///   (`control_provider.rs`), beside `load_vae`;
/// * the text-to-image routes are **request-scoped**: their staged heavy twins
///   (`pipeline::load_residency_heavy_for_request`, `load_residency_heavy_native`,
///   `load_residency_heavy_convrot`) all construct `vae_encoder: load_vae_encoder(root, device)`
///   eagerly on every `StagedResidency` request, whatever the request is, and the resident twin
///   materializes the same encoder lazily on the first img2img request.
///
/// The only render that never holds the encoder is a resident-shape text-to-image request — a
/// **request-time** fact this per-load declaration cannot see, and one whose absence is chosen
/// precisely when memory is *not* tight. E3 (estimates only ever err large) settles the remaining
/// choice: the staged path is the memory-tight path and it holds the encoder, so the encoder is
/// charged on every route rather than under-declared on the one shape the fit gate exists for.
/// The decode-only subtree is still separated by [`vae_tensor_is_encoder_only`], so a route whose
/// loader is later shown never to materialize the encoder can drop it by name.
fn vae_encoder_materialized(_provider_id: &str) -> bool {
    true
}

/// Load-exact bytes of the Qwen-Image autoencoder as `provider_id` materializes it, opened at
/// [`VAE_WIDTH`] from a bf16 checkpoint.
fn vae_resident_bytes(root: &std::path::Path, provider_id: &str) -> gen_core::Result<u64> {
    let dir = root.join("vae");
    let with_encoder = vae_encoder_materialized(provider_id);
    let kept = gen_core::safetensors_path_tensor_headers(&dir)?
        .into_iter()
        .filter(|header| with_encoder || !vae_tensor_is_encoder_only(&header.name))
        .collect::<Vec<_>>();
    gen_core::materialized_header_bytes(&kept, VAE_WIDTH, &dir)
}

/// Score allocation guard used by the imported Turbo base/reference path.
pub const KREA_HIRES_ATTENTION_SCORE_BUDGET: u64 = candle_gen::ATTN_SCORES_BUDGET as u64;

/// Source payload and device storage of the lazy encoder on an imported Turbo Hires pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KreaHiresEncoderWeights {
    pub source_bytes: u64,
    pub device_bytes: u64,
}

/// Read only the companion VAE headers. The encoder uses the same materialization dtype as the
/// decoder and does not load `post_quant_conv` or the decoder subtree.
pub fn hires_encoder_weights(spec: &LoadSpec) -> gen_core::Result<KreaHiresEncoderWeights> {
    let root = match &spec.weights {
        WeightsSource::File(_) if !spec.components.contains_key(KREA_CONVROT_DIT_COMPONENT) => {
            gen_core::require_base_snapshot(spec, KREA_2_TURBO_ID)?
        }
        WeightsSource::Dir(root) if is_convrot_import(spec) => root.as_path(),
        _ => {
            return Err(gen_core::Error::Unsupported(
                "Krea Turbo Hires encoder pricing requires an imported DiT and companion snapshot"
                    .into(),
            ));
        }
    };
    spec.read_prepared_files_unchanged(|| {
        let directory = root.join("vae");
        let encoder = gen_core::safetensors_path_tensor_headers(&directory)?
            .into_iter()
            .filter(|header| vae_tensor_is_encoder_only(&header.name))
            .collect::<Vec<_>>();
        let source_bytes = encoder
            .iter()
            .try_fold(0_u64, |bytes, header| bytes.checked_add(header.data_bytes))
            .filter(|bytes| *bytes > 0)
            .ok_or_else(|| {
                gen_core::Error::Unsupported(
                    "Krea Turbo Hires could not price the companion VAE encoder".into(),
                )
            })?;
        let device_bytes = gen_core::materialized_header_bytes(&encoder, VAE_WIDTH, &directory)?;
        Ok(KreaHiresEncoderWeights {
            source_bytes,
            device_bytes,
        })
    })
}

/// The TE store width this snapshot resolves to, from the same probe the loader uses.
fn te_store_width(headers: &[gen_core::SafetensorsTensorHeader]) -> u64 {
    match headers.iter().find(|header| header.name == TE_STORE_PROBE) {
        Some(header) if header.dtype == gen_core::weightsmeta::Dtype::BF16 => 2,
        // Either the snapshot does not ship bf16 (the loader reopens at f32), or the probe key is
        // absent and there is nothing to justify the halved store — both take the f32 branch, which
        // is the loader's own fail-safe direction.
        _ => 4,
    }
}

/// Load-exact bytes of the DiT the loader will build from a **snapshot `transformer/`** or an
/// **INT8-ConvRot** single file — the two DiT sources the shared `Weights` reader opens directly.
///
/// Candle's own `coerce_float` boundary is the rule for both: a float tensor is materialized at
/// `DIT_DTYPE` and everything else keeps its stored width. That prices a dense diffusers
/// `transformer/` at bf16 and an INT8-ConvRot file at its resident `i8` code planes; the ConvRot
/// per-row `weight_scale` retains its stored f32 width. A named ConvRot import additionally prices
/// source-precision bias when the native projection retains it. An **MLX-packed tier**
/// whose affine triples Candle repacks into a device-format GGML tensor that is neither the source
/// sidecars nor a dense matrix of the packed weight's shortened last dimension —
/// `mlx_packed_qtensor_resident_bytes` is the shared pricing for exactly that conversion.
///
/// A **planned single-file native import** is NOT priced here (SC-22667 review): that route reads
/// every projection through the checkpoint-codec plan, whose residency decides per row whether an
/// fp8 / NVFP4 layer stays packed or decodes dense — see [`native_dit_resident_bytes`].
fn dit_resident_bytes(path: &std::path::Path) -> gen_core::Result<u64> {
    let headers = gen_core::safetensors_path_tensor_headers(path)?;
    dit_header_resident_bytes(path, &headers)
}

fn dit_header_resident_bytes(
    path: &std::path::Path,
    headers: &[gen_core::SafetensorsTensorHeader],
) -> gen_core::Result<u64> {
    let by_name = headers
        .iter()
        .map(|header| (header.name.as_str(), header))
        .collect::<std::collections::BTreeMap<_, _>>();
    let group = loader::read_packed_config(path)
        .ok()
        .flatten()
        .map(|config| config.group_size as usize)
        .unwrap_or(candle_gen::quant::MLX_GROUP_SIZE);
    let mut total = 0_u64;
    let mut dense = Vec::new();
    for header in headers {
        if header.name.ends_with(".weight_scale") {
            // Native ConvRot keeps its per-output-row scale at the stored F32 width.
            total = total
                .checked_add(header.data_bytes)
                .ok_or_else(|| gen_core::Error::Msg("krea: DiT byte overflow".into()))?;
            continue;
        }
        if header.name.ends_with(".scales") || header.name.ends_with(".biases") {
            // Priced with the `.weight` of their triple; an orphan simply falls through as dense.
            if let Some(base) = header
                .name
                .strip_suffix(".scales")
                .or_else(|| header.name.strip_suffix(".biases"))
            {
                if by_name.contains_key(format!("{base}.weight").as_str()) {
                    continue;
                }
            }
            dense.push(header.clone());
            continue;
        }
        let triple = header.name.strip_suffix(".weight").and_then(|base| {
            Some((
                *by_name.get(format!("{base}.scales").as_str())?,
                *by_name.get(format!("{base}.biases").as_str())?,
            ))
        });
        match triple {
            Some((scales, biases)) => {
                total = total
                    .checked_add(candle_gen::quant::mlx_packed_qtensor_resident_bytes(
                        header, scales, biases, group,
                    )?)
                    .ok_or_else(|| gen_core::Error::Msg("krea: DiT byte overflow".into()))?;
            }
            None => dense.push(header.clone()),
        }
    }
    total
        .checked_add(gen_core::materialized_header_bytes(
            &dense, DIT_WIDTH, path,
        )?)
        .ok_or_else(|| gen_core::Error::Msg("krea: DiT byte overflow".into()))
}

/// The residency policy the memory contract prices a planned native import under: the SAME
/// [`loader::native_import_residency`] the loader plans under, probed on the same process-default
/// device the loader constructs on (`candle_gen::default_device`). A device that will not construct
/// is priced dense — the larger of the two residencies, and also the truth: a loader that cannot
/// build the device cannot take the native leg either.
fn native_pricing_residency() -> candle_gen::logical_weights::CandleCodecResidency {
    match candle_gen::default_device() {
        Ok(device) => loader::native_import_residency(&device),
        Err(_) => candle_gen::logical_weights::CandleCodecResidency::DENSE,
    }
}

fn native_dit_plan(
    path: &std::path::Path,
    headers: &[gen_core::SafetensorsTensorHeader],
    cfg: Option<&crate::config::Krea2Config>,
    residency: &candle_gen::logical_weights::CandleCodecResidency,
) -> gen_core::Result<gen_core::checkpoint_codec::LogicalWeightPlan> {
    let prefix = loader::detect_native_prefix_from_keys(headers.iter().map(|h| h.name.as_str()));
    let mapping = crate::native_mapping::KreaNativeToDiffusersMapping::new(
        &prefix,
        crate::native_mapping::DeclaredLogicalShapes::from_base(cfg),
    );
    // SW-6135: a native W4A8 tier's projections are delegated out of the plan exactly as the
    // loader delegates them, so pricing and loading compile the same plan.
    candle_gen::logical_weights::plan_logical_weights_delegating_w4a8(path, &mapping, residency)
        .map(|(plan, _)| plan)
        .map_err(|error| gen_core::Error::Msg(error.to_string()))
}

/// The W4A8 projections of a native single file (SW-6135): the same delegation the loader computes
/// before planning, from the header and descriptors only.
fn native_w4a8_delegation(
    path: &std::path::Path,
    headers: &[gen_core::SafetensorsTensorHeader],
) -> gen_core::Result<gen_core::w4a8_int8::W4A8Delegation> {
    let descriptors = gen_core::read_safetensors_tensor_payloads(
        path,
        |h| h.name.ends_with(".comfy_quant"),
        gen_core::w4a8_int8::MAX_DESCRIPTOR_BYTES as u64,
    )?;
    gen_core::w4a8_int8::delegate_projections(headers, &descriptors)
        .map_err(|error| gen_core::Error::Msg(format!("{}: {error}", path.display())))
}

/// Whether a native single file is a Krea **W4A8 tier** (SW-6135). Unreadable reads as `false`
/// here; the loader surfaces the real error.
fn is_native_w4a8_file(path: &std::path::Path) -> bool {
    gen_core::safetensors_path_tensor_headers(path)
        .and_then(|headers| native_w4a8_delegation(path, &headers))
        .is_ok_and(|delegation| !delegation.is_empty())
}

fn is_wide_convrot_bias(header: &gen_core::SafetensorsTensorHeader) -> bool {
    use gen_core::weightsmeta::Dtype;
    matches!(header.dtype, Dtype::F32 | Dtype::F8_E4M3 | Dtype::F8_E5M2)
}

fn retained_convrot_bias_extra(
    plan: &gen_core::checkpoint_codec::LogicalWeightPlan,
    headers: &[gen_core::SafetensorsTensorHeader],
    baseline_width: impl Fn(&gen_core::SafetensorsTensorHeader) -> u64,
) -> gen_core::Result<u64> {
    let biases: std::collections::BTreeSet<_> = plan
        .tensors
        .iter()
        .filter_map(|row| row.retained_convrot_bias_key())
        .collect();
    let mut present = headers
        .iter()
        .filter(|header| is_wide_convrot_bias(header) && biases.contains(&header.name))
        .peekable();
    if present.peek().is_none() {
        return Ok(0);
    }
    let projected =
        gen_core::checkpoint_codec::projected_bytes_from_plan(plan, headers, |_| DIT_WIDTH)?;
    present.try_fold(0_u64, |bytes, header| {
        let baseline = header.materialized_bytes(baseline_width(header))?;
        projected
            .get(&header.name)
            .and_then(|retained| retained.checked_sub(baseline))
            .and_then(|extra| bytes.checked_add(extra))
            .ok_or_else(|| {
                gen_core::Error::Msg(format!(
                    "krea: invalid ConvRot bias price for {}",
                    header.name
                ))
            })
    })
}

fn convrot_dit_resident_bytes(
    path: &std::path::Path,
    residency: impl FnOnce() -> candle_gen::logical_weights::CandleCodecResidency,
) -> gen_core::Result<u64> {
    use gen_core::weightsmeta::Dtype;

    let headers = gen_core::safetensors_path_tensor_headers(path)?;
    let baseline = dit_header_resident_bytes(path, &headers)?;
    // Stock ConvRot projects only the bias-free trunk. A custom file may also encode a
    // bias-bearing front or head projection. Only those files need a plan to price bias.
    let int8_projections: std::collections::BTreeSet<_> = headers
        .iter()
        .filter(|header| header.dtype == Dtype::I8)
        .filter_map(|header| header.name.strip_suffix(".weight"))
        .collect();
    if !headers.iter().any(|header| {
        is_wide_convrot_bias(header)
            && header
                .name
                .strip_suffix(".bias")
                .is_some_and(|stem| int8_projections.contains(stem))
    }) {
        return Ok(baseline);
    }
    let residency = residency();
    if !residency.fp8_e4m3_native {
        return Ok(baseline);
    }

    // The named ConvRot route opens the mapped file without declaring new logical shapes.
    let plan = native_dit_plan(path, &headers, None, &residency)?;
    let extra = retained_convrot_bias_extra(&plan, &headers, |header| {
        if header.is_float() {
            DIT_WIDTH
        } else {
            header.dtype.size() as u64
        }
    })?;
    baseline
        .checked_add(extra)
        .ok_or_else(|| gen_core::Error::Msg("krea: DiT byte overflow".into()))
}

/// Load-exact bytes of a **planned single-file native DiT import**, priced from the compiled plan
/// the loader consumes (SC-22667 review).
///
/// `Weights::from_pinned_native_file_for` compiles `plan_logical_weights` over this file under
/// `residency` and reads every projection through it, so the per-row residency is the plan's, not
/// the stored header's:
///
/// * a **Dense** row is a floating-point projection or an encoded row that takes the dense
///   fallback on this host. It occupies a `DIT_DTYPE` matrix over its logical shape and consumes
///   its scale companions during decode.
/// * a **Packed** row in a supported native format retains the representation and its companions
///   at the selected logical shape. NVFP4 is an exception when Krea's role table serves a layer
///   W4A16: `Krea2Transformer::load`
///   builds an NVFP4 import under `DitPlan::nvfp4(Nvfp4Quant::Mixed)`, whose `execution_role_for_layer`
///   sends the edge blocks, the context readers, the post-nonlinearity leaves and the trunk head to
///   dense bf16 (`demote_packed_row_to_dense`), which holds 2 B per logical element and consumes the
///   companions in its one-time dequant.
///
/// `cfg` is the base snapshot's architecture config, exactly as the loader hands it in
/// (`DeclaredLogicalShapes::FromConfig`), so a block-padded layer prices at its true geometry;
/// `None` plans at the stored grid, which is what the loader does with no config in scope.
fn native_dit_resident_bytes(
    path: &std::path::Path,
    cfg: Option<&crate::config::Krea2Config>,
    residency: &candle_gen::logical_weights::CandleCodecResidency,
) -> gen_core::Result<u64> {
    use gen_core::checkpoint_codec::ResidencyMode;

    let headers = gen_core::safetensors_path_tensor_headers(path)?;
    let plan = native_dit_plan(path, &headers, cfg, residency)?;
    let dit_plan = crate::nvfp4_dit::DitPlan::nvfp4(crate::nvfp4_dit::Nvfp4Quant::Mixed);
    let dit_plan = match cfg {
        Some(cfg) => dit_plan.with_num_layers(cfg.num_layers),
        None => dit_plan,
    };
    let overflow = || gen_core::Error::Msg("krea: native DiT byte overflow".into());
    let dense_bytes = |shape: &[usize]| -> gen_core::Result<u64> {
        shape
            .iter()
            .try_fold(DIT_WIDTH, |acc, dim| acc.checked_mul(*dim as u64))
            .ok_or_else(overflow)
    };
    let mut total = 0_u64;
    let mut packed_owner = std::collections::BTreeSet::new();
    for tensor in &plan.tensors {
        let base = tensor
            .logical_key
            .strip_suffix(".weight")
            .unwrap_or(&tensor.logical_key);
        let bytes = match tensor.residency.mode {
            ResidencyMode::Packed
                if tensor.codec_id != gen_core::checkpoint_codec::NVFP4_CODEC.codec_id
                    || dit_plan.execution_role_for_layer(base).is_packed_w4a4() =>
            {
                packed_owner.insert(tensor.physical_key.as_str());
                tensor.residency.resident_bytes
            }
            // A Packed-priced row the role table serves W4A16: dense bf16 over the logical shape.
            ResidencyMode::Packed | ResidencyMode::Dense => dense_bytes(&tensor.shape)?,
        };
        total = total.checked_add(bytes).ok_or_else(overflow)?;
    }
    for companion in &plan.companions {
        if companion.resident_bytes == 0
            || !packed_owner.contains(companion.owner_physical_key.as_str())
        {
            // Consumed by a dense decode (or a W4A16 dequant): nothing stays resident.
            continue;
        }
        total = total
            .checked_add(companion.resident_bytes)
            .ok_or_else(overflow)?;
    }
    let bias_extra = retained_convrot_bias_extra(&plan, &headers, |_| DIT_WIDTH)?;
    // The delegated W4A8 projections (SW-6135) stay packed: codes plus companions, no dense shadow.
    let w4a8 = native_w4a8_delegation(path, &headers)?.resident_bytes();
    total
        .checked_add(bias_extra)
        .and_then(|total| total.checked_add(w4a8))
        .ok_or_else(overflow)
}

/// Load-exact per-component asset facts for a validated Krea load (epic SC-22657, E1; feature-end
/// sweep SC-22667).
///
/// Every Krea contract used to publish `MemoryAssetFacts::default()` — all zeros — on a fully
/// materialized load, on the grounds that the manifest phase curves already carry the measured
/// resident floors. That reasoning is about the *predicted peak*, which these fields do not feed:
/// `predicted_peak_from_base` never reads `base_bytes`. What they do feed is
/// `MemoryProviderContract::total_resident_bytes` and the E1 decomposition, and a zero there is not
/// a conservative estimate but an absent fact — on the request-scoped routes it sat beside a formula
/// that declares `MemoryFormulaVariable::AssetBytes`.
///
/// The three fields follow the *One network, one field* rule. The Qwen-Image autoencoder is charged
/// once, in `decoder_bytes`, on every route including the Edit ones that VAE-encode their references
/// through the same weights (its encoder half by [`vae_encoder_materialized`]); the Qwen3-VL vision
/// tower is Edit-only residency and joins `conditioning_bytes` there and nowhere else, at the f32
/// [`VISION_WIDTH`] its loader opens it in. The control route's text encoder is opened f32
/// ([`CONTROL_TE_WIDTH`]) where the generation pipeline probes for a bf16 store.
/// A component that is not readable yet contributes **no signal**, never a load failure.
///
/// Krea's `build` is lazy: it constructs a generator whose components open on first use, so a
/// contract is legitimately built before a shard exists on disk (and the registry's own surface
/// specs resolve nothing at all). Refusing a load because a pre-load admission fact could not be
/// measured would be the strictly worse trade — the same call `candle-gen-ltx`'s
/// `component_footprint_reports_no_signal_rather_than_failing` documents — so an unreadable
/// component reads as 0 here and `load_components` surfaces the real error moments later.
fn component_bytes_or_no_signal(bytes: gen_core::Result<u64>) -> u64 {
    bytes.unwrap_or(0)
}

fn loaded_asset_facts(
    provider_id: &str,
    root: &std::path::Path,
    native_dit: Option<&std::path::Path>,
    convrot_dit: Option<&std::path::Path>,
    encoder_source: &gen_core::ValidatedEncoderSource,
) -> gen_core::Result<gen_core::MemoryAssetFacts> {
    let language = encoder_source
        .materialized_language_tensor_headers(&ENCODER_CONTRACT)
        .unwrap_or_default();
    let te_width = if is_control_route(provider_id) {
        CONTROL_TE_WIDTH
    } else {
        te_store_width(&language)
    };
    let mut conditioning = component_bytes_or_no_signal(gen_core::materialized_header_bytes(
        &language, te_width, root,
    ));
    if is_edit_route(provider_id) {
        // `pipeline::vision()` materializes the tower lazily on the Edit routes only — and at
        // `candle_gen::qwen3_vl::VISION_DTYPE` (f32), never at the TE's probed store width.
        let vision = encoder_source
            .materialized_vision_tensor_headers(&VISION_ENCODER_CONTRACT, &ENCODER_CONTRACT)
            .unwrap_or_default();
        conditioning = conditioning.saturating_add(component_bytes_or_no_signal(
            gen_core::materialized_header_bytes(&vision, VISION_WIDTH, root),
        ));
    }
    let transformer = component_bytes_or_no_signal(match (convrot_dit, native_dit) {
        (Some(convrot), _) => convrot_dit_resident_bytes(convrot, native_pricing_residency),
        (None, Some(native)) => native_dit_resident_bytes(
            native,
            crate::config::Krea2Config::from_snapshot(root)
                .ok()
                .as_ref(),
            &native_pricing_residency(),
        ),
        (None, None) => dit_resident_bytes(&root.join("transformer")),
    });
    let decoder = component_bytes_or_no_signal(vae_resident_bytes(root, provider_id));
    Ok(gen_core::MemoryAssetFacts {
        base_bytes: conditioning
            .saturating_add(transformer)
            .saturating_add(decoder),
        conditioning_bytes: conditioning,
        transformer_bytes: transformer,
        decoder_bytes: decoder,
        // Krea's adapter/PiD/control overlays are outside this base declaration; the routes that
        // accept them do so through their own request scope, and none is charged here.
        overlay_bytes: 0,
    })
}

const KREA_TURBO_FORMULA_VARIABLES: &[gen_core::MemoryFormulaVariable] = &[
    gen_core::MemoryFormulaVariable::PixelCount,
    gen_core::MemoryFormulaVariable::BatchCount,
    gen_core::MemoryFormulaVariable::OverlayBytes,
];
const KREA_TURBO_DECODE_OVERLAPS: &[u32] = SUPPORTED_DECODE_OVERLAPS;
const KREA_TURBO_PREREQUISITES: &[gen_core::RoutePrerequisiteEdge] = &[
    gen_core::RoutePrerequisiteEdge {
        strategy: gen_core::MemoryStrategy::BoundedDecode,
        prerequisite: gen_core::MemoryStrategy::StagedResidency,
        scope: gen_core::MemoryPrerequisiteScope::EngagedInSameRequest,
        emission: gen_core::RoutePrerequisiteEmission::Always,
    },
    gen_core::RoutePrerequisiteEdge {
        strategy: gen_core::MemoryStrategy::BoundedAttention,
        prerequisite: gen_core::MemoryStrategy::StagedResidency,
        scope: gen_core::MemoryPrerequisiteScope::EngagedInSameRequest,
        emission: gen_core::RoutePrerequisiteEmission::Always,
    },
    gen_core::RoutePrerequisiteEdge {
        strategy: gen_core::MemoryStrategy::BoundedTransformerResidency,
        prerequisite: gen_core::MemoryStrategy::StagedResidency,
        scope: gen_core::MemoryPrerequisiteScope::EngagedInSameRequest,
        emission: gen_core::RoutePrerequisiteEmission::Always,
    },
];
const KREA_TURBO_WEIGHTS_FREE_PINS: &[(&str, &str)] =
    &[("nvfp4", "krea-2-turbo-candle-registry-behavior-v1-nvfp4")];

fn krea_turbo_memory_contract_spec() -> gen_core::RouteMemoryContractSpec {
    gen_core::RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: gen_core::RouteMemorySurfaceUniverse::CandleNvfp4,
        backend: gen_core::RouteMemoryBackendSpec::CANDLE_STAGED,
        staged_residency: gen_core::RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: gen_core::RouteSynchronizedPhaseRelease::Always,
        codec: gen_core::RouteCodecMemorySpec::TilingSupported {
            tile_edges: SUPPORTED_DECODE_TILE_EDGES,
            overlaps: KREA_TURBO_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: gen_core::RouteAttentionMemorySpec::Chunked {
            chunk_sizes: SUPPORTED_ATTENTION_CHUNK_SIZES,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: gen_core::RouteBlockStackMemorySpec::Streamable {
            window_sizes: SUPPORTED_TRANSFORMER_WINDOWS,
            components: &[],
            requires_deferred_materialization: false,
            requires_sequential_offload: gen_core::RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: false,
            overlay_policy: gen_core::RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: KREA_TURBO_PREREQUISITES,
        default_engagement_exclusions: &[],
        resident_request_memory: gen_core::ResidentRequestMemory::PreserveLoadDefaults,
        formula: gen_core::RouteMemoryFormulaSpec {
            mode: gen_core::RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: KREA_TURBO_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_decode_tile_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            formula_phases_override: None,
            static_resident_components: &[],
        },
        calibration: gen_core::RouteCalibrationSpec {
            weights_free: gen_core::RouteCalibrationSource::Template {
                template: "krea-2-turbo-candle-registry-behavior-v1-{tier}",
                route_label: "",
                pins: KREA_TURBO_WEIGHTS_FREE_PINS,
            },
            production_default: gen_core::RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: gen_core::RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: gen_core::RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
            required_precision: None,
            validate_supported_quants_from_weight_plan: false,
            allow_adapters: true,
            allow_control: gen_core::RouteControlOverlayRule::AllowOptional,
            allow_extra_controls: true,
            allow_ip_adapter: gen_core::RouteOverlayDirRule::AllowAny,
            allow_pid_when_clean_base: true,
            allow_identity: true,
            allow_external_text_encoder: true,
            allow_named_components: true,
        },
        pinned_load_shape: Some(gen_core::LoadShape::DeferredMaterialization),
        lifecycle_phases_override: None,
    }
}

#[cfg(test)]
fn build_krea_turbo_memory_strategy_contract(spec: &LoadSpec) -> gen_core::MemoryProviderContract {
    route_turbo()
        .derive_memory_contract_with_overrides(
            spec,
            gen_core::RouteMemoryDerivationMode::Production,
            gen_core::RouteMemoryRuntimeFacts {
                calibration_override: Some(None),
                ..Default::default()
            },
        )
        .expect("krea_2_turbo test contract derivation succeeds")
}

/// Production calibration identity of `krea_2_turbo`, keyed on the **artifact-proven tier**.
///
/// sc-22735 (epic sc-22723 E1/E4). Turbo shipped three tiers behind one string, so a bf16 or q8
/// turbo capture would have been filed under the key of the single measured q4 record. Only the q4
/// arm is measured, and it keeps [`TURBO_MEMORY_CALIBRATION_FINGERPRINT`] byte-identical — the
/// SceneWorks anchor `krea_2_turbo:candle:q4` is bound by exactly that string. bf16 and q8 name
/// their own cells in the same `phase-curves` family, so an anchor captured on either can never be
/// read back as authority for the measured one.
///
/// `None` for a tier this lane does not ship (NVFP4 and the INT8-ConvRot rotated artifact): the
/// honest answer is no identity, never another cell's.
pub fn krea_turbo_production_calibration_fingerprint(tier: Option<Quant>) -> Option<String> {
    match tier {
        Some(Quant::Q4) => Some(TURBO_MEMORY_CALIBRATION_FINGERPRINT.to_owned()),
        None => Some("krea-2-turbo-bf16-cuda-phase-curves-v1".to_owned()),
        Some(Quant::Q8) => Some("krea-2-turbo-q8-cuda-phase-curves-v1".to_owned()),
        Some(_) => None,
    }
}

fn krea_turbo_validate_load(_provider_id: &'static str, spec: &LoadSpec) -> gen_core::Result<()> {
    validate_load_spec(spec, KREA_2_TURBO_ID).map(|_| ())
}

fn krea_turbo_runtime_facts(
    _provider_id: &'static str,
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::RouteMemoryRuntimeFacts> {
    let (root, native_dit, convrot_dit, _, encoder_source) =
        validate_load_spec(spec, KREA_2_TURBO_ID)?;
    let calibration = krea_provable_artifact_tier(spec, KREA_2_TURBO_ID)
        .and_then(krea_turbo_production_calibration_fingerprint)
        .map(|fingerprint| {
            gen_core::MemoryCalibrationIdentity::new(
                fingerprint,
                gen_core::LoadShape::DeferredMaterialization,
            )
        });
    let asset_facts = loaded_asset_facts(
        KREA_2_TURBO_ID,
        &root,
        native_dit
            .as_ref()
            .map(gen_core::PinnedWeightsFile::loader_path),
        convrot_dit.as_deref(),
        &encoder_source,
    )?;
    Ok(gen_core::RouteMemoryRuntimeFacts {
        asset_facts,
        calibration_override: Some(calibration),
        ..Default::default()
    })
}

fn validated_krea_turbo_memory_strategy_contract(
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    route_turbo().memory_contract_for_route(spec)
}

fn registered_krea_turbo_memory_strategy_contract(
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    validated_krea_turbo_memory_strategy_contract(spec)
}

#[cfg(test)]
fn weights_free_krea_turbo_memory_strategy_contract(
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    route_turbo().weights_free_memory_contract(spec)
}

/// Trailing stem of every request-scoped **production** calibration identity: the backend and the
/// structural mechanism the string names, after the `{route}-{tier}` key.
///
/// sc-22735 (epic sc-22723 E1/E4). This used to be a whole, standalone fingerprint —
/// `krea-candle-request-scoped-staged-residency-v1` — published verbatim by all three request-scoped
/// routes at all three artifact tiers, and republished by the weights-free surfaces. Nine production
/// cells and thirty-six weights-free surfaces shared one string, so a captured anchor could not say
/// which cell it measured. It survives only as this stem; the full identity is composed by
/// [`krea_request_scoped_production_calibration_fingerprint`].
const REQUEST_SCOPED_MEMORY_FINGERPRINT_STEM: &str = "cuda-staged-residency-v1";

/// Namespace of the **weights-free** request-scoped identities: registry-behavior declarations that
/// resolve no snapshot and therefore measure nothing. Kept disjoint from every production string so
/// a fixture or catalog surface can never read as evidence of a measured cell.
#[cfg(test)]
const REQUEST_SCOPED_STATIC_BEHAVIOR_FINGERPRINT: &str = "krea-2-candle-registry-behavior-v1";

fn is_request_scoped_memory_provider(provider_id: &str) -> bool {
    matches!(
        provider_id,
        KREA_2_RAW_ID | KREA_2_EDIT_ID | KREA_2_TURBO_EDIT_ID
    )
}

/// Kebab token naming an artifact tier inside a calibration identity.
fn request_scoped_tier_token(tier: Option<Quant>) -> Option<&'static str> {
    match tier {
        None => Some("bf16"),
        Some(Quant::Q4) => Some("q4"),
        Some(Quant::Q8) => Some("q8"),
        Some(_) => None,
    }
}

/// Production calibration identity of one request-scoped Krea route, keyed on **(route, tier)**.
///
/// `krea_2_raw`, `krea_2_edit` and `krea_2_turbo_edit` execute the same structural staging seam but
/// are three separate evidence domains, and each ships three artifact tiers — nine cells that an
/// anchor must be able to tell apart. The string is
/// `{route}-{tier}-cuda-staged-residency-v1` with `{route}` the provider id in kebab case and
/// `{tier}` in `{q4, q8, bf16}`.
///
/// `None` for a provider no request-scoped route serves and for a tier this lane does not ship
/// (NVFP4): publishing nothing is correct, publishing another cell's string is not.
pub fn krea_request_scoped_production_calibration_fingerprint(
    provider_id: &str,
    tier: Option<Quant>,
) -> Option<String> {
    if !is_request_scoped_memory_provider(provider_id) {
        return None;
    }
    let tier = request_scoped_tier_token(tier)?;
    Some(format!(
        "{}-{tier}-{REQUEST_SCOPED_MEMORY_FINGERPRINT_STEM}",
        provider_id.replace('_', "-")
    ))
}

/// The tier a Krea load can **prove** from the artifact, or `None` when it cannot. Shared by the
/// three request-scoped routes and by `krea_2_turbo`.
///
/// `LoadSpec::quantize` is not the answer: on a `WeightsSource::Dir` load this crate accepts it as a
/// no-op recipe knob (the turnkey is already packed), and the SceneWorks worker forwards a default
/// tier regardless of what is on disk. [`actual_quant_tier`] reads the transformer's own packed
/// marker instead, so the tier named in a published identity is the tier that was opened.
///
/// Fails closed to `None` — never to an error, and never to a fabricated tier — for an unreadable or
/// malformed packed config, an unsupported packed width, an imported single file whose companion
/// snapshot disagrees with the request, and the INT8-ConvRot DiT path, whose rotated single-file
/// artifact is not one of the three measured tiers.
fn krea_provable_artifact_tier(spec: &LoadSpec, provider_id: &str) -> Option<Option<Quant>> {
    match convrot_selector(spec, provider_id) {
        Ok(None) => {}
        Ok(Some(_)) | Err(_) => return None,
    }
    // SW-6135: a native W4A8 tier is none of the measured bf16/q8/q4 cells either; reading it as
    // the "no quant" (bf16) cell would publish the wrong identity.
    if let WeightsSource::File(path) = &spec.weights {
        if is_native_w4a8_file(path) {
            return None;
        }
    }
    actual_quant_tier(spec, provider_id).ok()
}

/// The production calibration identity a request-scoped load publishes, or `None` when the artifact
/// tier cannot be proven.
fn krea_request_scoped_production_calibration(
    provider_id: &str,
    spec: &LoadSpec,
) -> Option<gen_core::MemoryCalibrationIdentity> {
    let tier = krea_provable_artifact_tier(spec, provider_id)?;
    let fingerprint = krea_request_scoped_production_calibration_fingerprint(provider_id, tier)?;
    Some(gen_core::MemoryCalibrationIdentity::new(
        fingerprint,
        spec.load_shape,
    ))
}

/// Weights-free registry-behavior identity of one request-scoped route at one **declared** surface
/// tier: `krea-2-candle-registry-behavior-v1-{route}-{tier}`.
#[cfg(test)]
fn krea_request_scoped_static_behavior_fingerprint(
    provider_id: &str,
    tier: Option<Quant>,
) -> Option<String> {
    if !is_request_scoped_memory_provider(provider_id) {
        return None;
    }
    let tier = request_scoped_tier_token(tier)?;
    Some(format!(
        "{REQUEST_SCOPED_STATIC_BEHAVIOR_FINGERPRINT}-{}-{tier}",
        provider_id.replace('_', "-")
    ))
}

/// The artifact tier a weights-free surface selector declares, as a [`Quant`] key.
#[cfg(test)]
fn request_scoped_surface_tier(tier: gen_core::MemoryContractSurfaceTier) -> Option<Option<Quant>> {
    match tier {
        gen_core::MemoryContractSurfaceTier::Bf16 => Some(None),
        gen_core::MemoryContractSurfaceTier::Q4 => Some(Some(Quant::Q4)),
        gen_core::MemoryContractSurfaceTier::Q8 => Some(Some(Quant::Q8)),
        gen_core::MemoryContractSurfaceTier::Nvfp4
        | gen_core::MemoryContractSurfaceTier::Fp8Rowwise => None,
    }
}

const KREA_REQUEST_SCOPED_FORMULA_VARIABLES: &[gen_core::MemoryFormulaVariable] = &[
    gen_core::MemoryFormulaVariable::AssetBytes,
    gen_core::MemoryFormulaVariable::PixelCount,
    gen_core::MemoryFormulaVariable::BatchCount,
    gen_core::MemoryFormulaVariable::ConditioningTokenCount,
];

fn krea_raw_memory_contract_spec() -> gen_core::RouteMemoryContractSpec {
    gen_core::RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: gen_core::RouteMemorySurfaceUniverse::StandardCandle,
        backend: gen_core::RouteMemoryBackendSpec::CANDLE_STAGED,
        staged_residency: gen_core::RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: gen_core::RouteSynchronizedPhaseRelease::Always,
        codec: gen_core::RouteCodecMemorySpec::TilingSupported {
            tile_edges: SUPPORTED_DECODE_TILE_EDGES,
            overlaps: KREA_TURBO_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: gen_core::RouteAttentionMemorySpec::Chunked {
            chunk_sizes: SUPPORTED_ATTENTION_CHUNK_SIZES,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: gen_core::RouteBlockStackMemorySpec::Streamable {
            window_sizes: SUPPORTED_TRANSFORMER_WINDOWS,
            components: &[],
            requires_deferred_materialization: false,
            requires_sequential_offload: gen_core::RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: false,
            overlay_policy: gen_core::RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: KREA_TURBO_PREREQUISITES,
        resident_request_memory: gen_core::ResidentRequestMemory::PreserveLoadDefaults,
        formula: gen_core::RouteMemoryFormulaSpec {
            mode: gen_core::RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: KREA_REQUEST_SCOPED_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: false,
            formula_phases_override: None,
        },
        calibration: gen_core::RouteCalibrationSpec {
            weights_free: gen_core::RouteCalibrationSource::Template {
                template: "krea-2-candle-registry-behavior-v1-{route}-{tier}",
                route_label: "krea-2-raw",
                pins: &[],
            },
            production_default: gen_core::RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: gen_core::RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: gen_core::RouteMemoryLoadRules {
            require_dir_in_weights_free: true,
            require_dir_in_production: false,
            required_precision: None,
            validate_supported_quants_from_weight_plan: false,
            allow_adapters: true,
            allow_control: gen_core::RouteControlOverlayRule::Forbidden,
            allow_extra_controls: false,
            allow_ip_adapter: gen_core::RouteOverlayDirRule::Forbidden,
            allow_pid_when_clean_base: true,
            allow_identity: false,
            allow_external_text_encoder: true,
            allow_named_components: true,
        },
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

fn krea_request_scoped_memory_contract_spec(
    route_label: &'static str,
) -> gen_core::RouteMemoryContractSpec {
    gen_core::RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: gen_core::RouteMemorySurfaceUniverse::StandardCandle,
        backend: gen_core::RouteMemoryBackendSpec::CandleCuda {
            device_residency: true,
            host_backed_weights: gen_core::RouteCudaCapabilityMode::Always,
            host_to_device_block_materialization: gen_core::RouteCudaCapabilityMode::Disabled,
            window_conformance: gen_core::RouteCudaWindowMaterialization::DeviceFormatTransfer,
        },
        staged_residency: gen_core::RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: gen_core::RouteSynchronizedPhaseRelease::Always,
        codec: gen_core::RouteCodecMemorySpec::Missing,
        pid_decode: None,
        attention: gen_core::RouteAttentionMemorySpec::Missing,
        block_stack: gen_core::RouteBlockStackMemorySpec::Unsupported,
        additional_prerequisites: &[],
        resident_request_memory: gen_core::ResidentRequestMemory::PreserveLoadDefaults,
        formula: gen_core::RouteMemoryFormulaSpec {
            mode: gen_core::RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: KREA_REQUEST_SCOPED_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: false,
            formula_phases_override: None,
        },
        calibration: gen_core::RouteCalibrationSpec {
            weights_free: gen_core::RouteCalibrationSource::Template {
                template: "krea-2-candle-registry-behavior-v1-{route}-{tier}",
                route_label,
                pins: &[],
            },
            production_default: gen_core::RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: gen_core::RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: gen_core::RouteMemoryLoadRules {
            require_dir_in_weights_free: true,
            require_dir_in_production: false,
            required_precision: None,
            validate_supported_quants_from_weight_plan: false,
            allow_adapters: true,
            allow_control: gen_core::RouteControlOverlayRule::Forbidden,
            allow_extra_controls: false,
            allow_ip_adapter: gen_core::RouteOverlayDirRule::Forbidden,
            allow_pid_when_clean_base: true,
            allow_identity: false,
            allow_external_text_encoder: true,
            allow_named_components: true,
        },
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

fn krea_request_scoped_snapshot_architecture(
    _provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    architecture_facts(spec)
}

fn krea_request_scoped_validate_load(
    provider_id: &'static str,
    spec: &LoadSpec,
) -> gen_core::Result<()> {
    spec.validate_prepared_file_pins()?;
    gen_core::reject_unknown_components(
        spec,
        &[BASE_SNAPSHOT_COMPONENT, KREA_CONVROT_DIT_COMPONENT],
        provider_id,
    )?;
    let (_, native_dit) = resolved_base_and_native(spec, provider_id)?;
    let convrot_dit = convrot_selector(spec, provider_id)?;
    if native_dit.is_some() && convrot_dit.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "candle {provider_id}: primary imported DiT and {KREA_CONVROT_DIT_COMPONENT} are mutually exclusive",
        )));
    }
    let _ = actual_quant_tier(spec, provider_id)?;
    Ok(())
}

fn krea_request_scoped_runtime_facts(
    provider_id: &'static str,
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::RouteMemoryRuntimeFacts> {
    let (root, native_dit, convrot_dit, _, encoder_source) = validate_load_spec(spec, provider_id)?;
    let asset_facts = loaded_asset_facts(
        provider_id,
        &root,
        native_dit
            .as_ref()
            .map(gen_core::PinnedWeightsFile::loader_path),
        convrot_dit.as_deref(),
        &encoder_source,
    )?;
    Ok(gen_core::RouteMemoryRuntimeFacts {
        asset_facts,
        resident_components: Vec::new(),
        replace_resident_components: false,
        include_overlay_variable: None,
        calibration_override: Some(krea_request_scoped_production_calibration(
            provider_id,
            spec,
        )),
        streamable_override: None,
        phase_facts_override: None,
        architecture_facts_override: None,
        resolved_quant_override: None,
    })
}

fn validated_krea_request_scoped_memory_strategy_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    route_for_request_scoped_id(provider_id)?.memory_contract_for_route(spec)
}

/// The turbo contract the safety-check tests grade against: the shape
/// [`build_krea_turbo_memory_strategy_contract`] produces, carrying the identity a **validated q4**
/// load would stamp on it.
///
/// sc-22735: the shared builder itself publishes no identity any more — it serves both the validated
/// load and the weights-free surface, and only the validated path can prove a tier from the
/// artifact. These tests exercise the tier/authority handshake, which needs a contract that actually
/// names a calibration, and the q4 cell is the one turbo record that is measured. Stamping it here
/// (rather than restoring it in the builder) keeps the production split intact: a builder that
/// published this string again would re-file a bf16 or q8 capture under the measured q4 key, which
/// is exactly the defect this story closes. The path is deliberately nonexistent, so nothing here
/// can be mistaken for a real artifact-proven load.
#[cfg(test)]
fn krea_turbo_memory_strategy_contract() -> &'static gen_core::MemoryProviderContract {
    static CONTRACT: std::sync::OnceLock<gen_core::MemoryProviderContract> =
        std::sync::OnceLock::new();
    CONTRACT.get_or_init(|| {
        let mut contract = build_krea_turbo_memory_strategy_contract(&LoadSpec::new(
            WeightsSource::Dir("/nonexistent/krea".into()),
        ));
        assert!(
            contract.calibration.is_none(),
            "the shared turbo builder must publish no identity; only a validated load proves a tier"
        );
        contract.calibration = Some(gen_core::MemoryCalibrationIdentity::new(
            krea_turbo_production_calibration_fingerprint(Some(Quant::Q4))
                .expect("krea_2_turbo publishes a production identity at q4"),
            gen_core::LoadShape::DeferredMaterialization,
        ));
        contract
    })
}

fn companion_quant_tier(spec: &LoadSpec, id: &str) -> gen_core::Result<Option<Quant>> {
    let root = match &spec.weights {
        WeightsSource::Dir(root) => root,
        WeightsSource::File(_) => gen_core::require_base_snapshot(spec, id)?,
    };
    let companion_quant = loader::read_packed_config(&root.join("transformer"))
        .map_err(gen_core::Error::backend)?
        .map(|packed| match packed.bits {
            4 => Ok(Quant::Q4),
            8 => Ok(Quant::Q8),
            bits => Err(gen_core::Error::Unsupported(format!(
                "{id}: transformer declares unsupported packed quantization width {bits}"
            ))),
        })
        .transpose()?;
    Ok(companion_quant)
}

/// Resolve the quantize-on-load tier for an imported checkpoint's companion text encoder.
///
/// `LoadSpec::quantize` describes the imported DiT's numeric tier as well as the requested tier for
/// dense Q4/Q8 imports. Native NVFP4 is different: the single-file DiT is already packed and is
/// loaded by `Nvfp4Linear`, while the companion text encoder remains dense. Forwarding `Nvfp4` to
/// the text encoder would incorrectly enter the generic GGUF fold path, where NVFP4 deliberately
/// has no block type.
fn text_encoder_quant_tier(spec: &LoadSpec, id: &str) -> gen_core::Result<Option<Quant>> {
    if !matches!(spec.weights, WeightsSource::File(_)) || companion_quant_tier(spec, id)?.is_some()
    {
        return Ok(None);
    }

    Ok(spec
        .quantize
        .filter(|quant| matches!(quant, Quant::Q4 | Quant::Q8)))
}

/// Resolve the numeric tier used by the native loader for this exact source.
pub fn actual_quant_tier(spec: &LoadSpec, id: &str) -> gen_core::Result<Option<Quant>> {
    if convrot_selector(spec, id)?.is_some() {
        return Ok(Some(Quant::Q8));
    }
    let companion_quant = companion_quant_tier(spec, id)?;
    if matches!(spec.weights, WeightsSource::Dir(_)) {
        return Ok(companion_quant);
    }

    let requested = spec.quantize;
    match (companion_quant, requested) {
        (Some(companion), Some(requested)) if companion == requested => Ok(Some(requested)),
        (Some(companion), Some(requested)) => Err(gen_core::Error::Unsupported(format!(
            "{id}: imported native checkpoint requests {requested:?}, but its companion snapshot is packed {companion:?}; stage the matching tier or a dense companion snapshot"
        ))),
        (Some(companion), None) => Err(gen_core::Error::Unsupported(format!(
            "{id}: imported native checkpoint has no quant request, but its companion snapshot is packed {companion:?}; request the matching tier or stage a dense companion snapshot"
        ))),
        (None, requested) => Ok(requested),
    }
}

fn registered_krea_safety_check(
    spec: &LoadSpec,
    contract: &gen_core::MemoryProviderContract,
    context: &gen_core::MemoryRunContext,
) -> gen_core::MemorySafetyDecision {
    match actual_quant_tier(spec, &contract.provider_id) {
        Ok(quant) => krea_memory_strategy_safety_check(contract, quant, context),
        Err(error) => gen_core::MemorySafetyDecision::rejected(error),
    }
}

fn registered_krea_valid_fixture(
    spec: &LoadSpec,
    contract: &gen_core::MemoryProviderContract,
    strategy: gen_core::MemoryStrategy,
) -> gen_core::Result<Vec<gen_core::MemoryBehaviorFixture>> {
    if !strategy.is_optimized() {
        return Ok(Vec::new());
    }
    let tier = gen_core::MemoryNumericTier {
        precision: gen_core::Precision::Bf16,
        quant: actual_quant_tier(spec, &contract.provider_id)?,
        component_precision_floors: &[],
    };
    let routes: Vec<gen_core::MemoryBehaviorRoute> = match contract.provider_id.as_str() {
        KREA_2_RAW_ID => vec![
            (gen_core::MemoryMode::TextToImage, 0, false, false),
            (gen_core::MemoryMode::TextToImage, 0, true, false),
            (gen_core::MemoryMode::ImageToImage, 1, false, false),
            (gen_core::MemoryMode::ImageToImage, 1, true, false),
            (gen_core::MemoryMode::TextToImage, 0, false, true),
        ]
        .into_iter()
        .map(
            |(mode, reference_count, use_pid, has_phases)| gen_core::MemoryBehaviorRoute {
                mode,
                reference_count,
                use_pid,
                has_phases,
                overlay: None,
            },
        )
        .collect(),
        KREA_2_EDIT_ID | KREA_2_TURBO_EDIT_ID => [1, 2]
            .into_iter()
            .flat_map(|reference_count| {
                [false, true].map(move |use_pid| gen_core::MemoryBehaviorRoute {
                    mode: gen_core::MemoryMode::Edit,
                    reference_count,
                    use_pid,
                    has_phases: false,
                    overlay: None,
                })
            })
            .collect(),
        "krea_2_turbo_control" => vec![gen_core::MemoryBehaviorRoute {
            mode: gen_core::MemoryMode::ImageToImage,
            reference_count: 1,
            use_pid: false,
            has_phases: false,
            overlay: Some("pose-control".to_owned()),
        }],
        KREA_2_TURBO_ID => vec![gen_core::MemoryBehaviorRoute {
            mode: gen_core::MemoryMode::TextToImage,
            reference_count: 0,
            use_pid: false,
            has_phases: false,
            overlay: None,
        }],
        provider_id => {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: no Krea memory behavior route is registered"
            )))
        }
    };
    routes
        .into_iter()
        .map(|route| {
            let has_phases = route.has_phases;
            let edit = route.mode == gen_core::MemoryMode::Edit;
            let context =
                gen_core::standard_memory_behavior_context(contract, strategy, tier, route)?;
            let mut fixture = gen_core::MemoryBehaviorFixture::new(context);
            if contract.provider_id == KREA_2_TURBO_CONTROL_ID {
                // The pose-control route's one admitted image is its pose control at the render
                // size (what `control_registry::control_input` and its geometry check require),
                // not the generic placeholder reference.
                let (width, height) = (fixture.request.width, fixture.request.height);
                fixture.request.conditioning = vec![Conditioning::Control {
                    image: gen_core::Image {
                        width,
                        height,
                        pixels: vec![0; width as usize * height as usize * 3],
                    },
                    kind: gen_core::ControlKind::Pose,
                    scale: None,
                }];
            }
            if edit {
                for conditioning in &mut fixture.request.conditioning {
                    if let Conditioning::Reference { strength, .. } = conditioning {
                        *strength = None;
                    }
                }
            }
            if has_phases {
                fixture.request.features.phases = Some(vec![gen_core::GenerationPhase {
                    steps: 1,
                    ..Default::default()
                }]);
            }
            Ok(fixture)
        })
        .collect()
}

fn registered_krea_prepare_execution(
    spec: &LoadSpec,
    contract: &gen_core::MemoryProviderContract,
    context: &gen_core::MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    if let gen_core::MemorySafetyDecision::Reject { reason } =
        registered_krea_safety_check(spec, contract, context)
    {
        return Err(gen_core::Error::Unsupported(reason));
    }
    let provider_id = provider_id_static(&contract.provider_id)?;
    prepare_krea_execution(provider_id, Device::Cpu, contract, context, None).map(Some)
}

#[cfg(test)]
mod weights_free_behavior_tests {
    use super::*;

    fn surface_copy(
        surface: &gen_core::MemoryContractSurfaceSpec,
    ) -> gen_core::MemoryContractSurfaceSpec {
        gen_core::MemoryContractSurfaceSpec {
            selector: surface.selector,
            spec: surface.spec.clone(),
        }
    }

    #[test]
    fn raw_and_edit_catalog_surfaces_are_exact_and_only_publish_request_scoped_staging() {
        let registry = register_providers(gen_core::ProviderRegistryBuilder::new());
        #[cfg(not(feature = "cuda"))]
        let registry = register_memory_contract_surfaces(registry);
        let registry = registry.build().unwrap();
        assert_eq!(registry.memory_strategy_registrations().len(), 5);
        let surfaces = registry.memory_contract_surfaces().unwrap();
        assert_eq!(surfaces.len(), 2 * 16 + 3 * 12);
        for provider_id in [KREA_2_RAW_ID, KREA_2_EDIT_ID, KREA_2_TURBO_EDIT_ID] {
            let provider_surfaces: Vec<_> = surfaces
                .iter()
                .filter(|surface| surface.contract.provider_id == provider_id)
                .collect();
            assert_eq!(provider_surfaces.len(), 12, "{provider_id}");
            for surface in provider_surfaces {
                assert!(!surface.composed, "{provider_id}");
                assert_eq!(
                    surface.contract.asset_facts,
                    gen_core::MemoryAssetFacts::default(),
                    "{provider_id}: weights-free catalog surfaces cannot claim inventory"
                );
                // A weights-free catalog surface declares the registry-behavior identity of its own
                // (route, declared tier) — never a production cell's string.
                let tier = request_scoped_surface_tier(surface.resolved_artifact_tier()).unwrap();
                assert_eq!(
                    surface.contract.calibration.as_ref().unwrap().fingerprint,
                    krea_request_scoped_static_behavior_fingerprint(provider_id, tier).unwrap(),
                    "{provider_id}:{}",
                    surface.selector.id()
                );
                for strategy in gen_core::MemoryStrategy::ALL {
                    let support = &surface.contract.capability(strategy).unwrap().support;
                    let expected = if provider_id == KREA_2_RAW_ID {
                        true
                    } else {
                        matches!(
                            strategy,
                            gen_core::MemoryStrategy::Resident
                                | gen_core::MemoryStrategy::StagedResidency
                        )
                    };
                    assert_eq!(
                        support == &gen_core::MemoryStrategySupport::Implemented,
                        expected,
                        "{provider_id}:{}:{strategy:?}",
                        surface.selector.id()
                    );
                }
            }
        }
    }

    #[test]
    fn request_scoped_surface_resolver_uses_explicit_tier_and_fails_closed_on_axis_mutation() {
        let q4 = gen_core::candle_memory_contract_surface_specs()
            .into_iter()
            .find(|surface| {
                surface.resolved_artifact_tier() == gen_core::MemoryContractSurfaceTier::Q4
                    && surface.selector.offload_policy == gen_core::OffloadPolicy::Sequential
                    && surface.selector.load_shape == gen_core::LoadShape::DeferredMaterialization
            })
            .unwrap();
        let raw_route = route_for_request_scoped_id(KREA_2_RAW_ID).unwrap();
        let contract = raw_route
            .derive_memory_contract(
                &q4.spec,
                gen_core::RouteMemoryDerivationMode::WeightsFree {
                    resolved_tier: Some(q4.resolved_artifact_tier()),
                },
            )
            .expect("prepacked Q4 surface");
        assert_eq!(contract.provider_id, KREA_2_RAW_ID);
        assert_eq!(contract.load_shape, q4.selector.load_shape);

        let mut composed = surface_copy(&q4);
        composed.spec.adapters.push(gen_core::AdapterSpec::new(
            "/nonexistent/adapter.safetensors".into(),
            1.0,
            gen_core::AdapterKind::Lora,
        ));
        composed.spec.pid = Some(gen_core::PidWeights {
            checkpoint: WeightsSource::File("/nonexistent/pid.safetensors".into()),
            gemma: WeightsSource::Dir("/nonexistent/gemma".into()),
        });
        assert_eq!(
            gen_core::MemoryContractSurfaceSelector::from_spec(&composed.spec),
            Some(composed.selector)
        );
        raw_route
            .derive_memory_contract(
                &composed.spec,
                gen_core::RouteMemoryDerivationMode::WeightsFree {
                    resolved_tier: Some(composed.resolved_artifact_tier()),
                },
            )
            .expect("LoRA + PiD remains a valid Krea composition");

        let mut selector_mutations = Vec::new();
        let mut tier = surface_copy(&q4);
        tier.spec.quantize = Some(Quant::Q8);
        selector_mutations.push(tier);
        let mut precision = surface_copy(&q4);
        precision.spec.precision = gen_core::Precision::Fp32;
        selector_mutations.push(precision);
        let mut offload = surface_copy(&q4);
        offload.spec.offload_policy = gen_core::OffloadPolicy::Resident;
        selector_mutations.push(offload);
        let mut shape = surface_copy(&q4);
        shape.spec.load_shape = gen_core::LoadShape::EagerMaterialization;
        selector_mutations.push(shape);
        for mutation in selector_mutations {
            assert_ne!(
                gen_core::MemoryContractSurfaceSelector::from_spec(&mutation.spec),
                Some(mutation.selector),
                "mutated selector axis must fail closed"
            );
        }

        let mut rule_mutations = Vec::new();
        let mut source = surface_copy(&q4);
        source.spec.weights = WeightsSource::File("/nonexistent/krea.safetensors".into());
        rule_mutations.push(source);
        let mut control = surface_copy(&q4);
        control.spec.control = Some(WeightsSource::File(
            "/nonexistent/control.safetensors".into(),
        ));
        rule_mutations.push(control);
        let mut identity = surface_copy(&q4);
        identity.spec.identity = Some(gen_core::IdentityWeights::default());
        rule_mutations.push(identity);
        for mutation in rule_mutations {
            assert!(
                raw_route
                    .derive_memory_contract(
                        &mutation.spec,
                        gen_core::RouteMemoryDerivationMode::WeightsFree {
                            resolved_tier: Some(mutation.resolved_artifact_tier()),
                        },
                    )
                    .is_err(),
                "mutated load rule must fail closed"
            );
        }
    }

    #[test]
    fn request_scoped_behaviors_cover_raw_edit_and_turbo_edit_routes_exactly() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/krea".into()));
        for (provider_id, expected) in [
            (KREA_2_RAW_ID, 5),
            (KREA_2_EDIT_ID, 4),
            (KREA_2_TURBO_EDIT_ID, 4),
        ] {
            let contract = route_for_request_scoped_id(provider_id)
                .unwrap()
                .weights_free_memory_contract(&spec)
                .unwrap();
            let fixtures = registered_krea_valid_fixture(
                &spec,
                &contract,
                gen_core::MemoryStrategy::StagedResidency,
            )
            .unwrap();
            assert_eq!(fixtures.len(), expected, "{provider_id}");
            for mut fixture in fixtures {
                validate_krea_memory_route(provider_id, &fixture.context).unwrap();
                let mut handle =
                    registered_krea_prepare_execution(&spec, &contract, &fixture.context)
                        .unwrap()
                        .unwrap();
                handle.apply_to_request(&mut fixture.request).unwrap();
                assert_eq!(
                    fixture.request.memory,
                    Some(gen_core::GenerationMemory {
                        stage_residency: true,
                        ..Default::default()
                    })
                );
                {
                    use gen_core::PhaseObserver;
                    let mut observer =
                        handle
                            .execution()
                            .observer()
                            .with_decode_validator(krea_decode_validator(
                                provider_id_static(provider_id).unwrap(),
                            ));
                    assert!(observer
                        .on_configure_decode(512, 128, fixture.context.geometry)
                        .is_err());
                    assert!(observer.on_configure_attention(128 * 1024 * 1024).is_err());
                    assert!(observer.on_materialize_transformer_window(0, 1).is_err());
                }
                handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();
            }
        }
    }

    #[test]
    fn request_scoped_route_mutations_cannot_cross_provider_mode_or_geometry() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/krea".into()));
        let contract = route_for_request_scoped_id(KREA_2_RAW_ID)
            .unwrap()
            .weights_free_memory_contract(&spec)
            .unwrap();
        let mut context = gen_core::standard_memory_behavior_context(
            &contract,
            gen_core::MemoryStrategy::StagedResidency,
            gen_core::MemoryNumericTier {
                precision: gen_core::Precision::Bf16,
                quant: None,
                component_precision_floors: &[],
            },
            gen_core::MemoryBehaviorRoute {
                mode: gen_core::MemoryMode::TextToImage,
                reference_count: 0,
                use_pid: false,
                has_phases: false,
                overlay: None,
            },
        )
        .unwrap();
        validate_krea_memory_route(KREA_2_RAW_ID, &context).unwrap();
        assert!(validate_krea_memory_route(KREA_2_EDIT_ID, &context).is_err());

        context.mode = gen_core::MemoryMode::Edit;
        assert!(validate_krea_memory_route(KREA_2_RAW_ID, &context).is_err());
        context.mode = gen_core::MemoryMode::TextToImage;
        context.geometry.reference_count = 1;
        context.has_reference = true;
        assert!(validate_krea_memory_route(KREA_2_RAW_ID, &context).is_err());
        context.geometry.reference_count = 0;
        context.has_reference = false;
        context.overlay = Some("lora".to_owned());
        assert!(validate_krea_memory_route(KREA_2_RAW_ID, &context).is_err());
        context.overlay = None;
        context.use_pid = true;
        context.has_phases = true;
        assert!(validate_krea_memory_route(KREA_2_RAW_ID, &context).is_err());
    }

    #[test]
    fn dense_turbo_fixture_publishes_bf16_production_calibration() {
        let snapshot = tempfile::tempdir().unwrap();
        gen_core_testkit::write_multimodal_encoder_contract_fixture(
            &snapshot.path().join("text_encoder"),
            ENCODER_CONTRACT,
            VISION_ENCODER_CONTRACT,
        )
        .unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(snapshot.path().to_path_buf()));
        let contract = validated_krea_turbo_memory_strategy_contract(&spec).unwrap();
        assert_eq!(
            contract.calibration.unwrap().fingerprint,
            "krea-2-turbo-bf16-cuda-phase-curves-v1"
        );
    }

    #[test]
    fn catalog_contract_fixture_is_weights_free_but_production_admission_stays_strict() {
        let spec = LoadSpec::new(WeightsSource::Dir(
            "Z:\\nonexistent\\krea-catalog-fixture".into(),
        ));
        let contract = build_krea_turbo_memory_strategy_contract(&spec);
        assert_eq!(contract.provider_id, KREA_2_TURBO_ID);
        assert_eq!(contract.asset_facts, gen_core::MemoryAssetFacts::default());
        assert!(
            validated_krea_turbo_memory_strategy_contract(&spec).is_err(),
            "production admission must still validate Krea assets"
        );
        for provider_id in [KREA_2_RAW_ID, KREA_2_EDIT_ID, KREA_2_TURBO_EDIT_ID] {
            assert!(
                validated_krea_request_scoped_memory_strategy_contract(provider_id, &spec).is_err(),
                "{provider_id}: production admission must still validate Krea assets"
            );
        }
    }

    #[test]
    fn cpu_scope_executes_the_registered_base_and_control_behaviors() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/krea".into()));
        for (contract, strategy) in [
            (
                // sc-22735: the SHARED builder publishes no identity now (only a validated load can
                // prove a tier), and an optimized behavior needs one. Grade against the turbo
                // contract carrying the identity a validated q4 load stamps.
                krea_turbo_memory_strategy_contract().clone(),
                gen_core::MemoryStrategy::BoundedDecode,
            ),
            (
                build_krea_control_memory_strategy_contract(&spec).unwrap(),
                gen_core::MemoryStrategy::BoundedAttention,
            ),
        ] {
            let mut fixture = registered_krea_valid_fixture(&spec, &contract, strategy)
                .unwrap()
                .into_iter()
                .next()
                .unwrap();
            let mut handle = registered_krea_prepare_execution(&spec, &contract, &fixture.context)
                .unwrap()
                .unwrap();
            handle.apply_to_request(&mut fixture.request).unwrap();
            assert_eq!(
                fixture.request.memory,
                contract.generation_memory(&fixture.context.selection)
            );
            if contract.provider_id == KREA_2_TURBO_CONTROL_ID {
                // The registered control fixture is a valid pose request for the generator too.
                assert!(matches!(
                    fixture.request.conditioning.as_slice(),
                    [Conditioning::Control {
                        kind: gen_core::ControlKind::Pose,
                        image,
                        ..
                    }] if (image.width, image.height)
                        == (fixture.request.width, fixture.request.height)
                ));
            }
            handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();
        }
    }

    #[test]
    fn memory_execution_registrations_pass_all_five_krea_routes() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/krea".into()));
        let routes = [
            (
                route_turbo(),
                TURBO_MEMORY_REGISTRATION,
                TURBO_MEMORY_EXECUTION,
            ),
            (route_raw(), RAW_MEMORY_REGISTRATION, RAW_MEMORY_EXECUTION),
            (
                route_edit(),
                EDIT_MEMORY_REGISTRATION,
                EDIT_MEMORY_EXECUTION,
            ),
            (
                route_turbo_edit(),
                TURBO_EDIT_MEMORY_REGISTRATION,
                TURBO_EDIT_MEMORY_EXECUTION,
            ),
            (
                control_registry::route_control(),
                CONTROL_MEMORY_REGISTRATION,
                CONTROL_MEMORY_EXECUTION,
            ),
        ];
        for (route, reg, exec_reg) in routes {
            let mut errors = Vec::new();
            gen_core_testkit::check_memory_execution_registration(
                &reg,
                Some(&route),
                Some(&exec_reg),
                &spec,
                &mut errors,
            );
            assert!(
                errors.is_empty(),
                "{}: memory execution conformance errors: {errors:?}",
                route.route_id
            );
        }
    }
}

fn krea_memory_strategy_safety_check(
    contract: &gen_core::MemoryProviderContract,
    loaded_quant: Option<Quant>,
    context: &gen_core::MemoryRunContext,
) -> gen_core::MemorySafetyDecision {
    // Krea executes its dense tensors at the provider's BF16/default tier. `LoadSpec::precision`
    // is not wired into the loader, so it must not relabel the calibration evidence admitted here.
    let route_gate = || validate_krea_memory_route(&contract.provider_id, context);
    gen_core::standard_memory_strategy_safety_check(
        contract,
        context,
        Some(gen_core::MemoryNumericTier {
            precision: gen_core::Precision::Bf16,
            quant: loaded_quant,
            component_precision_floors: &[],
        }),
        Some(&route_gate),
    )
}

const TURBO_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: KREA_2_TURBO_ID,
    contract: registered_krea_turbo_memory_strategy_contract,
    safety_check: registered_krea_safety_check,
};
const TURBO_MEMORY_EXECUTION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: KREA_2_TURBO_ID,
        valid_fixtures: registered_krea_valid_fixture,
        prepare_execution: registered_krea_prepare_execution,
    };

macro_rules! request_scoped_memory_registration {
    (
        $registration:ident,
        $execution:ident,
        $registered_contract:ident,
        $provider_id:expr
    ) => {
        fn $registered_contract(
            spec: &LoadSpec,
        ) -> gen_core::Result<gen_core::MemoryProviderContract> {
            validated_krea_request_scoped_memory_strategy_contract($provider_id, spec)
        }

        const $registration: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
            provider_id: $provider_id,
            contract: $registered_contract,
            safety_check: registered_krea_safety_check,
        };

        const $execution: gen_core::MemoryExecutionRegistration =
            gen_core::MemoryExecutionRegistration {
                provider_id: $provider_id,
                valid_fixtures: registered_krea_valid_fixture,
                prepare_execution: registered_krea_prepare_execution,
            };
    };
}

request_scoped_memory_registration!(
    RAW_MEMORY_REGISTRATION,
    RAW_MEMORY_EXECUTION,
    registered_krea_raw_memory_strategy_contract,
    KREA_2_RAW_ID
);
request_scoped_memory_registration!(
    EDIT_MEMORY_REGISTRATION,
    EDIT_MEMORY_EXECUTION,
    registered_krea_edit_memory_strategy_contract,
    KREA_2_EDIT_ID
);
request_scoped_memory_registration!(
    TURBO_EDIT_MEMORY_REGISTRATION,
    TURBO_EDIT_MEMORY_EXECUTION,
    registered_krea_turbo_edit_memory_strategy_contract,
    KREA_2_TURBO_EDIT_ID
);

const KREA_CONTROL_DECODE_EDGES: &[u32] = &[512];
const KREA_CONTROL_DECODE_OVERLAPS: &[u32] = &[128];
const KREA_CONTROL_ATTENTION_CHUNKS: &[u32] = &[128 * 1024 * 1024];
const KREA_CONTROL_PREREQUISITES: &[gen_core::RoutePrerequisiteEdge] = &[
    gen_core::RoutePrerequisiteEdge {
        strategy: gen_core::MemoryStrategy::BoundedDecode,
        prerequisite: gen_core::MemoryStrategy::StagedResidency,
        scope: gen_core::MemoryPrerequisiteScope::EngagedInSameRequest,
        emission: gen_core::RoutePrerequisiteEmission::Always,
    },
    gen_core::RoutePrerequisiteEdge {
        strategy: gen_core::MemoryStrategy::BoundedAttention,
        prerequisite: gen_core::MemoryStrategy::StagedResidency,
        scope: gen_core::MemoryPrerequisiteScope::EngagedInSameRequest,
        emission: gen_core::RoutePrerequisiteEmission::Always,
    },
    gen_core::RoutePrerequisiteEdge {
        strategy: gen_core::MemoryStrategy::BoundedTransformerResidency,
        prerequisite: gen_core::MemoryStrategy::StagedResidency,
        scope: gen_core::MemoryPrerequisiteScope::EngagedInSameRequest,
        emission: gen_core::RoutePrerequisiteEmission::Always,
    },
];
const KREA_CONTROL_EXCLUSIONS: &[gen_core::RouteDefaultEngagementExclusionSpec] =
    &[gen_core::RouteDefaultEngagementExclusionSpec {
        selection: gen_core::MemoryStrategy::BoundedAttention,
        excluded_rung: gen_core::MemoryStrategy::BoundedDecode,
        evidence:
            "sc-16013-krea-control-direct-1024-v1: non-q4 decode tail is not the measured peak",
        condition: gen_core::RouteDefaultEngagementExclusionCondition::WhenEffectiveQuantIsNot(
            Quant::Q4,
        ),
    }];

pub(crate) fn krea_control_memory_contract_spec() -> gen_core::RouteMemoryContractSpec {
    gen_core::RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: gen_core::RouteMemorySurfaceUniverse::CandleNvfp4,
        backend: gen_core::RouteMemoryBackendSpec::CANDLE_STAGED,
        staged_residency: gen_core::RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: gen_core::RouteSynchronizedPhaseRelease::Always,
        codec: gen_core::RouteCodecMemorySpec::TilingSupported {
            tile_edges: KREA_CONTROL_DECODE_EDGES,
            overlaps: KREA_CONTROL_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: gen_core::RouteAttentionMemorySpec::Chunked {
            chunk_sizes: KREA_CONTROL_ATTENTION_CHUNKS,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: gen_core::RouteBlockStackMemorySpec::Streamable {
            window_sizes: SUPPORTED_TRANSFORMER_WINDOWS,
            components: &[],
            requires_deferred_materialization: false,
            requires_sequential_offload: gen_core::RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: false,
            overlay_policy: gen_core::RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: KREA_CONTROL_PREREQUISITES,
        default_engagement_exclusions: KREA_CONTROL_EXCLUSIONS,
        resident_request_memory: gen_core::ResidentRequestMemory::PreserveLoadDefaults,
        formula: gen_core::RouteMemoryFormulaSpec {
            mode: gen_core::RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: KREA_TURBO_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_decode_tile_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            formula_phases_override: None,
            static_resident_components: &[],
        },
        calibration: gen_core::RouteCalibrationSpec {
            weights_free: gen_core::RouteCalibrationSource::Fixed(
                CONTROL_MEMORY_CALIBRATION_FINGERPRINT,
            ),
            production_default: gen_core::RouteCalibrationSource::Fixed(
                CONTROL_MEMORY_CALIBRATION_FINGERPRINT,
            ),
            route_aliases: &[],
        },
        architecture: gen_core::RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: gen_core::RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
            required_precision: None,
            validate_supported_quants_from_weight_plan: false,
            allow_adapters: true,
            allow_control: gen_core::RouteControlOverlayRule::AllowOptional,
            allow_extra_controls: true,
            allow_ip_adapter: gen_core::RouteOverlayDirRule::AllowAny,
            allow_pid_when_clean_base: true,
            allow_identity: true,
            allow_external_text_encoder: true,
            allow_named_components: true,
        },
        pinned_load_shape: Some(gen_core::LoadShape::DeferredMaterialization),
        lifecycle_phases_override: None,
    }
}

pub(crate) fn krea_control_validate_load(
    _provider_id: &'static str,
    spec: &LoadSpec,
) -> gen_core::Result<()> {
    let _ = actual_quant_tier(spec, KREA_2_TURBO_CONTROL_ID)?;
    Ok(())
}

pub(crate) fn krea_control_runtime_facts(
    _provider_id: &'static str,
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::RouteMemoryRuntimeFacts> {
    let quant = actual_quant_tier(spec, KREA_2_TURBO_CONTROL_ID)?;
    let asset_facts = control_asset_facts(spec)?;
    let calibration_override = if matches!(spec.weights, WeightsSource::File(_)) {
        Some(None)
    } else {
        None
    };
    Ok(gen_core::RouteMemoryRuntimeFacts {
        asset_facts,
        calibration_override,
        resolved_quant_override: Some(quant),
        ..Default::default()
    })
}

/// Provider-owned executable capabilities for SceneWorks' composed Krea Turbo + pose-ControlNet
/// route. The worker owns measured evidence and live-budget selection; this declaration owns which
/// controls the provider can actually execute.
fn build_krea_control_memory_strategy_contract(
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    control_registry::route_control().memory_contract_for_route(spec)
}

/// Load-exact per-component asset facts for a materialized **control** load (SC-22667 review).
///
/// The control route validates its own spec shape (`control_provider::load_with_spec`): the base is
/// a runtime snapshot directory or an imported `File` with a `base_snapshot` companion. The ConvRot
/// DiT arrives as `KREA_CONVROT_DIT_COMPONENT`, and `spec.control` names the pose branch. The
/// components it then materializes differ from the generation routes in two widths, both read off
/// `control_provider.rs`: the text encoder opens f32 (`load_control_text`) and the autoencoder is
/// built encoder-and-decoder (`load_control_heavy`: `load_vae` + `QwenVaeEncoder::new`).
///
/// A spec whose snapshot is not on disk — the registry's sentinel surface, a fixture — publishes
/// the zero facts, exactly as the generation routes' weights-free builders do.
fn control_asset_facts(spec: &LoadSpec) -> gen_core::Result<gen_core::MemoryAssetFacts> {
    let (root, native_dit) = resolved_base_and_native(spec, KREA_2_TURBO_CONTROL_ID)?;
    if !root.is_dir() {
        return Ok(gen_core::MemoryAssetFacts::default());
    }
    let convrot_dit = convrot_selector(spec, KREA_2_TURBO_CONTROL_ID)?;
    // The same encoder-contract resolution `resolve_control_text_encoder_source` performs; a source
    // that does not validate is a load `Krea2Control::load` refuses, and contributes no signal here.
    let Ok(encoder_source) = ENCODER_CONTRACT.source_for_load(spec, &root) else {
        return Ok(gen_core::MemoryAssetFacts::default());
    };
    loaded_asset_facts(
        KREA_2_TURBO_CONTROL_ID,
        &root,
        native_dit
            .as_ref()
            .map(gen_core::PinnedWeightsFile::loader_path),
        convrot_dit.as_deref(),
        &encoder_source,
    )
}

#[cfg(test)]
fn build_krea_control_memory_strategy_contract_for_tier(
    quant: Option<Quant>,
    spec: &LoadSpec,
) -> gen_core::MemoryProviderContract {
    control_registry::route_control()
        .derive_memory_contract_with_overrides(
            spec,
            gen_core::RouteMemoryDerivationMode::Production,
            gen_core::RouteMemoryRuntimeFacts {
                resolved_quant_override: Some(quant),
                ..Default::default()
            },
        )
        .expect("krea_2_turbo_control test contract derivation succeeds")
}

fn registered_krea_control_memory_strategy_contract(
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    build_krea_control_memory_strategy_contract(spec)
}

#[cfg(test)]
fn weights_free_krea_control_memory_strategy_contract(
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::MemoryProviderContract> {
    control_registry::route_control().weights_free_memory_contract(spec)
}

const CONTROL_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: "krea_2_turbo_control",
    contract: registered_krea_control_memory_strategy_contract,
    safety_check: registered_krea_safety_check,
};
const CONTROL_MEMORY_EXECUTION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: "krea_2_turbo_control",
        valid_fixtures: registered_krea_valid_fixture,
        prepare_execution: registered_krea_prepare_execution,
    };

fn compile_turbo_render_plan(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    let descriptor = descriptor();
    validate_krea_request(&descriptor, req)?;
    pipeline::compile_turbo_plan(&descriptor, req, Some(spec)).map(Some)
}

// Both direct generation and registry planning must compile the ordinary native-VAE
// text-to-image trajectory before the memory selector engages higher rungs. Preserve the
// existing optional chained denoise path and legacy unplanned img2img/PiD forms.
fn raw_single_phase_plan_required(req: &GenerationRequest) -> bool {
    req.features.chained_denoise_passes.is_some()
        || (img2img_reference(req).is_none() && !req.use_pid())
}

fn compile_raw_render_plan(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<gen_core::RenderPlan>> {
    if req.features.nag.is_some() {
        raw_descriptor().capabilities.resolve_nag(req)?;
    }
    if req.features.phases.is_some() && req.features.chained_denoise_passes.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{KREA_2_RAW_ID}: chained_denoise_passes conflicts with multi-phase denoise (phases)"
        )));
    }
    if req.features.phases.is_none() {
        if raw_single_phase_plan_required(req) {
            let descriptor = raw_descriptor();
            validate_krea_request(&descriptor, req)?;
            return pipeline::compile_raw_single_phase_plan(&descriptor, req, Some(spec)).map(Some);
        }
        return Ok(None);
    }
    validate_phases(KREA_2_RAW_ID, req)?;
    let has_diff_patch = spec.read_prepared_files_unchanged(|| {
        Ok::<_, gen_core::Error>(crate::adapters::any_diff_patch(&spec.adapters))
    })?;
    ensure_multiphase_allowed_for(KREA_2_RAW_ID, has_diff_patch, req)?;
    pipeline::compile_multiphase_plan(&raw_descriptor(), spec, req).map(Some)
}

/// Add all Candle Krea generators and trainers to an explicit media registry builder via one-call
/// [`ProviderRegistryBuilder::register_route`](candle_gen::gen_core::ProviderRegistryBuilder::register_route)
/// (`SW-6979`, `REG-1`).
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_route(route_turbo())
        .register_route(route_raw())
        .register_route(route_edit())
        .register_route(route_turbo_edit())
        .register_route(control_registry::route_control())
        .register_checkpoint_adapter(gen_core::CheckpointAdapterRegistration {
            backend_bindings: &[
                gen_core::CheckpointBackendBindingRegistration {
                    backend: gen_core::CheckpointBackend::Candle,
                    source: gen_core::ImportedModelSource::TransformerFile,
                    operation: gen_core::ImportedModelOperation::Pose,
                    provider_id: KREA_2_TURBO_CONTROL_ID,
                    required_components: Some(&[BASE_SNAPSHOT_COMPONENT]),
                    inherit_adapters: true,
                },
                gen_core::CheckpointBackendBindingRegistration {
                    backend: gen_core::CheckpointBackend::Candle,
                    source: gen_core::ImportedModelSource::TransformerFile,
                    operation: gen_core::ImportedModelOperation::Generate,
                    provider_id: KREA_2_TURBO_ID,
                    required_components: Some(&[BASE_SNAPSHOT_COMPONENT]),
                    inherit_adapters: true,
                },
                gen_core::CheckpointBackendBindingRegistration {
                    backend: gen_core::CheckpointBackend::Candle,
                    source: gen_core::ImportedModelSource::TransformerFile,
                    operation: gen_core::ImportedModelOperation::Edit,
                    provider_id: KREA_2_TURBO_EDIT_ID,
                    required_components: Some(&[BASE_SNAPSHOT_COMPONENT]),
                    inherit_adapters: true,
                },
                gen_core::CheckpointBackendBindingRegistration {
                    backend: gen_core::CheckpointBackend::Candle,
                    source: gen_core::ImportedModelSource::TransformerFile,
                    operation: gen_core::ImportedModelOperation::MultiPhase,
                    provider_id: KREA_2_RAW_ID,
                    required_components: Some(&[BASE_SNAPSHOT_COMPONENT]),
                    inherit_adapters: true,
                },
            ],
            ..gen_core::KREA_2_CHECKPOINT_ADAPTER
        })
        .register_trainer(training::TRAINER_REGISTRATION)
        .register_trainer(control_trainer::CONTROL_TRAINER_REGISTRATION)
}

/// Register only weights-free memory-contract surfaces; safe on every build platform.
pub fn register_memory_contract_surfaces(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_memory_strategy(TURBO_MEMORY_REGISTRATION)
        .register_memory_execution(TURBO_MEMORY_EXECUTION)
        .register_memory_strategy(RAW_MEMORY_REGISTRATION)
        .register_memory_execution(RAW_MEMORY_EXECUTION)
        .register_memory_strategy(EDIT_MEMORY_REGISTRATION)
        .register_memory_execution(EDIT_MEMORY_EXECUTION)
        .register_memory_strategy(TURBO_EDIT_MEMORY_REGISTRATION)
        .register_memory_execution(TURBO_EDIT_MEMORY_EXECUTION)
        // The direct CUDA control runtime composes the registered Krea base with a native control
        // overlay in SceneWorks; it is a real route, but not a standalone gen-core Generator.
        .register_memory_strategy(CONTROL_MEMORY_REGISTRATION)
        .register_memory_execution(CONTROL_MEMORY_EXECUTION)
}

/// Build the complete explicit Candle Krea provider catalog.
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

/// sc-22735 (epic sc-22723 E1/E4): the request-scoped calibration identities are the key a captured
/// SceneWorks memory anchor is filed under, so every cell that can be measured separately must be
/// nameable separately. Three routes x three artifact tiers = nine production cells, plus a disjoint
/// weights-free namespace for the declarations that measure nothing.
#[cfg(test)]
mod request_scoped_calibration_identity_tests {
    use std::collections::BTreeSet;
    use std::path::Path;

    use super::*;

    const ROUTES: [&str; 3] = [KREA_2_RAW_ID, KREA_2_EDIT_ID, KREA_2_TURBO_EDIT_ID];
    const TIERS: [Option<Quant>; 3] = [None, Some(Quant::Q4), Some(Quant::Q8)];

    fn tier_token(tier: Option<Quant>) -> &'static str {
        Quant::affine_tier_label(tier)
            .unwrap_or_else(|| unreachable!("this lane ships no {tier:?} request-scoped tier"))
    }

    /// A snapshot whose `transformer/config.json` declares `tier` — the marker
    /// `loader::read_packed_config` reads and the only place the tier can be proven from.
    fn snapshot_at_tier(root: &Path, tier: Option<Quant>) -> LoadSpec {
        gen_core_testkit::write_multimodal_encoder_contract_fixture(
            &root.join("text_encoder"),
            ENCODER_CONTRACT,
            VISION_ENCODER_CONTRACT,
        )
        .unwrap();
        std::fs::create_dir_all(root.join("transformer")).unwrap();
        let config = match tier {
            None => serde_json::json!({ "hidden_size": 6144 }),
            Some(Quant::Q4) => {
                serde_json::json!({ "quantization": { "bits": 4, "group_size": 64 } })
            }
            Some(Quant::Q8) => {
                serde_json::json!({ "quantization": { "bits": 8, "group_size": 64 } })
            }
            Some(other) => unreachable!("this lane ships no {other:?} request-scoped tier"),
        };
        std::fs::write(
            root.join("transformer").join("config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        LoadSpec::new(WeightsSource::Dir(root.to_path_buf()))
    }

    fn derive_production_request_scoped(
        provider_id: &str,
        spec: &LoadSpec,
    ) -> gen_core::MemoryProviderContract {
        route_for_request_scoped_id(provider_id)
            .expect("registered request-scoped route")
            .derive_memory_contract_with_overrides(
                spec,
                gen_core::RouteMemoryDerivationMode::Production,
                gen_core::RouteMemoryRuntimeFacts {
                    calibration_override: Some(krea_request_scoped_production_calibration(
                        provider_id,
                        spec,
                    )),
                    ..Default::default()
                },
            )
            .expect("the request-scoped contract derivation never fails on a registered route")
    }

    fn published(provider_id: &str, spec: &LoadSpec) -> Option<String> {
        derive_production_request_scoped(provider_id, spec)
            .calibration
            .map(|identity| identity.fingerprint)
    }

    /// The nine production strings, derived from the documented format rather than frozen here, so
    /// the other tests can assert disjointness against a set that cannot silently shrink.
    fn production_identities() -> BTreeSet<String> {
        let set: BTreeSet<String> = ROUTES
            .into_iter()
            .flat_map(|route| {
                TIERS.into_iter().map(move |tier| {
                    krea_request_scoped_production_calibration_fingerprint(route, tier)
                        .expect("every shipped (route, tier) cell has a production identity")
                })
            })
            .collect();
        assert_eq!(set.len(), ROUTES.len() * TIERS.len());
        set
    }

    #[test]
    fn every_request_scoped_cell_publishes_its_own_production_identity_keyed_on_the_artifact() {
        let mut seen: std::collections::BTreeMap<String, (&str, Option<Quant>)> =
            Default::default();
        for route in ROUTES {
            for tier in TIERS {
                let tmp = tempfile::tempdir().unwrap();
                let spec = snapshot_at_tier(tmp.path(), tier);
                let fingerprint = published(route, &spec).unwrap_or_else(|| {
                    panic!("{route}/{tier:?} must publish a production identity")
                });
                assert_eq!(
                    fingerprint,
                    format!(
                        "{}-{}-cuda-staged-residency-v1",
                        route.replace('_', "-"),
                        tier_token(tier)
                    ),
                    "{route}/{tier:?}"
                );
                gen_core::validate_calibration_fingerprint(&fingerprint).unwrap();

                // THE load-bearing property: the key is the tier on disk, not the request knob. A
                // `Dir` load accepts `quantize` as a recipe-only no-op and the SceneWorks worker
                // forwards a default tier regardless of the artifact, so a request-keyed identity
                // would file three different artifacts under one string.
                for requested in [Some(Quant::Q4), Some(Quant::Q8)] {
                    let mut misrequested = spec.clone();
                    misrequested.quantize = requested;
                    assert_eq!(
                        published(route, &misrequested).as_deref(),
                        Some(fingerprint.as_str()),
                        "{route}/{tier:?}: a {requested:?} request must not relabel the artifact"
                    );
                }

                assert!(
                    seen.insert(fingerprint.clone(), (route, tier)).is_none(),
                    "{route}/{tier:?} collides with {:?} on '{fingerprint}'",
                    seen.get(&fingerprint)
                );
            }
        }
        assert_eq!(seen.len(), ROUTES.len() * TIERS.len());
        assert_eq!(
            seen.keys().cloned().collect::<BTreeSet<_>>(),
            production_identities()
        );
    }

    #[test]
    fn the_three_request_scoped_routes_never_share_an_identity_at_the_same_tier() {
        for tier in TIERS {
            let tmp = tempfile::tempdir().unwrap();
            let spec = snapshot_at_tier(tmp.path(), tier);
            let per_route: Vec<String> = ROUTES
                .into_iter()
                .map(|route| published(route, &spec).unwrap())
                .collect();
            assert_eq!(
                per_route.iter().collect::<BTreeSet<_>>().len(),
                ROUTES.len(),
                "{tier:?}: raw/edit/turbo-edit must be distinguishable: {per_route:?}"
            );
        }
    }

    #[test]
    fn the_validated_production_path_carries_the_same_cell_identity() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = snapshot_at_tier(tmp.path(), None);
        for route in ROUTES {
            let contract =
                validated_krea_request_scoped_memory_strategy_contract(route, &spec).unwrap();
            assert_eq!(
                contract.calibration.as_ref().unwrap().fingerprint,
                krea_request_scoped_production_calibration_fingerprint(route, None).unwrap(),
                "{route}"
            );
            assert!(contract.conformance_errors().is_empty(), "{route}");
        }
    }

    #[test]
    fn turbo_and_control_keep_the_bound_measured_identities_they_already_published() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/krea".into()));
        let turbo = build_krea_turbo_memory_strategy_contract(&spec);
        // sc-22735 fix pass. The SHARED builder publishes nothing: it serves the weights-free
        // surface as well as the validated load, and a surface that resolves no snapshot cannot
        // prove which of the three tiers it is describing.
        assert!(
            turbo.calibration.is_none(),
            "the shared turbo builder must not name a cell it cannot prove"
        );
        // The measured cell is q4 and ONLY q4, and it keeps its string byte-identical — the
        // SceneWorks anchor `krea_2_turbo:candle:q4` is bound by exactly this literal.
        assert_eq!(
            krea_turbo_production_calibration_fingerprint(Some(Quant::Q4)).unwrap(),
            TURBO_MEMORY_CALIBRATION_FINGERPRINT
        );
        assert_eq!(
            TURBO_MEMORY_CALIBRATION_FINGERPRINT, "krea-turbo-cuda-phase-curves-v1",
            "the SceneWorks anchor plan and the packaged krea_2_turbo candle q4 record name this"
        );
        // The two unmeasured tiers name their own cells, so a bf16 or q8 capture can never be read
        // back as authority for the measured one.
        let bf16 = krea_turbo_production_calibration_fingerprint(None).unwrap();
        let q8 = krea_turbo_production_calibration_fingerprint(Some(Quant::Q8)).unwrap();
        for other in [&bf16, &q8] {
            assert_ne!(
                other, TURBO_MEMORY_CALIBRATION_FINGERPRINT,
                "an unmeasured turbo tier must not republish the measured q4 key"
            );
        }
        assert_ne!(
            bf16, q8,
            "the two unmeasured turbo tiers are distinct cells"
        );
        // A tier this lane does not ship gets no identity rather than another cell's.
        assert_eq!(
            krea_turbo_production_calibration_fingerprint(Some(Quant::Nvfp4)),
            None
        );
        assert_eq!(
            turbo.load_shape,
            gen_core::LoadShape::DeferredMaterialization
        );

        let control = build_krea_control_memory_strategy_contract(&spec).unwrap();
        assert_eq!(
            control.calibration.as_ref().unwrap().fingerprint,
            CONTROL_MEMORY_CALIBRATION_FINGERPRINT
        );
        assert_eq!(
            CONTROL_MEMORY_CALIBRATION_FINGERPRINT,
            "sc-16013-krea-control-direct-1024-v1"
        );

        let production = production_identities();
        for bound in [
            TURBO_MEMORY_CALIBRATION_FINGERPRINT,
            CONTROL_MEMORY_CALIBRATION_FINGERPRINT,
        ] {
            assert!(
                !production.contains(bound),
                "the request-scoped split must not reach into '{bound}'"
            );
            assert!(!bound.starts_with(REQUEST_SCOPED_STATIC_BEHAVIOR_FINGERPRINT));
        }
    }

    #[test]
    fn weights_free_declarations_are_disjoint_from_every_production_identity() {
        let production = production_identities();
        let surfaces = gen_core::candle_memory_contract_surface_specs();
        assert!(!surfaces.is_empty());
        let mut every_route = BTreeSet::new();
        for route_id in [KREA_2_RAW_ID, KREA_2_EDIT_ID, KREA_2_TURBO_EDIT_ID] {
            let route = route_for_request_scoped_id(route_id).unwrap();
            let mut per_route = BTreeSet::new();
            for surface in &surfaces {
                let contract = route
                    .derive_memory_contract(
                        &surface.spec,
                        gen_core::RouteMemoryDerivationMode::WeightsFree {
                            resolved_tier: Some(surface.resolved_artifact_tier()),
                        },
                    )
                    .unwrap();
                let fingerprint = contract.calibration.as_ref().unwrap().fingerprint.clone();
                assert!(
                    fingerprint.starts_with(REQUEST_SCOPED_STATIC_BEHAVIOR_FINGERPRINT),
                    "{route_id}: '{fingerprint}' is outside the registry-behavior namespace"
                );
                assert!(
                    !production.contains(&fingerprint),
                    "{route_id}: weights-free surface republished production identity '{fingerprint}'"
                );
                assert_eq!(
                    fingerprint,
                    format!(
                        "{REQUEST_SCOPED_STATIC_BEHAVIOR_FINGERPRINT}-{}-{}",
                        route_id.replace('_', "-"),
                        tier_token(
                            request_scoped_surface_tier(surface.resolved_artifact_tier()).unwrap()
                        )
                    )
                );
                assert!(contract.conformance_errors().is_empty(), "{route_id}");
                assert_eq!(
                    route
                        .weights_free_memory_contract(&surface.spec)
                        .unwrap()
                        .calibration
                        .unwrap()
                        .fingerprint,
                    fingerprint
                );
                per_route.insert(fingerprint);
            }
            assert_eq!(
                per_route.len(),
                TIERS.len(),
                "{route_id}: the three declared surface tiers must be distinguishable: {per_route:?}"
            );
            every_route.extend(per_route);
        }
        assert_eq!(every_route.len(), ROUTES.len() * TIERS.len());

        for route_id in ROUTES {
            let route = route_for_request_scoped_id(route_id).unwrap();
            for tier in TIERS {
                let mut witness = LoadSpec::new(WeightsSource::Dir(
                    "/__sceneworks_memory_contract_surface__".into(),
                ));
                witness.quantize = tier;
                let fingerprint = route
                    .weights_free_memory_contract(&witness)
                    .unwrap()
                    .calibration
                    .unwrap()
                    .fingerprint;
                assert!(!production.contains(&fingerprint), "{route_id}/{tier:?}");
                assert!(every_route.contains(&fingerprint), "{route_id}/{tier:?}");
            }
        }
    }

    #[test]
    fn nvfp4_has_no_request_scoped_identity_on_either_side_of_the_split() {
        for route in ROUTES {
            assert!(krea_request_scoped_production_calibration_fingerprint(
                route,
                Some(Quant::Nvfp4)
            )
            .is_none());
            assert!(
                krea_request_scoped_static_behavior_fingerprint(route, Some(Quant::Nvfp4))
                    .is_none()
            );
        }
        assert!(
            request_scoped_surface_tier(gen_core::MemoryContractSurfaceTier::Nvfp4).is_none(),
            "the NVFP4 surface refusal must stay"
        );
        for foreign in [KREA_2_TURBO_ID, "krea_2_turbo_control", "krea_2_raw_typo"] {
            assert!(
                krea_request_scoped_production_calibration_fingerprint(foreign, None).is_none()
            );
            assert!(krea_request_scoped_static_behavior_fingerprint(foreign, None).is_none());
        }
    }

    #[test]
    fn an_unprovable_artifact_tier_withholds_the_identity_without_failing_the_contract() {
        // An unsupported packed width: the marker is present and readable, and names a tier this
        // lane has never measured.
        let unsupported = tempfile::tempdir().unwrap();
        let spec = snapshot_at_tier(unsupported.path(), Some(Quant::Q4));
        std::fs::write(
            unsupported.path().join("transformer").join("config.json"),
            br#"{"quantization": {"bits": 5, "group_size": 64}}"#,
        )
        .unwrap();

        // A malformed marker: present but not JSON.
        let corrupt = tempfile::tempdir().unwrap();
        let corrupt_spec = snapshot_at_tier(corrupt.path(), None);
        std::fs::write(
            corrupt.path().join("transformer").join("config.json"),
            b"{ not json",
        )
        .unwrap();

        // The INT8-ConvRot single-file DiT: a rotated artifact that is none of the three tiers.
        let convrot = tempfile::tempdir().unwrap();
        let mut convrot_spec = snapshot_at_tier(convrot.path(), None);
        convrot_spec.components.insert(
            KREA_CONVROT_DIT_COMPONENT.to_owned(),
            WeightsSource::File(convrot.path().join("krea2_int8_convrot.safetensors")),
        );

        // An imported single file with no base snapshot: nothing to read the marker from.
        let imported = tempfile::tempdir().unwrap();
        let native = imported.path().join("imported.safetensors");
        std::fs::write(&native, b"pinned source fixture").unwrap();
        let imported_spec = LoadSpec::new(WeightsSource::File(native));

        for (label, spec) in [
            ("unsupported packed width", &spec),
            ("corrupt packed marker", &corrupt_spec),
            ("convrot single-file DiT", &convrot_spec),
            ("imported file without a base snapshot", &imported_spec),
        ] {
            for route in ROUTES {
                let contract = derive_production_request_scoped(route, spec);
                assert!(
                    contract.calibration.is_none(),
                    "{route}: {label} must withhold the identity, not fabricate one"
                );
                assert!(contract.conformance_errors().is_empty(), "{route}: {label}");
                assert_eq!(
                    contract
                        .capability(gen_core::MemoryStrategy::StagedResidency)
                        .unwrap()
                        .support,
                    gen_core::MemoryStrategySupport::Implemented,
                    "{route}: {label}: the structural declaration still stands"
                );
            }
        }
    }
}

#[cfg(test)]
mod explicit_registry_tests {
    fn imported_file_spec() -> (tempfile::TempDir, candle_gen::gen_core::LoadSpec) {
        let tmp = tempfile::tempdir().unwrap();
        let dit = tmp.path().join("imported.safetensors");
        std::fs::write(&dit, b"pinned source fixture").unwrap();
        let base = tmp.path().join("base");
        gen_core_testkit::write_encoder_contract_fixture(
            &base.join("text_encoder"),
            super::ENCODER_CONTRACT,
        )
        .unwrap();
        let spec =
            candle_gen::gen_core::LoadSpec::new(candle_gen::gen_core::WeightsSource::File(dit))
                .with_component(
                    candle_gen::gen_core::BASE_SNAPSHOT_COMPONENT,
                    candle_gen::gen_core::WeightsSource::Dir(base),
                );
        (tmp, spec)
    }

    #[test]
    fn every_registered_file_route_rejects_identity_and_accepts_a_valid_selected_encoder() {
        let registry = super::provider_registry().unwrap();
        let (tmp, base_spec) = imported_file_spec();
        for id in [
            "krea_2_turbo",
            "krea_2_raw",
            "krea_2_edit",
            "krea_2_turbo_edit",
        ] {
            let mut identity = base_spec.clone();
            identity.identity = Some(candle_gen::gen_core::IdentityWeights::default());
            let error = registry
                .load(id, &identity)
                .err()
                .expect("identity field must be rejected")
                .to_string();
            assert!(error.contains("identity"), "{id}: {error}");

            let external = tmp.path().join(format!("{id}-external-te"));
            gen_core_testkit::write_encoder_contract_fixture(&external, super::ENCODER_CONTRACT)
                .unwrap();
            let mut text_encoder = base_spec.clone();
            text_encoder.text_encoder = Some(candle_gen::gen_core::WeightsSource::Dir(external));
            registry
                .load(id, &text_encoder)
                .unwrap_or_else(|error| panic!("{id}: valid selected encoder rejected: {error}"));
        }
    }

    #[test]
    fn explicit_catalog_has_stable_surface() {
        let registry = super::provider_registry().unwrap();
        let explicit_generators: Vec<String> = registry
            .generators()
            .map(|registration| (registration.descriptor)().id.to_string())
            .collect();
        let explicit_trainers: Vec<String> = registry
            .trainers()
            .map(|registration| (registration.descriptor)().id.to_string())
            .collect();

        assert_eq!(
            explicit_generators,
            [
                "krea_2_turbo",
                "krea_2_raw",
                "krea_2_edit",
                "krea_2_turbo_edit",
                "krea_2_turbo_control"
            ]
        );
        assert_eq!(explicit_trainers, ["krea_2_raw", "krea_2_control"]);
        assert_eq!(
            registry.provider_encoder_contract(super::KREA_2_TURBO_ID),
            Some(super::ENCODER_CONTRACT)
        );
        assert_eq!(
            registry.provider_encoder_contract("krea_2_turbo_control"),
            Some(super::ENCODER_CONTRACT)
        );
        assert_eq!(
            registry.provider_encoder_contract("krea_2_control_typo"),
            None
        );

        let spec = candle_gen::gen_core::LoadSpec::new(candle_gen::gen_core::WeightsSource::Dir(
            "/nonexistent".into(),
        ));
        #[cfg(feature = "cuda")]
        {
            let production_tmp = tempfile::tempdir().unwrap();
            gen_core_testkit::write_multimodal_encoder_contract_fixture(
                &production_tmp.path().join("text_encoder"),
                super::ENCODER_CONTRACT,
                super::VISION_ENCODER_CONTRACT,
            )
            .unwrap();
            let production_spec = candle_gen::gen_core::LoadSpec::new(
                candle_gen::gen_core::WeightsSource::Dir(production_tmp.path().to_path_buf()),
            );
            let contract = registry
                .memory_strategy_contract(super::KREA_2_TURBO_ID, &production_spec)
                .unwrap()
                .expect("Krea Turbo must register its CUDA memory-strategy contract");
            assert_eq!(
                contract.calibration.as_ref().unwrap().fingerprint,
                "krea-2-turbo-bf16-cuda-phase-curves-v1"
            );
            assert_eq!(contract.strategies.len(), 5);
            assert!(contract.strategies.iter().all(|capability| matches!(
                capability.support,
                candle_gen::gen_core::MemoryStrategySupport::Implemented
            )));
            gen_core_testkit::check_memory_strategy_contract(&contract).unwrap();

            let control_contract = registry
                .memory_strategy_contract("krea_2_turbo_control", &spec)
                .unwrap()
                .expect("Krea control must register its CUDA memory-strategy contract");
            assert_eq!(
                control_contract.calibration.as_ref().unwrap().fingerprint,
                "sc-16013-krea-control-direct-1024-v1"
            );
            // The registered Control route implements its native block window,
            // as checked independently by the executable-surface regression.
            assert_eq!(
                control_contract
                    .capability(candle_gen::gen_core::MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .support,
                candle_gen::gen_core::MemoryStrategySupport::Implemented
            );
            gen_core_testkit::check_memory_strategy_contract(&control_contract).unwrap();

            for provider_id in [
                super::KREA_2_RAW_ID,
                super::KREA_2_EDIT_ID,
                super::KREA_2_TURBO_EDIT_ID,
            ] {
                let contract = registry
                    .memory_strategy_contract(provider_id, &production_spec)
                    .unwrap()
                    .unwrap_or_else(|| {
                        panic!("{provider_id} must register its CUDA memory-strategy contract")
                    });
                // A production load: the dense fixture snapshot proves the bf16 cell, and the
                // identity names that route and that tier alone.
                assert_eq!(
                    contract.calibration.as_ref().unwrap().fingerprint,
                    super::krea_request_scoped_production_calibration_fingerprint(
                        provider_id,
                        None
                    )
                    .unwrap(),
                    "{provider_id}"
                );
                for strategy in candle_gen::gen_core::MemoryStrategy::ALL {
                    let expected = matches!(
                        strategy,
                        candle_gen::gen_core::MemoryStrategy::Resident
                            | candle_gen::gen_core::MemoryStrategy::StagedResidency
                    );
                    assert_eq!(
                        contract.capability(strategy).unwrap().support
                            == candle_gen::gen_core::MemoryStrategySupport::Implemented,
                        expected,
                        "{provider_id}: {strategy:?}"
                    );
                }
                gen_core_testkit::check_memory_strategy_contract(&contract).unwrap();
            }
        }
        #[cfg(not(feature = "cuda"))]
        {
            for provider_id in [
                super::KREA_2_TURBO_ID,
                super::KREA_2_RAW_ID,
                super::KREA_2_EDIT_ID,
                super::KREA_2_TURBO_EDIT_ID,
            ] {
                assert!(
                    registry
                        .memory_strategy_contract(provider_id, &spec)
                        .unwrap()
                        .is_none(),
                    "{provider_id} must not register a CUDA contract without the CUDA feature"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn write_valid_text_encoder(root: &Path) {
        gen_core_testkit::write_multimodal_encoder_contract_fixture(
            &root.join("text_encoder"),
            ENCODER_CONTRACT,
            VISION_ENCODER_CONTRACT,
        )
        .unwrap();
    }

    fn valid_directory_spec(root: &Path) -> LoadSpec {
        write_valid_text_encoder(root);
        LoadSpec::new(WeightsSource::Dir(root.to_path_buf()))
    }

    fn valid_imported_spec(root: &Path, name: &str) -> LoadSpec {
        write_valid_text_encoder(root);
        let native = root.join(name);
        std::fs::write(&native, b"pinned source fixture").unwrap();
        LoadSpec::new(WeightsSource::File(native)).with_component(
            BASE_SNAPSHOT_COMPONENT,
            WeightsSource::Dir(root.to_path_buf()),
        )
    }

    /// The published Krea-2 Turbo `transformer/config.json` axes the loader actually reads through
    /// [`config::Krea2Config::from_snapshot`], plus the `model_index.json` that carries
    /// `patch_size`. `num_layers` is a parameter so a drifting snapshot can be exercised.
    fn write_reference_dit_config(root: &Path, num_layers: usize) {
        std::fs::create_dir_all(root.join("transformer")).unwrap();
        std::fs::write(
            root.join("transformer").join("config.json"),
            serde_json::to_vec(&serde_json::json!({
                "num_attention_heads": 48,
                "attention_head_dim": 128,
                "num_key_value_heads": 12,
                "num_layers": num_layers,
                "in_channels": 64,
                "intermediate_size": 16384,
                "axes_dims_rope": [32, 48, 48],
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(root.join("model_index.json"), br#"{"patch_size": 2}"#).unwrap();
    }

    #[test]
    fn architecture_facts_match_the_loader_config_and_pass_conformance() {
        let fixture = tempfile::tempdir().unwrap();
        write_reference_dit_config(fixture.path(), 28);
        let spec = LoadSpec::new(WeightsSource::Dir(fixture.path().to_path_buf()));

        let expected = gen_core::MemoryArchitectureFacts {
            attention_heads: Some(48),
            head_dim: Some(128),
            transformer_blocks: Some(28),
            patch_size: Some(2),
            latent_channels: Some(16),
            vae_spatial_scale: Some(8),
            // Structurally absent: the reused Qwen-Image `AutoencoderKLQwenImage` decodes exactly
            // one frame per image here, so Krea has no frames-per-latent axis to declare.
            vae_temporal_scale: None,
            activation_dtype_width: Some(2),
            attention_score_budget_elements: Some(candle_gen::ATTN_SCORES_BUDGET as u64),
        };

        let turbo = build_krea_turbo_memory_strategy_contract(&spec);
        assert_eq!(turbo.architecture_facts, expected);
        gen_core_testkit::assert_memory_contract_facts_conform(&turbo);

        let raw = route_raw()
            .derive_memory_contract_with_overrides(
                &spec,
                gen_core::RouteMemoryDerivationMode::Production,
                gen_core::RouteMemoryRuntimeFacts {
                    calibration_override: Some(krea_request_scoped_production_calibration(
                        KREA_2_RAW_ID,
                        &spec,
                    )),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(raw.architecture_facts, expected);
        gen_core_testkit::assert_memory_contract_facts_conform(&raw);

        let control = build_krea_control_memory_strategy_contract_for_tier(None, &spec);
        assert_eq!(control.architecture_facts, expected);
        gen_core_testkit::assert_memory_contract_facts_conform(&control);

        // The axes are READ, not asserted: a snapshot declaring a different trunk publishes it.
        let drifted = tempfile::tempdir().unwrap();
        write_reference_dit_config(drifted.path(), 24);
        let drifted_spec = LoadSpec::new(WeightsSource::Dir(drifted.path().to_path_buf()));
        assert_eq!(
            build_krea_turbo_memory_strategy_contract(&drifted_spec)
                .architecture_facts
                .transformer_blocks,
            Some(24)
        );

        // The registry's weights-free surface names a sentinel that is not on disk: nothing about
        // the pipeline is resolved there, so every axis stays undeclared.
        let weights_free = LoadSpec::new(WeightsSource::Dir(
            "/__sceneworks_memory_contract_surface__".into(),
        ));
        assert!(build_krea_turbo_memory_strategy_contract(&weights_free)
            .architecture_facts
            .is_empty());
        assert!(route_raw()
            .weights_free_memory_contract(&weights_free)
            .unwrap()
            .architecture_facts
            .is_empty());
        assert!(
            weights_free_krea_control_memory_strategy_contract(&weights_free)
                .unwrap()
                .architecture_facts
                .is_empty()
        );
    }

    /// Header-only safetensors, for fixtures whose subject is tensor geometry rather than values.
    fn write_tensors(path: &Path, tensors: &[(&str, &str, &[usize])]) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut header = serde_json::Map::new();
        let mut offset = 0_u64;
        for &(name, dtype, shape) in tensors {
            let width = match dtype {
                "U8" | "F8_E4M3" => 1_u64,
                "BF16" | "F16" => 2,
                "F32" | "U32" => 4,
                other => panic!("unhandled fixture dtype {other}"),
            };
            let bytes = shape.iter().product::<usize>() as u64 * width;
            header.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, offset + bytes],
                }),
            );
            offset += bytes;
        }
        let mut json = serde_json::to_vec(&header).unwrap();
        while !json.len().is_multiple_of(8) {
            json.push(b' ');
        }
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend(json);
        bytes.extend(vec![0_u8; offset as usize]);
        std::fs::write(path, bytes).unwrap();
    }

    /// Feature-end review (SC-22667, E2). `load_from_native_dit_file` routes a single-file DiT
    /// import through a **resident turnkey snapshot** precisely because the single file omits the
    /// DiT architecture config — so the axes on that route are read from disk exactly as they are on
    /// a snapshot load, from the `BASE_SNAPSHOT_COMPONENT` directory.
    ///
    /// Mutation that fails this: narrowing `materialized_snapshot_root` back to
    /// `architecture_facts::snapshot_root(spec)`, which sees a `WeightsSource::File` and publishes
    /// `MemoryArchitectureFacts::default()` — every axis `None` on a fully materialized load.
    #[test]
    fn a_single_file_import_publishes_the_base_snapshots_architecture_axes() {
        let fixture = tempfile::tempdir().unwrap();
        write_reference_dit_config(fixture.path(), 28);
        let imported = valid_imported_spec(fixture.path(), "kreamania_variant5.safetensors");

        let facts = build_krea_turbo_memory_strategy_contract(&imported).architecture_facts;
        assert!(
            facts.has_declared_architecture_axis(),
            "the base snapshot supplies the geometry this route loads"
        );
        assert_eq!(facts.attention_heads, Some(48));
        assert_eq!(facts.head_dim, Some(128));
        assert_eq!(facts.transformer_blocks, Some(28));
        assert_eq!(facts.patch_size, Some(2));
        // The decoder axes are the reused Qwen-Image constants either way.
        assert_eq!(facts.latent_channels, Some(16));
        assert_eq!(facts.vae_spatial_scale, Some(8));

        // A single-file spec with NO base snapshot resolves nothing and declares nothing.
        let bare = LoadSpec::new(WeightsSource::File(
            fixture.path().join("kreamania_variant5.safetensors"),
        ));
        assert!(build_krea_turbo_memory_strategy_contract(&bare)
            .architecture_facts
            .is_empty());
    }

    /// Feature-end review (SC-22667, E1). Every loaded Krea contract used to publish
    /// `MemoryAssetFacts::default()` — all zeros — including the request-scoped routes whose formula
    /// declares `MemoryFormulaVariable::AssetBytes`. A validated load now publishes the per-component
    /// decomposition at the widths the loader opens each component in.
    ///
    /// Mutation that fails this: dropping the `contract.asset_facts = loaded_asset_facts(…)` stamp
    /// from `validated_krea_turbo_memory_strategy_contract`, which restores the all-zero facts.
    #[test]
    fn a_validated_load_publishes_its_per_component_decomposition() {
        let fixture = tempfile::tempdir().unwrap();
        let root = fixture.path();
        let spec = valid_directory_spec(root);
        write_reference_dit_config(root, 28);
        write_tensors(
            &root.join("transformer/model.safetensors"),
            &[("img_in.weight", "BF16", &[64, 64])],
        );
        // The reused Qwen-Image autoencoder ships bf16 and is opened f32.
        write_tensors(
            &root.join("vae/model.safetensors"),
            &[("decoder.conv_out.weight", "BF16", &[8, 8])],
        );

        let contract = validated_krea_turbo_memory_strategy_contract(&spec).unwrap();
        let facts = contract.asset_facts;
        assert_eq!(facts.transformer_bytes, 4_096 * 2, "the DiT is opened bf16");
        assert_eq!(
            facts.decoder_bytes,
            64 * 4,
            "the autoencoder is opened f32; its shards weigh half this"
        );
        assert!(
            facts.conditioning_bytes > 0,
            "the validated encoder source is priced"
        );
        assert_eq!(
            facts.base_bytes,
            facts.conditioning_bytes + facts.transformer_bytes + facts.decoder_bytes
        );
        gen_core_testkit::check_memory_contract_asset_facts(&contract)
            .unwrap_or_else(|errors| panic!("{errors:?}"));

        // The request-scoped routes carry the same decomposition, and their formula declares
        // `AssetBytes` — the variable that was never supplied before.
        let raw =
            validated_krea_request_scoped_memory_strategy_contract(KREA_2_RAW_ID, &spec).unwrap();
        assert_eq!(raw.asset_facts, facts);
        assert!(raw
            .formula
            .uses(gen_core::MemoryFormulaVariable::AssetBytes));
        gen_core_testkit::check_memory_contract_asset_facts(&raw)
            .unwrap_or_else(|errors| panic!("{errors:?}"));

        // The weights-free surface resolves no snapshot and still declares nothing.
        let weights_free = LoadSpec::new(WeightsSource::Dir(
            "/__sceneworks_memory_contract_surface__".into(),
        ));
        assert_eq!(
            weights_free_krea_turbo_memory_strategy_contract(&weights_free)
                .unwrap()
                .asset_facts,
            gen_core::MemoryAssetFacts::default()
        );
    }

    /// The `vae/` shard every fixture below ships: the decode path (`post_quant_conv` + `decoder.*`,
    /// 80 values) and the encoder half (`encoder.*` + `quant_conv`, 80 values), all bf16 on disk.
    fn write_full_vae(root: &Path) {
        write_tensors(
            &root.join("vae/model.safetensors"),
            &[
                ("decoder.conv_out.weight", "BF16", &[8, 8]),
                ("post_quant_conv.weight", "BF16", &[4, 4]),
                ("encoder.conv_in.weight", "BF16", &[8, 8]),
                ("quant_conv.weight", "BF16", &[4, 4]),
            ],
        );
    }

    /// Re-stamp the testkit fixture's `language_model.*` tensors from F16 to **BF16** — the dtype the
    /// shipping Krea snapshot stores its TE in, and the one `TE_STORE_PROBE` halves the store for.
    /// Without this every language tensor reads F16, `te_store_width` answers the f32 fail-safe (4),
    /// and a vision tower priced at `te_width` is indistinguishable from one priced at `VISION_WIDTH`.
    ///
    /// Only the header changes (F16 and BF16 are both 2 bytes per element): the header is rewritten
    /// at the front of the file, the sparse zero payload shifts by the header's growth, and the file
    /// is extended by the same amount so every `data_offsets` range still lands inside it.
    fn restamp_language_store_bf16(root: &Path) {
        use std::io::{Read, Seek, SeekFrom, Write};

        let path = root.join("text_encoder").join("model.safetensors");
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let mut len = [0_u8; 8];
        file.read_exact(&mut len).unwrap();
        let old_len = u64::from_le_bytes(len) as usize;
        let mut encoded = vec![0_u8; old_len];
        file.read_exact(&mut encoded).unwrap();
        let mut header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&encoded).unwrap();
        for (name, entry) in header.iter_mut() {
            if name.starts_with("language_model.")
                && entry.get("dtype").and_then(|dtype| dtype.as_str()) == Some("F16")
            {
                entry["dtype"] = serde_json::json!("BF16");
            }
        }
        let encoded = serde_json::to_vec(&header).unwrap();
        assert!(
            encoded.len() >= old_len,
            "the re-stamp only grows the header"
        );
        let total = file.metadata().unwrap().len();
        file.seek(SeekFrom::Start(0)).unwrap();
        file.write_all(&(encoded.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&encoded).unwrap();
        file.set_len(total + (encoded.len() - old_len) as u64)
            .unwrap();
    }

    /// Feature-end review (SC-22667). Two width corrections on the generation routes:
    ///
    /// * the Qwen-Image autoencoder is priced **by name**, with the `encoder.*` / `quant_conv`
    ///   subtree separated from the `post_quant_conv` / `decoder.*` decode path, and charged on the
    ///   routes whose heavy loaders materialize it (`vae_encoder_materialized` — every route, see
    ///   its doc for the four loader sites);
    /// * the Edit-only Qwen3-VL vision tower is priced at `crate::vision::VISION_DTYPE` (f32), not at the
    ///   TE's probed store width: the Edit delta over Turbo is exactly 4 bytes per stored element.
    ///
    /// Mutations that fail this: charging the vision headers at `te_width` (the Edit delta halves
    /// to 2 bytes per element); a `VISION_WIDTH` that drifts from `VISION_DTYPE`; and a
    /// `vae_tensor_is_encoder_only` that matches `post_quant_conv` (the decode-only figure drops
    /// to 64 values).
    #[test]
    fn the_vision_tower_is_priced_f32_and_the_autoencoder_by_name() {
        assert_eq!(
            VISION_WIDTH,
            crate::vision::VISION_DTYPE.size_in_bytes() as u64,
            "VISION_WIDTH must be the vision loader's own dtype"
        );

        let fixture = tempfile::tempdir().unwrap();
        let root = fixture.path();
        let spec = valid_directory_spec(root);
        write_reference_dit_config(root, 28);
        write_tensors(
            &root.join("transformer/model.safetensors"),
            &[("img_in.weight", "BF16", &[64, 64])],
        );
        write_full_vae(root);
        restamp_language_store_bf16(root);

        // The name split: the encoder half is exactly the tensors `QwenVaeEncoder::new` reads.
        assert!(vae_tensor_is_encoder_only("encoder.conv_in.weight"));
        assert!(vae_tensor_is_encoder_only("quant_conv.weight"));
        assert!(!vae_tensor_is_encoder_only("post_quant_conv.weight"));
        assert!(!vae_tensor_is_encoder_only("decoder.conv_out.weight"));
        let vae_headers = gen_core::safetensors_path_tensor_headers(root.join("vae")).unwrap();
        let decode_only = vae_headers
            .iter()
            .filter(|header| !vae_tensor_is_encoder_only(&header.name))
            .map(|header| header.element_count().unwrap())
            .sum::<u64>();
        assert_eq!(decode_only, 64 + 16);

        let turbo = validated_krea_turbo_memory_strategy_contract(&spec).unwrap();
        assert_eq!(
            turbo.asset_facts.decoder_bytes,
            (64 + 16 + 64 + 16) * VAE_WIDTH,
            "the whole autoencoder, opened f32, on a route whose staged heavy twin builds the encoder"
        );

        // The Edit route adds the vision tower and nothing else to conditioning, at 4 B/element.
        let edit =
            validated_krea_request_scoped_memory_strategy_contract(KREA_2_EDIT_ID, &spec).unwrap();
        let encoder_source = ENCODER_CONTRACT.source_for_load(&spec, root).unwrap();
        // The premise that makes the delta assertion discriminating: this snapshot's TE store is
        // bf16, so the TE width is 2 and only a tower priced at its own f32 dtype reaches 4.
        let language = encoder_source
            .materialized_language_tensor_headers(&ENCODER_CONTRACT)
            .unwrap();
        assert_eq!(
            te_store_width(&language),
            2,
            "the fixture's TE store is bf16"
        );
        let vision = encoder_source
            .materialized_vision_tensor_headers(&VISION_ENCODER_CONTRACT, &ENCODER_CONTRACT)
            .unwrap();
        let vision_elements = vision
            .iter()
            .map(|header| header.element_count().unwrap())
            .sum::<u64>();
        let vision_stored = vision.iter().map(|header| header.data_bytes).sum::<u64>();
        assert!(
            vision_elements > 0,
            "the multimodal fixture ships a vision tower"
        );
        assert_eq!(
            vision_stored,
            vision_elements * 2,
            "the fixture stores the tower at a 2-byte width"
        );
        assert_eq!(
            edit.asset_facts.conditioning_bytes - turbo.asset_facts.conditioning_bytes,
            vision_elements * 4,
            "the Edit delta is 4 bytes per stored element: VISION_DTYPE is f32"
        );
        assert_eq!(
            edit.asset_facts.decoder_bytes,
            turbo.asset_facts.decoder_bytes
        );
        assert_eq!(
            edit.asset_facts.transformer_bytes,
            turbo.asset_facts.transformer_bytes
        );
        gen_core_testkit::check_memory_contract_asset_facts(&edit)
            .unwrap_or_else(|errors| panic!("{errors:?}"));
    }

    /// Feature-end review (SC-22667). A planned single-file native import is priced from the
    /// **compiled plan** under the loader's own residency, not from stored headers through the
    /// `coerce_float` rule:
    ///
    /// * an `F8_E4M3` row uses its stored width on a native host and lands as `DIT_DTYPE`
    ///   on a dense-only host, using 2 bytes per logical element instead of the stored byte;
    /// * an NVFP4 row on a host below the `sm_120` floor decodes dense bf16 over its **logical**
    ///   shape, and on an eligible host stays packed only where Krea's role table serves it W4A4 —
    ///   the Kitchen fixture's block 0 is an edge block, so `Nvfp4Quant::Mixed` demotes it to dense
    ///   bf16 even under a packed residency.
    ///
    /// Mutations that fail this: pricing the native leg with `dit_resident_bytes` (fp8 reads 256,
    /// the NVFP4 nibbles read their stored 2_048 + scale planes); and pricing a Packed row at
    /// `residency.resident_bytes` without consulting the role table (the packed-residency figure
    /// drops below the dense one).
    #[test]
    fn a_planned_native_import_prices_fp8_and_nvfp4_rows_from_the_plan() {
        use candle_gen::logical_weights::CandleCodecResidency;
        use gen_core::checkpoint_codec::ResidencyMode;

        let fixture = tempfile::tempdir().unwrap();

        // ---- fp8: 256 stored bytes, 512 resident ------------------------------------------
        let fp8 = fixture.path().join("kreamania_fp8.safetensors");
        write_tensors(
            &fp8,
            &[(
                "model.diffusion_model.blocks.0.attn.wq.weight",
                "F8_E4M3",
                &[16, 16],
            )],
        );
        assert_eq!(
            dit_resident_bytes(&fp8).unwrap(),
            256,
            "the stored-width rule (the figure under review)"
        );
        assert_eq!(
            native_dit_resident_bytes(&fp8, None, &CandleCodecResidency::DENSE).unwrap(),
            256 * DIT_WIDTH,
            "the plan's dense decode of an fp8 row lands bf16"
        );
        let native = CandleCodecResidency {
            fp8_e4m3_native: true,
            nvfp4_native: false,
            mxfp8_native: false,
        };
        assert_eq!(
            native_dit_resident_bytes(&fp8, None, &native).unwrap(),
            256,
            "the native projection keeps its stored codes"
        );

        // ---- NVFP4: dense fallback below the floor, role-table demotion above it ------------
        let nvfp4 = fixture.path().join("kreamania_variant7.safetensors");
        crate::testfix::write_kitchen_nvfp4_native_file(&nvfp4);
        let cfg = crate::testfix::kitchen_nvfp4_config();
        // `attn.wq` is `[q_dim = 64, hidden = 64]` logical; `first` is `[64, 16]` f32 on disk.
        let dense_expected = (64 * 64 + 64 * 16) * DIT_WIDTH;
        assert_eq!(
            native_dit_resident_bytes(&nvfp4, Some(&cfg), &CandleCodecResidency::DENSE).unwrap(),
            dense_expected
        );
        let stored = dit_resident_bytes(&nvfp4).unwrap();
        assert!(
            stored < dense_expected,
            "the stored-width rule under-declares the dense fallback ({stored} < {dense_expected})"
        );
        let packed = CandleCodecResidency {
            fp8_e4m3_native: false,
            nvfp4_native: true,
            mxfp8_native: false,
        };
        let prefix = crate::native_mapping::KreaNativeToDiffusersMapping::DIFFUSION_MODEL_PREFIX;
        let mapping = crate::native_mapping::KreaNativeToDiffusersMapping::for_config(prefix, &cfg);
        let plan =
            candle_gen::logical_weights::plan_logical_weights(&nvfp4, &mapping, &packed).unwrap();
        assert!(
            plan.tensors
                .iter()
                .any(|tensor| tensor.residency.mode == ResidencyMode::Packed),
            "the premise: under the packed residency the plan prices the NVFP4 row Packed"
        );
        assert!(
            plan.resident_bytes() < dense_expected,
            "the plan's packed pricing is below the dense figure"
        );
        assert_eq!(
            native_dit_resident_bytes(&nvfp4, Some(&cfg), &packed).unwrap(),
            dense_expected,
            "block 0 is an edge block: `Nvfp4Quant::Mixed` serves it W4A16, dense bf16, so the \
             contract prices what the role table builds rather than what the plan priced"
        );
    }

    /// SW-6135: the memory contract plans a W4A8 tier exactly as the loader does (delegated), prices
    /// its packed projections at their packed bytes, and publishes no measured-tier calibration
    /// identity for it (it is none of the bf16/q8/q4 cells).
    #[test]
    fn native_w4a8_import_prices_its_packed_projections_and_claims_no_calibration_cell() {
        let tmp = tempfile::tempdir().unwrap();
        let (root, w4a8, cfg) = crate::testfix::tiny_native_w4a8_fixture(&tmp);
        let headers = gen_core::safetensors_path_tensor_headers(&w4a8).unwrap();
        let delegation = native_w4a8_delegation(&w4a8, &headers).unwrap();
        assert_eq!(delegation.projections.len(), 1);
        assert!(is_native_w4a8_file(&w4a8));
        let dense = candle_gen::logical_weights::CandleCodecResidency::DENSE;
        let priced = native_dit_resident_bytes(&w4a8, Some(&cfg), &dense).unwrap();
        let plan = native_dit_plan(&w4a8, &headers, Some(&cfg), &dense).unwrap();
        let planned: u64 = plan
            .tensors
            .iter()
            .map(|t| t.shape.iter().product::<usize>() as u64 * DIT_WIDTH)
            .sum();
        assert_eq!(priced, planned + delegation.resident_bytes());

        let spec = LoadSpec::new(WeightsSource::File(w4a8.clone()))
            .with_component(BASE_SNAPSHOT_COMPONENT, WeightsSource::Dir(root.clone()));
        assert_eq!(krea_provable_artifact_tier(&spec, KREA_2_TURBO_ID), None);
        // The same base with an ordinary dense native file still proves the bf16 cell.
        let dense_tmp = tempfile::tempdir().unwrap();
        let (_, dense_file, _) = crate::testfix::tiny_native_transformer_fixture(&dense_tmp);
        assert!(!is_native_w4a8_file(&dense_file));
    }

    /// SW-6135 review (PR #1526): an adapter-free Turbo File load of a resident-only native tier
    /// (W4A8, Kitchen NVFP4) with Sequential offload and DeferredMaterialization — the advertised
    /// `StagedResidency` shape — must NOT arm the native block loader implicitly. `build()` passes
    /// `native_file_streamable` straight into the sequential heavy phase, so a `true` here routed
    /// every ordinary staged W4A8/NVFP4 generation into the loader's "require resident" refusal
    /// *after* conditioning. The DiT now loads resident inside the sequential heavy phase; only an
    /// explicit `stream_transformer_blocks` request is refused, typed, at request admission.
    ///
    /// Mutation: drop the `resident_only_native_tier` arm from `native_file_streamable` and the
    /// first assertion goes red for both tiers; drop the NVFP4 plan arm from the classifier and the
    /// NVFP4 rows go red; drop the tier arm from `validate_native_file_transformer_request` and the
    /// refusal-reason assertion goes red (the generic eligibility text names no tier).
    #[test]
    fn resident_only_native_tiers_stage_resident_not_implicitly_block_streamed() {
        let tmp = tempfile::tempdir().unwrap();
        let (root, w4a8, _) = crate::testfix::tiny_native_w4a8_fixture(&tmp);
        let (tiny_nvfp4, _) = crate::testfix::tiny_native_nvfp4_fixture(&tmp);
        let kitchen_nvfp4 = tmp.path().join("kreamania_variant7.safetensors");
        crate::testfix::write_kitchen_nvfp4_native_file(&kitchen_nvfp4);
        let staged = |file: &Path| {
            LoadSpec::new(WeightsSource::File(file.to_path_buf()))
                .with_component(BASE_SNAPSHOT_COMPONENT, WeightsSource::Dir(root.clone()))
                .with_offload_policy(gen_core::OffloadPolicy::Sequential)
                .with_load_shape(gen_core::LoadShape::DeferredMaterialization)
        };
        let staged_only = gen_core::GenerationMemory {
            stage_residency: true,
            ..Default::default()
        };
        let streamed = gen_core::GenerationMemory {
            stage_residency: true,
            stream_transformer_blocks: true,
            ..Default::default()
        };

        for (file, tier) in [
            (&w4a8, ResidentOnlyNativeTier::W4A8),
            (&tiny_nvfp4, ResidentOnlyNativeTier::KitchenNvfp4),
            (&kitchen_nvfp4, ResidentOnlyNativeTier::KitchenNvfp4),
        ] {
            let label = tier.label();
            assert_eq!(resident_only_native_tier(file), Some(tier), "{label}");
            let spec = staged(file);
            assert!(spec.adapters.is_empty() && spec.quantize.is_none());
            assert!(
                !native_file_streamable(KREA_2_TURBO_ID, &spec),
                "an adapter-free staged {label} File load must load its DiT resident, not stream it"
            );
            // Staged residency without block streaming is admitted.
            validate_native_file_transformer_request(KREA_2_TURBO_ID, &spec, staged_only)
                .unwrap_or_else(|e| panic!("staged {label} residency is admitted: {e}"));
            // Explicit block streaming is refused at admission, typed, naming the tier.
            let error = validate_native_file_transformer_request(KREA_2_TURBO_ID, &spec, streamed)
                .expect_err("explicit block streaming of a resident-only tier is refused");
            assert!(matches!(error, gen_core::Error::Unsupported(_)), "{error}");
            assert!(error.to_string().contains(label), "{error}");
        }

        // Control: the same tiny trunk without packed projections keeps the physical stream path.
        let (_, dense_file, _) = crate::testfix::tiny_native_transformer_fixture(&tmp);
        assert_eq!(resident_only_native_tier(&dense_file), None);
        let dense = staged(&dense_file);
        assert!(native_file_streamable(KREA_2_TURBO_ID, &dense));
        validate_native_file_transformer_request(KREA_2_TURBO_ID, &dense, streamed)
            .expect("an eligible dense File load still reaches the physical block streamer");
    }

    #[test]
    fn native_convrot_import_prices_only_the_bias_its_projection_retains() {
        use ::safetensors::tensor::{serialize_to_file, Dtype, TensorView};
        use candle_gen::logical_weights::CandleCodecResidency;

        let fixture = tempfile::tempdir().unwrap();
        let biased = fixture.path().join("biased.safetensors");
        let bias_free = fixture.path().join("bias-free.safetensors");
        let codes = [0_u8; 16 * 64];
        let scales = [1_f32.to_le_bytes(); 16].concat();
        let descriptor = br#"{"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64}"#;
        let dense_weight = [0_u8; 16 * 64 * 2];
        let f32_bias = [0_u8; 16 * 4];
        let make_view = |dtype, shape, bytes| TensorView::new(dtype, shape, bytes).unwrap();
        for (path, has_native_bias) in [(&biased, true), (&bias_free, false)] {
            let mut tensors = vec![
                (
                    "first.weight",
                    make_view(Dtype::I8, vec![16, 64], &codes[..]),
                ),
                (
                    "first.weight_scale",
                    make_view(Dtype::F32, vec![16, 1], &scales[..]),
                ),
                (
                    "first.comfy_quant",
                    make_view(Dtype::U8, vec![descriptor.len()], &descriptor[..]),
                ),
                (
                    "txtmlp.1.weight",
                    make_view(Dtype::BF16, vec![16, 64], &dense_weight[..]),
                ),
                (
                    "txtmlp.1.bias",
                    make_view(Dtype::F32, vec![16], &f32_bias[..]),
                ),
            ];
            if has_native_bias {
                tensors.push(("first.bias", make_view(Dtype::F32, vec![16], &f32_bias[..])));
            }
            serialize_to_file(tensors, None, path).unwrap();
        }

        let native = CandleCodecResidency {
            fp8_e4m3_native: true,
            ..CandleCodecResidency::DENSE
        };
        let dense = CandleCodecResidency::DENSE;
        let ordinary_bias = 16 * DIT_WIDTH;
        let native_bias = 16 * 4;
        let packed_without_native_bias = 16 * 64 + 16 * 4 + 16 * 64 * DIT_WIDTH + ordinary_bias;
        assert_eq!(
            native_dit_resident_bytes(&bias_free, None, &native).unwrap(),
            packed_without_native_bias
        );
        assert_eq!(
            native_dit_resident_bytes(&biased, None, &native).unwrap(),
            packed_without_native_bias + native_bias
        );
        assert!(
            native_dit_resident_bytes(&biased, None, &dense).is_err(),
            "the mapped loader requires native ConvRot execution"
        );

        let biased_baseline = dit_resident_bytes(&biased).unwrap();
        assert_eq!(
            convrot_dit_resident_bytes(&biased, || native).unwrap(),
            biased_baseline + native_bias - ordinary_bias
        );
        assert_eq!(
            convrot_dit_resident_bytes(&biased, || dense).unwrap(),
            biased_baseline
        );
        assert_eq!(
            convrot_dit_resident_bytes(&bias_free, || panic!("bias-free pricing needs no device"))
                .unwrap(),
            dit_resident_bytes(&bias_free).unwrap()
        );
    }

    /// Feature-end review (SC-22667). `krea_2_turbo_control` is a registered memory provider whose
    /// contract was built from `compatibility_default` with no `asset_facts` stamp — the one Krea
    /// route still publishing all-zero component bytes on a materialized load. It now prices what
    /// `control_provider.rs` materializes: the text encoder opened **f32** (`load_control_text`),
    /// the snapshot (or ConvRot) DiT, and the autoencoder encoder-and-decoder (`load_control_heavy`).
    ///
    /// Mutation that fails this: dropping the `contract.asset_facts = control_asset_facts(spec)?`
    /// stamp from `build_krea_control_memory_strategy_contract` (all four fields read 0), or pricing
    /// the control TE at the probed store width (conditioning halves on a bf16 fixture).
    #[test]
    fn the_control_route_publishes_its_materialized_decomposition() {
        let fixture = tempfile::tempdir().unwrap();
        let root = fixture.path();
        let spec = valid_directory_spec(root);
        write_reference_dit_config(root, 28);
        write_tensors(
            &root.join("transformer/model.safetensors"),
            &[("img_in.weight", "BF16", &[64, 64])],
        );
        write_full_vae(root);
        restamp_language_store_bf16(root);

        let control = build_krea_control_memory_strategy_contract(&spec).unwrap();
        let facts = control.asset_facts;
        let language = ENCODER_CONTRACT
            .source_for_load(&spec, root)
            .unwrap()
            .materialized_language_tensor_headers(&ENCODER_CONTRACT)
            .unwrap();
        let language_elements = language
            .iter()
            .map(|header| header.element_count().unwrap())
            .sum::<u64>();
        assert!(language_elements > 0);
        // The generation pipeline probes this bf16 store and opens it at 2 B; the control route's
        // `load_control_text` opens `DType::F32` regardless.
        assert_eq!(
            te_store_width(&language),
            2,
            "the fixture's TE store is bf16"
        );
        assert_eq!(
            validated_krea_turbo_memory_strategy_contract(&spec)
                .unwrap()
                .asset_facts
                .conditioning_bytes,
            language_elements * 2
        );
        assert_eq!(
            facts.conditioning_bytes,
            language_elements * CONTROL_TE_WIDTH,
            "the control text encoder opens f32"
        );
        assert_eq!(facts.transformer_bytes, 64 * 64 * DIT_WIDTH);
        assert_eq!(
            facts.decoder_bytes,
            (64 + 16 + 64 + 16) * VAE_WIDTH,
            "`load_control_heavy` builds the decoder and the encoder"
        );
        assert_eq!(
            facts.base_bytes,
            facts.conditioning_bytes + facts.transformer_bytes + facts.decoder_bytes
        );
        gen_core_testkit::check_memory_contract_asset_facts(&control)
            .unwrap_or_else(|errors| panic!("{errors:?}"));

        // The weights-free surface still declares nothing.
        let weights_free = LoadSpec::new(WeightsSource::Dir(
            "/__sceneworks_memory_contract_surface__".into(),
        ));
        assert_eq!(
            weights_free_krea_control_memory_strategy_contract(&weights_free)
                .unwrap()
                .asset_facts,
            gen_core::MemoryAssetFacts::default()
        );
        assert_eq!(
            build_krea_control_memory_strategy_contract(&weights_free)
                .unwrap()
                .asset_facts,
            gen_core::MemoryAssetFacts::default(),
            "a snapshot that is not on disk contributes no signal"
        );
    }

    #[test]
    fn native_nvfp4_dit_does_not_quantize_the_dense_companion_text_encoder() {
        let fixture = tempfile::tempdir().unwrap();

        let nvfp4 =
            valid_imported_spec(fixture.path(), "krea-nvfp4.safetensors").with_quant(Quant::Nvfp4);
        assert_eq!(
            actual_quant_tier(&nvfp4, KREA_2_TURBO_ID).unwrap(),
            Some(Quant::Nvfp4),
            "the provider memory contract must retain the packed DiT tier"
        );
        assert_eq!(
            text_encoder_quant_tier(&nvfp4, KREA_2_TURBO_ID).unwrap(),
            None,
            "NVFP4 is already packed in the DiT and has no text-encoder GGUF fold"
        );

        for quant in [Quant::Q4, Quant::Q8] {
            let dense_import =
                valid_imported_spec(fixture.path(), "krea-dense.safetensors").with_quant(quant);
            assert_eq!(
                text_encoder_quant_tier(&dense_import, KREA_2_TURBO_ID).unwrap(),
                Some(quant),
                "dense imported checkpoints still quantize their dense companion text encoder"
            );
        }
    }

    /// **sc-21484 follow-up: the facts reach the surface a worker actually holds.**
    ///
    /// The merged handoff exposed `checkpoint_weight_facts()` only on `loader::Weights` and the
    /// shared `LogicalWeightReader` — types SceneWorks never touches. It hands the runtime registry
    /// a [`LoadSpec`] and gets back a `Box<dyn Generator>`, so the contract asserted here is
    /// [`gen_core::Generator::checkpoint_weight_facts`] on that handle.
    ///
    /// Both halves of the AC, on CPU:
    ///
    /// * a **native-NVFP4 single-file import** — the Kitchen fixture — reports `Some`, with the
    ///   source stored `nvfp4-v1` and this dense-only host's execution split as `dense-fallback`;
    /// * a **directory-sourced** load, built through the real `load()` entrypoint, reports `None`
    ///   because it compiles no plan at all.
    ///
    /// # Mutation
    ///
    /// Drop the propagation — return `None` from `KreaGenerator::checkpoint_weight_facts`, or make
    /// `CheckpointFactsSink::publish` a no-op, or drop `checkpoint_facts` from the `KreaGenerator`
    /// built by `build()` so the generator holds a sink nothing publishes into: the `expect` below
    /// goes red. `pipeline`'s
    /// `the_native_file_load_publishes_its_checkpoint_facts_into_the_generators_sink` is the other
    /// half — it proves the production load path is what calls `publish`.
    #[test]
    fn a_loaded_generator_exposes_the_checkpoint_facts_of_a_native_nvfp4_import() {
        use candle_gen::candle_core::DType;
        use candle_gen::gen_core::checkpoint_codec::NVFP4_CODEC;
        use candle_gen::gen_core::checkpoint_facts::ExecutionRepresentation;

        let tmp = tempfile::tempdir().unwrap();

        // ---- the directory route: no compiled plan, so no facts ------------------------------
        let dir_root = tmp.path().join("snapshot");
        std::fs::create_dir_all(&dir_root).unwrap();
        let directory = load(&valid_directory_spec(&dir_root)).expect("a directory spec loads");
        assert!(
            directory.checkpoint_weight_facts().is_none(),
            "a directory-sourced load has no plan and must report None rather than fabricating one"
        );

        // ---- the native NVFP4 import: the facts the provider build publishes ------------------
        // The sink is the seam `pipeline::load_native_dit_at_dtype` publishes into; here it is fed
        // the same accessor result that production line feeds it, from the same Kitchen fixture.
        let path = tmp.path().join("kreamania_variant7.safetensors");
        crate::testfix::write_kitchen_nvfp4_native_file(&path);
        let cfg = crate::testfix::kitchen_nvfp4_config();
        let weights = crate::loader::Weights::from_native_file_for(
            &path,
            &Device::Cpu,
            DType::F32,
            crate::native_mapping::DeclaredLogicalShapes::FromConfig(&cfg),
        )
        .expect("the Kitchen fixture imports");
        // Materialize the fixture's projections. The receipt measures what has actually been read,
        // so a reader nothing has consumed yet honestly reports no residency rows at all — the
        // facts only become interesting once the trunk has been built from them.
        let plan = crate::nvfp4_dit::DitPlan::nvfp4(crate::nvfp4_dit::Nvfp4Quant::Mixed)
            .with_num_layers(1);
        for base in ["transformer_blocks.0.attn.to_q", "img_in"] {
            crate::loader::linear_detect_planned(&weights, base, false, &plan)
                .expect("the Kitchen projections materialize on CPU");
        }

        let sink = gen_core::CheckpointFactsSink::new();
        let mut generator = sequential_generator(descriptor());
        generator.checkpoint_facts = sink.clone();
        assert!(
            Generator::checkpoint_weight_facts(&generator).is_none(),
            "before anything materializes there is no measured receipt to report"
        );

        sink.publish_optional(
            weights
                .checkpoint_weight_facts()
                .expect("the pinned source is unchanged"),
        );

        let facts = Generator::checkpoint_weight_facts(&generator)
            .expect("the generator surface exposes what the load published");
        assert!(
            facts.source().declares(NVFP4_CODEC.codec_id),
            "fact 2 — the source stores nvfp4-v1 whatever this host can execute"
        );
        assert!(
            facts.capability().is_dense_only(),
            "fact 1 — a CPU host executes nothing in its stored packing"
        );
        let dense = facts
            .materialized_as(NVFP4_CODEC.codec_id, ExecutionRepresentation::DenseFallback)
            .expect("fact 3 — the nvfp4 rows materialized as the declared dense fallback");
        assert!(dense.tensor_count > 0);
        assert!(
            facts
                .materialized_as(NVFP4_CODEC.codec_id, ExecutionRepresentation::NativePacked)
                .is_none(),
            "a dense-fallback run must never surface a native-packed row"
        );
        assert!(!facts.executes_natively(NVFP4_CODEC.codec_id));
        // The binding travels with the facts, so a consumer can say which artifact they describe.
        assert_eq!(
            facts
                .source_binding()
                .expect("the verified pin is carried through")
                .stable_token(),
            format!(
                "kreamania_variant7.safetensors@{}",
                std::fs::metadata(&path).unwrap().len()
            )
        );
    }

    #[test]
    fn raw_and_edit_contract_validation_preserves_low_rank_adapter_plus_pid_compositions() {
        for kind in [gen_core::AdapterKind::Lora, gen_core::AdapterKind::Lokr] {
            let tmp = tempfile::tempdir().unwrap();
            let mut spec = valid_directory_spec(tmp.path());
            spec.adapters.push(gen_core::AdapterSpec::new(
                tmp.path().join("adapter.safetensors"),
                0.75,
                kind,
            ));
            spec.pid = Some(gen_core::PidWeights {
                checkpoint: WeightsSource::File(tmp.path().join("pid.safetensors")),
                gemma: WeightsSource::Dir(tmp.path().join("gemma")),
            });
            for provider_id in [KREA_2_RAW_ID, KREA_2_EDIT_ID, KREA_2_TURBO_EDIT_ID] {
                let contract =
                    validated_krea_request_scoped_memory_strategy_contract(provider_id, &spec)
                        .unwrap_or_else(|error| {
                            panic!("{provider_id} rejected {kind:?} + PiD: {error}")
                        });
                assert_eq!(
                    contract
                        .capability(gen_core::MemoryStrategy::StagedResidency)
                        .unwrap()
                        .support,
                    gen_core::MemoryStrategySupport::Implemented
                );
            }
        }
    }

    #[test]
    fn directory_loads_reject_identity_for_every_krea_variant() {
        let tmp = tempfile::tempdir().unwrap();
        let mut spec = valid_directory_spec(tmp.path());
        spec.identity = Some(gen_core::IdentityWeights::default());
        for provider_id in [
            KREA_2_TURBO_ID,
            KREA_2_RAW_ID,
            KREA_2_EDIT_ID,
            KREA_2_TURBO_EDIT_ID,
        ] {
            let error = validate_load_spec(&spec, provider_id)
                .expect_err("identity must fail closed for directory loads")
                .to_string();
            assert!(error.contains("identity"), "{provider_id}: {error}");
        }
    }

    fn resident_memory_context(
        contract: &gen_core::MemoryProviderContract,
        quant: Option<Quant>,
    ) -> gen_core::MemoryRunContext {
        let calibration = contract.calibration.as_ref().unwrap();
        gen_core::MemoryRunContext {
            reference_resources: None,
            low_res_start: None,
            optimization_authority: gen_core::MemoryOptimizationAuthority::Calibrated,
            selection: gen_core::MemorySelection {
                strategy: gen_core::MemoryStrategy::Resident,
                parameters: Default::default(),
                tier: gen_core::MemoryNumericTier {
                    precision: gen_core::Precision::Bf16,
                    quant,
                    component_precision_floors: &[],
                },
            },
            calibration_abi: calibration.abi,
            calibration_fingerprint: calibration.fingerprint.clone(),
            load_shape: calibration.load_shape,
            mode: gen_core::MemoryMode::TextToImage,
            has_reference: false,
            use_pid: false,
            has_phases: false,
            geometry: gen_core::MemoryGeometry {
                width: 512,
                height: 512,
                batch: 1,
                frames: 1,
                reference_count: 0,
            },
            overlay: None,
            budget: gen_core::MemoryBudget {
                total_bytes: 1024,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 512,
            cache_state: gen_core::MemoryCacheState::Cold,
            evidence_revision: "test".to_owned(),
        }
    }

    #[test]
    fn prepacked_turnkeys_without_overrides_bind_registration_to_q4_and_q8() {
        for (bits, actual, wrong) in [
            (4, Quant::Q4, Some(Quant::Q8)),
            (8, Quant::Q8, Some(Quant::Q4)),
        ] {
            let root_tmp = tempfile::tempdir().unwrap();
            let root = root_tmp.path().to_path_buf();
            std::fs::create_dir_all(root.join("transformer")).unwrap();
            std::fs::write(
                root.join("transformer/config.json"),
                format!(r#"{{"quantization":{{"bits":{bits},"group_size":64}}}}"#),
            )
            .unwrap();
            let spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
            let contract = krea_turbo_memory_strategy_contract();
            let actual_context = resident_memory_context(contract, Some(actual));
            assert_eq!(
                registered_krea_safety_check(&spec, contract, &actual_context),
                gen_core::MemorySafetyDecision::Accept
            );
            let mut generator = sequential_generator(descriptor());
            generator.loaded_quant = Some(actual);
            assert_eq!(
                generator.memory_strategy_safety_check(&actual_context),
                gen_core::MemorySafetyDecision::Accept
            );
            for selected in [None, wrong] {
                assert!(matches!(
                    registered_krea_safety_check(
                        &spec,
                        contract,
                        &resident_memory_context(contract, selected),
                    ),
                    gen_core::MemorySafetyDecision::Reject { reason }
                        if reason.contains("does not match loaded tier")
                ));
                assert!(matches!(
                    generator.memory_strategy_safety_check(&resident_memory_context(
                        contract, selected,
                    )),
                    gen_core::MemorySafetyDecision::Reject { reason }
                        if reason.contains("does not match loaded tier")
                ));
            }
        }
    }

    /// **AC#3 (sc-21483) — a descriptor that does not inherit adapters REFUSES an adapter-bearing
    /// request** with a typed capability error, rather than loading and ignoring the adapter.
    ///
    /// This is the shape an imported-model route takes when its binding declares
    /// `inherit_adapters = false`: the registry withdraws `supports_lora`/`supports_lokr` from the
    /// route's descriptor before handing it to `build`. Krea's own registered descriptors all
    /// inherit adapters (asserted below), so the negative case is exercised by withdrawing the
    /// capability the way the registry does.
    #[test]
    fn a_descriptor_that_does_not_inherit_adapters_refuses_an_adapter_bearing_load() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("base");
        std::fs::create_dir_all(&root).unwrap();
        let adapter = tmp.path().join("style.safetensors");
        std::fs::write(&adapter, b"fixture").unwrap();

        let mut spec = LoadSpec::new(WeightsSource::Dir(root));
        spec.adapters = vec![gen_core::AdapterSpec::new(
            adapter,
            1.0,
            gen_core::AdapterKind::Lora,
        )];

        // The registered descriptor DOES inherit adapters, so the same spec is admitted here…
        let inheriting = descriptor();
        assert!(inheriting.capabilities.supports_lora || inheriting.capabilities.supports_lokr);
        gen_core::reject_unsupported_adapters(
            inheriting.id,
            &inheriting.capabilities,
            spec.adapters.len(),
        )
        .expect("an adapter-inheriting route admits an adapter-bearing spec");

        // …and refused once the route withdraws adapter inheritance.
        let mut withdrawn = descriptor();
        withdrawn.capabilities.supports_lora = false;
        withdrawn.capabilities.supports_lokr = false;
        let error = match build(&spec, withdrawn) {
            Ok(_) => panic!("an adapter-bearing load must not silently drop the adapter"),
            Err(error) => error,
        };
        assert!(
            matches!(error, gen_core::Error::Unsupported(_)),
            "the refusal must be a typed capability error, got {error:?}"
        );
        let error = error.to_string();
        assert!(error.contains("does not inherit adapters"), "{error}");
        assert!(error.contains(KREA_2_TURBO_ID), "{error}");

        // An adapter-free spec against the SAME withdrawn descriptor is not refused for this
        // reason — the gate keys off the adapter selection, not the capability alone.
        let mut withdrawn = descriptor();
        withdrawn.capabilities.supports_lora = false;
        withdrawn.capabilities.supports_lokr = false;
        gen_core::reject_unsupported_adapters(withdrawn.id, &withdrawn.capabilities, 0)
            .expect("an adapter-free spec is unaffected");
    }

    #[test]
    fn imported_file_refuses_a_mismatched_packed_companion_tier() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("base");
        std::fs::create_dir_all(root.join("transformer")).unwrap();
        std::fs::write(
            root.join("transformer/config.json"),
            r#"{"quantization":{"bits":4,"group_size":64}}"#,
        )
        .unwrap();
        let primary = tmp.path().join("imported.safetensors");
        std::fs::write(&primary, b"pinned fixture").unwrap();
        let spec = LoadSpec::new(WeightsSource::File(primary))
            .with_component(BASE_SNAPSHOT_COMPONENT, WeightsSource::Dir(root))
            .with_quant(Quant::Q8);
        let error = validate_load_spec(&spec, KREA_2_TURBO_ID)
            .expect_err("Q8 imported DiT plus Q4 companion must fail")
            .to_string();
        assert!(error.contains("companion snapshot is packed Q4"), "{error}");
    }

    #[test]
    fn fp32_load_spec_cannot_relabel_bf16_loaded_or_registered_admission() {
        let mut spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        spec.precision = gen_core::Precision::Fp32;
        let contract = krea_turbo_memory_strategy_contract();
        let generator = sequential_generator(descriptor());

        let mut fp32_context = resident_memory_context(contract, None);
        fp32_context.selection.tier.precision = gen_core::Precision::Fp32;
        assert!(matches!(
            registered_krea_safety_check(&spec, contract, &fp32_context),
            gen_core::MemorySafetyDecision::Reject { reason }
                if reason.contains("does not match loaded tier")
        ));
        assert!(matches!(
            generator.memory_strategy_safety_check(&fp32_context),
            gen_core::MemorySafetyDecision::Reject { reason }
                if reason.contains("does not match loaded tier")
        ));

        let bf16_context = resident_memory_context(contract, None);
        assert_eq!(
            registered_krea_safety_check(&spec, contract, &bf16_context),
            gen_core::MemorySafetyDecision::Accept
        );
        assert_eq!(
            generator.memory_strategy_safety_check(&bf16_context),
            gen_core::MemorySafetyDecision::Accept
        );
    }

    #[test]
    fn krea_control_memory_contract_publishes_the_executable_surface() {
        let dense = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let contract = build_krea_control_memory_strategy_contract(&dense).unwrap();
        gen_core_testkit::check_memory_strategy_contract(&contract).unwrap();
        assert!(matches!(
            contract
                .capability(gen_core::MemoryStrategy::BoundedTransformerResidency)
                .unwrap()
                .support,
            gen_core::MemoryStrategySupport::Implemented
        ));
        assert!(matches!(
            contract
                .capability(gen_core::MemoryStrategy::BoundedDecode)
                .unwrap()
                .support,
            gen_core::MemoryStrategySupport::Implemented
        ));
        assert!(!contract.engages(
            gen_core::MemoryStrategy::BoundedAttention,
            gen_core::MemoryStrategy::BoundedDecode
        ));

        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp.path().to_path_buf();
        std::fs::create_dir_all(root.join("transformer")).unwrap();
        std::fs::write(
            root.join("transformer/config.json"),
            r#"{"quantization":{"bits":4,"group_size":64}}"#,
        )
        .unwrap();
        let q4 = LoadSpec::new(WeightsSource::Dir(root.clone()));
        let q4_contract = build_krea_control_memory_strategy_contract(&q4).unwrap();
        assert!(q4_contract.engages(
            gen_core::MemoryStrategy::BoundedAttention,
            gen_core::MemoryStrategy::BoundedDecode
        ));
    }

    /// **Krea keeps its own 128 Mi budget while consuming the shared rung-3 planner (SC-15796).**
    ///
    /// SC-15796 hoisted candle's chunk arithmetic onto `gen_core::attention_budget`, which also carries
    /// Z-Image's measured 64 Mi operating point. Krea's 128 Mi is a **legitimately different, measured**
    /// family operating point — the GPU-validated ControlNet chunk size — published through the same
    /// `attentionChunkSize` field, and `configure_attention` rejects anything else. Unifying the two
    /// numbers would silently re-calibrate this family, so this pins the split explicitly:
    ///
    /// 1. Krea declares exactly 128 Mi, and it is **not** the shared Z-Image constant.
    /// 2. The declared value is still interpreted by the *shared planner* — at the krea grounded-TE
    ///    geometry (B·H = 1·32, Sq = Sk = 8192, the inclusive token cap) 128 Mi plans 512 query rows
    ///    where 64 Mi would plan 256, so the number is load-bearing and the planner reads it.
    /// 3. `configure_attention` accepts 128 Mi and rejects the shared 64 Mi.
    #[test]
    fn krea_keeps_its_own_128_mi_budget_on_the_shared_planner() {
        use candle_gen::attention::{AttentionBudget, CONSTRAINED_ATTN_SCORES_BUDGET as SHARED};

        // (1) The declared family operating point, and that it is not the shared one.
        assert_eq!(pipeline::CONSTRAINED_ATTN_SCORES_BUDGET, 128 * 1024 * 1024);
        assert_eq!(SHARED, 64 * 1024 * 1024);
        assert_ne!(pipeline::CONSTRAINED_ATTN_SCORES_BUDGET as u64, SHARED);

        // (2) Shared planner, krea's budget. The grounded TE at its 8192-token cap: 32·8192 score
        // elements per query row.
        let rows_per_query = 32u64 * 8192;
        let krea = AttentionBudget::from_score_elements(
            pipeline::CONSTRAINED_ATTN_SCORES_BUDGET as u64,
            false,
        );
        assert_eq!(krea.query_block_rows(rows_per_query, 8192), 512);
        let z_image = AttentionBudget::from_score_elements(SHARED, false);
        assert_eq!(z_image.query_block_rows(rows_per_query, 8192), 256);

        // (3) The published contract admits krea's value and only krea's value.
        use gen_core::PhaseObserver;
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/krea".into()));
        let contract = krea_turbo_memory_strategy_contract().clone();
        let fixture = registered_krea_valid_fixture(
            &spec,
            &contract,
            gen_core::MemoryStrategy::BoundedAttention,
        )
        .unwrap()
        .remove(0);
        let mut handle = prepare_krea_execution(
            KREA_2_TURBO_ID,
            Device::Cpu,
            &contract,
            &fixture.context,
            None,
        )
        .unwrap();
        {
            let mut observer = handle.execution().observer();
            observer
                .on_configure_attention(pipeline::CONSTRAINED_ATTN_SCORES_BUDGET as u32)
                .expect("krea must accept its own declared budget");
            let err = observer
                .on_configure_attention(SHARED as u32)
                .expect_err("krea must reject the shared z-image budget");
            assert!(err.to_string().contains("attention chunk size"), "{err}");
        }
        handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();
    }

    #[test]
    fn shared_memory_ladder_maps_to_cumulative_existing_controls() {
        let tier = gen_core::MemoryNumericTier {
            precision: gen_core::Precision::Bf16,
            quant: Some(Quant::Q4),
            component_precision_floors: &[],
        };
        let parameters = gen_core::MemoryStrategyParameters {
            stage_residency: None,
            decode_tile_edge: Some(512),
            decode_overlap: Some(128),
            attention_chunk_size: Some(pipeline::CONSTRAINED_ATTN_SCORES_BUDGET as u32),
            transformer_window_size: Some(1),
            // Krea streams only the DiT (SC-15794 scoped the encoder for z-image); None is the
            // DiT-only default, so this declaration is unchanged in meaning.
            transformer_window_component: None,
        };
        let selected = |strategy| gen_core::MemorySelection {
            strategy,
            parameters,
            tier,
        };
        let contract = krea_turbo_memory_strategy_contract();
        assert!(
            !gen_core::MemoryStrategy::BoundedTransformerResidency
                .engages(gen_core::MemoryStrategy::StagedResidency),
            "the shared rung-4 contract must not imply phase release"
        );
        assert!(
            contract.engages(
                gen_core::MemoryStrategy::BoundedDecode,
                gen_core::MemoryStrategy::StagedResidency
            ),
            "Krea's additive backend prerequisite must preserve its current three-stage coupling"
        );
        assert_eq!(
            contract.engaged_composition(gen_core::MemoryStrategy::BoundedAttention),
            vec![
                gen_core::MemoryStrategy::Resident,
                gen_core::MemoryStrategy::StagedResidency,
                gen_core::MemoryStrategy::BoundedDecode,
                gen_core::MemoryStrategy::BoundedAttention,
            ]
        );

        assert_eq!(
            krea_generation_memory(contract, selected(gen_core::MemoryStrategy::Resident)),
            None
        );
        assert_eq!(
            krea_generation_memory(
                contract,
                selected(gen_core::MemoryStrategy::StagedResidency)
            ),
            Some(gen_core::GenerationMemory {
                stage_residency: true,
                ..Default::default()
            })
        );
        assert_eq!(
            krea_generation_memory(contract, selected(gen_core::MemoryStrategy::BoundedDecode)),
            Some(gen_core::GenerationMemory {
                stage_residency: true,
                tile_vae_decode: true,
                decode_tile_edge: Some(512),
                decode_overlap: Some(128),
                ..Default::default()
            })
        );
        assert_eq!(
            krea_generation_memory(
                contract,
                selected(gen_core::MemoryStrategy::BoundedAttention)
            ),
            Some(gen_core::GenerationMemory {
                stage_residency: true,
                tile_vae_decode: true,
                decode_tile_edge: Some(512),
                decode_overlap: Some(128),
                chunk_attention: true,
                attention_chunk_size: Some(pipeline::CONSTRAINED_ATTN_SCORES_BUDGET as u32),
                ..Default::default()
            })
        );
        assert_eq!(
            krea_generation_memory(
                contract,
                selected(gen_core::MemoryStrategy::BoundedTransformerResidency)
            ),
            Some(gen_core::GenerationMemory {
                stage_residency: true,
                tile_vae_decode: true,
                decode_tile_edge: Some(512),
                decode_overlap: Some(128),
                chunk_attention: true,
                attention_chunk_size: Some(pipeline::CONSTRAINED_ATTN_SCORES_BUDGET as u32),
                stream_transformer_blocks: true,
                // SC-15792: the SELECTED window travels with the selection. Pinned as a non-default
                // value on purpose — `None` is `GenerationMemory::default()`, so asserting it would
                // pass with the propagation deleted, which is exactly how the field came to be
                // dropped on the floor in the first place.
                transformer_window_size: Some(1),
                transformer_window_component: Some(gen_core::TransformerComponent::Dit),
                ..Default::default()
            })
        );
    }

    /// **SC-15792 — the selected window must be the executed one.**
    ///
    /// `krea_generation_memory` used to build its `GenerationMemory` with `..Default::default()`,
    /// which silently discarded `transformer_window_size`: the pipeline then fell back to the
    /// provider constant no matter what the selector chose. That is invisible while the constant and
    /// the only published candidate are both 1 — so this drives a window the provider does NOT
    /// publish, which the shipped path can never produce, and asserts it survives the mapping.
    ///
    /// The companion half is that such a value is REJECTED at the request boundary rather than
    /// executed; `generate` checks it against `SUPPORTED_TRANSFORMER_WINDOWS`.
    #[test]
    fn the_selected_transformer_window_travels_to_the_request() {
        use gen_core::MemoryStrategy;

        let contract = krea_turbo_memory_strategy_contract();
        let select = |strategy, window| {
            krea_generation_memory(
                contract,
                gen_core::MemorySelection {
                    strategy,
                    parameters: gen_core::MemoryStrategyParameters {
                        transformer_window_size: window,
                        ..Default::default()
                    },
                    tier: gen_core::MemoryNumericTier {
                        precision: gen_core::Precision::Bf16,
                        quant: Some(Quant::Q4),
                        component_precision_floors: &[],
                    },
                },
            )
        };

        // A window the provider does not publish still arrives intact — the mapping's job is to
        // carry the selection faithfully, and rejecting it is `generate`'s job, not this one's.
        let engaged = select(MemoryStrategy::BoundedTransformerResidency, Some(4))
            .expect("rung 4 maps to a per-generation memory block");
        assert!(engaged.stream_transformer_blocks);
        assert_eq!(
            engaged.transformer_window_size,
            Some(4),
            "the selected window was dropped; the pipeline would silently run the provider default"
        );

        // A rung that does not stream blocks must not carry a window: it would be a parameter for a
        // lever that is off, and the pipeline reads the field without re-checking the flag.
        let shallower = select(MemoryStrategy::BoundedAttention, Some(4))
            .expect("rung 3 maps to a per-generation memory block");
        assert!(!shallower.stream_transformer_blocks);
        assert_eq!(shallower.transformer_window_size, None);
    }

    /// The three places this provider states its rung-4 window — what it publishes, what its request
    /// scope accepts, and what `generate` re-validates — must agree. They were three independent
    /// literals before SC-15792.
    #[test]
    fn the_published_window_candidates_are_the_ones_the_scope_accepts() {
        let contract = krea_turbo_memory_strategy_contract();
        let published = contract
            .capability(gen_core::MemoryStrategy::BoundedTransformerResidency)
            .expect("rung 4 is declared")
            .parameters
            .transformer_window_sizes
            .clone();
        assert_eq!(published, SUPPORTED_TRANSFORMER_WINDOWS.to_vec());
        assert!(
            !published.is_empty(),
            "an empty candidate list would make every window unsupported and rung 4 unselectable"
        );
        assert!(
            SUPPORTED_TRANSFORMER_WINDOWS
                .contains(&(crate::transformer::DEFAULT_TRANSFORMER_WINDOW as u32)),
            "the shipped default must be one of the windows the contract publishes"
        );
    }

    #[test]
    fn adapter_specs_remove_only_registered_transformer_streaming() {
        let plain = LoadSpec::new(WeightsSource::Dir("/nonexistent/krea".into()));
        let plain_contract = build_krea_turbo_memory_strategy_contract(&plain);
        assert!(matches!(
            plain_contract
                .capability(gen_core::MemoryStrategy::BoundedTransformerResidency)
                .unwrap()
                .support,
            gen_core::MemoryStrategySupport::Implemented
        ));
        for (path, kind) in [
            ("/nonexistent/lora.safetensors", gen_core::AdapterKind::Lora),
            ("/nonexistent/lokr.safetensors", gen_core::AdapterKind::Lokr),
            (
                "/nonexistent/weights.diff.safetensors",
                gen_core::AdapterKind::Lora,
            ),
        ] {
            let adapted =
                plain
                    .clone()
                    .with_adapters(vec![AdapterSpec::new(path.into(), 1.0, kind)]);
            let adapted_contract = build_krea_turbo_memory_strategy_contract(&adapted);
            let streaming = adapted_contract
                .capability(gen_core::MemoryStrategy::BoundedTransformerResidency)
                .unwrap();
            assert!(matches!(
                streaming.support,
                gen_core::MemoryStrategySupport::Missing
            ));
            assert!(streaming.parameters.transformer_window_sizes.is_empty());
            for rung in [
                gen_core::MemoryStrategy::Resident,
                gen_core::MemoryStrategy::StagedResidency,
                gen_core::MemoryStrategy::BoundedDecode,
                gen_core::MemoryStrategy::BoundedAttention,
            ] {
                assert!(matches!(
                    adapted_contract.capability(rung).unwrap().support,
                    gen_core::MemoryStrategySupport::Implemented
                ));
            }
        }
    }

    #[test]
    fn imported_file_does_not_claim_snapshot_rung_four_evidence() {
        let spec = LoadSpec::new(WeightsSource::File("/imports/krea.safetensors".into()))
            .with_component(
                BASE_SNAPSHOT_COMPONENT,
                WeightsSource::Dir("/snap/krea".into()),
            );
        let contract = build_krea_turbo_memory_strategy_contract(&spec);
        assert!(matches!(
            contract
                .capability(gen_core::MemoryStrategy::BoundedTransformerResidency)
                .expect("rung 4 declared")
                .support,
            gen_core::MemoryStrategySupport::Missing
        ));
        for rung in [
            gen_core::MemoryStrategy::Resident,
            gen_core::MemoryStrategy::StagedResidency,
            gen_core::MemoryStrategy::BoundedDecode,
            gen_core::MemoryStrategy::BoundedAttention,
        ] {
            assert!(matches!(
                contract
                    .capability(rung)
                    .expect("lower rung declared")
                    .support,
                gen_core::MemoryStrategySupport::Implemented
            ));
        }

        let eligible = spec
            .clone()
            .with_offload_policy(gen_core::OffloadPolicy::Sequential)
            .with_load_shape(gen_core::LoadShape::DeferredMaterialization);
        assert!(
            native_file_streamable(KREA_2_TURBO_ID, &eligible),
            "the explicit File load shape must arm the physical native block loader"
        );
        let explicit_window = gen_core::GenerationMemory {
            stage_residency: true,
            stream_transformer_blocks: true,
            transformer_window_size: Some(SUPPORTED_TRANSFORMER_WINDOWS[0]),
            transformer_window_component: Some(gen_core::TransformerComponent::Dit),
            ..Default::default()
        };
        validate_native_file_transformer_request(KREA_2_TURBO_ID, &eligible, explicit_window)
            .expect("an eligible explicit File window must reach the physical renderer");
        let default_dit_window = gen_core::GenerationMemory {
            stage_residency: true,
            stream_transformer_blocks: true,
            ..Default::default()
        };
        validate_native_file_transformer_request(KREA_2_TURBO_ID, &eligible, default_dit_window)
            .expect("an omitted component/window defaults to the calibrated DiT window");
        for component in [
            gen_core::TransformerComponent::TextEncoder,
            gen_core::TransformerComponent::Both,
        ] {
            let wrong_component = gen_core::GenerationMemory {
                transformer_window_component: Some(component),
                ..explicit_window
            };
            let error = validate_native_file_transformer_request(
                KREA_2_TURBO_ID,
                &eligible,
                wrong_component,
            )
            .expect_err("File streaming may not claim a non-DiT component");
            assert!(error.to_string().contains("DiT component only"), "{error}");
        }
        for parameter_only in [
            gen_core::GenerationMemory {
                transformer_window_size: Some(SUPPORTED_TRANSFORMER_WINDOWS[0]),
                ..Default::default()
            },
            gen_core::GenerationMemory {
                transformer_window_component: Some(gen_core::TransformerComponent::Dit),
                ..Default::default()
            },
        ] {
            let error = validate_native_file_transformer_request(
                KREA_2_TURBO_ID,
                &eligible,
                parameter_only,
            )
            .expect_err("transformer parameters without streaming must be rejected");
            assert!(
                error.to_string().contains("stream_transformer_blocks=true"),
                "{error}"
            );
        }
        let invalid_window = gen_core::GenerationMemory {
            transformer_window_size: Some(SUPPORTED_TRANSFORMER_WINDOWS[0] + 1),
            ..explicit_window
        };
        let error =
            validate_native_file_transformer_request(KREA_2_TURBO_ID, &eligible, invalid_window)
                .expect_err("an uncalibrated File window must be rejected");
        assert!(error.to_string().contains("window is fixed"), "{error}");
        let eligible_contract = build_krea_turbo_memory_strategy_contract(&eligible);
        assert!(matches!(
            eligible_contract
                .capability(gen_core::MemoryStrategy::BoundedTransformerResidency)
                .unwrap()
                .support,
            gen_core::MemoryStrategySupport::Missing
        ));

        let mut resident = eligible.clone();
        resident.offload_policy = gen_core::OffloadPolicy::Resident;
        assert!(!native_file_streamable(KREA_2_TURBO_ID, &resident));
        assert!(validate_native_file_transformer_request(
            KREA_2_TURBO_ID,
            &resident,
            explicit_window
        )
        .is_err());

        let mut eager = eligible.clone();
        eager.load_shape = gen_core::LoadShape::EagerMaterialization;
        assert!(!native_file_streamable(KREA_2_TURBO_ID, &eager));
        assert!(
            validate_native_file_transformer_request(KREA_2_TURBO_ID, &eager, explicit_window)
                .is_err()
        );

        let quantized = eligible.clone().with_quant(Quant::Q4);
        assert!(!native_file_streamable(KREA_2_TURBO_ID, &quantized));
        assert!(validate_native_file_transformer_request(
            KREA_2_TURBO_ID,
            &quantized,
            explicit_window
        )
        .is_err());

        let adapted = eligible.clone().with_adapters(vec![AdapterSpec::new(
            "/imports/adapter.safetensors".into(),
            1.0,
            gen_core::AdapterKind::Lora,
        )]);
        assert!(!native_file_streamable(KREA_2_TURBO_ID, &adapted));
        assert!(validate_native_file_transformer_request(
            KREA_2_TURBO_ID,
            &adapted,
            explicit_window
        )
        .is_err());
        assert!(
            !native_file_streamable(KREA_2_RAW_ID, &eligible),
            "Candle's streamed trunk is only wired through the ordinary Turbo t2i renderer"
        );
    }

    #[test]
    fn imported_file_contract_matches_the_loader_for_every_typed_field() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path().join("base");
        let valid = valid_imported_spec(&base, "krea.safetensors");

        let mut precision = valid.clone();
        precision.precision = gen_core::Precision::Fp32;
        let mut control = valid.clone();
        control.control = Some(WeightsSource::File(tmp.path().join("control.safetensors")));
        let mut extra_control = valid.clone();
        extra_control.extra_controls.push(WeightsSource::File(
            tmp.path().join("extra-control.safetensors"),
        ));
        let mut ip_adapter = valid.clone();
        ip_adapter.ip_adapter = Some(WeightsSource::Dir(tmp.path().join("ip-adapter")));
        let mut identity = valid.clone();
        identity.identity = Some(gen_core::IdentityWeights::default());
        let mut text_encoder = valid.clone();
        let external_text_encoder = tmp.path().join("external-text-encoder");
        gen_core_testkit::write_encoder_contract_fixture(&external_text_encoder, ENCODER_CONTRACT)
            .unwrap();
        text_encoder.text_encoder = Some(WeightsSource::Dir(external_text_encoder));
        let mut unknown_component = valid.clone();
        unknown_component.components.insert(
            "unknown".into(),
            WeightsSource::File(tmp.path().join("unknown.safetensors")),
        );
        let mut missing_base = valid.clone();
        missing_base.components.clear();
        let accepted_adapter = valid.clone().with_adapters(vec![AdapterSpec::new(
            tmp.path().join("adapter.safetensors"),
            1.0,
            gen_core::AdapterKind::Lora,
        )]);
        let accepted_pid = valid.clone().with_pid(
            WeightsSource::File(tmp.path().join("pid.safetensors")),
            WeightsSource::Dir(tmp.path().join("gemma")),
        );
        let accepted_deferred = valid
            .clone()
            .with_offload_policy(gen_core::OffloadPolicy::Sequential)
            .with_load_shape(gen_core::LoadShape::DeferredMaterialization);

        for (case, spec, expected) in [
            ("valid", valid.clone(), true),
            ("adapter", accepted_adapter, true),
            ("pid", accepted_pid, true),
            ("precision", precision, true),
            ("deferred", accepted_deferred, true),
            ("quantize", valid.clone().with_quant(Quant::Q4), true),
            ("control", control, false),
            ("extra_control", extra_control, false),
            ("ip_adapter", ip_adapter, false),
            ("identity", identity, false),
            ("text_encoder", text_encoder, true),
            ("unknown_component", unknown_component, false),
            ("missing_base", missing_base, false),
        ] {
            let loader = validate_load_spec(&spec, KREA_2_TURBO_ID).is_ok();
            let contract = validated_krea_turbo_memory_strategy_contract(&spec).is_ok();
            assert_eq!(loader, expected, "loader validation for {case}");
            assert_eq!(contract, loader, "contract/loader parity for {case}");
        }
    }

    #[test]
    fn memory_parameter_domains_reject_orphans_and_unknown_values() {
        let id = KREA_2_TURBO_ID;
        let valid = gen_core::GenerationMemory {
            tile_vae_decode: true,
            chunk_attention: true,
            decode_tile_edge: Some(512),
            decode_overlap: Some(128),
            attention_chunk_size: Some(pipeline::CONSTRAINED_ATTN_SCORES_BUDGET as u32),
            ..Default::default()
        };
        validate_memory_parameters(id, valid).unwrap();
        for invalid in [
            gen_core::GenerationMemory {
                decode_tile_edge: Some(512),
                ..Default::default()
            },
            gen_core::GenerationMemory {
                decode_overlap: Some(128),
                ..Default::default()
            },
            gen_core::GenerationMemory {
                attention_chunk_size: Some(pipeline::CONSTRAINED_ATTN_SCORES_BUDGET as u32),
                ..Default::default()
            },
            gen_core::GenerationMemory {
                tile_vae_decode: true,
                decode_tile_edge: Some(256),
                ..Default::default()
            },
            gen_core::GenerationMemory {
                chunk_attention: true,
                attention_chunk_size: Some(1),
                ..Default::default()
            },
        ] {
            assert!(matches!(
                validate_memory_parameters(id, invalid),
                Err(gen_core::Error::Unsupported(_))
            ));
        }
    }

    /// SC-15805: the cumulative default is DEFEASIBLE, and this provider now reads it from the
    /// contract rather than from the ladder's numeric order. Pin that with a contract that declares
    /// a cheaper rung unavailable: a deeper selection must leave that rung's lever OFF.
    ///
    /// Without this, reverting `krea_generation_memory` to its `match`-over-the-cost-order form is
    /// invisible — every other test uses the production contract, where all five rungs are
    /// `Implemented` and the two forms agree exactly.
    #[test]
    fn a_rung_the_provider_does_not_implement_is_not_engaged_by_a_deeper_selection() {
        use gen_core::{MemoryStrategy, MemoryStrategySupport};

        let mut contract = krea_turbo_memory_strategy_contract().clone();
        for capability in &mut contract.strategies {
            if capability.strategy == MemoryStrategy::BoundedDecode {
                capability.support = MemoryStrategySupport::Missing;
            }
        }

        let memory = krea_generation_memory(
            &contract,
            gen_core::MemorySelection {
                strategy: MemoryStrategy::BoundedTransformerResidency,
                parameters: gen_core::MemoryStrategyParameters {
                    transformer_window_size: Some(1),
                    ..Default::default()
                },
                tier: gen_core::MemoryNumericTier {
                    precision: gen_core::Precision::Bf16,
                    quant: Some(Quant::Q4),
                    component_precision_floors: &[],
                },
            },
        )
        .expect("an optimized rung maps to a control set");

        assert!(
            !memory.tile_vae_decode,
            "rung 2 is declared Missing, so a rung-4 selection must not tile the decode; the \
             cost order is not a dependency"
        );
        // ...while the rungs the provider DOES declare stay on, so this is not a vacuous all-false.
        assert!(memory.chunk_attention);
        assert!(memory.stream_transformer_blocks);
    }

    /// **SC-16090/SC-16096.** The shipped contract must be conformance-clean, asserted here rather than only in
    /// gen-core's own tests, because `conformance_errors` has no caller in this repo: the consumer is
    /// SceneWorks' selector, which bails on ANY non-empty result and drops this provider to
    /// resident-only gating. The assertion also pins SC-16096's device-format transfer declaration.
    #[test]
    fn the_shipped_contract_is_conformance_clean_and_declares_its_window_realization() {
        use gen_core::{MemoryStrategy, MemoryStrategySupport, MemoryWindowMaterialization};

        let contract = krea_turbo_memory_strategy_contract().clone();
        assert_eq!(
            contract.conformance_errors(),
            Vec::<String>::new(),
            "the shipped Krea contract must be conformance-clean; a non-empty result makes the \
             shared selector drop every rung, not just rung 4"
        );

        // Rung 4 is declared Implemented, so the window-realization rule is genuinely engaged above
        // rather than passing because nothing streams.
        assert!(matches!(
            contract
                .capability(MemoryStrategy::BoundedTransformerResidency)
                .map(|capability| &capability.support),
            Some(MemoryStrategySupport::Implemented)
        ));

        assert_eq!(
            contract.window_materialization(),
            Some(&MemoryWindowMaterialization::DeviceFormatTransfer),
            "Krea's streamed trunk maps a content-addressed GGML sidecar and transfers those bytes; \
             the shipped contract must not retain the transitional conversion escape hatch"
        );
    }

    #[test]
    fn request_scope_reapplies_warm_state_rejects_non_t2i_and_finishes_once() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/krea".into()));
        let contract = krea_turbo_memory_strategy_contract().clone();
        let fixture = registered_krea_valid_fixture(
            &spec,
            &contract,
            gen_core::MemoryStrategy::BoundedAttention,
        )
        .unwrap()
        .remove(0);
        let attention_memory = contract
            .generation_memory(&fixture.context.selection)
            .unwrap();
        let mut handle = prepare_krea_execution(
            KREA_2_TURBO_ID,
            Device::Cpu,
            &contract,
            &fixture.context,
            None,
        )
        .unwrap();
        let mut request = GenerationRequest {
            prompt: "test".to_owned(),
            width: fixture.request.width,
            height: fixture.request.height,
            memory: Some(gen_core::GenerationMemory {
                stream_transformer_blocks: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        handle.apply_to_request(&mut request).unwrap();
        assert_eq!(request.memory, Some(attention_memory));
        request.memory = Some(gen_core::GenerationMemory {
            stream_transformer_blocks: true,
            ..Default::default()
        });
        handle.apply_to_request(&mut request).unwrap();
        assert_eq!(
            request.memory,
            Some(attention_memory),
            "a warm follow-up request must not inherit deeper ladder state"
        );
        handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();
        assert!(handle.finish(gen_core::MemoryRunOutcome::Complete).is_err());

        let mut rejected = prepare_krea_execution(
            KREA_2_TURBO_ID,
            Device::Cpu,
            &contract,
            &fixture.context,
            None,
        )
        .unwrap();
        let mut img2img = GenerationRequest {
            prompt: "test".to_owned(),
            width: fixture.request.width,
            height: fixture.request.height,
            conditioning: vec![Conditioning::Reference {
                image: Image {
                    width: 16,
                    height: 16,
                    pixels: vec![0; 16 * 16 * 3],
                },
                strength: None,
            }],
            ..Default::default()
        };
        assert!(matches!(
            rejected.apply_to_request(&mut img2img),
            Err(gen_core::Error::Unsupported(_))
        ));
        rejected
            .finish(gen_core::MemoryRunOutcome::Canceled)
            .unwrap();
    }

    /// The pose-control route's execution guard accepts exactly one pose control image (the
    /// conditioning `control_registry::control_input` requires) and rejects references, other
    /// control kinds and extra images; every reference route still rejects a control image.
    /// Pure request validation on a CPU device: no model loads or runs.
    #[test]
    fn request_scope_conditioning_is_route_aware_for_pose_control() {
        let image = || Image {
            width: 16,
            height: 16,
            pixels: vec![0; 16 * 16 * 3],
        };
        let pose = |kind: gen_core::ControlKind| Conditioning::Control {
            image: image(),
            kind,
            scale: Some(0.8),
        };
        let reference = || Conditioning::Reference {
            image: image(),
            strength: None,
        };
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/krea".into()));
        let make_handle =
            |provider_id: &'static str, mode: gen_core::MemoryMode, reference_count: u32| {
                let contract = if provider_id == KREA_2_TURBO_CONTROL_ID {
                    build_krea_control_memory_strategy_contract(&spec).unwrap()
                } else if provider_id == KREA_2_TURBO_ID {
                    krea_turbo_memory_strategy_contract().clone()
                } else {
                    route_for_request_scoped_id(provider_id)
                        .unwrap()
                        .weights_free_memory_contract(&spec)
                        .unwrap()
                };
                let context = gen_core::standard_memory_behavior_context(
                    &contract,
                    gen_core::MemoryStrategy::Resident,
                    gen_core::MemoryNumericTier {
                        precision: gen_core::Precision::Bf16,
                        quant: None,
                        component_precision_floors: &[],
                    },
                    gen_core::MemoryBehaviorRoute {
                        mode,
                        reference_count,
                        use_pid: false,
                        has_phases: false,
                        overlay: (provider_id == KREA_2_TURBO_CONTROL_ID)
                            .then(|| "pose-control".to_owned()),
                    },
                )
                .unwrap();
                let handle =
                    prepare_krea_execution(provider_id, Device::Cpu, &contract, &context, None)
                        .unwrap();
                let geom = handle.execution().geometry;
                (handle, geom)
            };
        let request = |conditioning, geom: gen_core::MemoryGeometry| GenerationRequest {
            prompt: "a dancer".to_owned(),
            width: geom.width,
            height: geom.height,
            conditioning,
            ..Default::default()
        };

        let (mut control, control_geom) = make_handle(
            KREA_2_TURBO_CONTROL_ID,
            gen_core::MemoryMode::ImageToImage,
            1,
        );
        let control_expected_memory = control.execution().memory;
        let mut valid = request(vec![pose(gen_core::ControlKind::Pose)], control_geom);
        control.apply_to_request(&mut valid).unwrap();
        assert_eq!(valid.memory, control_expected_memory);
        for mismatched in [vec![reference()], vec![pose(gen_core::ControlKind::Canny)]] {
            let error = control
                .apply_to_request(&mut request(mismatched, control_geom))
                .unwrap_err()
                .to_string();
            assert!(error.contains("pose-control memory route"), "{error}");
        }
        for wrong_count in [
            vec![
                pose(gen_core::ControlKind::Pose),
                pose(gen_core::ControlKind::Pose),
            ],
            vec![pose(gen_core::ControlKind::Pose), reference()],
            Vec::new(),
        ] {
            assert!(control
                .apply_to_request(&mut request(wrong_count, control_geom))
                .is_err());
        }
        control
            .finish(gen_core::MemoryRunOutcome::Complete)
            .unwrap();

        // Reference routes keep counting image references and never accept a control image.
        for (provider_id, mode, references, accepted) in [
            (
                KREA_2_TURBO_ID,
                gen_core::MemoryMode::TextToImage,
                0,
                Vec::new(),
            ),
            (
                KREA_2_TURBO_ID,
                gen_core::MemoryMode::ImageToImage,
                1,
                vec![reference()],
            ),
            (
                KREA_2_TURBO_EDIT_ID,
                gen_core::MemoryMode::ImageToImage,
                1,
                vec![reference()],
            ),
            (
                KREA_2_EDIT_ID,
                gen_core::MemoryMode::ImageToImage,
                1,
                vec![reference()],
            ),
            (
                KREA_2_RAW_ID,
                gen_core::MemoryMode::TextToImage,
                0,
                Vec::new(),
            ),
        ] {
            let (mut route, route_geom) = make_handle(provider_id, mode, references);
            route
                .apply_to_request(&mut request(accepted, route_geom))
                .unwrap();
            let err = route
                .apply_to_request(&mut request(
                    vec![pose(gen_core::ControlKind::Pose)],
                    route_geom,
                ))
                .unwrap_err()
                .to_string();
            if references == 1 {
                assert!(
                    err.contains("does not match the admitted memory route"),
                    "{provider_id}: {err}"
                );
            }
            route.finish(gen_core::MemoryRunOutcome::Complete).unwrap();
        }
    }

    #[test]
    fn registers_krea_2_turbo_as_candle() {
        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path());
        let g = crate::provider_registry()
            .unwrap()
            .load(KREA_2_TURBO_ID, &spec)
            .expect("krea_2_turbo is registered");
        assert_eq!(g.descriptor().id, KREA_2_TURBO_ID);
        assert_eq!(g.descriptor().family, "krea_2");
        assert_eq!(g.descriptor().backend, "candle");
        assert!(!g.descriptor().capabilities.mac_only);
    }

    // --- Raw (undistilled, full-CFG) variant — sc-9994 / epic 9992 ---

    #[test]
    fn registers_krea_2_raw_as_candle() {
        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path());
        let g = crate::provider_registry()
            .unwrap()
            .load(KREA_2_RAW_ID, &spec)
            .expect("krea_2_raw is registered");
        assert_eq!(g.descriptor().id, KREA_2_RAW_ID);
        assert_eq!(g.descriptor().family, "krea_2");
        assert_eq!(g.descriptor().backend, "candle");
        assert!(!g.descriptor().capabilities.mac_only);
    }

    #[test]
    fn raw_descriptor_is_krea_2_raw_and_cfg_capable() {
        let d = raw_descriptor();
        assert_eq!(d.id, KREA_2_RAW_ID);
        // The generator id MUST equal the LoRA-trainer base id (Path 1: one id, both roles).
        assert_eq!(KREA_2_RAW_ID, crate::training::KREA_2_RAW_ID);
        assert_eq!(d.family, "krea_2");
        assert_eq!(d.backend, "candle");
        assert_eq!(d.modality, Modality::Image);
        // Undistilled base: real CFG guidance + a user negative prompt (unlike Turbo / Boogu base).
        assert!(d.capabilities.supports_guidance);
        assert!(d.capabilities.supports_negative_prompt);
        // Not guidance-distilled: no separate embedded-guidance axis, so no true_cfg toggle.
        assert!(!d.capabilities.supports_true_cfg);
        // Shared surface stays in lockstep with Turbo (derived from `descriptor()`).
        assert!(d.capabilities.supports_lora && d.capabilities.supports_lokr);
        assert_eq!(
            d.capabilities.supported_quants,
            &[Quant::Q4, Quant::Q8, Quant::Nvfp4]
        );
        assert_eq!(d.capabilities.samplers, descriptor().capabilities.samplers);
        assert!(!d.capabilities.mac_only);
        assert_eq!(pipeline::RAW_STEPS, 52);
        assert_eq!(pipeline::RAW_GUIDANCE, 3.5);
    }

    #[test]
    fn raw_validate_accepts_guidance_and_negative_prompt() {
        // The CFG floor that rejects these on Turbo must ACCEPT them on Raw.
        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path());
        let g = crate::provider_registry()
            .unwrap()
            .load(KREA_2_RAW_ID, &spec)
            .unwrap();
        let ok = GenerationRequest {
            prompt: "a red apple on a wooden table".into(),
            width: 1024,
            height: 1024,
            guidance: Some(3.5),
            negative_prompt: Some("blurry, lowres".into()),
            ..Default::default()
        };
        assert!(g.validate(&ok).is_ok());
    }

    /// sc-12612: `SIZE_MULTIPLE` is the pinned stride SceneWorks ties every advertised Krea bucket to.
    /// Pin the value and mutation-check that a multiple of 8 which is not SIZE_MULTIPLE (16) is rejected
    /// with the stride error, and an on-stride size passes.
    #[test]
    fn size_multiple_is_the_pinned_stride() {
        assert_eq!(SIZE_MULTIPLE, 16);
        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path());
        let g = crate::provider_registry()
            .unwrap()
            .load(KREA_2_TURBO_ID, &spec)
            .unwrap();
        let off_stride = g
            .validate(&GenerationRequest {
                prompt: "x".into(),
                width: 1000, // 125×8 — a multiple of 8 but not SIZE_MULTIPLE
                height: 1024,
                ..Default::default()
            })
            .unwrap_err()
            .to_string();
        assert!(
            off_stride.contains("multiples of 16"),
            "expected the stride error, got: {off_stride}"
        );
        assert!(g
            .validate(&GenerationRequest {
                prompt: "x".into(),
                width: 1024,
                height: 1024,
                ..Default::default()
            })
            .is_ok());
    }

    #[test]
    fn load_raw_requires_a_base_snapshot_for_single_file() {
        let tmp = tempfile::tempdir().unwrap();
        let native = tmp.path().join("raw.safetensors");
        std::fs::write(&native, b"pinned source fixture").unwrap();
        let file = LoadSpec::new(WeightsSource::File(native));
        assert!(load_raw(&file).is_err());
        write_valid_text_encoder(tmp.path());
        let imported = file.with_component(
            BASE_SNAPSHOT_COMPONENT,
            WeightsSource::Dir(tmp.path().to_path_buf()),
        );
        assert!(load_raw(&imported).is_ok());
        // A LoRA `LoadSpec` on the Raw id is accepted + lazy, exactly like Turbo (sc-7836 wiring).
        let dir = valid_directory_spec(tmp.path());
        assert!(load_raw(&dir).is_ok());
    }

    #[test]
    fn descriptor_surface_is_cfg_free_turbo() {
        let d = descriptor();
        assert_eq!(d.id, KREA_2_TURBO_ID);
        assert_eq!(d.modality, Modality::Image);
        assert!(d.capabilities.supports_guidance);
        assert!(d.capabilities.supports_negative_prompt);
        // Turbo advertises single-reference img2img (sc-10134) — but NOT MultiReference (the edit surface).
        assert_eq!(
            d.capabilities.conditioning,
            vec![ConditioningKind::Reference]
        );
        // LoRA/LoKr merge wired (sc-7836); packed Q4/Q8 tiers and native NVFP4 advertised.
        assert!(d.capabilities.supports_lora);
        assert!(d.capabilities.supports_lokr);
        assert_eq!(
            d.capabilities.supported_quants,
            &[Quant::Q4, Quant::Q8, Quant::Nvfp4]
        );
        assert_eq!(d.capabilities.max_size, 4096);
        assert_eq!(TURBO_STEPS, 8);
    }

    #[test]
    fn low_res_start_is_turbo_text_to_image_only() {
        use gen_core::{FeatureParams, LowResStartSpec};
        let registry = crate::provider_registry().unwrap();
        let applicability = registry.all_route_feature_applicability();
        assert!(applicability[KREA_2_TURBO_ID]["low_res_start"].applicable);
        for id in [KREA_2_RAW_ID, KREA_2_EDIT_ID, KREA_2_TURBO_EDIT_ID] {
            assert!(!applicability[id]["low_res_start"].applicable, "{id}");
        }

        let request = GenerationRequest {
            prompt: "a lighthouse".into(),
            width: 1664,
            height: 2496,
            seed: Some(42),
            features: FeatureParams {
                low_res_start: Some(LowResStartSpec::new(4, Some(0.5))),
                ..Default::default()
            },
            ..Default::default()
        };
        let unloaded = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let plan = registry
            .compile_render_plan(KREA_2_TURBO_ID, &unloaded, &request)
            .unwrap()
            .expect("krea_2_turbo render plan");
        assert_eq!(plan.denoise_spans(), vec![0..4, 4..8]);
        assert_eq!(plan.phase_output_size(0), (832, 1248));
        assert_eq!(plan.phase_output_size(1), (1664, 2496));

        let mut previous = request.clone();
        previous.features.low_res_start = Some(
            LowResStartSpec::new(4, Some(0.5))
                .with_estimate_source(gen_core::EstimateSource::PreviousEvaluation),
        );
        let previous = registry
            .compile_render_plan(KREA_2_TURBO_ID, &unloaded, &previous)
            .unwrap()
            .expect("krea_2_turbo render plan");
        let provenance = low_res_start_report(&previous)
            .unwrap()
            .expect("low_res_start report")
            .estimate_provenance;
        assert_eq!(provenance.dtype, "f32");
        // 16 latent channels at 832x1248 / 8, four bytes each.
        assert_eq!(
            provenance.retained_primary_estimate_bytes,
            16 * 104 * 156 * 4
        );

        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path());
        let turbo = registry.load(KREA_2_TURBO_ID, &spec).unwrap();
        turbo.validate(&request).unwrap();
        for (steps, k, accepted) in [(8, 5, true), (8, 7, true), (8, 8, false), (10, 9, true)] {
            let mut boundary = request.clone();
            boundary.steps = Some(steps);
            boundary.features.low_res_start = Some(LowResStartSpec::new(k, Some(0.5)));
            assert_eq!(
                turbo.validate(&boundary).is_ok(),
                accepted,
                "switch at {k} of {steps}"
            );
        }
        let mut img2img = request.clone();
        img2img.conditioning = vec![Conditioning::Reference {
            image: Image {
                width: 16,
                height: 16,
                pixels: vec![127; 16 * 16 * 3],
            },
            strength: Some(0.3),
        }];
        assert!(turbo.validate(&img2img).is_err());
        let raw = registry.load(KREA_2_RAW_ID, &spec).unwrap();
        assert!(raw.validate(&request).is_err());
    }

    #[test]
    fn validate_accepts_4k_hires_refinement() {
        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path());
        let registry = crate::provider_registry().unwrap();
        for id in [KREA_2_TURBO_ID, KREA_2_RAW_ID] {
            let generator = registry.load(id, &spec).unwrap();
            for (width, height) in [(4096, 2816), (2816, 4096), (4096, 4096)] {
                let request = GenerationRequest {
                    prompt: "a lighthouse".into(),
                    width,
                    height,
                    conditioning: vec![Conditioning::Reference {
                        image: Image {
                            width: 16,
                            height: 16,
                            pixels: vec![127; 16 * 16 * 3],
                        },
                        strength: Some(0.3),
                    }],
                    ..Default::default()
                };
                generator.validate(&request).unwrap_or_else(|error| {
                    panic!("{id} must accept Hires.fix at {width}x{height}: {error}")
                });
                for (width, height) in [(4112, height), (width, 4112), (4095, height)] {
                    assert!(generator
                        .validate(&GenerationRequest {
                            width,
                            height,
                            ..request.clone()
                        })
                        .is_err());
                }
            }
        }
    }

    #[test]
    fn validate_accepts_txt2img_and_rejects_bad() {
        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path());
        let g = crate::provider_registry()
            .unwrap()
            .load(KREA_2_TURBO_ID, &spec)
            .unwrap();
        let ok = GenerationRequest {
            prompt: "a red apple on a wooden table".into(),
            width: 1024,
            height: 1024,
            ..Default::default()
        };
        assert!(g.validate(&ok).is_ok());
        for bad in [
            GenerationRequest::default(),
            GenerationRequest {
                prompt: "x".into(),
                width: 1000,
                height: 1024,
                ..Default::default()
            },
            GenerationRequest {
                prompt: "x".into(),
                width: 1024,
                height: 1024,
                steps: Some(0),
                ..Default::default()
            },
        ] {
            assert!(g.validate(&bad).is_err(), "should reject: {bad:?}");
        }
    }

    /// F-154 (sc-11210): the empty-prompt guard rejects a whitespace-only prompt (`trim().is_empty()`),
    /// matching the chroma and krea control-provider siblings — a whitespace prompt would otherwise
    /// reach the TE as an effectively-empty sequence.
    #[test]
    fn validate_rejects_whitespace_only_prompt() {
        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path());
        let g = crate::provider_registry()
            .unwrap()
            .load(KREA_2_TURBO_ID, &spec)
            .unwrap();
        for ws in ["   ", "\t", "\n", " \t\n "] {
            let req = GenerationRequest {
                prompt: ws.into(),
                width: 1024,
                height: 1024,
                ..Default::default()
            };
            assert!(
                g.validate(&req).is_err(),
                "whitespace-only prompt {ws:?} must be rejected"
            );
        }
    }

    #[test]
    fn validate_allows_experimental_cfg_and_refuses_negative_at_cfg_off() {
        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path());
        let g = crate::provider_registry()
            .unwrap()
            .load(KREA_2_TURBO_ID, &spec)
            .unwrap();
        let base = GenerationRequest {
            prompt: "x".into(),
            width: 512,
            height: 512,
            ..Default::default()
        };
        assert!(g
            .validate(&GenerationRequest {
                guidance: Some(3.5),
                ..base.clone()
            })
            .is_ok());
        assert!(g
            .validate(&GenerationRequest {
                negative_prompt: Some("y".into()),
                ..base
            })
            .is_err());
    }

    #[test]
    fn load_accepts_lora_and_complete_single_file_specs() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        let tmp = tempfile::tempdir().unwrap();
        let native = tmp.path().join("turbo.safetensors");
        std::fs::write(&native, b"pinned source fixture").unwrap();
        let file = LoadSpec::new(WeightsSource::File(native));
        assert!(load(&file).is_err());
        write_valid_text_encoder(tmp.path());
        let imported = file.with_component(
            BASE_SNAPSHOT_COMPONENT,
            WeightsSource::Dir(tmp.path().to_path_buf()),
        );
        assert!(load(&imported).is_ok());
        // LoRA/LoKr now wired (sc-7836): a LoRA `LoadSpec` is accepted (lazily — the merge happens at
        // first `generate`), so `load` resolves rather than rejecting.
        let lora = valid_directory_spec(tmp.path()).with_adapters(vec![AdapterSpec::new(
            "/lora.safetensors".into(),
            1.0,
            AdapterKind::Lora,
        )]);
        assert!(load(&lora).is_ok(), "LoRA load is wired + lazy (sc-7836)");
        // sc-9607: a Q4/Q8 `spec.quantize` is now ACCEPTED (a no-op on the already-packed tier) — load
        // proceeds past the quant check and constructs lazily, exactly like the LoRA case above.
        let quant = valid_directory_spec(tmp.path()).with_quant(Quant::Q8);
        assert!(
            load(&quant).is_ok(),
            "Q4/Q8 quant is accepted + lazy (sc-9607)"
        );
    }

    #[test]
    fn imported_source_is_pinned_before_resident_or_sequential_materialization() {
        for policy in [OffloadPolicy::Resident, OffloadPolicy::Sequential] {
            let tmp = tempfile::tempdir().unwrap();
            let native = tmp.path().join("krea.safetensors");
            std::fs::write(&native, b"construction-time bytes").unwrap();
            let mut spec = LoadSpec::new(WeightsSource::File(native.clone()))
                .with_component(
                    BASE_SNAPSHOT_COMPONENT,
                    WeightsSource::Dir(tmp.path().join("base")),
                )
                .with_offload_policy(policy);
            spec.prepare_file_sources().unwrap();
            let prepared = spec.weights_file_pin().unwrap().unwrap();
            let (_, pinned) = resolved_base_and_native(&spec, KREA_2_RAW_ID).unwrap();
            let pinned = pinned.expect("File source must carry a construction-time pin");
            assert_eq!(pinned, prepared, "provider must retain the cache-key token");
            assert_eq!(pinned.loader_path(), std::path::absolute(&native).unwrap());

            std::fs::write(&native, b"replacement after construction").unwrap();
            let error = pinned
                .ensure_unchanged()
                .expect_err("later materialization must reject the replacement")
                .to_string();
            assert!(error.contains("changed after load"), "{policy:?}: {error}");
        }
    }

    // sc-9300: the ConvRot consume path is reachable through the LoadSpec API. The selector routes a
    // `WeightsSource::File` on the named ConvRot component to the INT8-ConvRot DiT (`load_components_convrot`), a
    // plain `Dir` weights spec to the dense/packed snapshot path (`load_components`), and rejects the
    // mis-shaped / incompatible combinations. These assert the routing decision on CPU (no weights).
    #[test]
    fn convrot_selector_routes_file_to_convrot_dir_to_dense() {
        // A `Dir`-only spec (canonical snapshot, no ConvRot DiT) ⇒ the dense/packed path.
        let dense = LoadSpec::new(WeightsSource::Dir("/snap".into()));
        assert_eq!(
            convrot_selector(&dense, KREA_2_TURBO_ID).unwrap(),
            None,
            "a Dir-only spec dispatches to the dense/packed snapshot path"
        );
        // A ConvRot DiT single-file on the named component ⇒ the ConvRot path, carrying the DiT checkpoint.
        let convrot = LoadSpec::new(WeightsSource::Dir("/snap".into())).with_convrot_text_encoder();
        assert_eq!(
            convrot_selector(&convrot, KREA_2_TURBO_ID).unwrap(),
            Some(PathBuf::from("/krea2_int8_convrot.safetensors")),
            "a File on the named component selects the ConvRot DiT consume path"
        );
        // A `Dir` on the ConvRot component is not valid (ConvRot is a single file).
        let mut bad = LoadSpec::new(WeightsSource::Dir("/snap".into()));
        bad.components.insert(
            KREA_CONVROT_DIT_COMPONENT.to_owned(),
            WeightsSource::Dir("/convrot-dir".into()),
        );
        assert!(
            convrot_selector(&bad, KREA_2_TURBO_ID).is_err(),
            "a Dir on text_encoder is a mis-shaped ConvRot selector and errors"
        );
    }

    #[test]
    fn load_accepts_convrot_adapters_and_rejects_only_pid_overlay() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        // A ConvRot-selecting spec loads (lazily — the int8 DiT + snapshot load at first `generate`).
        let fixture = tempfile::tempdir().unwrap();
        let convrot = valid_directory_spec(fixture.path()).with_convrot_text_encoder();
        assert!(
            load(&convrot).is_ok(),
            "a ConvRot LoadSpec is accepted + lazy (sc-9300)"
        );
        // ConvRot LoRA/LoKr stays lazy and installs as a residual over the int8 DiT at generation.
        let convrot_lora = valid_directory_spec(fixture.path())
            .with_convrot_text_encoder()
            .with_adapters(vec![AdapterSpec::new(
                "/lora.safetensors".into(),
                1.0,
                AdapterKind::Lora,
            )]);
        assert!(
            load(&convrot_lora).is_ok(),
            "ConvRot + LoRA must be admitted to the adapter-wired int8 DiT path"
        );
        // ConvRot does not thread a PiD decoder overlay either.
        let convrot_pid = valid_directory_spec(fixture.path())
            .with_convrot_text_encoder()
            .with_pid(
                WeightsSource::File("/pid.safetensors".into()),
                WeightsSource::Dir("/gemma".into()),
            );
        assert!(
            load(&convrot_pid).is_err(),
            "ConvRot + PiD is rejected (the int8 DiT path is not PiD-wired)"
        );
    }

    // --- Edit (Kontext instruction edit, full-CFG) variant — epic 10871 / sc-11085 ---

    #[test]
    fn registers_krea_2_edit_as_candle() {
        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path());
        let g = crate::provider_registry()
            .unwrap()
            .load(KREA_2_EDIT_ID, &spec)
            .expect("krea_2_edit is registered");
        assert_eq!(g.descriptor().id, KREA_2_EDIT_ID);
        assert_eq!(g.descriptor().family, "krea_2");
        assert_eq!(g.descriptor().backend, "candle");
        assert!(!g.descriptor().capabilities.mac_only);
    }

    /// SW-7522: an active NAG edit prices both grounded captions with every reference's vision pads
    /// and one canvas frame of rows per reference; the other routes keep the shared default.
    #[test]
    fn edit_nag_workspace_prices_grounded_captions_through_a_weightless_generator() {
        use gen_core::{NagConfig, NagRequestShape};
        use gen_core_family::krea_edit::{TEMPLATE_PREFIX_TOKENS, VISION_MARKER_TOKENS};
        use gen_core_family::KREA_NAG_WORKSPACE as W;

        // The shared law's constants are this crate's encode constants.
        assert_eq!(TEMPLATE_PREFIX_TOKENS, tokenizer::PREFIX_TOKENS as u64);
        assert_eq!(W.max_text_tokens as usize, pipeline::MAX_TEXT_TOKENS);
        assert_eq!(W.max_edit_text_tokens as usize, pipeline::MAX_EDIT_TOKENS);

        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path());
        let registry = crate::provider_registry().unwrap();
        let image = |side: u32| Image {
            width: side,
            height: side,
            pixels: vec![0; (side * side * 3) as usize],
        };
        let request = |references: Vec<Image>, nag: Option<NagConfig>| {
            let mut req = GenerationRequest {
                prompt: "make it autumn".into(),
                width: 1024,
                height: 1024,
                count: 1,
                guidance: Some(0.0),
                conditioning: if references.is_empty() {
                    Vec::new()
                } else {
                    vec![Conditioning::MultiReference { images: references }]
                },
                ..Default::default()
            };
            req.features.nag = nag;
            req
        };
        let active = || NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        let text = u64::from(W.max_text_tokens);
        let frame = W.frame_target_rows(1024, 1024);
        let law = |caption: u64, references: u64| {
            W.incremental_workspace_bytes(1024, 1024, 1, caption, caption, references * frame)
        };

        for id in [KREA_2_EDIT_ID, KREA_2_TURBO_EDIT_ID] {
            let generator = registry.load(id, &spec).expect("weightless edit generator");
            // One 2048² reference: 4096 merged pads (plus its two markers) in BOTH captions.
            let one = request(vec![image(2048)], Some(active()));
            let caption = text + 4096 + VISION_MARKER_TOKENS;
            let priced = generator.request_nag_workspace_bytes(&one).unwrap();
            assert_eq!(priced, Some(law(caption, 1)), "{id}");
            let default = gen_core::nag_request_workspace_bytes(
                &generator.descriptor().capabilities,
                &one,
                NagRequestShape::of(&one),
            )
            .unwrap()
            .unwrap();
            assert_eq!(
                default,
                W.incremental_workspace_bytes(
                    1024,
                    1024,
                    1,
                    u64::from(W.max_edit_text_tokens),
                    text,
                    frame
                ),
                "{id}: the default prices the negative at the text cap alone"
            );

            // Two references sum their pads and their packed rows.
            let two = request(vec![image(1024), image(512)], Some(active()));
            let caption = text + (1024 + 2) + (256 + 2);
            assert_eq!(
                generator.request_nag_workspace_bytes(&two).unwrap(),
                Some(law(caption, 2)),
                "{id}"
            );

            // Inactive NAG prices nothing.
            for nag in [
                None,
                Some(NagConfig {
                    phi: 0.0,
                    ..active()
                }),
                Some(NagConfig {
                    alpha: 0.0,
                    ..active()
                }),
            ] {
                let req = request(vec![image(2048)], nag);
                assert_eq!(
                    generator.request_nag_workspace_bytes(&req).unwrap(),
                    None,
                    "{id}"
                );
            }
        }

        // The text-to-image routes are unchanged: exactly the shared default.
        for id in [KREA_2_TURBO_ID, KREA_2_RAW_ID] {
            let generator = registry.load(id, &spec).expect("weightless t2i generator");
            let req = request(Vec::new(), Some(active()));
            let expected = gen_core::nag_request_workspace_bytes(
                &generator.descriptor().capabilities,
                &req,
                NagRequestShape::of(&req),
            )
            .unwrap();
            assert_eq!(
                expected,
                Some(W.incremental_workspace_bytes(1024, 1024, 1, text, text, 0)),
                "{id}"
            );
            assert_eq!(
                generator.request_nag_workspace_bytes(&req).unwrap(),
                expected,
                "{id}"
            );
        }
    }

    #[test]
    fn edit_descriptor_is_cfg_capable_and_advertises_references() {
        let d = edit_descriptor();
        assert_eq!(d.id, KREA_2_EDIT_ID);
        assert_eq!(d.family, "krea_2");
        assert_eq!(d.backend, "candle");
        assert_eq!(d.modality, Modality::Image);
        // Derived from the Raw surface: real CFG guidance + a user negative prompt (the edit runs the
        // undistilled full-CFG loop with the references as in-context conditioning).
        assert!(d.capabilities.supports_guidance);
        assert!(d.capabilities.supports_negative_prompt);
        assert!(!d.capabilities.supports_true_cfg);
        // And it advertises BOTH single- and two-reference conditioning. Turbo (sc-10134) and Raw
        // (sc-10226) each advertise the single `Reference` img2img surface; only Edit adds MultiReference.
        assert_eq!(
            d.capabilities.conditioning,
            vec![
                ConditioningKind::Reference,
                ConditioningKind::MultiReference
            ]
        );
        assert_eq!(
            descriptor().capabilities.conditioning,
            vec![ConditioningKind::Reference]
        );
        assert_eq!(
            raw_descriptor().capabilities.conditioning,
            vec![ConditioningKind::Reference]
        );
        // Shared surface stays in lockstep with Raw/Turbo (derived from `raw_descriptor()`).
        assert!(d.capabilities.supports_lora && d.capabilities.supports_lokr);
        assert_eq!(
            d.capabilities.supported_quants,
            &[Quant::Q4, Quant::Q8, Quant::Nvfp4]
        );
    }

    #[test]
    fn load_edit_accepts_complete_single_file_dir_and_lora() {
        use candle_gen::gen_core::{AdapterKind, AdapterSpec};
        let tmp = tempfile::tempdir().unwrap();
        let native = tmp.path().join("edit.safetensors");
        std::fs::write(&native, b"pinned source fixture").unwrap();
        let file = LoadSpec::new(WeightsSource::File(native));
        assert!(load_edit(&file).is_err());
        write_valid_text_encoder(tmp.path());
        let imported = file.with_component(
            BASE_SNAPSHOT_COMPONENT,
            WeightsSource::Dir(tmp.path().to_path_buf()),
        );
        assert!(load_edit(&imported).is_ok());
        // A plain snapshot dir loads lazily.
        let dir = valid_directory_spec(tmp.path());
        assert!(load_edit(&dir).is_ok());
        // The edit LoRA rides the shared `spec.adapters` merge path (accepted + lazy).
        let lora = valid_directory_spec(tmp.path()).with_adapters(vec![AdapterSpec::new(
            "/edit_lora.safetensors".into(),
            1.0,
            AdapterKind::Lora,
        )]);
        assert!(load_edit(&lora).is_ok(), "edit LoRA load is wired + lazy");
    }

    fn ref_image(w: u32, h: u32) -> Image {
        Image {
            width: w,
            height: h,
            pixels: vec![0u8; (w * h * 3) as usize],
        }
    }

    #[test]
    fn resolve_edit_references_single_and_pair_fixed_order() {
        // A single `Reference` → one source (image 1).
        let one = GenerationRequest {
            prompt: "make it autumn".into(),
            conditioning: vec![Conditioning::Reference {
                image: ref_image(2, 2),
                strength: None,
            }],
            ..Default::default()
        };
        let refs = resolve_edit_references(&one).unwrap();
        assert_eq!(refs.len(), 1);
        assert_eq!((refs[0].width, refs[0].height), (2, 2));

        // A two-image `MultiReference` → image 1 then image 2, order preserved.
        let two = GenerationRequest {
            prompt: "combine the two references into one image".into(),
            conditioning: vec![Conditioning::MultiReference {
                images: vec![ref_image(4, 4), ref_image(6, 6)],
            }],
            ..Default::default()
        };
        let refs = resolve_edit_references(&two).unwrap();
        assert_eq!(refs.len(), 2);
        assert_eq!((refs[0].width, refs[0].height), (4, 4), "image 1");
        assert_eq!((refs[1].width, refs[1].height), (6, 6), "image 2");
    }

    #[test]
    fn resolve_edit_references_rejects_zero_and_over_cap() {
        // Zero references → error (an edit needs a source).
        let none = GenerationRequest {
            prompt: "make it autumn".into(),
            ..Default::default()
        };
        assert!(resolve_edit_references(&none).is_err());

        // Three references → past the fixed-order cap (image 1, image 2).
        let three = GenerationRequest {
            prompt: "x".into(),
            conditioning: vec![Conditioning::MultiReference {
                images: vec![ref_image(2, 2), ref_image(2, 2), ref_image(2, 2)],
            }],
            ..Default::default()
        };
        let err = resolve_edit_references(&three).unwrap_err().to_string();
        assert!(err.contains("at most 2"), "got: {err}");
    }

    #[test]
    fn resolve_edit_references_rejects_reference_and_request_strength() {
        let reference_strength = GenerationRequest {
            prompt: "make it autumn".into(),
            conditioning: vec![Conditioning::Reference {
                image: ref_image(2, 2),
                strength: Some(0.5),
            }],
            ..Default::default()
        };
        let reference_err = resolve_edit_references(&reference_strength)
            .unwrap_err()
            .to_string();
        assert!(
            reference_err.contains(KREA_2_RAW_ID),
            "got: {reference_err}"
        );

        let request_strength = GenerationRequest {
            strength: Some(0.5),
            conditioning: vec![Conditioning::Reference {
                image: ref_image(2, 2),
                strength: None,
            }],
            ..reference_strength
        };
        let request_err = resolve_edit_references(&request_strength)
            .unwrap_err()
            .to_string();
        assert!(request_err.contains(KREA_2_RAW_ID), "got: {request_err}");
    }

    // --- Turbo img2img (reference-guided latent-init) — sc-10134 / epic 8588 ---

    #[test]
    fn img2img_reference_extracts_first_reference_and_strength() {
        // A single `Reference` with an explicit strength → (image, Some(strength)).
        let req = GenerationRequest {
            prompt: "a red apple".into(),
            conditioning: vec![Conditioning::Reference {
                image: ref_image(8, 4),
                strength: Some(0.6),
            }],
            ..Default::default()
        };
        let (image, strength) = img2img_reference(&req).expect("a Reference is present");
        assert_eq!((image.width, image.height), (8, 4));
        assert_eq!(strength, Some(0.6));

        // No conditioning → plain txt2img (None).
        let plain = GenerationRequest {
            prompt: "a red apple".into(),
            ..Default::default()
        };
        assert!(img2img_reference(&plain).is_none());
    }

    #[test]
    fn turbo_validate_accepts_reference_rejects_multireference() {
        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path());
        let g = crate::provider_registry()
            .unwrap()
            .load(KREA_2_TURBO_ID, &spec)
            .unwrap();
        // A single-reference img2img request validates on Turbo (the sc-10134 surface).
        let img2img = GenerationRequest {
            prompt: "a red apple on a wooden table".into(),
            width: 1024,
            height: 1024,
            conditioning: vec![Conditioning::Reference {
                image: ref_image(64, 64),
                strength: Some(0.5),
            }],
            ..Default::default()
        };
        assert!(g.validate(&img2img).is_ok());
        // A two-image MultiReference is NOT the Turbo img2img surface (that's `krea_2_edit`) — rejected.
        let multi = GenerationRequest {
            prompt: "x".into(),
            width: 1024,
            height: 1024,
            conditioning: vec![Conditioning::MultiReference {
                images: vec![ref_image(64, 64), ref_image(64, 64)],
            }],
            ..Default::default()
        };
        assert!(g.validate(&multi).is_err(), "MultiReference not on Turbo");
    }

    // --- Sequential component residency — sc-12089 / epic 10765 Phase 1c ---

    /// Image construction stays lazy and ignores the legacy load-time policy; the request owns the
    /// decision. This is weight-free because no loader runs until `generate`.
    #[test]
    fn image_load_policy_is_not_a_residency_authority() {
        let fixture = tempfile::tempdir().unwrap();
        let resident = valid_directory_spec(fixture.path());
        let legacy_staged =
            valid_directory_spec(fixture.path()).with_offload_policy(OffloadPolicy::Sequential);
        for spec in [&resident, &legacy_staged] {
            assert!(load(spec).is_ok());
            assert!(load_raw(spec).is_ok());
            assert!(load_edit(spec).is_ok());
        }
    }

    /// **The lockstep contract (sc-10840 / sc-12089 / sc-12129).** `supports_sequential_offload` must be true on
    /// exactly the ids whose provider actually wires the phased path — no more.
    ///
    /// This is the load-bearing assertion of the story: the bit is what a consumer's fit-gate reads to
    /// predict a staged (ex-text) peak, while `OffloadPolicy::Sequential` is *advisory* — an unwired lane
    /// silently runs resident. So an id that advertises but defers would be admitted on a card that only
    /// fits the staged set and then OOM. The flag is inherited `descriptor` → `raw_descriptor` →
    /// `edit_descriptor`; sc-12129 makes all three registered ids phase-complete.
    #[test]
    fn sequential_is_advertised_only_where_wired() {
        // Wired: both plain-txt2img lanes and the grounded edit lane phase their loads.
        assert!(descriptor().capabilities.supports_sequential_offload);
        assert!(raw_descriptor().capabilities.supports_sequential_offload);
        assert!(edit_descriptor().capabilities.supports_sequential_offload);
    }

    fn unused_validated_text_encoder() -> gen_core::ValidatedEncoderSource {
        let component = tempfile::tempdir().unwrap();
        gen_core_testkit::write_encoder_contract_fixture(component.path(), ENCODER_CONTRACT)
            .unwrap();
        // These synthetic generators replace every residency loader and therefore never open this
        // source. Constructing a real validated value keeps the production invariant non-optional;
        // the dropped fixture also makes any accidental use fail closed.
        ENCODER_CONTRACT
            .validate_source(&WeightsSource::Dir(component.path().to_path_buf()))
            .unwrap()
    }

    fn sequential_generator(descriptor: ModelDescriptor) -> KreaGenerator {
        let has_memory_contract = descriptor.id == KREA_2_TURBO_ID;
        KreaGenerator {
            descriptor,
            device: candle_gen::default_device().expect("a default device"),
            loaded_quant: None,
            text_load_quant: None,
            memory_contract: has_memory_contract
                .then(|| krea_turbo_memory_strategy_contract().clone()),
            residency: candle_gen::Residency::request_scoped(
                |_| {
                    Err(candle_gen::CandleError::Msg(
                        "test text loader must not run".into(),
                    ))
                },
                |_, _| {
                    Err(candle_gen::CandleError::Msg(
                        "test heavy loader must not run".into(),
                    ))
                },
            ),
            root: "/snap".into(),
            text_encoder_source: unused_validated_text_encoder(),
            native_dit: None,
            adapters: Vec::new(),
            has_diff_patch: false,
            file_pin_spec: LoadSpec::new(WeightsSource::Dir("/snap".into())),
            checkpoint_facts: gen_core::CheckpointFactsSink::new(),
            engine: KreaEngineOptions::default(),
        }
    }

    #[test]
    fn constrained_memory_route_honors_a_pre_cancel_before_loading() {
        let generator = sequential_generator(descriptor());
        let cancel = gen_core::CancelFlag::default();
        cancel.cancel();
        let req = GenerationRequest {
            prompt: "test".into(),
            memory: Some(gen_core::GenerationMemory {
                tile_vae_decode: true,
                chunk_attention: true,
                stream_transformer_blocks: true,
                ..Default::default()
            }),
            cancel,
            ..Default::default()
        };
        assert!(matches!(
            generator.generate(&req, &mut |_| {}),
            Err(gen_core::Error::Canceled)
        ));
    }

    #[test]
    fn direct_streamed_request_with_adapter_rejects_before_progress_or_load() {
        let mut generator = sequential_generator(descriptor());
        generator.adapters.push(AdapterSpec::new(
            "/nonexistent/adapter.safetensors".into(),
            1.0,
            gen_core::AdapterKind::Lora,
        ));
        let request = GenerationRequest {
            prompt: "a lighthouse".to_owned(),
            memory: Some(gen_core::GenerationMemory {
                stage_residency: true,
                tile_vae_decode: true,
                chunk_attention: true,
                stream_transformer_blocks: true,
                decode_tile_edge: Some(512),
                decode_overlap: Some(128),
                attention_chunk_size: Some(pipeline::CONSTRAINED_ATTN_SCORES_BUDGET as u32),
                transformer_window_size: Some(1),
                ..Default::default()
            }),
            ..Default::default()
        };
        let progress_calls = std::cell::Cell::new(0usize);
        let error = generator
            .generate(&request, &mut |_| {
                progress_calls.set(progress_calls.get() + 1)
            })
            .expect_err("adapter-bearing direct streaming must reject");
        assert!(matches!(error, gen_core::Error::Unsupported(_)));
        assert_eq!(progress_calls.get(), 0);
    }

    /// F-173 (sc-12089): a request cancelled before `generate` returns `Canceled` without loading a
    /// thing.
    ///
    /// That this passes with `root = /snap` — a path holding no weights — IS the assertion. The
    /// `Sequential` path's first act used to be `load_text`, which would fail here with a missing-file
    /// error; reaching the cancel check first is what makes the error `Canceled`. On a real snapshot the
    /// difference is a cancelled job returning immediately instead of streaming the Qwen3-VL-4B encoder
    /// and then the 12B DiT from disk before noticing.
    ///
    /// The `Resident` path is not measured here: it loads behind the cross-request components cache, so
    /// a cancelled request reaches the sampler's per-step gate almost at once. Staging is what put a
    /// multi-GB load inside `generate`, ahead of the first cancellable step.
    #[test]
    fn cancelled_sequential_request_returns_before_loading_anything() {
        let cancel = gen_core::runtime::CancelFlag::new();
        cancel.cancel();
        let req = GenerationRequest {
            prompt: "a rusty robot holding a lit candle".into(),
            width: 1024,
            height: 1024,
            cancel: cancel.clone(),
            memory: Some(gen_core::GenerationMemory {
                stage_residency: true,
                ..Default::default()
            }),
            ..Default::default()
        };

        for descriptor in [descriptor(), raw_descriptor()] {
            let g = sequential_generator(descriptor.clone());
            let err = g
                .generate(&req, &mut |_| {})
                .expect_err("a cancelled request must not produce images");
            assert!(
                matches!(err, gen_core::Error::Canceled),
                "{}: expected Canceled, got {err:?} — the stage-boundary check must precede the load",
                descriptor.id
            );
        }

        let edit_req = GenerationRequest {
            conditioning: vec![Conditioning::Reference {
                image: ref_image(64, 64),
                strength: None,
            }],
            ..req
        };
        let g = sequential_generator(edit_descriptor());
        let err = g
            .generate(&edit_req, &mut |_| {})
            .expect_err("a cancelled edit request must not load its vision tower");
        assert!(
            matches!(err, gen_core::Error::Canceled),
            "{}: expected Canceled, got {err:?} — the text-phase load must follow the cancel check",
            KREA_2_EDIT_ID
        );
    }

    #[test]
    fn stage_only_requests_cancel_inside_cold_source_hash_for_every_krea_descriptor() {
        use candle_gen::candle_core::{DType, Device, Tensor};
        use std::collections::HashMap;

        let component_tmp = tempfile::tempdir().unwrap();
        let component = component_tmp.path().to_path_buf();
        std::fs::write(
            component.join("config.json"),
            r#"{"quantization":{"bits":4,"group_size":64}}"#,
        )
        .unwrap();
        // The packed code tensor alone is exactly one 4 MiB cancellation chunk. Scales and biases
        // make the fixture a valid group-64 affine triple without ever reaching repack/build.
        let out_dim = 131_072usize;
        let tensors = HashMap::from([
            (
                "layers.0.proj.weight".to_owned(),
                Tensor::zeros((out_dim, 8), DType::U32, &Device::Cpu).unwrap(),
            ),
            (
                "layers.0.proj.scales".to_owned(),
                Tensor::zeros((out_dim, 1), DType::F32, &Device::Cpu).unwrap(),
            ),
            (
                "layers.0.proj.biases".to_owned(),
                Tensor::zeros((out_dim, 1), DType::F32, &Device::Cpu).unwrap(),
            ),
        ]);
        candle_gen::candle_core::safetensors::save(&tensors, component.join("model.safetensors"))
            .unwrap();

        for descriptor in [descriptor(), raw_descriptor(), edit_descriptor()] {
            let text_component = component.clone();
            let has_memory_contract = descriptor.id == KREA_2_TURBO_ID;
            let generator = KreaGenerator {
                descriptor: descriptor.clone(),
                device: Device::Cpu,
                loaded_quant: None,
                text_load_quant: None,
                memory_contract: has_memory_contract
                    .then(|| krea_turbo_memory_strategy_contract().clone()),
                residency: candle_gen::Residency::request_scoped_with_resident_cancelable(
                    |_| {
                        Err(candle_gen::CandleError::Msg(
                            "warm loader must not run for a stage-only request".into(),
                        ))
                    },
                    move |_, cancel| {
                        let _ = crate::loader::Weights::from_dir_cancelable(
                            &text_component,
                            &Device::Cpu,
                            DType::BF16,
                            cancel,
                        )?;
                        Err(candle_gen::CandleError::Msg(
                            "cold source hash unexpectedly completed".into(),
                        ))
                    },
                    |_, _, _| {
                        Err(candle_gen::CandleError::Msg(
                            "heavy loader must not run after text cancellation".into(),
                        ))
                    },
                ),
                root: "/snap".into(),
                text_encoder_source: unused_validated_text_encoder(),
                native_dit: None,
                adapters: Vec::new(),
                has_diff_patch: false,
                file_pin_spec: LoadSpec::new(WeightsSource::Dir("/snap".into())),
                checkpoint_facts: gen_core::CheckpointFactsSink::new(),
                engine: KreaEngineOptions::default(),
            };
            let cancel = gen_core::CancelFlag::new();
            let request = GenerationRequest {
                prompt: "cancel during cold packed hashing".into(),
                conditioning: (descriptor.id == KREA_2_EDIT_ID)
                    .then(|| Conditioning::Reference {
                        image: ref_image(64, 64),
                        strength: None,
                    })
                    .into_iter()
                    .collect(),
                memory: Some(gen_core::GenerationMemory {
                    stage_residency: true,
                    ..Default::default()
                }),
                cancel: cancel.clone(),
                ..Default::default()
            };
            candle_gen::quant::sidecar::cancel_source_hash_after_chunks(1);
            let error = generator
                .generate(&request, &mut |_| {})
                .expect_err("stage-only cold hashing must observe cancellation");
            assert!(
                matches!(error, gen_core::Error::Canceled),
                "{} returned {error:?}",
                descriptor.id
            );
            assert!(cancel.is_cancelled());
        }
    }

    #[test]
    fn rung_one_reaches_the_shared_staged_loader_for_every_advertised_krea_shape() {
        let staged = || GenerationRequest {
            prompt: "a rusty robot holding a lit candle".into(),
            memory: Some(gen_core::GenerationMemory {
                stage_residency: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut cases = vec![
            (descriptor(), staged()),
            (raw_descriptor(), staged()),
            (
                descriptor(),
                GenerationRequest {
                    conditioning: vec![Conditioning::Reference {
                        image: ref_image(64, 64),
                        strength: Some(0.5),
                    }],
                    ..staged()
                },
            ),
            (
                edit_descriptor(),
                GenerationRequest {
                    conditioning: vec![Conditioning::Reference {
                        image: ref_image(64, 64),
                        strength: None,
                    }],
                    ..staged()
                },
            ),
            (
                descriptor(),
                GenerationRequest {
                    features: candle_gen::gen_core::FeatureParams {
                        pid: Some(candle_gen::gen_core::PidParams::enabled()),
                        ..Default::default()
                    },
                    ..staged()
                },
            ),
            (
                raw_descriptor(),
                GenerationRequest {
                    features: candle_gen::gen_core::FeatureParams {
                        phases: Some(vec![gen_core::GenerationPhase {
                            steps: 1,
                            ..Default::default()
                        }]),
                        ..Default::default()
                    },
                    ..staged()
                },
            ),
        ];

        for (descriptor, request) in cases.drain(..) {
            let generator = sequential_generator(descriptor.clone());
            let error = generator
                .generate(&request, &mut |_| {})
                .expect_err("the fake text loader must fail");
            assert!(
                error.to_string().contains("test text loader must not run"),
                "{} must reach rung-one staging for this request shape, got {error:?}",
                descriptor.id
            );
        }
    }

    /// Sequential-residency GPU validation (epic 10765 Phase 1c, sc-12089) — the candle twin of the MLX
    /// krea A/B (sc-11101), mirroring the candle-gen-flux harness (sc-10769).
    ///
    /// ONE probed generation whose residency mode is carried by the request memory contract and
    /// calibrated with `KREA_OFFLOAD_MODE=request-staged`. Prints
    /// the device peak VRAM and writes the raw RGB pixels to `KREA_OUT`.
    ///
    /// **Run it TWICE in SEPARATE processes** (resident vs sequential) and compare: the pixel files must
    /// be byte-identical (parity) and the sequential peak materially lower (the Qwen3-VL-4B TE dropped
    /// before the 12B DiT loads). Two processes are REQUIRED — this is the epic's cudarc caveat: candle's
    /// caching allocator has no `empty_cache` and `Device::synchronize()` does not reclaim, so a second
    /// in-process run would reuse the first run's pool and read the same peak. For the same reason
    /// `nvidia-smi` resident VRAM will NOT fall within a process; what moves is peak *allocation demand*,
    /// which is what the probe reads and what any gate math must key off.
    ///
    /// Reports through [`testkit::VramProbe`] (sc-9094) rather than a bare `PeakSampler`: it separates
    /// load-peak / steady / overall-peak and states each as a delta over a recorded **idle baseline** —
    /// which is what makes the number trustworthy here. The probe is device-level (`nvidia-smi
    /// memory.used`; WDDM reports per-process as `[N/A]`), so anything else resident on the sampled GPU
    /// lands in the measurement. The printed `baseline` is the tell — it must be ~0, else the run shared
    /// the card and the A/B delta is noise. `overall-peak` is also exactly the quantity the manifest's
    /// `candle.vramGbByTier` / `sequentialPeakGb` are derived from (sc-9094 / sc-10856), so this harness
    /// feeds the re-measure directly.
    ///
    /// **Multi-GPU:** the compute device is candle's `cuda:0`, but `nvidia-smi -i` takes a PHYSICAL
    /// ordinal and ignores `CUDA_VISIBLE_DEVICES` — so on a box where you pin the run to a free card with
    /// `CUDA_VISIBLE_DEVICES=1`, a hardcoded `start(0)` would sample the OTHER (busy) card and silently
    /// report its residency as this run's peak. [`candle_gen::testkit::probe_gpu`] derives the physical
    /// ordinal from `CUDA_VISIBLE_DEVICES` so the sampled card is always the one being rendered on.
    ///
    /// `KREA_SEQ_RAW=1` measures `krea_2_raw` (full-CFG, two forwards/step) instead of `krea_2_turbo`.
    /// `KREA_SEQ_EDIT=1` measures the sc-12129 grounded edit path and additionally requires
    /// `KREA_EDIT_LORA` + `KREA_EDIT_SOURCE`; it uses `KREA_RAW_DIR` and must be run resident/sequential
    /// in separate processes with the same explicit seed and source.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore]
    fn krea_probed_generate_for_offload_ab() {
        let out = std::env::var("KREA_OUT").expect("set KREA_OUT to the pixel-dump path");
        let raw = std::env::var("KREA_SEQ_RAW").is_ok();
        let edit = std::env::var("KREA_SEQ_EDIT").is_ok();
        assert!(!(raw && edit), "set only one of KREA_SEQ_RAW/KREA_SEQ_EDIT");
        let id = if edit {
            KREA_2_EDIT_ID
        } else if raw {
            KREA_2_RAW_ID
        } else {
            KREA_2_TURBO_ID
        };
        // `krea_2_raw` is a DIFFERENT CHECKPOINT (the undistilled base DiT), not a mode of the Turbo
        // snapshot — so it reads its own dir (the mlx-gen-krea `KREA_RAW_DIR` convention, sc-11101).
        // Sharing `KREA_TURBO_DIR` across both would silently load the DISTILLED DiT and run it under
        // the full-CFG loop: same architecture, so it would "work" and report a plausible peak, but the
        // number would not belong to the model it was published against.
        let dir = if raw || edit {
            std::env::var("KREA_RAW_DIR").expect("set KREA_RAW_DIR to a Krea 2 Raw snapshot")
        } else {
            std::env::var("KREA_TURBO_DIR").expect("set KREA_TURBO_DIR to a Krea 2 Turbo snapshot")
        };

        let mut spec = LoadSpec::new(WeightsSource::Dir(dir.into()));
        if edit {
            use candle_gen::gen_core::{AdapterKind, AdapterSpec};
            let lora =
                std::env::var("KREA_EDIT_LORA").expect("set KREA_EDIT_LORA for KREA_SEQ_EDIT=1");
            spec = spec.with_adapters(vec![AdapterSpec::new(lora.into(), 1.0, AdapterKind::Lora)]);
        }
        // sc-12425: `KREA_CONVROT_DIT` measures the community INT8-ConvRot lane through its named DiT
        // component. Run resident vs request-staged in two
        // processes: sequential must drop the 15.6 GB f32 Qwen3-VL TE before the int8 DiT loads, taking
        // the ~42.9 GB resident peak (sc-12381) down toward the DiT phase alone.
        if let Ok(convrot) = std::env::var("KREA_CONVROT_DIT") {
            assert!(
                !raw && !edit,
                "KREA_CONVROT_DIT is the Turbo-only community checkpoint; unset KREA_SEQ_RAW/EDIT"
            );
            spec = spec.with_component(
                KREA_CONVROT_DIT_COMPONENT,
                WeightsSource::File(convrot.into()),
            );
        }
        let stage_residency =
            std::env::var("KREA_OFFLOAD_MODE").is_ok_and(|mode| mode == "request-staged");
        let memory_mode = std::env::var("KREA_MEMORY_RUNG").unwrap_or_default();
        // Square edge (default 768, the sc-11101 MLX A/B's resolution so the two backends compare).
        // Set `KREA_AB_RES=1024` to match the condition the manifest's `candle.vramGbByTier` q4 was
        // measured at (RTX PRO 6000, 1024²/8-step) — the activation transient scales with pixel count and
        // is the epic's dominant unknown (sc-11925: it was only ever calibrated at 1024²), so the tier
        // re-measure must be taken at the SAME resolution as the number it replaces.
        let res: u32 = std::env::var("KREA_AB_RES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(768);
        let measured_steps: u32 = std::env::var("KREA_AB_STEPS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(8);
        let conditioning = if edit {
            let source = std::env::var("KREA_EDIT_SOURCE")
                .expect("set KREA_EDIT_SOURCE for KREA_SEQ_EDIT=1");
            let rgb = candle_gen::gen_core::__model_input_reader!(
image::open(source),
"crates/media/candle-gen/candle-gen-krea/src/lib.rs::krea_probed_generate_for_offload_ab::image::open@325143",
Reference,
source,
|__model_input_path| image::open(__model_input_path)
,
origin = candle_gen::gen_core::model_input_proof::SourceOrigin::ExternalSelected
)
                .expect("decode KREA_EDIT_SOURCE")
                .to_rgb8();
            let (width, height) = rgb.dimensions();
            vec![Conditioning::Reference {
                image: Image {
                    width,
                    height,
                    pixels: rgb.into_raw(),
                },
                strength: None,
            }]
        } else {
            Vec::new()
        };
        let memory = match memory_mode.as_str() {
            "" if stage_residency => Some(gen_core::GenerationMemory {
                stage_residency: true,
                ..Default::default()
            }),
            "" => None,
            "three-stage" => Some(gen_core::GenerationMemory {
                stage_residency: true,
                ..Default::default()
            }),
            "tiled-vae" => Some(gen_core::GenerationMemory {
                stage_residency: true,
                tile_vae_decode: true,
                ..Default::default()
            }),
            "chunked-attention" => Some(gen_core::GenerationMemory {
                stage_residency: true,
                tile_vae_decode: true,
                chunk_attention: true,
                ..Default::default()
            }),
            "streamed-blocks" => Some(gen_core::GenerationMemory {
                stage_residency: true,
                tile_vae_decode: true,
                chunk_attention: true,
                stream_transformer_blocks: true,
                ..Default::default()
            }),
            other => panic!(
                "unknown KREA_MEMORY_RUNG={other}; use three-stage/tiled-vae/chunked-attention/streamed-blocks"
            ),
        };
        assert!(
            memory.is_none() || (!raw && !edit),
            "KREA_MEMORY_RUNG measures ordinary Turbo text-to-image only"
        );
        let nag = std::env::var("KREA_TIER_NAG")
            .ok()
            .map(|negative_prompt| gen_core::NagConfig {
                negative_prompt,
                ..Default::default()
            });
        let req = GenerationRequest {
            guidance: nag.as_ref().map(|_| 0.0),
            features: gen_core::FeatureParams {
                nag,
                ..Default::default()
            },
            prompt: if edit {
                "make the person smile warmly, keep their identity".into()
            } else {
                "a rusty robot holding a lit candle, studio lighting".into()
            },
            width: res,
            height: res,
            // Turbo is the 8-step distilled student; Raw is undistilled, so hold it to a short schedule
            // (the A/B measures PEAK, which is step-count-independent — not sample quality).
            steps: Some(measured_steps),
            seed: Some(42),
            count: 1,
            conditioning,
            memory,
            ..Default::default()
        };

        let max_baseline_gb = std::env::var("KREA_PROBE_MAX_BASELINE_GB")
            .ok()
            .and_then(|value| value.trim().parse::<f64>().ok())
            .unwrap_or(1.0);
        let mut probe = candle_gen::testkit::VramProbe::start_rendered();

        // Optional same-process model-swap probe (sc-15205). Exercise another complete Turbo
        // snapshot first, drop it, then perform the measured target-tier run below. This catches
        // allocator/host-map retention that isolated one-model processes cannot expose. The swap uses
        // the same constrained route and fixed seed, but one step is sufficient because the working
        // set is step-count invariant.
        if let Ok(swap_dir) = std::env::var("KREA_SWAP_DIR") {
            assert!(
                !raw && !edit && memory.is_some(),
                "KREA_SWAP_DIR is supported only by the constrained ordinary Turbo probe"
            );
            let swap_spec = LoadSpec::new(WeightsSource::Dir(swap_dir.into()));
            let swap = load(&swap_spec).expect("load KREA_SWAP_DIR");
            let mut swap_req = req.clone();
            swap_req.steps = Some(1);
            let swap_output = swap
                .generate(&swap_req, &mut |_| {})
                .expect("generate KREA_SWAP_DIR before measured target");
            let swap_bytes = match swap_output {
                GenerationOutput::Images(mut images) => images.remove(0).pixels.len(),
                other => panic!("expected swap images, got {other:?}"),
            };
            drop(swap);
            eprintln!(
                "KREA_SWAP completed before target tier: {}x{} bytes={swap_bytes}",
                swap_req.width, swap_req.height
            );
        }

        // Load and generate are sampled as SEPARATE phases so the report separates the load transient
        // (weights → device) from the denoise/decode activation spike — the epic's open question is which
        // dominates, and a single fused peak can't say (sc-11925 notes the transient was only calibrated
        // at 1024²).
        assert!(
            candle_gen::testkit::reset_cuda_mempool_high_water(0),
            "reset CUDA live-allocation high-water after any swap probe"
        );
        let load_phase = probe.phase();
        let g = if edit {
            load_edit(&spec).expect("load krea_2_edit")
        } else if raw {
            load_raw(&spec).expect("load krea_2_raw")
        } else {
            load(&spec).expect("load krea_2_turbo")
        };
        probe.end_load(load_phase);
        let gen_phase = probe.phase();
        if let Ok(delay_ms) = std::env::var("KREA_CANCEL_AFTER_MS") {
            let delay_ms = delay_ms
                .trim()
                .parse::<u64>()
                .expect("KREA_CANCEL_AFTER_MS must be an integer");
            let cancel = req.cancel.clone();
            let timer = std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_millis(delay_ms));
                cancel.cancel();
            });
            let cancel_started = std::time::Instant::now();
            let error = match g.generate(&req, &mut |_| {}) {
                Ok(_) => panic!("delayed cancellation unexpectedly produced an image"),
                Err(error) => error,
            };
            timer.join().expect("join delayed cancellation timer");
            let cancel_elapsed_s = cancel_started.elapsed().as_secs_f64();
            assert!(
                matches!(error, gen_core::Error::Canceled),
                "expected delayed cancellation, got {error:?}"
            );
            probe.end_gen(gen_phase);
            let report = probe.report();
            eprintln!("KREA_CANCEL delay_ms={delay_ms} elapsed_s={cancel_elapsed_s:.3} | {report}");
            report.assert_trustworthy(max_baseline_gb);
            return;
        }
        let repeats: usize = std::env::var("KREA_AB_REPEATS")
            .ok()
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(1);
        assert!(repeats > 0, "KREA_AB_REPEATS must be positive");
        let mut phase_peaks = Vec::new();
        let mut repeat_elapsed = Vec::with_capacity(repeats);
        let mut first_pixels = None;
        let mut img = None;
        let started = std::time::Instant::now();
        for repeat in 0..repeats {
            let mut observed = None;
            let mut phase_index = 0usize;
            let repeat_started = std::time::Instant::now();
            let output = candle_gen::testkit::generate_with_nag_probe(
                g.as_ref(),
                &req,
                &mut |progress| {
                    if matches!(
                        progress,
                        Progress::Loading(
                            candle_gen::gen_core::LoadPhase::TextEncoder
                                | candle_gen::gen_core::LoadPhase::Renderer
                        )
                    ) {
                        if let Some((name, phase)) = observed.take() {
                            phase_peaks.push((repeat, name, probe.end_observed(phase)));
                        }
                        let name = match phase_index {
                            0 => "text",
                            1 => "denoise",
                            _ => "decode",
                        };
                        phase_index += 1;
                        observed = Some((name, probe.phase()));
                    }
                },
                "krea",
                pipeline::CONSTRAINED_ATTN_SCORES_BUDGET as u64,
            )
            .expect("generate");
            if req.features.nag.is_some() && memory.is_some_and(|m| m.stage_residency) {
                assert!(
                    phase_index >= 2,
                    "expected staged text and denoise lifecycles"
                );
            }
            repeat_elapsed.push(repeat_started.elapsed().as_secs_f64());
            if let Some((name, phase)) = observed.take() {
                phase_peaks.push((repeat, name, probe.end_observed(phase)));
            }
            let current = match output {
                GenerationOutput::Images(mut images) => images.remove(0),
                other => panic!("expected images, got {other:?}"),
            };
            if let Some(expected) = &first_pixels {
                assert_eq!(
                    &current.pixels, expected,
                    "repeat {repeat} changed the fixed-seed RGB output"
                );
            } else {
                first_pixels = Some(current.pixels.clone());
            }
            img = Some(current);
        }
        let elapsed_s = started.elapsed().as_secs_f64();
        probe.end_gen(gen_phase);
        let report = probe.report().assert_trustworthy(max_baseline_gb);
        let live_peak_bytes = candle_gen::testkit::cuda_mempool_used_high_bytes(0)
            .expect("read CUDA live-allocation high-water");
        assert!(
            live_peak_bytes > 0,
            "CUDA live-allocation peak must be positive"
        );

        let img = img.expect("at least one repeated image");
        std::fs::write(&out, &img.pixels).expect("write pixels");

        // A guided render is a distinct activation workload. Its measured peak is reported below
        // without writing a calibration observation for the ordinary unguided cell.
        if req.features.nag.is_none() {
            let (strategy, parameters) = match memory_mode.as_str() {
                "three-stage" => (
                    gen_core::MemoryStrategy::StagedResidency,
                    gen_core::MemoryStrategyParameters::default(),
                ),
                "" if stage_residency => (
                    gen_core::MemoryStrategy::StagedResidency,
                    gen_core::MemoryStrategyParameters::default(),
                ),
                "" => (
                    gen_core::MemoryStrategy::Resident,
                    gen_core::MemoryStrategyParameters::default(),
                ),
                "tiled-vae" => (
                    gen_core::MemoryStrategy::BoundedDecode,
                    gen_core::MemoryStrategyParameters {
                        decode_tile_edge: Some(512),
                        decode_overlap: Some(128),
                        ..Default::default()
                    },
                ),
                "chunked-attention" => (
                    gen_core::MemoryStrategy::BoundedAttention,
                    gen_core::MemoryStrategyParameters {
                        decode_tile_edge: Some(512),
                        decode_overlap: Some(128),
                        attention_chunk_size: Some(pipeline::CONSTRAINED_ATTN_SCORES_BUDGET as u32),
                        ..Default::default()
                    },
                ),
                "streamed-blocks" => (
                    gen_core::MemoryStrategy::BoundedTransformerResidency,
                    gen_core::MemoryStrategyParameters {
                        decode_tile_edge: Some(512),
                        decode_overlap: Some(128),
                        attention_chunk_size: Some(pipeline::CONSTRAINED_ATTN_SCORES_BUDGET as u32),
                        transformer_window_size: Some(1),
                        ..Default::default()
                    },
                ),
                other => unreachable!("validated KREA_MEMORY_RUNG {other}"),
            };
            let engaged_composition = if raw || edit {
                if strategy == gen_core::MemoryStrategy::StagedResidency {
                    vec![
                        gen_core::MemoryStrategy::Resident,
                        gen_core::MemoryStrategy::StagedResidency,
                    ]
                } else {
                    vec![gen_core::MemoryStrategy::Resident]
                }
            } else {
                build_krea_turbo_memory_strategy_contract(&spec).engaged_composition(strategy)
            };
            let observed_calibration = if raw || edit {
                gen_core::MemoryCalibrationIdentity::new(
                    RESIDENCY_CALIBRATION_FINGERPRINT,
                    spec.load_shape,
                )
            } else {
                build_krea_turbo_memory_strategy_contract(&spec)
                    .calibration
                    .clone()
                    .expect("Krea Turbo contract must export its calibration identity")
            };
            let evidence_load_shape = observed_calibration.load_shape;
            eprintln!(
                "{}",
                candle_gen::testkit::memory_evidence_v1_line(
                    candle_gen::testkit::MemoryEvidenceProbe {
                        resolved_route: id,
                        declared_calibration: candle_gen::testkit::expected_memory_calibration(
                            evidence_load_shape,
                        ),
                        observed_calibration,
                        tier: gen_core::MemoryNumericTier {
                            precision: spec.precision,
                            quant: actual_quant_tier(&spec, id)
                                .expect("resolve measured Krea tier"),
                            component_precision_floors: &[],
                        },
                        load_shape: evidence_load_shape,
                        mode: if edit {
                            gen_core::MemoryMode::Edit
                        } else {
                            gen_core::MemoryMode::TextToImage
                        },
                        overlay: edit.then(|| "edit-adapter".to_owned()),
                        geometry: gen_core::MemoryGeometry {
                            width: req.width,
                            height: req.height,
                            batch: req.count,
                            frames: 1,
                            reference_count: u32::from(edit),
                        },
                        strategy,
                        engaged_composition,
                        parameters,
                        observed_peak_bytes: live_peak_bytes,
                        harness_version: "candle-krea-residency-ladder-v1",
                        output_bytes: &img.pixels,
                    }
                )
            );
        } else {
            let quant = actual_quant_tier(&spec, id).expect("resolved Krea tier");
            eprintln!("NAG_KREA_TIER quant={quant:?} live_peak_bytes={live_peak_bytes}");
        }
        eprintln!(
            "MEMORY_EVIDENCE_DIAGNOSTIC id={id} gpu={} {}x{} steps={:?} repeats={repeats} \
             elapsed_s={elapsed_s:.3} repeat_elapsed_s={repeat_elapsed:?} | {report} | bytes={} out={out}",
            candle_gen::testkit::probe_gpu(),
            req.width,
            req.height,
            req.steps,
            img.pixels.len(),
        );
        for (repeat, phase, peak_gb) in phase_peaks {
            eprintln!(
                "KREA_PHASE rung={memory_mode} repeat={repeat} phase={phase} peak_gb={peak_gb:.3}"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED tests::krea_probed_generate_for_offload_ab");
    }

    #[cfg(all(feature = "cuda", feature = "model-inference-proof"))]
    #[test]
    #[ignore = "requires the pinned Krea Turbo Q4 snapshot and the dedicated CUDA lane"]
    fn krea_nag_q4_bounded_cuda() {
        let root =
            std::env::var_os("KREA_TURBO_DIR").expect("select pinned Krea Turbo Q4 snapshot");
        let output = std::path::PathBuf::from(
            std::env::var_os("MODEL_PROOF_OUTPUT_DIR").expect("select proof artifact directory"),
        );
        let spec = LoadSpec::new(WeightsSource::Dir(root.into()));
        let generator = load(&spec).expect("load Krea Turbo Q4");
        candle_gen::testkit::run_bounded_nag_proof(
            generator.as_ref(),
            "krea",
            pipeline::CONSTRAINED_ATTN_SCORES_BUDGET as u64,
            &output,
        );
        println!("\nMODEL_INFERENCE_BODY_COMPLETED tests::krea_nag_q4_bounded_cuda");
    }

    /// Test helper: attach a ConvRot DiT single-file selector on `text_encoder` (sc-9300).
    trait WithConvRot {
        fn with_convrot_text_encoder(self) -> Self;
    }
    impl WithConvRot for LoadSpec {
        fn with_convrot_text_encoder(mut self) -> Self {
            self.components.insert(
                KREA_CONVROT_DIT_COMPONENT.to_owned(),
                WeightsSource::File("/krea2_int8_convrot.safetensors".into()),
            );
            self
        }
    }

    // --- Multi-phase Raw denoise (epic 13879, sc-13887) — the candle mirror of mlx-gen-krea's sc-13884.
    // These pin the request-validation gates (Raw-only / from-noise / diff-patch reject); the schedule
    // decomposition + per-phase adapter resolution are pinned in `crate::multiphase`'s own unit tests, and
    // the shared-core per-phase adapter toggle in `candle_gen::quant::AdaptLinear`'s tests
    // (`clear_adapters_reverts_to_bare_base_and_repush_reinstalls`).

    fn phase(steps: u32, guidance: Option<f32>) -> gen_core::GenerationPhase {
        gen_core::GenerationPhase {
            steps,
            guidance,
            adapters: vec![],
        }
    }

    fn phase_req(phases: Vec<gen_core::GenerationPhase>) -> GenerationRequest {
        GenerationRequest {
            prompt: "a red apple on a wooden table".into(),
            width: 1024,
            height: 1024,
            features: candle_gen::gen_core::FeatureParams {
                phases: Some(phases),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// The canonical Raw multi-phase split (CFG-on then CFG-off, base-only) validates on `krea_2_raw`.
    #[test]
    fn multiphase_base_only_guidance_split_validates_on_raw() {
        let r = phase_req(vec![phase(20, Some(3.5)), phase(8, Some(0.0))]);
        assert!(validate_phases(KREA_2_RAW_ID, &r).is_ok());
    }

    #[test]
    fn ordinary_raw_text_to_image_compiles_native_single_phase_plan() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(tmp.path().into()));
        let request = GenerationRequest {
            prompt: "a courtyard".into(),
            width: 1024,
            height: 1024,
            steps: Some(4),
            ..Default::default()
        };
        let registry = provider_registry().unwrap();
        assert!(raw_single_phase_plan_required(&request));
        let plan = registry
            .compile_render_plan(KREA_2_RAW_ID, &spec, &request)
            .unwrap()
            .unwrap();
        assert!(plan.adapter_phases().is_empty());
        assert_eq!(plan.executed_steps(), 4);
        assert_eq!(plan.sigmas().len(), 5);
        assert!(!raw_single_phase_plan_required(&GenerationRequest {
            features: gen_core::FeatureParams {
                pid: Some(gen_core::PidParams::enabled()),
                ..Default::default()
            },
            ..request
        }));
    }

    #[test]
    fn ordinary_raw_optimized_plan_reaches_native_planned_execution() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(tmp.path());
        let registry = provider_registry().unwrap();
        let generator = registry.load(KREA_2_RAW_ID, &spec).unwrap();
        let request = GenerationRequest {
            prompt: "a courtyard".into(),
            width: 1024,
            height: 1024,
            steps: Some(4),
            memory: Some(gen_core::GenerationMemory {
                chunk_attention: true,
                attention_chunk_size: Some(SUPPORTED_ATTENTION_CHUNK_SIZES[0]),
                ..Default::default()
            }),
            ..Default::default()
        };
        let plan = registry
            .compile_render_plan(KREA_2_RAW_ID, &spec, &request)
            .unwrap()
            .unwrap();
        request.cancel.cancel();
        assert!(matches!(
            generator.generate_planned_with_memory_execution(
                &request,
                &plan,
                None,
                None,
                &mut |_| {}
            ),
            Err(gen_core::Error::Canceled)
        ));
        assert!(matches!(
            generator.generate_planned_with_execution(&request, &plan, None, None, &mut |_| {}),
            Err(gen_core::Error::Canceled)
        ));
    }

    #[test]
    fn multiphase_registry_compiles_raw_plan_and_refuses_folded_patch_before_loading() {
        let tmp = tempfile::tempdir().unwrap();
        let request = phase_req(vec![phase(2, Some(3.5)), phase(1, Some(0.0))]);
        let spec = LoadSpec::new(WeightsSource::Dir(tmp.path().into()));
        let registry = provider_registry().unwrap();
        let plan = registry
            .compile_render_plan(KREA_2_RAW_ID, &spec, &request)
            .unwrap()
            .unwrap();
        assert_eq!(plan.adapter_phases().len(), 2);
        assert!(plan.adapter_phases_need_negative());
        assert_eq!(plan.executed_steps(), 3);

        let source = tmp.path().join("patch.safetensors");
        let weight = candle_gen::candle_core::Tensor::zeros(
            (1, 1),
            candle_gen::candle_core::DType::F32,
            &candle_gen::candle_core::Device::Cpu,
        )
        .unwrap();
        candle_gen::candle_core::safetensors::save(
            &std::collections::HashMap::from([("img_in.diff", weight)]),
            &source,
        )
        .unwrap();
        let spec = spec.with_adapters(vec![AdapterSpec::new(
            source,
            1.0,
            gen_core::AdapterKind::Lora,
        )]);
        assert!(matches!(
            registry.compile_render_plan(KREA_2_RAW_ID, &spec, &request),
            Err(gen_core::Error::Unsupported(message)) if message.contains("diff-patch")
        ));
    }

    #[test]
    fn turbo_plan_uses_native_schedule_and_exact_source_before_load() {
        let fixture = tempfile::tempdir().unwrap();
        let mut spec = valid_imported_spec(fixture.path(), "model.safetensors");
        let registry = crate::provider_registry().unwrap();
        let request = GenerationRequest {
            prompt: "A courtyard".into(),
            width: 512,
            height: 768,
            steps: Some(8),
            seed: Some(u64::MAX),
            count: 2,
            ..Default::default()
        };
        assert!(matches!(
            registry.compile_render_plan(KREA_2_TURBO_ID, &spec, &request),
            Err(gen_core::Error::Unsupported(message)) if message.contains("finalized file source pins")
        ));
        spec.prepare_file_sources().unwrap();
        let plan = registry
            .compile_render_plan(KREA_2_TURBO_ID, &spec, &request)
            .unwrap()
            .unwrap();
        assert_eq!(plan.denoise_sigmas(), crate::schedule::turbo_sigmas(8));
        assert_eq!(plan.executed_steps(), 8);
        assert_eq!(plan.capture_sigma(), 0.0);
        assert_eq!(plan.packed_tokens(), (512 / 16) * (768 / 16));
        assert_eq!(plan.base_seed(), u64::MAX);
        assert_eq!(plan.image_count(), 2);
        assert_eq!(plan.sampler(), "euler");
        assert!(plan.check_request(&descriptor(), &request).is_ok());
        assert!(plan.check_load_spec(&spec).is_ok());
        let run = gen_core::RenderRun::with_phase_observer(&plan, &request.cancel, None);
        run.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
        let seeds = run
            .images(
                &mut |_| {},
                Ok::<_, gen_core::Error>,
                |_, seed, _| Ok(seed),
                |_, seed, _| Ok(seed),
            )
            .unwrap();
        assert_eq!(seeds, [u64::MAX, 0]);

        let shifted = GenerationRequest {
            scheduler: Some("karras".into()),
            scheduler_shift: Some(1.3),
            ..request
        };
        let shifted_plan = registry
            .compile_render_plan(KREA_2_TURBO_ID, &spec, &shifted)
            .unwrap()
            .unwrap();
        let native = crate::schedule::turbo_sigmas(8);
        let expected = candle_gen::resolve_flow_schedule_with_shift(
            Some("karras"),
            Some(1.3),
            crate::schedule::TURBO_MU as f32,
            8,
            &native,
        )
        .unwrap();
        assert_eq!(shifted_plan.denoise_sigmas(), expected);
        let mut other = valid_imported_spec(fixture.path(), "other.safetensors");
        other.prepare_file_sources().unwrap();
        assert!(matches!(
            plan.check_load_spec(&other),
            Err(gen_core::Error::Unsupported(_))
        ));
    }

    #[test]
    fn turbo_hires_plans_clip_the_reference_window_and_keep_terminal_noop() {
        let spec = LoadSpec::new(WeightsSource::Dir("/unused-krea-plan-fixture".into()));
        let registry = crate::provider_registry().unwrap();
        let base = GenerationRequest {
            prompt: "A courtyard".into(),
            width: 512,
            height: 512,
            steps: Some(8),
            seed: Some(19),
            ..Default::default()
        };
        let fidelity = 1.0 - 0.4;
        for steps in [1, 5] {
            let refine = GenerationRequest {
                width: 768,
                height: 768,
                steps: Some(steps),
                sampler: Some("heun".into()),
                ..base.clone()
            };
            let reference = gen_core::ProducedReference {
                from_pass: 0,
                width: refine.width,
                height: refine.height,
                strength: Some(fidelity),
            };
            let compiled = registry
                .compile_multi_pass_render_plan(
                    KREA_2_TURBO_ID,
                    &spec,
                    &[
                        gen_core::PlannedPassRequest {
                            request: &base,
                            produced_reference: None,
                        },
                        gen_core::PlannedPassRequest {
                            request: &refine,
                            produced_reference: Some(reference),
                        },
                    ],
                )
                .unwrap()
                .unwrap();
            let [first, second] = compiled.passes() else {
                unreachable!()
            };
            assert_eq!(first.executed_steps(), 8);
            assert_eq!(second.pass_index(), 1);
            assert_eq!(second.produced_reference(), Some(reference));
            assert_eq!(second.sampler(), "heun");
            let expected = crate::schedule::turbo_sigmas(steps as usize);
            let start = pipeline::init_time_step(steps as usize, Some(fidelity));
            assert_eq!(second.denoise_sigmas(), &expected[start..]);
            assert_eq!(second.executed_steps(), if steps == 1 { 0 } else { 2 });
            assert_eq!(compiled.total_executed_steps(), 8 + second.executed_steps());
            assert!(second.check_load_spec(&spec).is_ok());
            let mut live = refine;
            live.conditioning = vec![Conditioning::Reference {
                image: Image {
                    width: reference.width,
                    height: reference.height,
                    pixels: vec![93; (reference.width * reference.height * 3) as usize],
                },
                strength: reference.strength,
            }];
            assert!(second.check_request(&descriptor(), &live).is_ok());
            let single = registry
                .compile_render_plan(KREA_2_TURBO_ID, &spec, &live)
                .unwrap()
                .unwrap();
            assert_eq!(single.denoise_sigmas(), second.denoise_sigmas());
            if let Conditioning::Reference { image, .. } = &mut live.conditioning[0] {
                image.pixels[0] ^= 1;
            }
            assert!(single.check_request(&descriptor(), &live).is_err());
            assert!(second.check_request(&descriptor(), &live).is_ok());
            if let Conditioning::Reference { strength, .. } = &mut live.conditioning[0] {
                *strength = Some(0.4);
            }
            assert!(second.check_request(&descriptor(), &live).is_err());
        }
    }

    #[test]
    fn imported_turbo_refiner_scope_binds_only_the_admitted_produced_pass() {
        use gen_core::{MemoryMode, MemoryOptimizationAuthority, MemoryPhase, MemoryStrategy};
        let fixture = tempfile::tempdir().unwrap();
        let mut spec = valid_imported_spec(fixture.path(), "fixture.safetensors");
        spec.prepare_file_sources().unwrap();
        let mut generator = sequential_generator(descriptor());
        let WeightsSource::File(path) = &spec.weights else {
            unreachable!()
        };
        generator.native_dit = Some(spec.file_pin_for(path).unwrap());
        generator.file_pin_spec = spec.clone();
        let registry = crate::provider_registry().unwrap();
        let base = GenerationRequest {
            prompt: "a courtyard".into(),
            width: 512,
            height: 512,
            steps: Some(2),
            ..Default::default()
        };
        let mut refine = GenerationRequest {
            steps: Some(1),
            ..base.clone()
        };
        let plan = registry
            .compile_multi_pass_render_plan(
                KREA_2_TURBO_ID,
                &spec,
                &[
                    gen_core::PlannedPassRequest {
                        request: &base,
                        produced_reference: None,
                    },
                    gen_core::PlannedPassRequest {
                        request: &refine,
                        produced_reference: Some(gen_core::ProducedReference {
                            from_pass: 0,
                            width: 512,
                            height: 512,
                            strength: Some(0.6),
                        }),
                    },
                ],
            )
            .unwrap()
            .unwrap();
        let refiner = &plan.passes()[1];
        refine.conditioning.push(Conditioning::Reference {
            image: Image {
                width: 512,
                height: 512,
                pixels: vec![40; 512 * 512 * 3],
            },
            strength: Some(0.6),
        });
        let mut context =
            resident_memory_context(generator.memory_strategy_contract().unwrap(), None);
        context.mode = MemoryMode::ImageToImage;
        context.optimization_authority = MemoryOptimizationAuthority::Resident;
        context.has_reference = true;
        context.geometry.reference_count = 1;

        assert!(matches!(
            generator.memory_strategy_safety_check(&context),
            gen_core::MemorySafetyDecision::Reject { .. }
        ));
        let standalone = registry
            .compile_render_plan(KREA_2_TURBO_ID, &spec, &refine)
            .unwrap()
            .unwrap();
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        {
            // Exercise the real registry wrapper before any components are materialized.
            let loaded = registry.load(KREA_2_TURBO_ID, &spec).unwrap();
            let mut context = context.clone();
            let contract = loaded.memory_strategy_contract().unwrap();
            let calibration = contract.calibration.as_ref().unwrap();
            context.calibration_abi = calibration.abi;
            context
                .calibration_fingerprint
                .clone_from(&calibration.fingerprint);
            context.load_shape = contract.load_shape;
            let mut handle = loaded
                .prepare_memory_execution(&refine, &context, Some(refiner))
                .unwrap()
                .unwrap();
            handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();
            assert!(loaded
                .prepare_memory_execution(&refine, &context, Some(&standalone))
                .is_err());
            context.budget.total_bytes = 64;
            assert!(loaded
                .prepare_memory_execution(&refine, &context, Some(refiner))
                .is_err());
            assert_eq!(
                loaded.retained_component_state().unwrap(),
                Some(gen_core::generator::GeneratorComponentResidency::default())
            );
        }
        assert!(generator
            .prepare_memory_execution(&refine, &context, Some(&standalone))
            .is_err());
        assert!(matches!(
            generator.generate_planned_with_memory_execution(&refine, refiner, None, None, &mut |_| {}),
            Err(gen_core::Error::Unsupported(message)) if message.contains("admitted planned request scope")
        ));
        let mut handle = generator
            .prepare_memory_execution(&refine, &context, Some(refiner))
            .unwrap()
            .unwrap();
        let mut mutated = refine.clone();
        if let Conditioning::Reference { strength, .. } = &mut mutated.conditioning[0] {
            *strength = Some(0.4);
        }
        assert!(handle.apply_to_request(&mut mutated).is_err());
        refine.memory = Some(gen_core::GenerationMemory {
            tile_vae_decode: true,
            ..Default::default()
        });
        handle.apply_to_request(&mut refine).unwrap();
        assert_eq!(
            refine.memory,
            generator
                .memory_strategy_contract()
                .unwrap()
                .generation_memory(&context.selection)
        );
        {
            let mut observer = handle
                .execution()
                .observer()
                .with_decode_validator(krea_decode_validator(KREA_2_TURBO_ID));
            let mut refiner_observer = KreaProducedReferenceObserver {
                pass: refiner.pass_index(),
                geometry: context.geometry,
                inner: Some(&mut observer),
            };
            use gen_core::PhaseObserver;
            let mut phase = gen_core::render::RenderPhaseIdentity {
                pass: 0,
                phase: 0,
                geometry: context.geometry,
            };
            assert!(refiner_observer
                .on_enter_phase(MemoryPhase::Conditioning, &phase)
                .is_err());
            phase.pass = 1;
            assert!(refiner_observer
                .on_enter_phase(MemoryPhase::Conditioning, &phase)
                .is_ok());
            assert!(refiner_observer
                .on_configure_decode(512, 128, context.geometry)
                .is_err());
        }
        handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();
        drop(handle);

        let mut rejected = context.clone();
        rejected.selection.strategy = MemoryStrategy::StagedResidency;
        assert!(generator
            .prepare_memory_execution(&refine, &rejected, Some(refiner))
            .is_err());
        rejected = context.clone();
        rejected.geometry.height = 768;
        assert!(generator
            .prepare_memory_execution(&refine, &rejected, Some(refiner))
            .is_err());
        rejected = context.clone();
        rejected.load_shape = gen_core::LoadShape::EagerMaterialization;
        assert!(generator
            .prepare_memory_execution(&refine, &rejected, Some(refiner))
            .is_err());
        rejected = context.clone();
        rejected.budget.total_bytes = 64;
        assert!(generator
            .prepare_memory_execution(&refine, &rejected, Some(refiner))
            .is_err());
        use gen_core::generator::GeneratorComponentResidency;
        assert_eq!(
            generator.retained_component_state().unwrap(),
            Some(GeneratorComponentResidency::default()),
            "a pinned lazy generator may be cached before any components are resident"
        );
        generator.native_dit = None;
        assert!(generator
            .prepare_memory_execution(&refine, &context, Some(refiner))
            .is_err());
        assert!(generator.retained_component_state().unwrap().is_none());

        // The ConvRot import uses the snapshot as primary, with the actual pinned DiT in the
        // named component. A standalone snapshot still cannot claim an imported refiner scope.
        let mut convrot = LoadSpec::new(WeightsSource::Dir(fixture.path().to_path_buf()))
            .with_component(KREA_CONVROT_DIT_COMPONENT, spec.weights.clone());
        convrot.prepare_file_sources().unwrap();
        generator.loaded_quant = actual_quant_tier(&convrot, KREA_2_TURBO_ID).unwrap();
        assert_eq!(generator.loaded_quant, Some(Quant::Q8));
        context.selection.tier.quant = generator.loaded_quant;
        generator.file_pin_spec = convrot.clone();
        let draft_refine = GenerationRequest {
            conditioning: Vec::new(),
            ..refine.clone()
        };
        let convrot_plan = registry
            .compile_multi_pass_render_plan(
                KREA_2_TURBO_ID,
                &convrot,
                &[
                    gen_core::PlannedPassRequest {
                        request: &base,
                        produced_reference: None,
                    },
                    gen_core::PlannedPassRequest {
                        request: &draft_refine,
                        produced_reference: refiner.produced_reference(),
                    },
                ],
            )
            .unwrap()
            .unwrap();
        let convrot_refiner = &convrot_plan.passes()[1];
        assert!(generator
            .prepare_memory_execution(&refine, &context, Some(refiner))
            .is_err());
        assert!(matches!(
            generator.generate_planned_with_memory_execution(
                &refine,
                convrot_refiner,
                None,
                None,
                &mut |_| {}
            ),
            Err(gen_core::Error::Unsupported(message)) if message.contains("admitted planned request scope")
        ));
        let mut handle = generator
            .prepare_memory_execution(&refine, &context, Some(convrot_refiner))
            .unwrap()
            .unwrap();
        handle.apply_to_request(&mut refine).unwrap();
        handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();
        assert_eq!(
            generator.retained_component_state().unwrap(),
            Some(GeneratorComponentResidency::default()),
            "admission leaves the sealed ConvRot DiT unloaded"
        );
    }

    #[test]
    fn imported_hires_price_reads_only_encoder_weights_at_loader_width() {
        let fixture = tempfile::tempdir().unwrap();
        let mut spec = valid_imported_spec(fixture.path(), "fixture.safetensors");
        spec.prepare_file_sources().unwrap();
        write_full_vae(fixture.path());
        let expected = KreaHiresEncoderWeights {
            source_bytes: 160,
            device_bytes: 320,
        };
        assert_eq!(hires_encoder_weights(&spec).unwrap(), expected);
        let root = WeightsSource::Dir(fixture.path().to_path_buf());
        let mut convrot = LoadSpec::new(root.clone())
            .with_component(KREA_CONVROT_DIT_COMPONENT, spec.weights.clone());
        convrot.prepare_file_sources().unwrap();
        assert_eq!(hires_encoder_weights(&convrot).unwrap(), expected);
        assert!(hires_encoder_weights(&LoadSpec::new(root)).is_err());
        let WeightsSource::File(path) = &spec.weights else {
            unreachable!()
        };
        std::fs::write(path, b"changed imported source").unwrap();
        assert!(matches!(
            hires_encoder_weights(&convrot),
            Err(gen_core::Error::Unsupported(message)) if message.contains("artifact seal mismatch")
        ));
    }

    #[test]
    fn turbo_immediate_generation_accepts_compatibility_file_sources() {
        let fixture = tempfile::tempdir().unwrap();
        let path = fixture.path().join("overlay.safetensors");
        let bytes = 1.0_f32.to_le_bytes();
        let factor = || {
            safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![1, 1], &bytes)
                .unwrap()
        };
        safetensors::tensor::serialize_to_file(
            [
                ("img_in.lora_A.weight", factor()),
                ("img_in.lora_B.weight", factor()),
            ],
            None,
            &path,
        )
        .unwrap();
        let spec = valid_directory_spec(fixture.path());
        let registry = crate::provider_registry().unwrap();
        let cancel = gen_core::CancelFlag::default();
        cancel.cancel();
        for spec in [
            spec.clone().with_adapters(vec![gen_core::AdapterSpec::new(
                path.clone(),
                1.0,
                gen_core::AdapterKind::Lora,
            )]),
            spec.with_pid(
                WeightsSource::File(path),
                WeightsSource::Dir(fixture.path().to_path_buf()),
            ),
        ] {
            let req = GenerationRequest {
                prompt: "a courtyard".into(),
                width: 512,
                height: 512,
                cancel: cancel.clone(),
                features: candle_gen::gen_core::FeatureParams {
                    pid: (spec.pid.is_some()).then(candle_gen::gen_core::PidParams::enabled),
                    ..Default::default()
                },
                ..Default::default()
            };
            let generator = registry.load(KREA_2_TURBO_ID, &spec).unwrap();
            assert!(matches!(
                generator.generate(&req, &mut |_| {}),
                Err(gen_core::Error::Canceled)
            ));
            assert!(matches!(
                registry.compile_render_plan(KREA_2_TURBO_ID, &spec, &req),
                Err(gen_core::Error::Unsupported(message)) if message.contains("finalized file source pins")
            ));

            let mut prepared = spec.clone();
            prepared.prepare_file_sources().unwrap();
            let plan = registry
                .compile_render_plan(KREA_2_TURBO_ID, &prepared, &req)
                .unwrap()
                .unwrap();
            assert!(matches!(
                generator.generate_planned_with_memory_execution(&req, &plan, None, None, &mut |_| {}),
                Err(gen_core::Error::Unsupported(message)) if message.contains("different model or adapter stack")
            ));
            let generator = registry.load(KREA_2_TURBO_ID, &prepared).unwrap();
            assert!(matches!(
                generator.generate_planned_with_memory_execution(
                    &req,
                    &plan,
                    None,
                    None,
                    &mut |_| {}
                ),
                Err(gen_core::Error::Canceled)
            ));
        }
    }

    #[test]
    fn turbo_planner_preserves_phase_and_edit_route_boundaries() {
        let spec = LoadSpec::new(WeightsSource::Dir("/unused-krea-plan-fixture".into()));
        let registry = crate::provider_registry().unwrap();
        let mut request = phase_req(vec![phase(8, None)]);
        assert!(matches!(
            registry.compile_render_plan(KREA_2_TURBO_ID, &spec, &request),
            Err(gen_core::Error::Unsupported(message)) if message.contains("krea_2_raw")
        ));
        request.features.phases = None;
        let raw_plan = registry
            .compile_render_plan(KREA_2_RAW_ID, &spec, &request)
            .unwrap()
            .expect("ordinary Raw uses its compiled trajectory for memory adaptation");
        assert!(raw_plan.adapter_phases().is_empty());
        assert_eq!(raw_plan.executed_steps(), pipeline::RAW_STEPS);
        for id in [KREA_2_EDIT_ID, KREA_2_TURBO_EDIT_ID] {
            assert!(registry
                .compile_render_plan(id, &spec, &request)
                .unwrap()
                .is_none());
        }
    }

    /// Multi-phase is Raw-only in v1: Turbo/edit reject it (Turbo is CFG-free single-phase; edit is out
    /// of scope). Exercised through the full generator `validate`, so the whole request-gate chain runs.
    #[test]
    fn multiphase_rejected_on_non_raw_variants() {
        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path());
        let r = phase_req(vec![phase(8, None)]);
        for id in [KREA_2_TURBO_ID, KREA_2_EDIT_ID] {
            // Free-fn gate.
            let err = validate_phases(id, &r).unwrap_err().to_string();
            assert!(err.contains("supported on krea_2_raw"), "{id}: {err}");
            // And through the generator's `validate` (Turbo reaches the phase gate; edit resolves refs
            // first, but a phase request with no conditioning trips the Raw-only gate before that matters).
            if id == KREA_2_TURBO_ID {
                let g = crate::provider_registry().unwrap().load(id, &spec).unwrap();
                assert!(g
                    .validate(&r)
                    .unwrap_err()
                    .to_string()
                    .contains("supported on krea_2_raw"));
            }
        }
    }

    /// An empty phase list and a 0-step phase are malformed trajectories.
    #[test]
    fn multiphase_rejects_empty_list_and_zero_step_phase() {
        let empty = validate_phases(KREA_2_RAW_ID, &phase_req(vec![]))
            .unwrap_err()
            .to_string();
        assert!(empty.contains("at least one phase"), "{empty}");
        let zero = validate_phases(
            KREA_2_RAW_ID,
            &phase_req(vec![phase(4, None), phase(0, None)]),
        )
        .unwrap_err()
        .to_string();
        assert!(
            zero.contains("phase 1 must run at least one step"),
            "{zero}"
        );
    }

    /// Per-phase adapters are WIRED (sc-13887): the flagship "N steps Raw (CFG on) + M steps
    /// Raw+turbo-LoRA (CFG off)" request VALIDATES (no longer rejected). The adapter-index bounds check
    /// runs at `generate` time (`multiphase::resolve_phases`), not here — see the multiphase resolver
    /// tests.
    #[test]
    fn multiphase_accepts_per_phase_adapters() {
        let with_adapter = gen_core::GenerationPhase {
            steps: 8,
            guidance: Some(0.0),
            adapters: vec![gen_core::PhaseAdapter {
                adapter: 0,
                weight: Some(1.0),
            }],
        };
        assert!(validate_phases(
            KREA_2_RAW_ID,
            &phase_req(vec![phase(20, Some(3.5)), with_adapter])
        )
        .is_ok());
    }

    /// sc-13887 diff-patch guard: a multi-phase request on a model that had a `.diff`/`.diff_b`
    /// diff-patch folded at load is REJECTED loudly (the baked delta can't be toggled off per phase); a
    /// multi-phase request on a low-rank-only model (the epic's turbo-LoRA case) is ACCEPTED; and a
    /// single-phase request on a diff-patch model is unaffected.
    #[test]
    fn multiphase_rejected_on_diff_patch_model_but_allowed_low_rank() {
        let mp = phase_req(vec![phase(20, Some(3.5)), phase(8, Some(0.0))]);
        // diff-patch folded at load → multi-phase rejected with the diff-patch error.
        let err = ensure_multiphase_allowed_for(KREA_2_RAW_ID, true, &mp)
            .unwrap_err()
            .to_string();
        assert!(err.contains("diff-patch"), "{err}");
        assert!(err.contains(".diff/.diff_b"), "{err}");
        // Low-rank-only model (no diff-patch) → the same multi-phase request is allowed.
        assert!(ensure_multiphase_allowed_for(KREA_2_RAW_ID, false, &mp).is_ok());
        // A single-phase request on a diff-patch model is unaffected (the guard is phases-only).
        let single = GenerationRequest {
            prompt: "x".into(),
            width: 1024,
            height: 1024,
            ..Default::default()
        };
        assert!(ensure_multiphase_allowed_for(KREA_2_RAW_ID, true, &single).is_ok());
    }

    /// Multi-phase renders from pure noise — reference/edit conditioning and the PiD decoder are
    /// rejected (t2i-from-noise only in v1).
    #[test]
    fn multiphase_rejects_reference_and_pid() {
        let mut with_ref = phase_req(vec![phase(8, None)]);
        with_ref.conditioning = vec![Conditioning::Reference {
            image: ref_image(64, 64),
            strength: None,
        }];
        assert!(validate_phases(KREA_2_RAW_ID, &with_ref)
            .unwrap_err()
            .to_string()
            .contains("renders from pure noise"));

        let mut with_pid = phase_req(vec![phase(8, None)]);
        with_pid.features.pid = Some(candle_gen::gen_core::PidParams::enabled());
        assert!(validate_phases(KREA_2_RAW_ID, &with_pid)
            .unwrap_err()
            .to_string()
            .contains("PiD decoder"));
    }

    /// `phases: None` is the ordinary single-phase render — validation is unchanged, both through the
    /// free gate and the full generator `validate`.
    #[test]
    fn single_phase_request_is_unaffected() {
        let single = GenerationRequest {
            prompt: "x".into(),
            width: 1024,
            height: 1024,
            ..Default::default()
        };
        assert!(validate_phases(KREA_2_RAW_ID, &single).is_ok());
        assert_eq!(single.features.phases, None);
        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path());
        let g = crate::provider_registry()
            .unwrap()
            .load(KREA_2_RAW_ID, &spec)
            .unwrap();
        assert!(g.validate(&single).is_ok());
    }

    #[test]
    fn pag_capabilities_advertised_on_all_four_krea_variants_and_cleared_on_control() {
        for desc in [
            descriptor(),
            turbo_edit_descriptor(),
            raw_descriptor(),
            edit_descriptor(),
            crate::control_registry::descriptor(),
        ] {
            assert!(
                gen_core::registry::model_descriptor_errors(&desc).is_empty(),
                "{}: {:?}",
                desc.id,
                gen_core::registry::model_descriptor_errors(&desc)
            );
        }

        for desc in [descriptor(), turbo_edit_descriptor()] {
            assert_eq!(
                desc.capabilities.nag,
                Some(
                    gen_core::NagCapability::new(0.0, 0.0)
                        .with_workspace(gen_core_family::KREA_NAG_WORKSPACE)
                )
            );
            let pag = desc
                .capabilities
                .pag
                .as_ref()
                .expect("Turbo PAG advertised");
            assert_eq!(pag.num_blocks, 28);
            assert_eq!(pag.block_domain, "single_stream_blocks");
            assert_eq!(pag.default_layers, vec![14]);
            assert_eq!(pag.default_start, 0.0);
            assert_eq!(pag.default_stop, 0.75);
            assert_eq!(pag.recommended_scale, 1.2);
            assert_eq!(pag.max_scale, 15.0);
        }

        for desc in [raw_descriptor(), edit_descriptor()] {
            assert_eq!(
                desc.capabilities.nag,
                Some(
                    gen_core::NagCapability::new(pipeline::RAW_GUIDANCE, 0.0)
                        .with_workspace(gen_core_family::KREA_NAG_WORKSPACE)
                )
            );
            let pag = desc.capabilities.pag.as_ref().expect("Raw PAG advertised");
            assert_eq!(pag.num_blocks, 28);
            assert_eq!(pag.block_domain, "single_stream_blocks");
            assert_eq!(pag.default_layers, vec![14]);
            assert_eq!(pag.default_start, 0.0);
            assert_eq!(pag.default_stop, 1.0);
            assert_eq!(pag.recommended_scale, 1.5);
            assert_eq!(pag.max_scale, 15.0);
        }

        let ctrl = crate::control_registry::descriptor();
        assert!(ctrl.capabilities.nag.is_none());
        let nag_request = GenerationRequest {
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "blur".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(
            matches!(ctrl.capabilities.validate_request(ctrl.id,&nag_request), Err(gen_core::Error::Unsupported(message)) if message.contains("NAG"))
        );
        assert!(ctrl.capabilities.pag.is_none());
        let ctrl_req = GenerationRequest {
            prompt: "a pose".into(),
            width: 1024,
            height: 1024,
            conditioning: vec![Conditioning::Control {
                image: ref_image(1024, 1024),
                kind: gen_core::ControlKind::Pose,
                scale: Some(1.0),
            }],
            features: candle_gen::gen_core::FeatureParams {
                pag: Some(gen_core::PagConfig {
                    scale: 1.2,
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(matches!(
            ctrl.capabilities.validate_request(ctrl.id, &ctrl_req),
            Err(gen_core::Error::Unsupported(_))
        ));
    }

    #[test]
    fn pag_request_validation_enforces_block_range_zero_scale_noop_and_executed_steps() {
        use gen_core::PagConfig;

        let fixture = tempfile::tempdir().unwrap();
        let spec = valid_directory_spec(fixture.path());
        let registry = crate::provider_registry().unwrap();

        for id in [
            KREA_2_TURBO_ID,
            KREA_2_RAW_ID,
            KREA_2_EDIT_ID,
            KREA_2_TURBO_EDIT_ID,
        ] {
            let g = registry.load(id, &spec).unwrap();
            let mut base = GenerationRequest {
                prompt: "a lighthouse".into(),
                width: 1024,
                height: 1024,
                ..Default::default()
            };
            if matches!(id, KREA_2_EDIT_ID | KREA_2_TURBO_EDIT_ID) {
                base.conditioning = vec![Conditioning::Reference {
                    image: ref_image(64, 64),
                    strength: None,
                }];
            }

            let mut ok_default = base.clone();
            ok_default.features.pag = Some(PagConfig {
                scale: 1.5,
                ..Default::default()
            });
            assert!(g.validate(&ok_default).is_ok());
            assert_eq!(
                g.descriptor()
                    .capabilities
                    .resolve_pag(id, &ok_default)
                    .unwrap()
                    .unwrap()
                    .layers,
                vec![14]
            );

            let mut ok_bounds = base.clone();
            ok_bounds.features.pag = Some(PagConfig {
                scale: 1.5,
                layers: Some(vec![27, 0, 14, 0]),
                ..Default::default()
            });
            assert!(g.validate(&ok_bounds).is_ok());
            assert_eq!(
                g.descriptor()
                    .capabilities
                    .resolve_pag(id, &ok_bounds)
                    .unwrap()
                    .unwrap()
                    .layers,
                vec![0, 14, 27]
            );

            // scale == 0.0 resolves to None (strict zero-pass no-op), while still rejecting block >= 28.
            let mut zero_noop = base.clone();
            zero_noop.features.pag = Some(PagConfig {
                scale: 0.0,
                layers: Some(vec![14]),
                ..Default::default()
            });
            assert!(g.validate(&zero_noop).is_ok());
            assert_eq!(
                g.descriptor()
                    .capabilities
                    .resolve_pag(id, &zero_noop)
                    .unwrap(),
                None
            );

            let mut bad_zero_layer = base.clone();
            bad_zero_layer.features.pag = Some(PagConfig {
                scale: 0.0,
                layers: Some(vec![28]),
                ..Default::default()
            });
            assert!(g.validate(&bad_zero_layer).is_err());

            for bad in [
                PagConfig {
                    scale: 1.5,
                    layers: Some(vec![28]),
                    ..Default::default()
                },
                PagConfig {
                    scale: -0.1,
                    ..Default::default()
                },
                PagConfig {
                    scale: 15.1,
                    ..Default::default()
                },
                PagConfig {
                    scale: f32::NAN,
                    ..Default::default()
                },
                PagConfig {
                    scale: 1.5,
                    start: Some(0.8),
                    stop: Some(0.2),
                    ..Default::default()
                },
            ] {
                let mut invalid = base.clone();
                invalid.features.pag = Some(bad);
                assert!(g.validate(&invalid).is_err());
            }
        }

        // Turbo and Turbo Edit share the guidance/negative-prompt capability surface (defaulting
        // guidance to 0.0 / CFG-off while accepting explicit overrides and rejecting non-empty
        // negative prompts when CFG is off).
        let turbo_edit = turbo_edit_descriptor();
        assert!(turbo_edit.capabilities.supports_guidance);
        assert!(turbo_edit.capabilities.supports_negative_prompt);
        assert!(!turbo_edit.capabilities.supports_true_cfg);

        // CFG-off (`guidance == 0.0`) with PAG across all four variants accepts absent or
        // whitespace-only negative prompts for 2-pass PAG, and rejects non-empty negative prompts.
        for id in [
            KREA_2_TURBO_ID,
            KREA_2_TURBO_EDIT_ID,
            KREA_2_RAW_ID,
            KREA_2_EDIT_ID,
        ] {
            let g = registry.load(id, &spec).unwrap();
            let mut base_zero = GenerationRequest {
                prompt: "a portrait".into(),
                width: 1024,
                height: 1024,
                guidance: Some(0.0),
                negative_prompt: None,
                features: candle_gen::gen_core::FeatureParams {
                    pag: Some(PagConfig {
                        scale: 1.5,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..Default::default()
            };
            if matches!(id, KREA_2_EDIT_ID | KREA_2_TURBO_EDIT_ID) {
                base_zero.conditioning = vec![Conditioning::Reference {
                    image: ref_image(64, 64),
                    strength: None,
                }];
            }
            assert!(g.validate(&base_zero).is_ok(), "{id} at g=0.0 without neg");

            let mut whitespace_neg = base_zero.clone();
            whitespace_neg.negative_prompt = Some("   ".into());
            assert!(
                g.validate(&whitespace_neg).is_ok(),
                "{id} at g=0.0 with whitespace neg"
            );

            let mut with_neg = base_zero;
            with_neg.negative_prompt = Some("blurry".into());
            assert!(
                matches!(g.validate(&with_neg), Err(gen_core::Error::Unsupported(_))),
                "{id} at g=0.0 must reject non-empty negative_prompt"
            );
        }

        // `guidance == 1.0` on Raw / Edit runs active true CFG (`krea_uses_cfg(1.0) == true`,
        // `2 * v_cond - v_uncond`), so both absent and non-empty negative prompts are accepted.
        for id in [KREA_2_RAW_ID, KREA_2_EDIT_ID] {
            let g = registry.load(id, &spec).unwrap();
            let mut r = GenerationRequest {
                prompt: "a portrait".into(),
                width: 1024,
                height: 1024,
                guidance: Some(1.0),
                negative_prompt: None,
                features: candle_gen::gen_core::FeatureParams {
                    pag: Some(PagConfig {
                        scale: 1.5,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..Default::default()
            };
            if id == KREA_2_EDIT_ID {
                r.conditioning = vec![Conditioning::MultiReference {
                    images: vec![ref_image(64, 64), ref_image(64, 64)],
                }];
            }
            assert!(g.validate(&r).is_ok());
            r.negative_prompt = Some("blurry".into());
            assert!(g.validate(&r).is_ok());
        }

        // Multiphase Raw: rejects non-empty negative_prompt when every phase resolves to CFG-off
        // (`0.0`), accepts when any phase resolves to nonzero CFG (including `1.0`).
        let raw_g = registry.load(KREA_2_RAW_ID, &spec).unwrap();
        let all_cfg_off = GenerationRequest {
            prompt: "a portrait".into(),
            width: 1024,
            height: 1024,
            guidance: Some(0.0),
            negative_prompt: Some("blurry".into()),
            features: candle_gen::gen_core::FeatureParams {
                phases: Some(vec![phase(20, Some(0.0)), phase(8, None)]),
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(matches!(
            raw_g.validate(&all_cfg_off),
            Err(gen_core::Error::Unsupported(_))
        ));
        let all_cfg_off_no_neg = GenerationRequest {
            negative_prompt: None,
            ..all_cfg_off.clone()
        };
        assert!(raw_g.validate(&all_cfg_off_no_neg).is_ok());
        let mixed_cfg = GenerationRequest {
            features: candle_gen::gen_core::FeatureParams {
                phases: Some(vec![phase(20, Some(0.0)), phase(8, Some(1.0))]),
                ..Default::default()
            },
            ..all_cfg_off
        };
        assert!(raw_g.validate(&mixed_cfg).is_ok());

        assert!(!pipeline::krea_uses_cfg(0.0));
        assert!(pipeline::krea_uses_cfg(1.0));
        assert!(pipeline::krea_uses_cfg(3.5));

        // Executed step accounting for PagExecutionReport across T2I, Img2Img, and Multiphase.
        let t2i_req = GenerationRequest {
            prompt: "x".into(),
            width: 1024,
            height: 1024,
            ..Default::default()
        };
        assert_eq!(
            pipeline::executed_steps_for_request(false, None, &t2i_req).unwrap(),
            8
        );
        assert_eq!(
            pipeline::executed_steps_for_request(true, None, &t2i_req).unwrap(),
            52
        );
        assert_eq!(
            pipeline::executed_steps_for_request(false, Some(Some(0.5)), &t2i_req).unwrap(),
            4
        );
        assert_eq!(
            pipeline::executed_steps_for_request(false, Some(Some(1.0)), &t2i_req).unwrap(),
            0
        );
        let request = phase_req(vec![phase(20, Some(3.5)), phase(8, Some(1.0))]);
        let spec = LoadSpec::new(WeightsSource::Dir(PathBuf::new()));
        let plan = compile_raw_render_plan(&spec, &request).unwrap().unwrap();
        assert_eq!(plan.sigmas().len() - 1, 28);
    }
}
