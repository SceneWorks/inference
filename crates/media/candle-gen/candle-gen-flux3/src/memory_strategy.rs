//! The distilled FLUX 3 Candle request-memory contract (the shared ladder, sc-26235) — the Candle
//! twin of `mlx_gen_flux3::memory_strategy`, published through the seams the other Candle families
//! use (`gen_core::MemoryRegistration`, its weights-free contract fixture, and the executable
//! behavior registration).
//!
//! | rung | strategy | `flux3_klein` |
//! |---|---|---|
//! | 0 | [`MemoryStrategy::Resident`] | implemented |
//! | 1 | [`MemoryStrategy::StagedResidency`] | **implemented** — the Qwen3-VL tower is loaded, encodes, and is dropped before the DiT + autoencoder load |
//! | 2 | [`MemoryStrategy::BoundedDecode`] | missing — the autoencoder decodes whole (the tiled decode is sc-26241's) |
//! | 3 | [`MemoryStrategy::BoundedAttention`] | missing |
//! | 4 | [`MemoryStrategy::BoundedTransformerResidency`] | missing |
//!
//! # What each declaration is true of
//!
//! * **Rung 1.** [`crate::model::Flux3Klein`] holds a request-scoped [`candle_gen::Residency`]: a
//!   request whose admitted `GenerationMemory::stage_residency` is set (written by the request
//!   scope this module opens), or any request of a generator loaded `OffloadPolicy::Sequential`,
//!   evicts the warm pair, loads the text encoder, encodes, synchronizes, drops the encoder, then
//!   loads the DiT and the autoencoder. The staged weight floor is therefore
//!   `max(tower, DiT + autoencoder)`, never the sum.
//! * **Rungs 2–4 are `Missing`, not "not applicable".** The route has an autoencoder, attention
//!   and a block stack, so all three describe real work; none is wired in S2. See
//!   [`DECODE_NOT_ENABLED`], [`ATTENTION_NOT_ENABLED`] and [`TRANSFORMER_WINDOW_NOT_ENABLED`].
//!   (The shared i32-overflow guards the DiT attention and the autoencoder convolutions run
//!   through are correctness bounds, not a selectable memory rung.)
//!
//! # Nothing here is a measurement
//!
//! The contract carries the route shape and, for a materialized package, the resident bytes of
//! the components the loaders build — priced from safetensors **headers** at the width each
//! loader materializes them (the DiT at the compute dtype for every tensor of rank ≥ 2 and f32
//! for the q/k norm scales, the Qwen3-VL language tower at the dtype the production device runs
//! it in, the autoencoder at f32). No activation number is published and this crate registers no
//! `ActivationMemoryRegistration`: that carrier is measurement-only, and the epic's terminal
//! campaign owns the anchors. The fingerprint is distinct from the MLX twin's: the two backends
//! never share calibration evidence.

use std::path::Path;

use candle_gen::candle_core::DType;
use candle_gen::gen_core::flux3::BASE_MODEL_ID;
use candle_gen::gen_core::weightsmeta::{safetensors_path_tensor_headers, SafetensorsTensorHeader};
#[cfg(not(test))]
use candle_gen::gen_core::MemoryBehaviorFixture;
use candle_gen::gen_core::{
    self, Error as CoreError, LoadSpec, MemoryArchitectureFacts, MemoryAssetFacts,
    MemoryFormulaVariable, MemoryNumericTier, MemoryProviderContract, MemoryRunContext,
    MemorySafetyDecision, MemoryStrategy, Precision, Quant, ResidentRequestMemory,
    Result as CoreResult, RouteAttentionMemorySpec, RouteBlockStackMemorySpec,
    RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule,
    RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec, RouteMemoryBackendSpec,
    RouteMemoryContractSpec, RouteMemoryDerivationMode, RouteMemoryFormulaSpec,
    RouteMemoryLoadRules, RouteMemoryRuntimeFacts, RouteMemorySurfaceUniverse, RouteOverlayDirRule,
    RoutePhaseFactsSpec, RouteStagedResidencyMode, RouteSynchronizedPhaseRelease,
    RouteWindowOverlayPolicy, RouteWindowSequentialOffload, TransformerComponent,
};
#[cfg(test)]
use candle_gen::gen_core::{
    LoadShape, MemoryBackendRealization, MemoryBehaviorFixture, MemoryBehaviorRoute,
    MemoryFormulaKind, MemoryMode, MemoryStrategySupport, OffloadPolicy,
};
use gen_core_flux3::artifacts::NativeDitStorage;
use gen_core_flux3::quantization::DitFormat;
use gen_core_flux3::{resolve_checkpoint, Flux3Config, GenerationResources, TextEncoderConfig};

use crate::model::MODEL_ID;

/// Content fingerprint of the contract. Load shape is a separate typed axis on
/// [`candle_gen::gen_core::MemoryCalibrationIdentity`], so it is deliberately absent from the string.
pub const MEMORY_CALIBRATION_FINGERPRINT: &str = "flux3-klein-candle-derived-2026-10-15-v1";

/// Why rung 2 is declared `Missing` (applicable, not enabled): the autoencoder's decoder runs
/// whole-image GroupNorm resnets; a bounded decode is the normalization-correct tiled tail the
/// FLUX.2 crate has (sc-19753), not yet ported to this autoencoder (sc-26241).
pub const DECODE_NOT_ENABLED: &str =
    "the FLUX 3 autoencoder decodes the whole image; the normalization-correct tiled decode tail \
     is not ported to it yet (sc-26241)";

/// Why rung 3 is declared `Missing`: the shared bounded-attention plan's saving is a per-family
/// real-weight measurement this story's lane cannot take, and no request budget is wired through
/// `Flux3Dit::forward` (the i32-overflow guard it runs through is a correctness bound).
pub const ATTENTION_NOT_ENABLED: &str =
    "bounded attention is not wired through Flux3Dit::forward: the shared plan's saving is a \
     per-family real-weight measurement";

/// Why rung 4 is declared `Missing`: the loader materializes the whole DiT at load; there is no
/// deferred-materialization load shape and no block-window inference loader.
pub const TRANSFORMER_WINDOW_NOT_ENABLED: &str =
    "the FLUX 3 loader materializes the whole DiT at load; there is no deferred-materialization \
     load shape or block-window inference loader";

/// The numeric tier a spec loads: its precision and its DiT storage tier (`None` dense, or the
/// GGML Q4_1 / Q8_0 package `LoadSpec::quantize` selects). No component is resident above the
/// selected width; the encoder and autoencoder keep their own representations. Production resolves
/// it through the profile's [`gen_core::MemoryProfileTier::Requested`].
#[cfg(test)]
fn loaded_tier(spec: &LoadSpec) -> MemoryNumericTier {
    MemoryNumericTier {
        precision: spec.precision,
        quant: spec.quantize,
        component_precision_floors: &[],
    }
}

pub const DECODE_TILE_EDGES: &[u32] = &[768, 640, 512];
pub const DECODE_TILE_EDGE: u32 = 768;
pub const DECODE_OVERLAP: u32 = 128;
pub const ATTENTION_CHUNK_SIZE: u32 = 67_108_864;
pub const TRANSFORMER_WINDOW_SIZE: u32 = 1;
const FLUX3_TRANSFORMER_WINDOW_SIZES: &[u32] = &[TRANSFORMER_WINDOW_SIZE];
const FLUX3_TRANSFORMER_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];

/// Both `EagerMaterialization` and `DeferredMaterialization` are supported (the latter routes
/// DiT blocks through `CandleBlockStack` on demand).
pub(crate) fn refuse_deferred_load_shape(_id: &str, _spec: &LoadSpec) -> CoreResult<()> {
    Ok(())
}

/// Refuse the spec axes that would make a contract describe a load that cannot happen.
fn refuse_unloadable_spec(id: &str, spec: &LoadSpec) -> CoreResult<()> {
    refuse_deferred_load_shape(id, spec)?;
    selected_storage(id, spec.quantize).map(|_| ())
}

/// The `'static` registry id of one of this crate's two routes (the request-scope config keeps
/// it). Anything else is not this provider.
pub(crate) fn route_id(provider_id: &str) -> CoreResult<&'static str> {
    match provider_id {
        MODEL_ID => Ok(MODEL_ID),
        BASE_MODEL_ID => Ok(BASE_MODEL_ID),
        other => Err(CoreError::Unsupported(format!(
            "{other}: not the FLUX 3 Candle memory provider"
        ))),
    }
}

/// The Candle native DiT storage a `LoadSpec::quantize` selects: dense, or the GGML Q4_1 / Q8_0
/// packages converted from the ORIGINAL dense checkpoint; on the CUDA build also the publisher
/// FP8R/NVFP4 artifacts as shipped. Every other format (and FP8R/NVFP4 off CUDA) is a typed
/// refusal naming `id`, never a dequantized or dense substitute.
pub fn selected_storage(id: &str, quant: Option<Quant>) -> CoreResult<NativeDitStorage> {
    storage_for(id, quant, "LoadSpec::quantize")
}

/// [`selected_storage`] with the refusal naming where the format came from (`origin`): the
/// caller's `LoadSpec::quantize`, or a publisher package's own quantization marker when the
/// caller selected nothing (see [`resolved_package_storage`]).
fn storage_for(id: &str, quant: Option<Quant>, origin: &str) -> CoreResult<NativeDitStorage> {
    Ok(match quant {
        None => NativeDitStorage::Publisher(DitFormat::Dense),
        Some(Quant::Q4) => NativeDitStorage::GgmlQ4_1,
        Some(Quant::Q8) => NativeDitStorage::GgmlQ8_0,
        // The frozen publisher artifacts, loaded as shipped onto their CUDA kernels. CUDA-only
        // formats are normal: other builds refuse them below rather than dequantizing.
        #[cfg(feature = "cuda")]
        Some(Quant::Fp8Rowwise) => NativeDitStorage::Publisher(DitFormat::Fp8Rowwise),
        #[cfg(feature = "cuda")]
        Some(Quant::Nvfp4) => NativeDitStorage::Publisher(DitFormat::Nvfp4),
        // Every format has a storage on the CUDA build; this refusal is the other builds'.
        #[cfg_attr(feature = "cuda", allow(unreachable_patterns))]
        Some(other) => {
            return Err(CoreError::Unsupported(format!(
                "{id}: {origin} {} has no Candle FLUX3 kernel on this build; the \
                 native Candle tiers are q4 (GGML Q4_1) and q8 (GGML Q8_0) converted from the \
                 original dense package",
                other.key()
            )))
        }
    })
}

/// The calibration identity of one numeric tier. A packed tier is a different stored footprint
/// and a different GEMM, so it never inherits the dense tier's identity.
pub fn tier_fingerprint(id: &str, base: &str, quant: Option<Quant>) -> CoreResult<String> {
    Ok(match selected_storage(id, quant)? {
        NativeDitStorage::Publisher(DitFormat::Dense) => base.to_owned(),
        storage => format!("{base}-{}", storage.key()?.replace('_', "-")),
    })
}

// ================================================================================================
// Pricing.
// ================================================================================================

/// Whether the build's production device ([`candle_gen::default_device`]) is the Candle CPU
/// backend. The contract prices the production device without opening it.
fn production_device_is_cpu() -> bool {
    !cfg!(any(feature = "cuda", feature = "metal"))
}

/// The dtype the Qwen3-VL tower is materialized in on the production device — the same rule as
/// [`crate::text_encoder::tower_dtype`]: the package's `text_encoder.dtype` on a GPU, f32 on the
/// Candle CPU backend.
pub fn production_tower_dtype(cfg: &TextEncoderConfig) -> CoreResult<DType> {
    let declared = crate::text_encoder::declared_tower_dtype(cfg)?;
    Ok(if production_device_is_cpu() {
        DType::F32
    } else {
        declared
    })
}

fn tensor_bytes(header: &SafetensorsTensorHeader, float_width: u64) -> CoreResult<u64> {
    if header.is_float() {
        header.materialized_bytes(float_width)
    } else {
        Ok(header.data_bytes)
    }
}

fn checked_sum(id: &str, parts: impl Iterator<Item = CoreResult<u64>>) -> CoreResult<u64> {
    candle_gen::gen_core::checked_byte_total(
        id,
        "component",
        parts.collect::<CoreResult<Vec<_>>>()?,
    )
}

/// Resident bytes of the DiT as [`crate::model::load_dit`] holds it: every tensor of rank two or
/// more at the compute dtype; vectors (the q/k norm scales) in f32.
pub fn dit_bytes(id: &str, weights: &Path, precision: Precision) -> CoreResult<u64> {
    let compute_width = compute_width(precision) as u64;
    let headers = safetensors_path_tensor_headers(weights)?;
    let encoded = candle_gen::logical_weights::projection_prices(
        weights,
        &headers,
        |h| if h.shape.len() >= 2 { compute_width } else { 4 },
        candle_gen::logical_weights::standard_linear_weight,
    )?;
    checked_sum(
        id,
        headers.iter().map(|header| {
            if let Some(&bytes) = encoded.get(&header.name) {
                return Ok(bytes);
            }
            tensor_bytes(
                header,
                if header.shape.len() >= 2 {
                    compute_width
                } else {
                    4
                },
            )
        }),
    )
}

/// Resident DiT bytes for an explicit native storage, as `Flux3Dit::load_with_storage` holds it:
///
/// * each packed target at its EXACT stored bytes (GGML block scales live inside the blocks;
///   publisher FP8 codes and packed E2M1 nibbles stage as stored), no dequantized copy anywhere;
/// * a publisher `<stem>.weight_scale` at its STAGED width whatever its stored rank: FP8R row
///   scales stage as f32 (4 B/element), NVFP4 block scales as their E4M3 bytes;
/// * every other matrix at the compute width and every vector at f32, exactly as the dense path;
/// * plus [`gen_core_flux3::packed_gemm::PACKED_GEMM_TRANSIENT_BUDGET`], charged ONCE as resident.
///   The row-chunk planner caps every packed launch (f32 activation copy, Q8/FP8/FP4 activation
///   codes, output and padding) at it, and it also bounds candle's grows-only CUDA quantized-matmul
///   workspace, which persists after the largest launch. An upper bound, not a measurement.
pub fn native_dit_bytes(
    id: &str,
    weights: &Path,
    precision: Precision,
    storage: NativeDitStorage,
    cfg: &gen_core_flux3::DitConfig,
) -> CoreResult<u64> {
    if storage == NativeDitStorage::Publisher(DitFormat::Dense) {
        return dit_bytes(id, weights, precision);
    }
    let headers = safetensors_path_tensor_headers(weights)?;
    storage.validate_headers(cfg, &headers)?;
    let targets = storage.packed_targets(cfg)?;
    let compute_width = compute_width(precision) as u64;
    let weights = checked_sum(
        id,
        headers.iter().map(|header| {
            if targets.contains(&header.name) {
                Ok(header.data_bytes)
            } else if header.name.ends_with(".weight_scale") {
                let elements = header
                    .shape
                    .iter()
                    .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
                    .ok_or_else(|| CoreError::Unsupported(format!("{id}: scale size overflow")))?;
                let staged = if storage == NativeDitStorage::Publisher(DitFormat::Fp8Rowwise) {
                    4
                } else {
                    1
                };
                elements
                    .checked_mul(staged)
                    .ok_or_else(|| CoreError::Unsupported(format!("{id}: scale size overflow")))
            } else {
                tensor_bytes(
                    header,
                    if header.shape.len() >= 2 {
                        compute_width
                    } else {
                        4
                    },
                )
            }
        }),
    )?;
    weights
        .checked_add(gen_core_flux3::packed_gemm::PACKED_GEMM_TRANSIENT_BUDGET)
        .ok_or_else(|| CoreError::Unsupported(format!("{id}: DiT byte overflow")))
}

/// Resident bytes of the autoencoder as [`crate::model::load_autoencoder`] holds it: f32.
pub fn autoencoder_bytes(id: &str, weights: &Path) -> CoreResult<u64> {
    candle_gen::logical_weights::selected_component_bytes(weights, 4, |_| true)
        .map_err(|e| CoreError::Msg(format!("{id}: {e}")))
}

/// Whether [`crate::text_encoder::Flux3TextEncoder::load`] keeps the checkpoint tensor `name`
/// resident: the language tower under `model.language_model.*`, plus the root `lm_head.weight`
/// when the head is untied (the shared `CausalLm` holds it; a tied head is a handle to the
/// embedding). The vision tower (`model.visual.*`) never reaches the device.
pub fn text_encoder_keeps(name: &str, tie_word_embeddings: bool) -> bool {
    name.starts_with("model.language_model.") || (name == "lm_head.weight" && !tie_word_embeddings)
}

/// Resident bytes of the text encoder as the loader builds it, at a `tower_width`-byte dtype,
/// over the exact shard files the loader opens.
pub fn text_encoder_bytes(id: &str, dir: &Path, tower_width: u64) -> CoreResult<u64> {
    let tied = candle_llm::ModelConfig::from_dir(dir)
        .map_err(|e| CoreError::Msg(format!("{id}: text encoder config: {e}")))?
        .tie_word_embeddings;
    let files = crate::text_encoder::shard_files(dir)?;
    let mut headers = Vec::new();
    for file in &files {
        headers.extend(safetensors_path_tensor_headers(file)?);
    }
    let encoded = gen_core::checkpoint_codec::projected_checkpoint_bytes(
        &files,
        &headers,
        |_| tower_width,
        &candle_gen::logical_weights::CandleCodecResidency::default_device_for_admission(),
        candle_gen::logical_weights::standard_linear_weight,
    )?;
    checked_sum(
        id,
        headers
            .iter()
            .filter(|h| {
                text_encoder_keeps(&h.name, tied)
                    || (!tied
                        && gen_core::checkpoint_codec::projection_companion_base(&h.name)
                            == Some("lm_head"))
            })
            .map(|header| match encoded.get(&header.name) {
                Some(&bytes) => Ok(bytes),
                None => tensor_bytes(header, tower_width),
            }),
    )
}

/// Bytes per element of the DiT's compute dtype.
const fn compute_width(precision: Precision) -> u32 {
    match precision {
        Precision::Bf16 => 2,
        Precision::Fp32 => 4,
    }
}

/// Architecture axes of the DiT, read from a parsed package `config.json` (the package's own
/// values; the 16× token is the 2×2 patch of the 8× VAE latent). A weights-free surface names a
/// sentinel path with no config to read, so it declares nothing — the shared Candle rule
/// (`MemoryArchitectureFacts::default()` on every weights-free surface) rather than a guessed axis.
fn architecture_facts(
    config: Option<&Flux3Config>,
    precision: Precision,
) -> MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;
    let Some(config) = config else {
        return MemoryArchitectureFacts::default();
    };
    let dit = &config.dit;
    let heads = af::declared(dit.heads);
    MemoryArchitectureFacts {
        attention_heads: heads,
        head_dim: af::head_dim(af::declared(dit.hidden), heads),
        transformer_blocks: af::declared(dit.depth + dit.depth_single),
        patch_size: Some(2),
        latent_channels: af::declared(dit.image_in_channels),
        vae_spatial_scale: Some(8),
        vae_temporal_scale: None,
        activation_dtype_width: Some(compute_width(precision)),
        attention_score_budget_elements: None,
    }
}

// ================================================================================================
// Contracts.
// ================================================================================================

/// The calibration identity of the base CFG route: a distinct graph (no target-time embedder),
/// never a distilled calibration. CFG's [unconditional, conditional] pack is a FIXED x2
/// coefficient of the base route (always two rows, any guidance), carried by this separate
/// identity. It is not a request variable: `count` still renders sequentially, so no BatchCount
/// axis.
const BASE_CALIBRATION_FINGERPRINT: &str = "flux3-klein-base-candle-cfg-source-v1";

#[cfg(feature = "cuda")]
const FLUX3_SURFACE_UNIVERSE: RouteMemorySurfaceUniverse =
    RouteMemorySurfaceUniverse::CandlePublisher;
#[cfg(not(feature = "cuda"))]
const FLUX3_SURFACE_UNIVERSE: RouteMemorySurfaceUniverse =
    RouteMemorySurfaceUniverse::StandardCandle;

const FLUX3_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::ConditioningTokenCount,
];

const FLUX3_DISTILLED_PINS: &[(&str, &str)] = &[
    ("bf16", MEMORY_CALIBRATION_FINGERPRINT),
    ("q4", "flux3-klein-candle-derived-2026-10-15-v1-ggml-q4-1"),
    ("q8", "flux3-klein-candle-derived-2026-10-15-v1-ggml-q8-0"),
];

const FLUX3_BASE_PINS: &[(&str, &str)] = &[
    ("bf16", BASE_CALIBRATION_FINGERPRINT),
    ("q4", "flux3-klein-base-candle-cfg-source-v1-ggml-q4-1"),
    ("q8", "flux3-klein-base-candle-cfg-source-v1-ggml-q8-0"),
];

pub(crate) fn memory_contract_spec(provider_id: &str) -> RouteMemoryContractSpec {
    let calibration = if provider_id == BASE_MODEL_ID {
        RouteCalibrationSource::Template {
            template: "flux3-klein-base-candle-cfg-source-v1-{tier}",
            route_label: "base",
            pins: FLUX3_BASE_PINS,
        }
    } else {
        RouteCalibrationSource::Template {
            template: "flux3-klein-candle-derived-2026-10-15-v1-{tier}",
            route_label: "klein",
            pins: FLUX3_DISTILLED_PINS,
        }
    };
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: FLUX3_SURFACE_UNIVERSE,
        backend: RouteMemoryBackendSpec::CANDLE_STAGED,
        staged_residency: RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: &[DECODE_OVERLAP],
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: &[ATTENTION_CHUNK_SIZE],
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: FLUX3_TRANSFORMER_WINDOW_SIZES,
            components: FLUX3_TRANSFORMER_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::StagedSequential,
            require_streamable_weight_plan: false,
            overlay_policy: RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: FLUX3_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: true,
            include_overlay_when_resident_overlay_present: true,
            static_resident_components: &[],
            include_decode_tile_when_implemented: true,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: calibration,
            production_default: calibration,
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: Some(RoutePhaseFactsSpec {
            staged_weights: gen_core::StagedWeightSchedule::ThreeStage,
            architecture: None,
            decoder_workspace: None,
        }),
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
            required_precision: None,
            validate_supported_quants_from_weight_plan: false,
            allow_adapters: true,
            allow_control: RouteControlOverlayRule::AllowOptional,
            allow_extra_controls: true,
            allow_ip_adapter: RouteOverlayDirRule::AllowAny,
            allow_pid_when_clean_base: true,
            allow_identity: true,
            allow_external_text_encoder: true,
            allow_named_components: true,
        },
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

pub(crate) fn snapshot_architecture_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> MemoryArchitectureFacts {
    let Some(root) = gen_core::resolved_snapshot_root(spec) else {
        return MemoryArchitectureFacts::default();
    };
    let Ok(config) = resolve_route_checkpoint(provider_id, root) else {
        return MemoryArchitectureFacts::default();
    };
    architecture_facts(Some(&config), spec.precision)
}

pub(crate) fn validate_production_load(id: &str, spec: &LoadSpec) -> CoreResult<()> {
    refuse_unloadable_spec(route_id(id)?, spec)
}

fn route_for_id(id: &str) -> CoreResult<gen_core::RouteRecord> {
    match route_id(id)? {
        MODEL_ID => Ok(crate::model::route_distilled()),
        BASE_MODEL_ID => Ok(crate::model::route_base()),
        _ => unreachable!("route_id only returns MODEL_ID or BASE_MODEL_ID"),
    }
}

/// The declaration every surface shares: route shape, calibration identity and strategy
/// classification, with no asset facts, for the route `id` names.
#[cfg(test)]
fn base_contract(
    id: &'static str,
    precision: Precision,
    config: Option<&Flux3Config>,
) -> MemoryProviderContract {
    let mut spec = LoadSpec::new(gen_core::WeightsSource::Dir("/__weights_free__".into()));
    spec.precision = precision;
    route_for_id(id)
        .expect("valid FLUX 3 route id")
        .derive_memory_contract_with_overrides(
            &spec,
            RouteMemoryDerivationMode::Production,
            RouteMemoryRuntimeFacts {
                architecture_facts_override: Some(architecture_facts(config, precision)),
                ..Default::default()
            },
        )
        .expect("FLUX 3 route derivation must succeed")
}

/// Declaration-equivalent contract with no asset facts — derived from the variant's `RouteRecord`.
#[cfg(test)]
pub fn weights_free_memory_strategy_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<MemoryProviderContract> {
    let id = route_id(provider_id)?;
    refuse_unloadable_spec(id, spec)?;
    if !spec.adapters.is_empty() {
        return Err(CoreError::Unsupported(
            "flux3: adapters require the real package config for identity/rank admission".into(),
        ));
    }
    route_for_id(id)?.weights_free_memory_contract(spec)
}

/// The package root a spec names; a single file is a typed refusal naming the route.
pub(crate) fn package_dir(id: &str, spec: &LoadSpec) -> CoreResult<std::path::PathBuf> {
    match &spec.weights {
        gen_core::WeightsSource::Dir(dir) => Ok(dir.clone()),
        gen_core::WeightsSource::File(file) => Err(CoreError::Unsupported(format!(
            "{id}: the weights resource must be the package directory, not {}",
            file.display()
        ))),
    }
}

/// The header-authoritative checkpoint of the route `id` selects: the package resolved through
/// [`resolve_checkpoint`] (the mode is the DiT header's, never the metadata's) and refused unless
/// it IS that route. Runs before any component, adapter or pricing work.
pub(crate) fn resolve_route_checkpoint(id: &str, package_dir: &Path) -> CoreResult<Flux3Config> {
    let config = resolve_checkpoint(package_dir)?;
    config.validate_route(id)?;
    Ok(config)
}

fn resolved_package_storage(
    id: &str,
    spec: &LoadSpec,
    path: &Path,
) -> CoreResult<NativeDitStorage> {
    let actual = NativeDitStorage::from_package(path)?;
    let selection = actual.source_selection(spec.quantize);
    // With no `LoadSpec::quantize`, a publisher FP8R/NVFP4 package selects its own format
    // (d4b0d0642e), so a build without that kernel refuses the package's marker — name it as
    // such rather than blaming a `LoadSpec::quantize` the caller never set.
    let origin = if spec.quantize.is_some() {
        "LoadSpec::quantize"
    } else {
        "the package quantization marker"
    };
    let selected = storage_for(id, selection, origin)?;
    if actual != selected {
        return Err(CoreError::Unsupported(format!(
            "{id}: selected {} but the package quantization marker is {}; install the exact requested native tier",
            selected.key()?, actual.key()?
        )));
    }
    actual.validate_selection(selection, spec.precision)?;
    Ok(actual)
}

/// The DiT storage `spec` selects on a resolved package, preflighted header-only BEFORE any
/// text-encoder, autoencoder, adapter, memory or device work, for EVERY storage (dense included):
/// the package marker is exactly the selection (no tier or model fallback), the selection is
/// legal at the spec's precision, the config's graph is one the native graph implements, and the
/// selected checkpoint's full physical inventory (names / dtypes / shapes and the `ref_time_in`
/// pair) is the one that storage and the resolved config imply.
pub(crate) fn preflight_checkpoint(
    id: &str,
    spec: &LoadSpec,
    package_dir: &Path,
    config: &Flux3Config,
) -> CoreResult<NativeDitStorage> {
    let storage = resolved_package_storage(id, spec, package_dir)?;
    if storage == NativeDitStorage::Publisher(DitFormat::Dense) {
        config.validate_supported()?;
    } else {
        config.validate_native_storage_graph()?;
    }
    let headers = gen_core_flux3::checkpoint_tensor_headers(package_dir)?;
    crate::dit::validate_source_checkpoint(
        &config.dit,
        storage,
        &package_dir.join(gen_core_flux3::DIT_WEIGHTS_FILE),
        &headers,
    )?;
    Ok(storage)
}

/// The executable contract for a real load: the declaration plus the resident bytes of what the
/// loaders build, read from the resources `spec` names.
pub fn memory_strategy_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<MemoryProviderContract> {
    let id = route_id(provider_id)?;
    refuse_unloadable_spec(id, spec)?;
    let package_dir = package_dir(id, spec)?;
    let config = resolve_route_checkpoint(id, &package_dir)?;
    preflight_checkpoint(id, spec, &package_dir, &config)?;
    let resources = GenerationResources::from_spec(spec, &config, id)?;
    generation_contract(id, spec, &resources, &config)
}

/// The contract for already-resolved resources (what [`crate::model::load`] holds), for the
/// route `provider_id` names (already checked against the resolved checkpoint by the caller).
pub(crate) fn generation_contract(
    provider_id: &str,
    spec: &LoadSpec,
    resources: &GenerationResources,
    config: &Flux3Config,
) -> CoreResult<MemoryProviderContract> {
    let id = route_id(provider_id)?;
    refuse_unloadable_spec(id, spec)?;
    let precision = spec.precision;
    for adapter in &spec.adapters {
        gen_core_flux3::adapters::inspect(adapter, &config.dit)?;
    }

    let storage = resolved_package_storage(id, spec, &resources.package_dir)?;
    let shared_source = storage.validate_source_headers(
        &config.dit,
        &resources.dit_weights(),
        &gen_core_flux3::checkpoint_tensor_headers(&resources.package_dir)?,
    )?;
    let base_fp = if id == BASE_MODEL_ID {
        BASE_CALIBRATION_FINGERPRINT
    } else {
        MEMORY_CALIBRATION_FINGERPRINT
    };
    let calibration_override = if shared_source {
        Some(None)
    } else {
        let fingerprint = tier_fingerprint(id, base_fp, storage.quant()?)?;
        Some(Some(gen_core::MemoryCalibrationIdentity::new(
            fingerprint,
            spec.load_shape,
        )))
    };

    let transformer = native_dit_bytes(
        id,
        &resources.dit_weights(),
        precision,
        storage,
        &config.dit,
    )?;
    let conditioning = text_encoder_bytes(
        id,
        &resources.text_encoder_dir,
        production_tower_dtype(&config.text_encoder)?.size_in_bytes() as u64,
    )?;
    let decoder = autoencoder_bytes(id, &resources.autoencoder_file)?;
    let base_bytes = conditioning
        .checked_add(transformer)
        .and_then(|b| b.checked_add(decoder))
        .ok_or_else(|| CoreError::Msg(format!("{id}: base component byte sum overflow")))?;

    let mut overlay_bytes = 0u64;
    let mut resident_components = Vec::new();
    if let Some(dir) = gen_core_flux3::pup::UpsamplePackage::component_dir(spec)? {
        let bytes = crate::pup::load_memory_bytes(&dir)?;
        if bytes == 0 {
            return Err(CoreError::Unsupported(format!(
                "{id}: prompt_upsampler has no accountable weights; install the complete package"
            )));
        }
        overlay_bytes = bytes;
        resident_components.push(gen_core::MemoryResidentComponent {
            id: gen_core_flux3::pup::UPSAMPLER_COMPONENT.into(),
            kind: gen_core::MemoryComponentKind::PromptUpsampler,
            resident_bytes: bytes,
            bounded_by: None,
            residency: upsampler_residency(spec.offload_policy),
        });
    }
    let mut adapter_bytes = 0u64;
    for adapter in &spec.adapters {
        for header in safetensors_path_tensor_headers(&adapter.path)? {
            // Source F32 plus one compute-dtype preparation: a source-derived upper bound,
            // not a measured peak. Each admitted tensor is charged once per loaded adapter.
            adapter_bytes = adapter_bytes
                .checked_add(header.materialized_bytes(8)?)
                .ok_or_else(|| CoreError::Unsupported("flux3: adapter byte sum overflow".into()))?;
        }
    }
    if adapter_bytes > 0 {
        overlay_bytes = overlay_bytes
            .checked_add(adapter_bytes)
            .ok_or_else(|| CoreError::Unsupported("flux3: overlay byte sum overflow".into()))?;
        resident_components.push(gen_core::MemoryResidentComponent {
            id: "lora_adapters".into(),
            kind: gen_core::MemoryComponentKind::AdapterStack,
            resident_bytes: adapter_bytes,
            bounded_by: None,
            residency: gen_core::MemoryComponentResidency::WholeRender,
        });
    }

    route_for_id(id)?.derive_memory_contract_with_overrides(
        spec,
        RouteMemoryDerivationMode::Production,
        RouteMemoryRuntimeFacts {
            asset_facts: MemoryAssetFacts {
                base_bytes,
                conditioning_bytes: conditioning,
                transformer_bytes: transformer,
                decoder_bytes: decoder,
                overlay_bytes,
            },
            resident_components,
            replace_resident_components: true,
            calibration_override,
            architecture_facts_override: Some(architecture_facts(Some(config), precision)),
            ..Default::default()
        },
    )
}

/// A `Sequential` load always runs the PUP slot exclusively: the bounded VLM is fenced and its
/// actual owner dropped before the text encoder loads, so it is priced as consumed during
/// conditioning with nothing retained. A `Resident` load may keep it warm across requests and
/// stays conservatively whole-render (a request-admitted staging only lowers the real peak).
pub(crate) fn upsampler_residency(
    policy: gen_core::OffloadPolicy,
) -> gen_core::MemoryComponentResidency {
    match policy {
        gen_core::OffloadPolicy::Resident => gen_core::MemoryComponentResidency::WholeRender,
        gen_core::OffloadPolicy::Sequential => {
            gen_core::MemoryComponentResidency::PrecomputedThenEvicted {
                precomputed_in: gen_core::MemoryPhase::Conditioning,
                retained_bytes: 0,
                evidence: "candle_gen_flux3::model::tests::actual_generator_lazy_pup_bypass_and_exclusive_ownership_are_honest; \
                           gen_core_flux3::phase_resource::tests::exclusive_work_fences_and_really_drops_before_the_next_phase"
                    .into(),
            }
        }
    }
}

/// Keep the optional VLM separate from the image encoder. `bytes` is its native header-only
/// load bound (prefix cache and CUDA graphs disabled), NOT measured KV/activation peak memory;
/// the LLM admits its request-time KV separately.
#[cfg(test)]
fn account_upsampler(
    id: &str,
    contract: &mut MemoryProviderContract,
    bytes: u64,
    residency: gen_core::MemoryComponentResidency,
) -> CoreResult<()> {
    if bytes == 0 {
        return Err(CoreError::Unsupported(format!(
            "{id}: prompt_upsampler has no accountable weights; install the complete package"
        )));
    }
    contract.asset_facts.overlay_bytes = bytes;
    contract.formula = MemoryFormulaKind::ComponentPhaseEnvelope {
        phases: contract.lifecycle.phases.clone(),
        variables: vec![
            MemoryFormulaVariable::AssetBytes,
            MemoryFormulaVariable::PixelCount,
            MemoryFormulaVariable::ConditioningTokenCount,
            MemoryFormulaVariable::OverlayBytes,
        ],
        resident_components: vec![gen_core::MemoryResidentComponent {
            id: gen_core_flux3::pup::UPSAMPLER_COMPONENT.into(),
            kind: gen_core::MemoryComponentKind::PromptUpsampler,
            resident_bytes: bytes,
            bounded_by: None,
            residency,
        }],
    };
    Ok(())
}

/// The provider safety check: the shared handshake (calibration identity, loaded tier,
/// selection, budget), then the route's own gate. It can reject, never swap in a different
/// strategy or tier.
pub fn safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core::standard_registered_safety_check(&MEMORY_PROFILE, spec, contract, context)
}

/// The Candle FLUX.3 memory profile (sc-27307): the requested tier, the route gate inside the
/// shared pipeline, and one phased text-to-image fixture per implemented optimized rung.
fn resolved_tier(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
) -> CoreResult<MemoryNumericTier> {
    let quant = match &spec.weights {
        gen_core::WeightsSource::Dir(path) if path.is_dir() => {
            resolved_package_storage(&contract.provider_id, spec, path)?.quant()?
        }
        _ => spec.quantize,
    };
    Ok(MemoryNumericTier {
        precision: spec.precision,
        quant,
        component_precision_floors: &[],
    })
}

const MEMORY_PROFILE: gen_core::ProviderMemoryProfile = gen_core::ProviderMemoryProfile {
    tier: gen_core::MemoryProfileTier::Resolved(resolved_tier),
    gates: gen_core::MemoryProfileGates::within(route_gate),
    fixtures: gen_core::MemoryProfileFixtures::routes(&[
        gen_core::MemoryFixtureRoute::TEXT_TO_IMAGE
            .with_phases(gen_core::MemoryFixturePhases::Always),
    ])
    .implemented_only(),
    ..gen_core::ProviderMemoryProfile::STANDARD
};

fn route_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> CoreResult<()> {
    let id = contract.provider_id.as_str();
    gen_core_flux3::references::validate_memory_route(
        &context.mode,
        context.geometry.reference_count,
    )?;
    if context.use_pid {
        return Err(CoreError::Unsupported(format!(
            "{id}: there is no PiD decoder on this route"
        )));
    }
    if context.geometry.frames > 1 {
        return Err(CoreError::Unsupported(format!(
            "{id}: a still-image route cannot admit {} frames",
            context.geometry.frames
        )));
    }
    Ok(())
}

/// One provider-owned valid context per implemented optimized rung (staged residency).
pub(crate) fn registered_valid_fixture(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> CoreResult<Vec<MemoryBehaviorFixture>> {
    gen_core::standard_registered_valid_fixture(&MEMORY_PROFILE, spec, contract, strategy)
}

pub(crate) fn three_stage_component_lifetimes() -> gen_core::ComponentLifetimes {
    gen_core::ComponentLifetimes::for_staged_schedule(gen_core::StagedWeightSchedule::ThreeStage)
}

pub(crate) fn prepare_execution_with_device(
    id: &'static str,
    device: candle_gen::candle_core::Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<gen_core::MemoryRunHandle<'static>>> {
    let reference_plan = gen_core_flux3::references::ReferenceExecutionPlan::with_resources(
        context.geometry,
        context.reference_resources.clone(),
    );
    let reference_plan_norm = reference_plan.clone();
    let transformer_blocks = contract.architecture_facts.transformer_blocks.unwrap_or(20) as usize;
    candle_gen::request_scope::prepare_candle_execution(
        MemorySafetyDecision::Accept,
        id,
        device,
        contract,
        context,
        |plan| {
            Ok(plan
                .with_component_lifetimes(Some(three_stage_component_lifetimes()))
                .with_transformer_blocks(transformer_blocks)?
                .with_request_normalizer(move |req| {
                    let _ = reference_plan_norm.validate_request_and_normalize(req)?;
                    Ok(())
                })
                .with_request_validator(move |req| {
                    let _ = reference_plan.validate_admitted_request(req)?;
                    Ok(())
                }))
        },
    )
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Flux3MemoryOptions {
    pub(crate) decode_tiling: Option<candle_gen::gen_core::tiling::TilingConfig>,
    pub(crate) attn_scores_budget: Option<usize>,
    pub(crate) stream_window_size: Option<usize>,
}

pub(crate) fn resolve_request_memory_options(
    id: &str,
    req: &gen_core::GenerationRequest,
    has_adapters: bool,
) -> CoreResult<Flux3MemoryOptions> {
    let Some(memory) = req.memory else {
        return Ok(Flux3MemoryOptions::default());
    };
    let decode_tiling = if memory.tile_vae_decode {
        let edge = memory.decode_tile_edge.unwrap_or(DECODE_TILE_EDGE);
        let overlap = memory.decode_overlap.unwrap_or(DECODE_OVERLAP);
        if !DECODE_TILE_EDGES.contains(&edge) || overlap != DECODE_OVERLAP {
            return Err(CoreError::Unsupported(format!(
                "{id}: decode tile geometry ({edge}, {overlap}) is outside published domain"
            )));
        }
        Some(candle_gen::gen_core::tiling::TilingConfig::spatial_only(
            edge as i32,
            overlap as i32,
        ))
    } else if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
        return Err(CoreError::Unsupported(format!(
            "{id}: decode tile parameters require tile_vae_decode=true"
        )));
    } else {
        None
    };
    let attn_scores_budget = if memory.chunk_attention {
        let chunk = memory.attention_chunk_size.unwrap_or(ATTENTION_CHUNK_SIZE);
        if chunk != ATTENTION_CHUNK_SIZE {
            return Err(CoreError::Unsupported(format!(
                "{id}: unsupported attention_chunk_size={chunk}; expected {ATTENTION_CHUNK_SIZE}"
            )));
        }
        Some(chunk as usize)
    } else if memory.attention_chunk_size.is_some() {
        return Err(CoreError::Unsupported(format!(
            "{id}: attention_chunk_size requires chunk_attention=true"
        )));
    } else {
        None
    };
    let stream_window_size = if memory.stream_transformer_blocks {
        if !memory.stage_residency {
            return Err(CoreError::Unsupported(format!(
                "{id}: stream_transformer_blocks requires stage_residency=true"
            )));
        }
        if has_adapters {
            return Err(CoreError::Unsupported(format!(
                "{id}: transformer block streaming does not support runtime adapters"
            )));
        }
        let window = memory
            .transformer_window_size
            .unwrap_or(TRANSFORMER_WINDOW_SIZE);
        if window != TRANSFORMER_WINDOW_SIZE {
            return Err(CoreError::Unsupported(format!(
                "{id}: unsupported transformer_window_size={window}; expected {TRANSFORMER_WINDOW_SIZE}"
            )));
        }
        if let Some(component) = memory.transformer_window_component {
            if component != TransformerComponent::Dit {
                return Err(CoreError::Unsupported(format!(
                    "{id}: unsupported transformer_window_component={component:?}; expected Dit"
                )));
            }
        }
        Some(window as usize)
    } else if memory.transformer_window_size.is_some()
        || memory.transformer_window_component.is_some()
    {
        return Err(CoreError::Unsupported(format!(
            "{id}: transformer window parameters require stream_transformer_blocks=true"
        )));
    } else {
        None
    };
    Ok(Flux3MemoryOptions {
        decode_tiling,
        attn_scores_budget,
        stream_window_size,
    })
}

pub(crate) fn registered_prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<gen_core::MemoryRunHandle<'static>>> {
    let id = route_id(&contract.provider_id)?;
    gen_core::standard_prepare_execution(
        &MEMORY_PROFILE,
        id,
        spec,
        contract,
        context,
        prepare_execution,
    )
}

fn prepare_execution(
    id: &'static str,
    _spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> CoreResult<Option<gen_core::MemoryRunHandle<'static>>> {
    prepare_execution_with_device(id, candle_gen::candle_core::Device::Cpu, contract, context)
}

/// The registry-load surface the route witnesses: derived from `RouteRecord`.
#[cfg(test)]
pub fn memory_contract_surface_specs() -> Vec<gen_core::MemoryContractSurfaceSpec> {
    crate::model::route_distilled()
        .memory_contract_surface_specs()
        .expect("flux3 route declares memory_contract")
}

/// PRE-FIT reference workspace of one request on the package `spec` names, through the shared
/// formula ([`gen_core_flux3::reference_workspace`]). On the Candle CPU backend every DiT GEMM
/// runs over f32 temporaries whatever the compute dtype, so the per-token term is priced at f32.
fn reference_workspace_for(
    provider_id: &str,
    spec: &LoadSpec,
    facts: &gen_core::MemoryReferenceResourceFacts,
) -> CoreResult<u64> {
    refuse_unloadable_spec(route_id(provider_id)?, spec)?;
    let width = if production_device_is_cpu() {
        4
    } else {
        u64::from(compute_width(spec.precision))
    };
    let inputs = gen_core_flux3::reference_workspace::ReferenceWorkspaceInputs::from_spec(
        spec,
        provider_id,
        width,
    )?;
    gen_core_flux3::reference_workspace::reference_workspace_bytes(&inputs, Some(facts))
}

/// `flux3_klein`'s pre-fit reference pricer.
pub fn reference_workspace_bytes(
    spec: &LoadSpec,
    facts: &gen_core::MemoryReferenceResourceFacts,
) -> CoreResult<u64> {
    reference_workspace_for(MODEL_ID, spec, facts)
}

/// `flux3_klein_base`'s pre-fit reference pricer (references occupy both CFG rows).
pub fn base_reference_workspace_bytes(
    spec: &LoadSpec,
    facts: &gen_core::MemoryReferenceResourceFacts,
) -> CoreResult<u64> {
    reference_workspace_for(BASE_MODEL_ID, spec, facts)
}

pub const REFERENCE_WORKSPACE_REGISTRATION: gen_core::ReferenceWorkspaceRegistration =
    gen_core::ReferenceWorkspaceRegistration {
        provider_id: MODEL_ID,
        reference_workspace_bytes,
    };

pub const BASE_REFERENCE_WORKSPACE_REGISTRATION: gen_core::ReferenceWorkspaceRegistration =
    gen_core::ReferenceWorkspaceRegistration {
        provider_id: gen_core::flux3::BASE_MODEL_ID,
        reference_workspace_bytes: base_reference_workspace_bytes,
    };

/// The pre-load contract and admission check of `flux3_klein`.
pub const MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: MODEL_ID,
    contract: |spec| memory_strategy_contract(MODEL_ID, spec),
    safety_check,
};

pub(crate) fn memory_execution_registration() -> gen_core::MemoryExecutionRegistration {
    gen_core::MemoryExecutionRegistration {
        provider_id: MODEL_ID,
        valid_fixtures: registered_valid_fixture,
        prepare_execution: registered_prepare_execution,
    }
}

pub const BASE_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: gen_core::flux3::BASE_MODEL_ID,
    contract: |spec| memory_strategy_contract(gen_core::flux3::BASE_MODEL_ID, spec),
    safety_check,
};

pub(crate) fn base_memory_execution_registration() -> gen_core::MemoryExecutionRegistration {
    gen_core::MemoryExecutionRegistration {
        provider_id: gen_core::flux3::BASE_MODEL_ID,
        valid_fixtures: registered_valid_fixture,
        prepare_execution: registered_prepare_execution,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{Quant, WeightsSource};

    /// A spec no loader could open: the weights-free surface.
    #[test]
    fn base_identity_and_adapter_overlay_are_distinct_and_counted_once() {
        let empty = sentinel();
        let distilled = weights_free_memory_strategy_contract(MODEL_ID, &empty).unwrap();
        let base =
            weights_free_memory_strategy_contract(gen_core::flux3::BASE_MODEL_ID, &empty).unwrap();
        assert_ne!(base.provider_id, distilled.provider_id);
        assert_ne!(base.calibration, distilled.calibration);
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-flux3/tests/fixtures");
        // The real tiny CFG package (its DiT header carries no `ref_time_in`), with the distilled
        // package's encoder and autoencoder as components.
        let mut spec = LoadSpec::new(WeightsSource::Dir(fixture.join("tiny-base-snapshot")));
        spec.components.insert(
            gen_core_flux3::TEXT_ENCODER_COMPONENT.into(),
            WeightsSource::Dir(fixture.join("tiny-snapshot/text_encoder")),
        );
        spec.components.insert(
            gen_core_flux3::AUTOENCODER_COMPONENT.into(),
            WeightsSource::File(fixture.join("tiny-snapshot/ae.safetensors")),
        );
        let config =
            resolve_route_checkpoint(BASE_MODEL_ID, &fixture.join("tiny-base-snapshot")).unwrap();
        let resources = GenerationResources::from_spec(&spec, &config, BASE_MODEL_ID).unwrap();
        let plain = generation_contract(BASE_MODEL_ID, &spec, &resources, &config).unwrap();
        assert_eq!(plain.provider_id, BASE_MODEL_ID);
        assert_eq!(plain.calibration, base.calibration);
        spec.adapters.push(gen_core::AdapterSpec::new(
            fixture.join("flux3_base_lora.safetensors"),
            0.4,
            gen_core::AdapterKind::Lora,
        ));
        let adapted = generation_contract(BASE_MODEL_ID, &spec, &resources, &config).unwrap();
        assert!(adapted.asset_facts.overlay_bytes > 0);
        assert_eq!(adapted.asset_facts.base_bytes, plain.asset_facts.base_bytes);
        for contract in [&plain, &adapted] {
            let variables = match &contract.formula {
                MemoryFormulaKind::PhaseEnvelope { variables, .. }
                | MemoryFormulaKind::ComponentPhaseEnvelope { variables, .. } => variables.clone(),
                other => panic!("unexpected formula {other:?}"),
            };
            assert!(
                !variables.contains(&MemoryFormulaVariable::BatchCount),
                "CFG x2 is fixed, not a batch axis"
            );
        }
        spec.components.insert(
            gen_core_flux3::pup::UPSAMPLER_COMPONENT.into(),
            WeightsSource::Dir(fixture.join("tiny-pup-snapshot")),
        );
        let both = generation_contract(BASE_MODEL_ID, &spec, &resources, &config).unwrap();
        spec.adapters.clear();
        let pup = generation_contract(BASE_MODEL_ID, &spec, &resources, &config).unwrap();
        assert_eq!(
            both.asset_facts.overlay_bytes,
            adapted.asset_facts.overlay_bytes + pup.asset_facts.overlay_bytes
        );
        let MemoryFormulaKind::ComponentPhaseEnvelope {
            resident_components,
            ..
        } = both.formula
        else {
            panic!("component envelope required")
        };
        assert_eq!(resident_components.len(), 2);
        assert_eq!(
            resident_components
                .iter()
                .filter(|c| c.kind == gen_core::MemoryComponentKind::AdapterStack)
                .count(),
            1
        );
        assert_eq!(
            resident_components
                .iter()
                .filter(|c| c.kind == gen_core::MemoryComponentKind::PromptUpsampler)
                .count(),
            1
        );
    }

    fn sentinel() -> LoadSpec {
        LoadSpec::new(WeightsSource::Dir("/flux3-not-on-disk".into()))
    }

    fn support(contract: &MemoryProviderContract, strategy: MemoryStrategy) -> &'static str {
        match &contract.capability(strategy).unwrap().support {
            MemoryStrategySupport::Implemented => "implemented",
            MemoryStrategySupport::StructurallyNotApplicable { .. } => "not-applicable",
            MemoryStrategySupport::Missing => "missing",
        }
    }

    /// The ladder the route publishes, on every surface it witnesses.
    ///
    /// *Mutations that red this:* declaring `StagedResidency` `Missing`; promoting a bounded
    /// rung to `Implemented` (no lifecycle hook backs it); dropping the eager filter in
    /// `memory_contract_surface_specs`.
    #[test]
    fn optional_upsampler_is_a_separate_whole_render_component() {
        let mut contract = base_contract(MODEL_ID, Precision::Bf16, None);
        contract.asset_facts.base_bytes = 113;
        contract.asset_facts.conditioning_bytes = 17;
        account_upsampler(
            MODEL_ID,
            &mut contract,
            37,
            upsampler_residency(gen_core::OffloadPolicy::Resident),
        )
        .unwrap();
        assert_eq!(contract.asset_facts.base_bytes, 113);
        assert_eq!(contract.asset_facts.conditioning_bytes, 17);
        assert_eq!(contract.asset_facts.overlay_bytes, 37);
        let MemoryFormulaKind::ComponentPhaseEnvelope {
            resident_components,
            variables,
            ..
        } = &contract.formula
        else {
            panic!("optional model must be included in the component envelope");
        };
        assert!(variables.contains(&MemoryFormulaVariable::OverlayBytes));
        assert_eq!(resident_components.len(), 1);
        assert_eq!(resident_components[0].id, "prompt_upsampler");
        assert_eq!(resident_components[0].resident_bytes, 37);
        assert_eq!(
            resident_components[0].kind,
            gen_core::MemoryComponentKind::PromptUpsampler
        );
        assert_eq!(
            resident_components[0].residency,
            gen_core::MemoryComponentResidency::WholeRender
        );
        assert_eq!(contract.auxiliary_resident_bytes(), 37);
        assert!(account_upsampler(
            MODEL_ID,
            &mut contract,
            0,
            upsampler_residency(gen_core::OffloadPolicy::Resident)
        )
        .is_err());

        // Sequential: the exclusive slot drops PUP before conditioning work, so the bound is the
        // conditioning-phase head only and NO later phase is charged for it.
        let mut staged = base_contract(MODEL_ID, Precision::Bf16, None);
        staged.asset_facts.base_bytes = 113;
        staged.asset_facts.conditioning_bytes = 17;
        staged.asset_facts.transformer_bytes = 96;
        account_upsampler(
            MODEL_ID,
            &mut staged,
            37,
            upsampler_residency(gen_core::OffloadPolicy::Sequential),
        )
        .unwrap();
        let component = &staged.resident_components()[0];
        assert_eq!(component.resident_bytes, 37);
        assert_eq!(component.steady_state_bytes(), 0);
        assert_eq!(component.evicted_bytes(), 37);
        assert!(matches!(
            component.residency,
            gen_core::MemoryComponentResidency::PrecomputedThenEvicted {
                precomputed_in: gen_core::MemoryPhase::Conditioning,
                retained_bytes: 0,
                ..
            }
        ));
        assert!(
            staged.conformance_errors().is_empty(),
            "{:?}",
            staged.conformance_errors()
        );
    }

    /// The pre-fit reference pricer through the real catalog: zero without references, priced
    /// and monotone with them, and the base CFG route charges its reference tokens in both rows.
    ///
    /// *Mutations that red this:* not registering the pricer, pricing `None` as non-zero, or the
    /// base route pricing one CFG row.
    /// Publisher packages price codes as stored, `weight_scale` at its STAGED width (FP8R f32 row
    /// scales 4 B, NVFP4 E4M3 block scales 1 B), every other matrix at the compute width and
    /// vectors at f32, plus the one resident packed-launch cap.
    ///
    /// *Mutations that red this:* pricing FP8R scales at the compute width, or NVFP4 block scales
    /// as a float matrix.
    #[test]
    fn publisher_scales_price_at_their_staged_width() {
        use gen_core::weightsmeta::Dtype;
        use gen_core_flux3::safetensors_stream::{PlannedTensor, SafetensorsStreamWriter};
        let cfg = resolve_checkpoint(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../mlx-gen/mlx-gen-flux3/tests/fixtures/tiny-snapshot"),
        )
        .unwrap()
        .dit;
        let dir = tempfile::tempdir().unwrap();
        for format in [DitFormat::Fp8Rowwise, DitFormat::Nvfp4] {
            let storage = NativeDitStorage::Publisher(format);
            let expected = storage.expected_tensors(&cfg).unwrap();
            let path = dir.path().join(format!("{format:?}.safetensors"));
            let planned: Vec<PlannedTensor> = expected
                .iter()
                .map(|(name, spec)| PlannedTensor {
                    name: name.clone(),
                    dtype: format!("{:?}", spec.dtype),
                    shape: spec.shape.clone(),
                })
                .collect();
            let mut writer =
                SafetensorsStreamWriter::create(&path, planned, &Default::default()).unwrap();
            for (name, spec) in &expected {
                writer
                    .write(name, &vec![0u8; spec.bytes().unwrap() as usize])
                    .unwrap();
            }
            writer.finish().unwrap();
            let targets = storage.packed_targets(&cfg).unwrap();
            let want: u64 = expected
                .iter()
                .map(|(name, spec)| {
                    let elements: u64 = spec.shape.iter().map(|&d| d as u64).product();
                    if targets.contains(name) {
                        spec.bytes().unwrap()
                    } else if name.ends_with(".weight_scale") {
                        elements
                            * if format == DitFormat::Fp8Rowwise {
                                4
                            } else {
                                1
                            }
                    } else if spec.dtype == Dtype::BF16 && spec.shape.len() >= 2 {
                        elements * 2
                    } else if spec.dtype == Dtype::BF16 || spec.dtype == Dtype::F32 {
                        elements * 4
                    } else {
                        spec.bytes().unwrap()
                    }
                })
                .sum::<u64>()
                + gen_core_flux3::packed_gemm::PACKED_GEMM_TRANSIENT_BUDGET;
            assert_eq!(
                native_dit_bytes(MODEL_ID, &path, Precision::Bf16, storage, &cfg).unwrap(),
                want,
                "{format:?}"
            );
        }
    }

    #[test]
    fn registered_reference_pricer_is_additive_and_monotone_on_both_routes() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-flux3/tests/fixtures");
        let registry = crate::provider_registry().unwrap();
        let facts = |canvases: &[(u32, u32)]| gen_core::MemoryReferenceResourceFacts {
            conditioning_tokens: canvases
                .iter()
                .map(|&(w, h)| u64::from(w / 16) * u64::from(h / 16))
                .sum(),
            prepared_canvases: canvases.to_vec(),
        };
        let mut per_route = Vec::new();
        for (id, dir) in [
            (MODEL_ID, "tiny-snapshot"),
            (gen_core::flux3::BASE_MODEL_ID, "tiny-base-snapshot"),
        ] {
            let mut spec = LoadSpec::new(gen_core::WeightsSource::Dir(fixtures.join(dir)));
            // The tiny base package ships only config + DiT; both routes take the distilled
            // package's encoder and autoencoder as components, as the generator tests do.
            spec.components.insert(
                gen_core_flux3::TEXT_ENCODER_COMPONENT.into(),
                gen_core::WeightsSource::Dir(fixtures.join("tiny-snapshot/text_encoder")),
            );
            spec.components.insert(
                gen_core_flux3::AUTOENCODER_COMPONENT.into(),
                gen_core::WeightsSource::File(fixtures.join("tiny-snapshot/ae.safetensors")),
            );
            assert_eq!(
                registry.reference_workspace_bytes(id, &spec, None).unwrap(),
                Some(0)
            );
            let one = registry
                .reference_workspace_bytes(id, &spec, Some(&facts(&[(64, 64)])))
                .unwrap()
                .unwrap();
            let two = registry
                .reference_workspace_bytes(id, &spec, Some(&facts(&[(64, 64), (64, 64)])))
                .unwrap()
                .unwrap();
            let big = registry
                .reference_workspace_bytes(id, &spec, Some(&facts(&[(128, 128)])))
                .unwrap()
                .unwrap();
            assert!(one > 0 && two > one && big > one, "{id}: {one} {two} {big}");
            per_route.push(two - one);
        }
        // Same tiny DiT widths: the base route's per-reference DiT term is at least the
        // distilled one's (two CFG rows vs one).
        assert!(per_route[1] > per_route[0], "{per_route:?}");
    }

    #[test]
    fn the_route_declares_exactly_the_rungs_its_engine_runs() {
        let surfaces = memory_contract_surface_specs();
        // Dense + GGML q4/q8 everywhere; the CUDA build adds the publisher fp8r/nvfp4 tiers.
        let mut tiers = vec!["bf16", "q4", "q8"];
        if cfg!(feature = "cuda") {
            tiers.extend(["fp8r", "nvfp4"]);
        }
        let mut want: Vec<String> = tiers
            .iter()
            .flat_map(|t| {
                [
                    format!("{t}:resident:eager"),
                    format!("{t}:resident:deferred"),
                    format!("{t}:sequential:eager"),
                    format!("{t}:sequential:deferred"),
                ]
            })
            .collect();
        want.sort();
        let mut selectors: Vec<String> = surfaces
            .iter()
            .map(|s| s.selector.id().to_string())
            .collect();
        selectors.sort();
        assert_eq!(
            selectors, want,
            "tiers x 2 offload policies x 2 load shapes"
        );
        for surface in &surfaces {
            let contract = weights_free_memory_strategy_contract(MODEL_ID, &surface.spec).unwrap();
            gen_core_testkit::memory_strategy_conformance(&contract);
            assert_eq!(contract.provider_id, MODEL_ID);
            let calibration = contract.calibration.as_ref().unwrap();
            assert_eq!(
                calibration.fingerprint,
                tier_fingerprint(
                    MODEL_ID,
                    MEMORY_CALIBRATION_FINGERPRINT,
                    surface.spec.quantize
                )
                .unwrap()
            );
            gen_core::validate_calibration_fingerprint(&calibration.fingerprint).unwrap();
            assert_eq!(contract.asset_facts, MemoryAssetFacts::default());
            let declared: Vec<&str> = MemoryStrategy::ALL
                .into_iter()
                .map(|strategy| support(&contract, strategy))
                .collect();
            let streamed = surface.spec.load_shape == LoadShape::DeferredMaterialization
                && surface.spec.offload_policy == OffloadPolicy::Sequential;
            assert_eq!(
                declared,
                [
                    "implemented",
                    "implemented",
                    "implemented",
                    "implemented",
                    if streamed { "implemented" } else { "missing" },
                ],
                "[{}]",
                surface.selector.id()
            );
            assert!(contract.lifecycle.decode_tiling);
            assert!(contract.lifecycle.attention_chunking);
            assert_eq!(
                contract.lifecycle.transformer_window_materialization,
                streamed
            );
            assert!(contract.lifecycle.synchronized_phase_release);
            assert!(contract.phase_facts.is_some());
            assert!(matches!(
                contract.backend,
                MemoryBackendRealization::CandleCuda { .. }
            ));
        }
    }

    #[test]
    fn fingerprint_is_valid_and_not_the_mlx_twins() {
        gen_core::validate_calibration_fingerprint(MEMORY_CALIBRATION_FINGERPRINT).unwrap();
        assert!(MEMORY_CALIBRATION_FINGERPRINT.contains("candle"));
    }

    /// *Mutation that reds this:* dropping any arm of `refuse_unloadable_spec`, or advertising
    /// the publisher FP8R/NVFP4 tiers off the CUDA build (or refusing them on it).
    #[test]
    fn a_spec_no_loader_opens_has_no_contract() {
        let mut adapters = sentinel();
        adapters.adapters.push(gen_core::AdapterSpec {
            path: "/lora-not-on-disk".into(),
            scale: 1.0,
            kind: gen_core::AdapterKind::Lora,
            pass_scales: None,
            moe_expert: None,
        });
        let mut refused = vec![adapters];
        let publisher = [
            sentinel().with_quant(Quant::Nvfp4),
            sentinel().with_quant(Quant::Fp8Rowwise),
        ];
        // The publisher tiers are a CUDA-build capability (loaded as shipped onto their kernels):
        // a weights-free contract on CUDA, a typed refusal everywhere else.
        if cfg!(feature = "cuda") {
            for id in [MODEL_ID, BASE_MODEL_ID] {
                for spec in &publisher {
                    let contract = weights_free_memory_strategy_contract(id, spec).unwrap();
                    assert_eq!(contract.provider_id, id);
                }
            }
        } else {
            refused.extend(publisher);
        }
        for id in [MODEL_ID, BASE_MODEL_ID] {
            for spec in &refused {
                match weights_free_memory_strategy_contract(id, spec) {
                    Err(CoreError::Unsupported(_)) => {}
                    other => panic!("{id}: expected a typed refusal, got {other:?}"),
                }
            }
        }
    }

    /// The executable contract resolves the checkpoint from its DiT HEADER and refuses the wrong
    /// route, and a dense package whose physical inventory is not the resolved graph's, BEFORE
    /// any text-encoder / autoencoder resource is resolved or priced (neither package below names
    /// one: reaching that step would be a missing-resource `Msg`, not a typed refusal).
    ///
    /// *Mutations that red this:* dropping `validate_route`, resolving the route from
    /// `config.json` (both real packages carry the same metadata), skipping the dense inventory
    /// preflight, or running it after `GenerationResources::from_spec`.
    #[test]
    fn route_and_dense_inventory_are_refused_before_component_work() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-flux3/tests/fixtures");
        for (id, dir) in [
            (BASE_MODEL_ID, "tiny-snapshot"),
            (MODEL_ID, "tiny-base-snapshot"),
        ] {
            let spec = LoadSpec::new(WeightsSource::Dir(fixtures.join(dir)));
            match memory_strategy_contract(id, &spec) {
                Err(CoreError::Unsupported(m)) => assert!(m.contains("flow_map"), "{id}: {m}"),
                other => panic!("{id} on {dir}: expected a typed route refusal, got {other:?}"),
            }
        }
        // A base package whose DiT lacks one projection the resolved graph needs.
        let dir = tempfile::tempdir().unwrap();
        let base = fixtures.join("tiny-base-snapshot");
        std::fs::copy(base.join("config.json"), dir.path().join("config.json")).unwrap();
        let mut tensors = candle_gen::candle_core::safetensors::load(
            base.join("model.safetensors"),
            &candle_gen::candle_core::Device::Cpu,
        )
        .unwrap();
        assert!(tensors.remove("final_layer.image.linear.weight").is_some());
        candle_gen::candle_core::safetensors::save(&tensors, dir.path().join("model.safetensors"))
            .unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(dir.path().to_path_buf()));
        match memory_strategy_contract(BASE_MODEL_ID, &spec) {
            Err(CoreError::Unsupported(m)) => {
                assert!(m.contains("final_layer.image.linear.weight"), "{m}")
            }
            other => panic!("expected a typed inventory refusal, got {other:?}"),
        }
    }

    /// The route gate rejects a reference-carrying, PiD or multi-frame context by name.
    #[test]
    fn route_gate_rejects_foreign_requests() {
        let contract = weights_free_memory_strategy_contract(MODEL_ID, &sentinel()).unwrap();
        let mut context = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::StagedResidency,
            loaded_tier(&sentinel()),
            MemoryBehaviorRoute {
                mode: MemoryMode::TextToImage,
                reference_count: 0,
                use_pid: false,
                has_phases: true,
                overlay: None,
            },
        )
        .unwrap();
        assert!(matches!(
            safety_check(&sentinel(), &contract, &context),
            MemorySafetyDecision::Accept
        ));
        context.geometry.reference_count = 1;
        match safety_check(&sentinel(), &contract, &context) {
            MemorySafetyDecision::Reject { reason } => {
                assert!(reason.contains("reference"), "{reason}")
            }
            other => panic!("expected a rejection, got {other:?}"),
        }
        context.geometry.reference_count = 0;
        context.use_pid = true;
        match safety_check(&sentinel(), &contract, &context) {
            MemorySafetyDecision::Reject { reason } => assert!(reason.contains("PiD"), "{reason}"),
            other => panic!("expected a rejection, got {other:?}"),
        }
    }

    /// The architecture axes are read off the package's `config.json` (the miniature fixture's
    /// widths, not the release's), the weights-free surface declares none, and the executable
    /// contract prices every component the loaders build from the resources on disk.
    ///
    /// *Mutation that reds this:* returning `MemoryArchitectureFacts::default()` for a parsed
    /// config, or pricing the DiT at f32 under the bf16 tier.
    #[test]
    fn architecture_facts_are_read_from_the_package_config() {
        let package = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-flux3/tests/fixtures/tiny-snapshot");
        let spec = LoadSpec::new(WeightsSource::Dir(package.clone()));
        let weights_free = weights_free_memory_strategy_contract(MODEL_ID, &sentinel()).unwrap();
        assert_eq!(
            weights_free.architecture_facts,
            MemoryArchitectureFacts::default()
        );
        let contract = memory_strategy_contract(MODEL_ID, &spec).unwrap();
        let facts = &contract.architecture_facts;
        assert_eq!(facts.attention_heads, Some(2));
        assert_eq!(facts.head_dim, Some(32));
        assert_eq!(facts.transformer_blocks, Some(5));
        assert_eq!(facts.patch_size, Some(2));
        assert_eq!(facts.latent_channels, Some(16));
        assert_eq!(facts.vae_spatial_scale, Some(8));
        assert_eq!(facts.vae_temporal_scale, None);
        assert_eq!(facts.activation_dtype_width, Some(2));
        let assets = &contract.asset_facts;
        assert!(assets.transformer_bytes > 0 && assets.decoder_bytes > 0);
        assert!(assets.conditioning_bytes > 0);
        assert_eq!(
            assets.base_bytes,
            assets.conditioning_bytes + assets.transformer_bytes + assets.decoder_bytes
        );
        assert_eq!(assets.overlay_bytes, 0);
        // The DiT is priced at the compute width: the f32 tier doubles its rank-2 tensors.
        let mut fp32 = spec.clone();
        fp32.precision = Precision::Fp32;
        let wide = memory_strategy_contract(MODEL_ID, &fp32).unwrap();
        assert_eq!(wide.architecture_facts.activation_dtype_width, Some(4));
        assert!(wide.asset_facts.transformer_bytes > assets.transformer_bytes);
        assert_eq!(wide.asset_facts.decoder_bytes, assets.decoder_bytes);
    }

    /// The language-tower filter keeps exactly what the loader uploads.
    #[test]
    fn text_encoder_pricing_keeps_the_language_tower_only() {
        assert!(text_encoder_keeps(
            "model.language_model.layers.0.mlp.up_proj.weight",
            true
        ));
        assert!(!text_encoder_keeps(
            "model.visual.blocks.0.attn.qkv.weight",
            true
        ));
        assert!(!text_encoder_keeps("lm_head.weight", true));
        assert!(text_encoder_keeps("lm_head.weight", false));
    }

    #[test]
    fn memory_execution_registration_validates_distilled_and_base_fixtures() {
        let package = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-flux3/tests/fixtures/tiny-snapshot");
        let spec = LoadSpec::new(WeightsSource::Dir(package));
        let distilled_route = crate::model::route_distilled();
        let distilled_exec = memory_execution_registration();
        let mut errors = Vec::new();
        gen_core_testkit::check_memory_execution_registration(
            &MEMORY_REGISTRATION,
            Some(&distilled_route),
            Some(&distilled_exec),
            &spec,
            &mut errors,
        );
        assert!(
            errors.is_empty(),
            "flux3 distilled execution errors: {errors:?}"
        );

        let base_route = crate::model::route_base();
        let base_exec = base_memory_execution_registration();
        let mut errors = Vec::new();
        gen_core_testkit::check_memory_execution_registration(
            &BASE_MEMORY_REGISTRATION,
            Some(&base_route),
            Some(&base_exec),
            &sentinel(),
            &mut errors,
        );
        assert!(errors.is_empty(), "flux3 base execution errors: {errors:?}");
    }

    #[test]
    fn apply_to_request_normalizes_unnormalized_reference_canvas_and_route_sheds_dit() {
        let spec = sentinel().with_offload_policy(gen_core::OffloadPolicy::Sequential);
        let contract = weights_free_memory_strategy_contract(MODEL_ID, &spec).unwrap();
        let ref_img = gen_core::Image {
            width: 128,
            height: 64,
            pixels: vec![1; 128 * 64 * 3],
        };
        let mut req = gen_core::GenerationRequest {
            width: 1024,
            height: 1024,
            conditioning: vec![gen_core::Conditioning::Reference {
                image: ref_img.clone(),
                strength: None,
            }],
            extensions: gen_core::FamilyExtensions {
                flux3: Some(gen_core::Flux3Extension {
                    reference_output: Some(gen_core::flux3::references::ReferenceOutputSize {
                        width: Some(128),
                        height: Some(64),
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let ref_plan = gen_core_flux3::references::request_plan(&req)
            .unwrap()
            .expect("reference plan");
        let facts = ref_plan.memory_resources().unwrap();
        let mut ctx = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::StagedResidency,
            loaded_tier(&spec),
            MemoryBehaviorRoute {
                mode: MemoryMode::ImageToImage,
                reference_count: 1,
                use_pid: false,
                has_phases: true,
                overlay: None,
            },
        )
        .unwrap();
        ctx.geometry.width = 128;
        ctx.geometry.height = 64;
        ctx.reference_resources = Some(facts);

        // Unnormalized request (1024x1024 raw, 128x64 resolved reference_output) must normalize
        // BEFORE generic geometry validation inside `MemoryRunHandle::apply_to_request`.
        let mut handle = registered_prepare_execution(&spec, &contract, &ctx)
            .unwrap()
            .expect("flux3 candle execution handle");
        handle.apply_to_request(&mut req).unwrap();
        assert_eq!((req.width, req.height), (128, 64));
        assert!(req.memory.unwrap().stage_residency);
        handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();

        // Mismatched reference_output canvas must still fail closed.
        let mut mismatched = gen_core::GenerationRequest {
            width: 128,
            height: 64,
            conditioning: vec![gen_core::Conditioning::Reference {
                image: ref_img,
                strength: None,
            }],
            extensions: gen_core::FamilyExtensions {
                flux3: Some(gen_core::Flux3Extension {
                    reference_output: Some(gen_core::flux3::references::ReferenceOutputSize {
                        width: Some(256),
                        height: Some(64),
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bad_handle = registered_prepare_execution(&spec, &contract, &ctx)
            .unwrap()
            .expect("flux3 candle execution handle");
        assert!(bad_handle.apply_to_request(&mut mismatched).is_err());
        bad_handle
            .finish(gen_core::MemoryRunOutcome::Canceled)
            .unwrap();

        // Route-derived lifetimes must also agree on three-stage denoiser shedding.
        assert!(gen_core::ComponentLifetimes::from_residency_surface(
            &crate::model::route_distilled().structure.residency
        )
        .shed_dit_before_decode());
        assert!(gen_core::ComponentLifetimes::from_residency_surface(
            &crate::model::route_base().structure.residency
        )
        .shed_dit_before_decode());
    }
}
