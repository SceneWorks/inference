//! Iris-3B MLX request-memory contracts for the three inference tasks (sc-25690).
//!
//! Each task is its own route with its own resource closure, so each publishes its own contract,
//! behavior registration and calibration fingerprint:
//!
//! | rung | strategy | `iris_3b` (generation) | `iris_3b_depth` | `iris_3b_restore` |
//! |---|---|---|---|---|
//! | 0 | [`MemoryStrategy::Resident`] | implemented | implemented | implemented |
//! | 1 | [`MemoryStrategy::StagedResidency`] | **implemented** — the Qwen3-VL tower is loaded, encodes, and is dropped before the backbone loads | not applicable — no text encoder | not applicable — no text encoder |
//! | 2 | [`MemoryStrategy::BoundedDecode`] | not applicable — pixel space, no decoder | not applicable | not applicable |
//! | 3 | [`MemoryStrategy::BoundedAttention`] | implemented (query rows, per-row PiT stage) | implemented (query rows, `SW-7439`) | implemented (query rows, `SW-7439`) |
//! | 4 | [`MemoryStrategy::BoundedTransformerResidency`] | **implemented on a deferred load** — the backbone's four block stacks and the Qwen3-VL tower's layers by window ([`crate::stream`]) | implemented on a deferred load (backbone) | implemented on a deferred load (backbone) |
//!
//! # What each declaration is true of
//!
//! * **Generation, rung 1.** [`crate::model::Iris3b`] holds a request-scoped
//!   [`mlx_gen::Residency`]: a request whose admitted `GenerationMemory::stage_residency` is set
//!   (written by the request scope this module opens), or any request of a generator loaded
//!   `OffloadPolicy::Sequential`, evicts the warm pair, loads the text encoder, encodes (the
//!   conditioning is evaluated inside the encode), drops the encoder, then loads the backbone. The
//!   staged weight floor is therefore `max(tower, backbone)`, never the sum.
//! * **Depth and restoration, rung 1.** Neither task loads a text encoder (epic E4): the
//!   conditioning is the export's shipped empty-prompt states, read once at load. There is one
//!   heavy component and nothing to stage, so the rung is structurally absent rather than missing.
//! * **Rung 2, every task.** Iris denoises in pixel space: the backbone's PiT head emits RGB (or
//!   the depth map) directly and no autoencoder exists on any route.
//! * **Restoration tiling is the resident baseline, not a rung.** The restorer runs one backbone
//!   forward per export tile (the release: 1024-px tiles on a 50 %-overlap stride,
//!   [`gen_core_iris::restoration`]) on every request larger than one tile, whatever is selected,
//!   and has no untiled path. Its accelerator transient is therefore bounded by one tile and stops
//!   growing with the output; what does grow with the output is the host-side fusion canvas. That
//!   is why the contract prices the tiling inside [`MemoryStrategy::Resident`] with a pixel-count
//!   formula and publishes no tiling rung: one the engine could not decline.
//! * **Rung 3** is request-selected on generation, including the GQA trunk, text adapter and pixel
//!   stage, and runs the PiT stage one batch row at a time (its rows never attend to each other).
//!   It is tolerance-equivalent, not bit-exact. The encoder-free routes chunk their backbone's
//!   query rows at the one published chunk size (`SW-7439`, `downstream_attention_plan`).
//! * **Rung 4** exists only on a `LoadShape::DeferredMaterialization` load (the shared prerequisite):
//!   such a load holds each component's skeleton and reads its block stacks per window
//!   ([`crate::stream`], `BlockStream`, [`crate::text_encoder::IrisTextEncoder::load_streamed`]).
//!   Generation selects the window and the component scope (`Dit`, `TextEncoder`, `Both`) per
//!   request; a component outside the selected scope runs its whole stack as one window, so a
//!   deferred load never keeps a stack resident. The encoder-free routes have no request channel
//!   for a selection: their deferred load always streams at the published window. A streamed load
//!   reads the artifact's own tier — the dense release at the dense tier, a packed export at its
//!   tier — and carries no adapter stack (refused by name).
//!
//! # Nothing here is a measurement
//!
//! The contracts carry the route shape and, for a materialized snapshot, the resident bytes of the
//! components each loader builds — priced from safetensors **headers** at the width the loader
//! materializes them. No activation number is published and this crate registers no
//! [`mlx_gen::gen_core::ActivationMemoryRegistration`]: that carrier is measurement-only, and the
//! epic's terminal campaign owns the anchors.

use std::path::Path;

use gen_core_iris::depth::DepthInputPlan;
use gen_core_iris::downstream::TaskExport;
use gen_core_iris::restoration::{RestorationPlan, RestorationResources};
use gen_core_iris::{GenerationResources, IrisConfig, IrisTask};
use mlx_gen::asset_facts::{projected_safetensors_bytes, ResidentProjection};
#[cfg(test)]
use mlx_gen::gen_core::MemoryBehaviorRoute;
#[cfg(test)]
use mlx_gen::gen_core::MemoryContractSurfaceTier;
#[cfg(test)]
use mlx_gen::gen_core::MemoryRunOutcome;
use mlx_gen::gen_core::{
    self, adapter_stack_resident_bytes, AdapterResidencyMode, ComponentLifetimes,
    Error as CoreError, LoadShape, MemoryArchitectureFacts, MemoryAssetFacts,
    MemoryBehaviorFixture, MemoryCalibrationIdentity, MemoryComponentKind,
    MemoryContractSurfaceSpec, MemoryExecutionRegistration, MemoryFixtureMode,
    MemoryFixtureOverlay, MemoryFixturePhases, MemoryFixtureRoute, MemoryFormulaVariable,
    MemoryMode, MemoryNumericTier, MemoryPhase, MemoryProfileFixtures, MemoryProfileGates,
    MemoryProviderContract, MemoryResidentComponent, MemoryRunContext, MemoryRunHandle,
    MemorySafetyDecision, MemoryStrategy, Precision, ProviderMemoryProfile, ResidentRequestMemory,
    Result as CoreResult, RouteAttentionMemorySpec, RouteBlockStackMemorySpec,
    RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule,
    RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec, RouteMemoryBackendSpec,
    RouteMemoryContractSpec, RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemoryRuntimeFacts,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RoutePhaseFactsSpec, RouteStagedResidencyMode,
    RouteStaticActivationWidth, RouteStaticArchitectureFacts, RouteSynchronizedPhaseRelease,
    RouteWindowOverlayPolicy, RouteWindowSequentialOffload, StagedWeightSchedule,
};
use mlx_gen::gen_core::{GenerationRequest, MemoryGeometry};
use mlx_gen::LoadSpec;

use crate::depth::DEPTH_MODEL_ID;
use crate::model::MODEL_ID;
use crate::restoration::MODEL_ID as RESTORE_MODEL_ID;

/// Content fingerprint of the generation contract. Load shape is a separate typed axis on
/// [`MemoryCalibrationIdentity`], so it is deliberately absent from the string.
pub const MEMORY_CALIBRATION_FINGERPRINT: &str = "iris-3b-mlx-derived-2026-10-12-v1";
/// Content fingerprint of the depth contract.
pub const DEPTH_MEMORY_CALIBRATION_FINGERPRINT: &str = "iris-3b-depth-mlx-derived-2026-10-12-v1";
/// Content fingerprint of the restoration contract.
pub const RESTORE_MEMORY_CALIBRATION_FINGERPRINT: &str =
    "iris-3b-restore-mlx-derived-2026-10-12-v1";

/// [`MemoryMode::Other`] key of the depth route (`IrisTask::Depth.name()`).
pub const DEPTH_MEMORY_MODE: &str = "depth";
/// [`MemoryMode::Other`] key of the restoration route (`IrisTask::Restoration.name()`).
pub const RESTORE_MEMORY_MODE: &str = "restoration";

/// Score-element bound of the query-row attention plan. This is an execution parameter,
/// not a measured activation/footprint bound. iOS admission still needs capture evidence.
pub const ATTENTION_CHUNK_SIZE: u32 = 67_108_864;

/// Historical reason string from before `SW-7439` graduated query-row attention on the
/// encoder-free routes; no current contract declaration publishes it.
pub const ATTENTION_NOT_ENABLED: &str =
    "encoder-free Iris routes have no request-selected attention carrier";

/// Why rung 4 is `Missing` on an eager load: its stacks are materialized and held, so a window
/// would add a second copy of a block rather than bound residency. Load with
/// `LoadShape::DeferredMaterialization`.
pub const TRANSFORMER_WINDOW_NEEDS_DEFERRED_LOAD: &str =
    "an eager Iris load materializes and holds its block stacks; bounded transformer residency \
     needs a deferred-materialization load";

/// The rung-4 component scopes of generation (both transformers stream; each scope is real).
pub const GENERATION_WINDOW_COMPONENTS: &[gen_core::TransformerComponent] = &[
    gen_core::TransformerComponent::Dit,
    gen_core::TransformerComponent::TextEncoder,
    gen_core::TransformerComponent::Both,
];

/// The rung-4 component scope of the encoder-free routes: the backbone, their one transformer.
pub const ENCODER_FREE_WINDOW_COMPONENTS: &[gen_core::TransformerComponent] =
    &[gen_core::TransformerComponent::Dit];

/// The Iris task a registered provider id names.
fn task_of(provider_id: &str) -> CoreResult<IrisTask> {
    match provider_id {
        MODEL_ID => Ok(IrisTask::Generation),
        DEPTH_MODEL_ID => Ok(IrisTask::Depth),
        RESTORE_MODEL_ID => Ok(IrisTask::Restoration),
        other => Err(CoreError::Unsupported(format!(
            "{other}: not an Iris-3B MLX memory provider"
        ))),
    }
}

/// The registered provider id of `task`.
pub const fn provider_id(task: IrisTask) -> &'static str {
    match task {
        IrisTask::Generation => MODEL_ID,
        IrisTask::Depth => DEPTH_MODEL_ID,
        IrisTask::Restoration => RESTORE_MODEL_ID,
    }
}

/// The retained calibration fingerprint of `task`'s DENSE bf16 contract (the strings both backends'
/// consumers already key on). Every other tier has its own identity: [`calibration_fingerprint_for`].
pub const fn calibration_fingerprint(task: IrisTask) -> &'static str {
    match task {
        IrisTask::Generation => MEMORY_CALIBRATION_FINGERPRINT,
        IrisTask::Depth => DEPTH_MEMORY_CALIBRATION_FINGERPRINT,
        IrisTask::Restoration => RESTORE_MEMORY_CALIBRATION_FINGERPRINT,
    }
}

/// The calibration identity of `task` at the tier the artifact stores and the load computes in,
/// keyed on **(task, artifact tier)** — the sc-22731 rule SANA follows. One string per task across
/// tiers would let a q8 record satisfy a q4 request (and vice versa), though the packed widths and
/// so the footprints differ. The dense bf16 cell keeps its retained string byte-for-byte; the
/// fp32 dense reference and the q8/q4 packed tiers each get their own.
pub fn calibration_fingerprint_for(
    task: IrisTask,
    precision: Precision,
    quant: Option<gen_core::Quant>,
) -> String {
    let tier = match (quant, precision) {
        (None, Precision::Bf16) => return calibration_fingerprint(task).to_owned(),
        (None, Precision::Fp32) => "fp32",
        (Some(gen_core::Quant::Q8), _) => "q8",
        (Some(gen_core::Quant::Q4), _) => "q4",
        // Refused before any contract is built (`refuse_unloadable_quant`); never published.
        (Some(_), _) => "unsupported",
    };
    let route = match task {
        IrisTask::Generation => "iris-3b",
        IrisTask::Depth => "iris-3b-depth",
        IrisTask::Restoration => "iris-3b-restore",
    };
    format!("{route}-{tier}-mlx-derived-2026-10-12-v1")
}

/// The request surface `task`'s evidence is keyed on. Optimized evidence never transfers between
/// modes, and neither downstream task is a text-to-image request.
pub fn memory_mode(task: IrisTask) -> MemoryMode {
    match task {
        IrisTask::Generation => MemoryMode::TextToImage,
        IrisTask::Depth => MemoryMode::Other(DEPTH_MEMORY_MODE.to_owned()),
        IrisTask::Restoration => MemoryMode::Other(RESTORE_MEMORY_MODE.to_owned()),
    }
}

/// The numeric tier of an already-loaded encoder-free model, which holds its precision and the
/// packed tier of the export it loaded (`None`: the dense export) but no spec: the same tier
/// [`loaded_tier`] names for the spec it was loaded from.
const fn export_tier(precision: Precision, quant: Option<gen_core::Quant>) -> MemoryNumericTier {
    MemoryNumericTier {
        precision,
        quant,
        component_precision_floors: &[],
    }
}

/// Refuse an adapter stack on a deferred-materialization (streamed) load: the adapters are
/// installed on the projections of the materialized backbone, which a streamed load never holds —
/// each window rebuilds its blocks from the checkpoint. The loaders and the contract factories
/// share this one refusal. This metadata-only check performs no I/O or model construction;
/// configured endpoint enumeration can identify this known load-form incompatibility without
/// treating unrelated contract/configuration errors as candidate skips.
pub fn refuse_streamed_adapters(id: &str, spec: &LoadSpec) -> CoreResult<()> {
    if spec.load_shape == LoadShape::DeferredMaterialization && !spec.adapters.is_empty() {
        return Err(CoreError::Unsupported(format!(
            "{id}: LoadSpec::adapters cannot ride a deferred-materialization (streamed) load; each \
             window rebuilds its blocks from the checkpoint, so load the adapters eagerly"
        )));
    }
    Ok(())
}

/// Refuse a quantized tier the generation loader cannot build (sc-26266): it packs the affine
/// `q8` / `q4` tiers only, and only under the bf16 compute policy (the packed scales are bf16, and
/// upstream's FP32 path is a dense reference, not a tier). The loader and the contract factories
/// share this one refusal.
pub(crate) fn refuse_unloadable_quant(id: &str, spec: &LoadSpec) -> CoreResult<()> {
    match spec.quantize {
        None | Some(gen_core::Quant::Q4 | gen_core::Quant::Q8) => {}
        Some(other) => {
            return Err(CoreError::Unsupported(format!(
                "{id}: LoadSpec::quantize {other:?} is not a tier of the MLX Iris-3B route; it \
                 packs the q8 and q4 affine tiers"
            )))
        }
    }
    if spec.quantize.is_some() && spec.precision != Precision::Bf16 {
        return Err(CoreError::Unsupported(format!(
            "{id}: a quantized tier runs under the bf16 compute policy; LoadSpec::precision {:?} \
             is the dense reference path only",
            spec.precision
        )));
    }
    Ok(())
}

/// Refuse the spec axes that would make a contract describe a load that cannot happen: a deferred
/// load shape on any route, a tier the generation loader cannot pack
/// ([`refuse_unloadable_quant`]), a quantized tier on the two encoder-free tasks (their loaders
/// ship one dense tier), and an adapter stack on those tasks (their loaders refuse
/// `LoadSpec::adapters`; only generation installs adapters, and prices them as overlays).
fn refuse_unloadable_spec(task: IrisTask, spec: &LoadSpec) -> CoreResult<()> {
    let id = provider_id(task);
    refuse_streamed_adapters(id, spec)?;
    // Every task names the q8 / q4 tiers: generation quantizes a dense release at load or reads a
    // packed artifact; the encoder-free tasks read a packed export only (`crate::packed`). Which
    // one the resources on disk are decides the calibration identity (see
    // [`production_calibration_identity`]).
    refuse_unloadable_quant(id, spec)?;
    if !task.uses_text_encoder() && !spec.adapters.is_empty() {
        return Err(CoreError::Unsupported(format!(
            "{id}: LoadSpec::adapters is refused at load on this task, so there is no adapter \
             memory contract"
        )));
    }
    Ok(())
}

/// Bytes per element of the backbone's compute dtype.
const fn compute_width(precision: Precision) -> u32 {
    match precision {
        Precision::Bf16 => mlx_gen::architecture_facts::HALF_ACTIVATION_WIDTH,
        Precision::Fp32 => mlx_gen::architecture_facts::FLOAT32_ACTIVATION_WIDTH,
    }
}

/// Architecture axes of the backbone.
///
/// With a parsed `config.yaml` these are the checkpoint's own values. Weights-free, the one axis
/// the route fixes at compile time is the patch size: [`gen_core_iris::SIZE_MULTIPLE`] is the
/// request grid every size is validated against, and the loaders refuse a checkpoint whose patch
/// does not divide it. Heads, width and depth live only in `config.yaml` and are left undeclared
/// rather than guessed. Pixel space has no latent and no autoencoder, so those axes are absent.
fn architecture_facts(
    config: Option<&IrisConfig>,
    precision: Precision,
) -> MemoryArchitectureFacts {
    use mlx_gen::architecture_facts as af;
    let model = config.map(|config| &config.model);
    MemoryArchitectureFacts {
        attention_heads: model.and_then(|m| af::axis(m.num_heads)),
        head_dim: model.and_then(|m| af::head_dim(m.hidden_size, m.num_heads)),
        transformer_blocks: model.and_then(|m| af::axis(m.depth)),
        patch_size: match model {
            Some(m) => af::axis(m.patch_size),
            None => af::axis(gen_core_iris::SIZE_MULTIPLE),
        },
        latent_channels: None,
        vae_spatial_scale: None,
        vae_temporal_scale: None,
        activation_dtype_width: Some(compute_width(precision)),
        attention_score_budget_elements: None,
    }
}

const GENERATION_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::BatchCount,
];

const ENCODER_FREE_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
];

const GENERATION_LIFECYCLE_PHASES: &[MemoryPhase] = &[
    MemoryPhase::Conditioning,
    MemoryPhase::Denoise,
    MemoryPhase::Decode,
];

const IRIS_CALIBRATION_PINS: &[(&str, &str)] = &[
    ("bf16", "{route}-mlx-derived-2026-10-12-v1"),
    ("fp32", "{route}-fp32-mlx-derived-2026-10-12-v1"),
    ("q8", "{route}-q8-mlx-derived-2026-10-12-v1"),
    ("q4", "{route}-q4-mlx-derived-2026-10-12-v1"),
];

const IRIS_PERMISSIVE_LOAD_RULES: RouteMemoryLoadRules = RouteMemoryLoadRules {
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
};

fn iris_static_architecture_spec() -> RouteMemoryArchitectureSpec {
    RouteMemoryArchitectureSpec::StaticDynamicWidth {
        facts: RouteStaticArchitectureFacts {
            attention_heads: None,
            head_dim: None,
            transformer_blocks: None,
            patch_size: mlx_gen::architecture_facts::axis(gen_core_iris::SIZE_MULTIPLE),
            latent_channels: None,
            vae_spatial_scale: None,
            vae_temporal_scale: None,
            activation_dtype_width: None,
        },
        width: RouteStaticActivationWidth::FromSpecPrecision {
            bf16: mlx_gen::architecture_facts::HALF_ACTIVATION_WIDTH,
            fp32: mlx_gen::architecture_facts::FLOAT32_ACTIVATION_WIDTH,
        },
    }
}

/// Declarative [`RouteMemoryContractSpec`] for `iris_3b`.
pub(crate) fn generation_memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardMlx,
        backend: RouteMemoryBackendSpec::MlxMetalDeferredMmap {
            bounded_wired_residency: true,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
        staged_residency: RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::StructurallyNotApplicable(
            "iris_3b runs in pixel space: the backbone's pixel head emits the output directly and no autoencoder exists on the route",
        ),
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: &[ATTENTION_CHUNK_SIZE],
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: crate::stream::TRANSFORMER_WINDOW_SIZES,
            components: GENERATION_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: false,
            overlay_policy: RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: &[],
        default_engagement_exclusions: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: GENERATION_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: true,
            include_decode_tile_when_implemented: false,
            include_overlay_when_resident_overlay_present: true,
            formula_phases_override: None,
            static_resident_components: &[],
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Template {
                template: "{route}-{tier}-mlx-derived-2026-10-12-v1",
                route_label: "iris-3b",
                pins: IRIS_CALIBRATION_PINS,
            },
            production_default: RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: iris_static_architecture_spec(),
        phase_facts: Some(RoutePhaseFactsSpec {
            staged_weights: StagedWeightSchedule::TwoStage,
            architecture: None,
            decoder_workspace: None,
        }),
        load_rules: IRIS_PERMISSIVE_LOAD_RULES,
        pinned_load_shape: None,
        lifecycle_phases_override: Some(GENERATION_LIFECYCLE_PHASES),
    }
}

fn encoder_free_memory_contract_spec(
    route_label: &'static str,
    staged_reason: &'static str,
    decode_reason: &'static str,
) -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::Bf16Only,
        backend: RouteMemoryBackendSpec::MlxMetalDeferredMmap {
            bounded_wired_residency: true,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
        staged_residency: RouteStagedResidencyMode::StructurallyNotApplicable(staged_reason),
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Never,
        codec: RouteCodecMemorySpec::StructurallyNotApplicable(decode_reason),
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: &[ATTENTION_CHUNK_SIZE],
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: crate::stream::TRANSFORMER_WINDOW_SIZES,
            components: ENCODER_FREE_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: false,
            overlay_policy: RouteWindowOverlayPolicy::DisallowAllOverlays,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: &[],
        default_engagement_exclusions: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::Affine,
            base_variables: ENCODER_FREE_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: true,
            include_decode_tile_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            formula_phases_override: None,
            static_resident_components: &[],
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Template {
                template: "{route}-{tier}-mlx-derived-2026-10-12-v1",
                route_label,
                pins: IRIS_CALIBRATION_PINS,
            },
            production_default: RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: iris_static_architecture_spec(),
        phase_facts: None,
        load_rules: IRIS_PERMISSIVE_LOAD_RULES,
        pinned_load_shape: None,
        lifecycle_phases_override: Some(&[]),
    }
}

/// Declarative [`RouteMemoryContractSpec`] for `iris_3b_depth`.
pub(crate) fn depth_memory_contract_spec() -> RouteMemoryContractSpec {
    encoder_free_memory_contract_spec(
        "iris-3b-depth",
        "iris_3b_depth loads no text encoder: its conditioning is the export's shipped empty-prompt states, read once at load, so the backbone is the only heavy component and there is no phase to stage",
        "iris_3b_depth runs in pixel space: the backbone's pixel head emits the output directly and no autoencoder exists on the route",
    )
}

/// Declarative [`RouteMemoryContractSpec`] for `iris_3b_restore`.
pub(crate) fn restore_memory_contract_spec() -> RouteMemoryContractSpec {
    encoder_free_memory_contract_spec(
        "iris-3b-restore",
        "iris_3b_restore loads no text encoder: its conditioning is the export's shipped empty-prompt states, read once at load, so the backbone is the only heavy component and there is no phase to stage",
        "iris_3b_restore has no decoder (pixel space); its per-tile backbone forward is the unconditional resident baseline, not a selectable rung",
    )
}

fn route_for_task(task: IrisTask) -> gen_core::RouteRecord {
    match task {
        IrisTask::Generation => crate::model::route(),
        IrisTask::Depth => crate::model::route_depth(),
        IrisTask::Restoration => crate::model::route_restore(),
    }
}

pub(crate) fn validate_load(provider_id: &str, spec: &LoadSpec) -> CoreResult<()> {
    refuse_unloadable_spec(task_of(provider_id)?, spec)
}

fn generation_runtime_facts(
    spec: &LoadSpec,
    resources: &GenerationResources,
    config: &IrisConfig,
) -> CoreResult<RouteMemoryRuntimeFacts> {
    let precision = spec.precision;
    let backbone_tier = crate::packed::artifact_tier(
        &resources
            .backbone_dir
            .join(gen_core_iris::BACKBONE_WEIGHTS_FILE),
    )?;
    let text_tier = crate::packed::text_encoder_tier(&resources.text_encoder_dir)?;
    let requested = spec.quantize.or(backbone_tier).or(text_tier);
    if spec.load_shape == LoadShape::DeferredMaterialization {
        let id = MODEL_ID;
        crate::stream::refuse_stream_requantization(
            id,
            "the backbone",
            backbone_tier,
            spec.quantize,
        )
        .map_err(CoreError::from)?;
        crate::stream::refuse_stream_requantization(
            id,
            "the text encoder",
            text_tier,
            spec.quantize,
        )
        .map_err(CoreError::from)?;
    }
    let quant = crate::nn::BackboneQuant::for_load(spec.quantize)?;
    let transformer = backbone_bytes(
        &resources
            .backbone_dir
            .join(gen_core_iris::BACKBONE_WEIGHTS_FILE),
        precision,
        quant,
    )?;
    let conditioning = text_encoder_bytes(&resources.text_encoder_dir, spec.quantize)?;
    let calibration = match (backbone_tier, text_tier, requested, spec.load_shape) {
        // The desktop generation catalog ships the dense backbone and text tower and packs them
        // once during eager loading. Its load peak and executable strategy domain differ from a
        // pre-packed export. Give that real product load its own calibration identity, while iOS
        // continues to require the stored tier and streamed loads still refuse re-quantization.
        (
            None,
            None,
            Some(gen_core::Quant::Q4 | gen_core::Quant::Q8),
            LoadShape::EagerMaterialization,
        ) if cfg!(target_os = "macos") => Some(MemoryCalibrationIdentity::new(
            format!(
                "{}-dense-load-quantized",
                calibration_fingerprint_for(IrisTask::Generation, precision, requested)
            ),
            spec.load_shape,
        )),
        _ => production_calibration_identity(&[backbone_tier, text_tier], requested).then(|| {
            MemoryCalibrationIdentity::new(
                calibration_fingerprint_for(IrisTask::Generation, precision, requested),
                spec.load_shape,
            )
        }),
    };
    let overlays = adapter_overlay_components(
        spec,
        precision,
        &resources
            .backbone_dir
            .join(gen_core_iris::BACKBONE_WEIGHTS_FILE),
    )?;
    let overlay_bytes = overlays
        .iter()
        .try_fold(0_u64, |total, component| {
            total.checked_add(component.resident_bytes)
        })
        .ok_or_else(|| CoreError::Msg(format!("{MODEL_ID}: overlay byte sum overflow")))?;
    let base_bytes = conditioning
        .checked_add(transformer)
        .ok_or_else(|| CoreError::Msg(format!("{MODEL_ID}: base component byte sum overflow")))?;
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: MemoryAssetFacts {
            base_bytes,
            conditioning_bytes: conditioning,
            transformer_bytes: transformer,
            decoder_bytes: 0,
            overlay_bytes,
        },
        resident_components: overlays,
        replace_resident_components: true,
        calibration_override: Some(calibration),
        architecture_facts_override: Some(architecture_facts(Some(config), precision)),
        ..Default::default()
    })
}

fn export_runtime_facts(
    task: IrisTask,
    precision: Precision,
    requested: Option<gen_core::Quant>,
    export: &TaskExport,
    load_shape: LoadShape,
) -> CoreResult<RouteMemoryRuntimeFacts> {
    let tier = crate::packed::artifact_tier(&export.weights_path())?;
    let effective = requested.or(tier);
    let calibration = production_calibration_identity(&[tier], effective).then(|| {
        MemoryCalibrationIdentity::new(
            calibration_fingerprint_for(task, precision, effective),
            load_shape,
        )
    });
    let transformer = backbone_bytes(&export.weights_path(), precision, None)?;
    let conditioning =
        projected_safetensors_bytes(export.empty_prompt_path(), |_| ResidentProjection::Stored)?;
    let base_bytes = conditioning.checked_add(transformer).ok_or_else(|| {
        CoreError::Msg(format!(
            "{}: base component byte sum overflow",
            provider_id(task)
        ))
    })?;
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: MemoryAssetFacts {
            base_bytes,
            conditioning_bytes: conditioning,
            transformer_bytes: transformer,
            decoder_bytes: 0,
            overlay_bytes: 0,
        },
        calibration_override: Some(calibration),
        architecture_facts_override: Some(architecture_facts(Some(&export.config), precision)),
        ..Default::default()
    })
}

pub(crate) fn runtime_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<RouteMemoryRuntimeFacts> {
    let task = task_of(provider_id)?;
    match task {
        IrisTask::Generation => {
            let resources = GenerationResources::from_spec(spec, MODEL_ID)?;
            let config = IrisConfig::from_dir(&resources.backbone_dir)?;
            generation_runtime_facts(spec, &resources, &config)
        }
        IrisTask::Depth => {
            let export = TaskExport::from_spec(spec, IrisTask::Depth, DEPTH_MODEL_ID)?;
            export_runtime_facts(
                IrisTask::Depth,
                spec.precision,
                spec.quantize,
                &export,
                spec.load_shape,
            )
        }
        IrisTask::Restoration => {
            let resources = RestorationResources::from_spec(spec, RESTORE_MODEL_ID)?;
            export_runtime_facts(
                IrisTask::Restoration,
                spec.precision,
                spec.quantize,
                &resources.export,
                spec.load_shape,
            )
        }
    }
}

/// Declaration-equivalent contract with no asset facts — the registry conformance surface. It
/// carries the same shape, calibration identity and strategy classification as the loaded
/// contract.
pub fn weights_free_memory_strategy_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<MemoryProviderContract> {
    let task = task_of(provider_id)?;
    refuse_unloadable_spec(task, spec)?;
    route_for_task(task).weights_free_memory_contract(spec)
}

/// The executable contract for a real load: the declaration plus the resident bytes of what the
/// task's loader builds, read from the resources `spec` names.
pub fn memory_strategy_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<MemoryProviderContract> {
    let task = task_of(provider_id)?;
    route_for_task(task).memory_contract_for_route(spec)
}

/// The generation contract for already-resolved resources (what [`crate::model::load`] holds).
pub(crate) fn generation_contract(
    spec: &LoadSpec,
    resources: &GenerationResources,
    config: &IrisConfig,
) -> CoreResult<MemoryProviderContract> {
    refuse_unloadable_spec(IrisTask::Generation, spec)?;
    let runtime = generation_runtime_facts(spec, resources, config)?;
    crate::model::route().derive_memory_contract_with_overrides(
        spec,
        gen_core::RouteMemoryDerivationMode::Production,
        runtime,
    )
}

/// The depth or restoration contract for an already-resolved task export, at the precision its
/// loader computes in and the load shape it was (or will be) loaded with.
pub(crate) fn export_contract(
    task: IrisTask,
    precision: Precision,
    requested: Option<gen_core::Quant>,
    export: &TaskExport,
    load_shape: LoadShape,
) -> CoreResult<MemoryProviderContract> {
    let mut spec =
        LoadSpec::new(mlx_gen::WeightsSource::Dir(Default::default())).with_load_shape(load_shape);
    spec.precision = precision;
    spec.quantize = requested;
    let runtime = export_runtime_facts(task, precision, requested, export, load_shape)?;
    route_for_task(task).derive_memory_contract_with_overrides(
        &spec,
        gen_core::RouteMemoryDerivationMode::Production,
        runtime,
    )
}

/// Whether a load publishes the stored-tier calibration identity: every artifact it reads must
/// store the tier it asks for (`requested`, `None` = dense). Desktop eager generation assigns a
/// separate identity to its supported dense load-time quantization above. A mismatched stored tier
/// still publishes no identity, which the iOS catalog refuses before pricing anything.
pub(crate) fn production_calibration_identity(
    artifacts: &[Option<gen_core::Quant>],
    requested: Option<gen_core::Quant>,
) -> bool {
    artifacts.iter().all(|tier| *tier == requested)
}

/// Resident bytes of a backbone checkpoint, priced the way the loaders hold it: every projection
/// weight (a rank-2 `.weight`) as [`crate::nn::ProjectionLayout::of`] holds it under `quant` —
/// in the compute dtype on the dense tier, packed (over its zero-padded input) on a quantized one;
/// every other tensor of rank two or more (the text position table excepted) cast to the compute
/// dtype; a projection's bias in the compute dtype (the dtype [`crate::nn`]'s linear layers hold
/// it in); other vectors (norm gains) and that table as stored. Each tensor is one allocation,
/// counted as the allocator holds it ([`crate::retention::allocated`]: page-rounded above a page).
/// The rule is the one in [`crate::model::load_backbone_quantized`] and
/// [`crate::depth::load_depth_export`] (whose keys carry a `pixel.` prefix, hence the suffix
/// match).
pub(crate) fn backbone_bytes(
    weights: &Path,
    precision: Precision,
    quant: Option<crate::nn::BackboneQuant>,
) -> CoreResult<u64> {
    backbone_bytes_where(weights, precision, quant, |_| true)
}

/// [`backbone_bytes`] over only the tensors `keep(name)` names — a streamed load's skeleton
/// (rung 4), whose block stacks are read per window instead of held.
pub(crate) fn backbone_bytes_where(
    weights: &Path,
    precision: Precision,
    quant: Option<crate::nn::BackboneQuant>,
    keep: impl Fn(&str) -> bool,
) -> CoreResult<u64> {
    let headers = gen_core::weightsmeta::safetensors_path_tensor_headers(weights)?;
    let prices = crate::stream::SourcePrices::compile(&[weights.to_owned()], &headers, &keep)?;
    backbone_resident(&headers, precision, quant, keep, &prices)
}

pub(crate) fn backbone_resident(
    headers: &[gen_core::weightsmeta::SafetensorsTensorHeader],
    precision: Precision,
    quant: Option<crate::nn::BackboneQuant>,
    keep: impl Fn(&str) -> bool,
    prices: &crate::stream::SourcePrices,
) -> CoreResult<u64> {
    let compute = match precision {
        Precision::Bf16 => mlx_rs::Dtype::Bfloat16,
        Precision::Fp32 => mlx_rs::Dtype::Float32,
    };
    let ordinary_bytes = backbone_bytes_from_headers(
        &prices.backbone_resident_rows(headers, compute)?,
        precision,
        quant,
        &keep,
    )?;
    // Decoded coefficients are already counted at their actual constructor precision.
    ordinary_bytes
        .checked_add(prices.packed_resident(keep)?)
        .ok_or_else(|| CoreError::Msg(format!("{MODEL_ID}: backbone resident byte overflow")))
}

pub(crate) fn backbone_bytes_from_headers(
    headers: &[gen_core::weightsmeta::SafetensorsTensorHeader],
    precision: Precision,
    quant: Option<crate::nn::BackboneQuant>,
    keep: impl Fn(&str) -> bool,
) -> CoreResult<u64> {
    let width = u64::from(compute_width(precision));
    let mut total = 0_u64;
    // Every projection of the checkpoint (a rank-2 `.weight`, dense or packed), whether or not
    // `keep` retains its weight: its bias is held in the compute dtype.
    let projections: std::collections::HashSet<String> = headers
        .iter()
        .filter(|h| h.shape.len() == 2)
        .filter_map(|h| h.name.strip_suffix(".weight").map(str::to_owned))
        .collect();
    // A packed artifact (`crate::packed`) is resident exactly as stored: its codes, scales,
    // biases and logical-width markers.
    let packed: std::collections::HashSet<&str> = headers
        .iter()
        .filter(|h| keep(&h.name))
        .filter_map(|h| h.name.strip_suffix(".scales"))
        .collect();
    for header in headers.iter().filter(|h| keep(&h.name)) {
        let position_table =
            header.name == "y_pos_embedding" || header.name.ends_with(".y_pos_embedding");
        let elements = header.shape.iter().map(|&d| d as u64).product::<u64>();
        let packed_part = [
            ".weight",
            ".scales",
            ".biases",
            crate::packed::IN_FEATURES_SUFFIX,
        ]
        .iter()
        .any(|suffix| {
            header
                .name
                .strip_suffix(suffix)
                .is_some_and(|base| packed.contains(base))
        });
        let projection_bias = header
            .name
            .strip_suffix(".bias")
            .is_some_and(|base| projections.contains(base));
        let allocated = crate::retention::allocated;
        let bytes = match header.shape.as_slice() {
            _ if packed_part => allocated(header.data_bytes),
            [_] if projection_bias => allocated(elements * width),
            [out, input] if header.name.ends_with(".weight") => {
                match crate::nn::ProjectionLayout::of(*input, quant) {
                    crate::nn::ProjectionLayout::Dense => allocated(elements * width),
                    crate::nn::ProjectionLayout::Quantized { bits, padded_in } => {
                        // quantize returns three distinct arrays: uint32 codes, BF16 scales,
                        // BF16 biases. Each buffer is rounded separately, never their byte sum.
                        let out = *out as u64;
                        let padded = padded_in as u64;
                        let codes = allocated(out * padded * bits as u64 / 8);
                        let table =
                            allocated(out * (padded / crate::nn::QUANT_GROUP_SIZE as u64) * 2);
                        codes
                            .checked_add(table)
                            .and_then(|n| n.checked_add(table))
                            .ok_or_else(|| {
                                CoreError::Msg(format!(
                                    "{MODEL_ID}: packed projection byte sum overflow"
                                ))
                            })?
                    }
                }
            }
            shape if shape.len() >= 2 && !position_table => allocated(elements * width),
            _ => allocated(header.data_bytes),
        };
        total = total
            .checked_add(bytes)
            .ok_or_else(|| CoreError::Msg(format!("{MODEL_ID}: backbone byte sum overflow")))?;
    }
    Ok(total)
}

use crate::text_encoder::{is_text_tower_tensor, LANGUAGE_TOWER_PREFIX};

/// Resident bytes of the text encoder as [`crate::text_encoder::IrisTextEncoder::load_quantized`]
/// builds it at `quant`.
///
/// The shared decoder (`mlx_llm::CausalLm`) reads the language tower (`model.language_model.*`)
/// and, when the head is untied, `lm_head.weight`, casting each to bf16 whatever the file stores.
/// On a quantized tier every attention / MLP projection (each rank-2 `.weight` of the tower but
/// the token embedding) is packed at the tower's group size
/// ([`crate::text_encoder::text_encoder_quant_group`]); the embedding, the head and the norms stay
/// bf16. The vision tower (`model.visual.*`) rides along on disk and is materialized by nothing on
/// this route. The file list is the loader's own ([`crate::text_encoder::weight_shards`]), so a
/// stray safetensors beside the shards is not priced.
pub(crate) fn text_encoder_bytes(dir: &Path, quant: Option<gen_core::Quant>) -> CoreResult<u64> {
    let config = mlx_llm::ModelConfig::from_dir(dir)
        .map_err(|e| CoreError::Msg(format!("{MODEL_ID}: reading the text encoder config: {e}")))?;
    let untied_head = !config.tie_word_embeddings;
    // A pre-quantized tower (`crate::packed`) is resident as stored; a dense one is packed at load
    // when a tier is asked for.
    let stored = config.quantization.is_some();
    let packed = if stored {
        None
    } else {
        crate::text_encoder::text_encoder_quant_spec(&config, quant)?
    };
    let embedding = format!("{LANGUAGE_TOWER_PREFIX}embed_tokens.weight");
    let shards = crate::text_encoder::weight_shards(dir, untied_head)?;
    mlx_gen::asset_facts::projected_shards_bytes(&shards, |header| {
        let packed_part = header.name.ends_with(".scales")
            || header.name.ends_with(".biases")
            || header.dtype == gen_core::weightsmeta::Dtype::U32;
        if stored && packed_part && header.name.starts_with(LANGUAGE_TOWER_PREFIX) {
            ResidentProjection::Stored
        } else if header.name.starts_with(LANGUAGE_TOWER_PREFIX) {
            match packed {
                Some(spec)
                    if header.shape.len() == 2
                        && header.name.ends_with(".weight")
                        && header.name != embedding =>
                {
                    ResidentProjection::GroupQuantized {
                        bits: spec.bits,
                        group_size: spec.group_size as usize,
                    }
                }
                _ => ResidentProjection::Bfloat16,
            }
        } else if is_text_tower_tensor(&header.name, untied_head) {
            ResidentProjection::Bfloat16
        } else {
            ResidentProjection::Omit
        }
    })
}

/// Stable provider-local ids for the adapter overlays [`adapter_overlay_components`] declares.
const ADAPTER_RESIDUALS_COMPONENT_ID: &str = "iris_3b.adapters.forward_residuals";
const ADAPTER_DELTAS_COMPONENT_ID: &str = "iris_3b.adapters.materialized_deltas";

/// The adapter stack [`crate::adapters::install`] leaves beside the backbone, priced as held.
///
/// * **The factors.** Every file is installed as a forward-time residual and never folded into the
///   base, so the stack is priced through the shared [`adapter_stack_resident_bytes`] at
///   [`AdapterResidencyMode::Additive`]. A `None` from it means a requested source could not be
///   sized; this fails closed rather than declaring a zero.
/// * **The materialized deltas.** The Iris projections are dense, so the shared install
///   reconstructs every LoKr / LoHa module's full `[out, in]` delta in the compute dtype
///   ([`materialized_delta_elements`]). A LoRA file carries no such keys and prices zero here.
///
/// A materialized module's factors stay priced too: whether the install releases them is not a
/// contract this crate owns, and the error is in the conservative direction.
fn adapter_overlay_components(
    spec: &LoadSpec,
    precision: Precision,
    backbone: &Path,
) -> CoreResult<Vec<MemoryResidentComponent>> {
    if spec.adapters.is_empty() {
        return Ok(Vec::new());
    }
    let (projections, _) = crate::adapters::projection_shapes_from_headers(backbone)?;
    let inventory = crate::adapters::header_inventory(
        &spec.adapters,
        &projections,
        crate::model::compute_dtype(spec),
        IrisTask::Generation,
        MODEL_ID,
    )?;
    // Validate the SAME reconstruction form the actual loader selects. In particular LoHa uses
    // Tucker only with BOTH t tensors; decomposed LoKr may use vectors or batched matmuls.
    inventory.projection_loads()?;
    let mut components = Vec::new();
    let residuals = adapter_stack_resident_bytes(&spec.adapters, AdapterResidencyMode::Additive)
        .ok_or_else(|| {
            CoreError::Unsupported(format!(
                "{MODEL_ID}: an adapter stack was requested but at least one source could not be \
                 sized; refusing to declare a zero the shared validator would wave through"
            ))
        })?;
    // Same factor category, not two independent allocations: keep the historical conservative
    // whole-file allowance, but never below the actual normalized retained LoRA payloads (B can
    // widen to F32 when alpha is folded). LoKr/LoHa deltas remain their separate existing axis.
    push_overlay(
        &mut components,
        ADAPTER_RESIDUALS_COMPONENT_ID,
        adapter_factor_bytes(residuals, &inventory)?,
    );
    let elements = materialized_delta_elements(&inventory)?;
    push_overlay(
        &mut components,
        ADAPTER_DELTAS_COMPONENT_ID,
        elements
            .checked_mul(u64::from(compute_width(precision)))
            .ok_or_else(|| CoreError::Msg("iris: materialized adapter byte sum overflow".into()))?,
    );
    Ok(components)
}

/// Record one adapter overlay, skipping a zero: the shared validator refuses a declared component
/// with zero bytes.
fn push_overlay(into: &mut Vec<MemoryResidentComponent>, id: &str, resident_bytes: u64) {
    mlx_gen::request_scope::push_unbounded_overlay(
        into,
        id,
        MemoryComponentKind::AdapterStack,
        resident_bytes,
    );
}

/// Full deltas after the SAME normalized loader graph has been validated by projection_loads.
/// Do not re-infer a matrix product from the first/second factor axes: vector/batched matmul and
/// LoHa's both-or-neither Tucker rule are real accepted forms, not a 2-D low-rank shorthand.
pub(crate) fn materialized_delta_elements(
    inventory: &crate::adapters::AdapterHeaderInventory,
) -> CoreResult<u64> {
    use mlx_gen::adapters::facts::AdapterFacts;
    inventory
        .projections
        .values()
        .flatten()
        .try_fold(0_u64, |total, adapter| {
            let elements = match adapter {
                AdapterFacts::Lora { .. } => 0,
                AdapterFacts::Materialized { delta, .. } => delta.elements(),
                AdapterFacts::Structured { .. } => {
                    return Err(CoreError::Unsupported(
                        "iris: the dense install host does not produce a structured residual"
                            .into(),
                    ))
                }
            };
            total.checked_add(elements).ok_or_else(|| {
                CoreError::Msg("iris: materialized adapter element sum overflow".into())
            })
        })
}

pub(crate) fn adapter_factor_bytes(
    file_allowance: u64,
    inventory: &crate::adapters::AdapterHeaderInventory,
) -> CoreResult<u64> {
    Ok(file_allowance.max(retained_lora_bytes(inventory)?))
}

pub(crate) fn retained_lora_bytes(
    inventory: &crate::adapters::AdapterHeaderInventory,
) -> CoreResult<u64> {
    use mlx_gen::adapters::facts::AdapterFacts;
    inventory
        .projections
        .values()
        .flatten()
        .try_fold(0_u64, |total, adapter| {
            let bytes = match adapter {
                AdapterFacts::Lora { a, b, .. } => {
                    a.bytes().checked_add(b.bytes()).ok_or_else(|| {
                        CoreError::Msg("iris: retained LoRA factor sum overflow".into())
                    })?
                }
                _ => 0,
            };
            total
                .checked_add(bytes)
                .ok_or_else(|| CoreError::Msg("iris: retained LoRA stack sum overflow".into()))
        })
}

/// The provider safety check of all three routes: the shared handshake (calibration identity,
/// loaded tier, selection, budget), then the route's own gate. It can reject, never swap in a
/// different strategy or tier.
pub fn safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core::standard_registered_safety_check(&MEMORY_PROFILE, spec, contract, context)
}

/// [`safety_check`] for an already-loaded encoder-free model (`IrisDepth`, `IrisRestorer`), which
/// holds its precision rather than a spec: the same check against the same tier.
pub(crate) fn loaded_safety_check(
    precision: Precision,
    quant: Option<gen_core::Quant>,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    safety_check_at(export_tier(precision, quant), contract, context)
}

fn safety_check_at(
    tier: MemoryNumericTier,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core::standard_safety_check(&MEMORY_PROFILE, contract, context, tier)
}

/// The Iris-3B MLX memory profile (sc-27307) of the generation route: the requested tier, the
/// per-task route gate every route shares, and one staged text-to-image fixture (keyed apart when
/// the load carries an adapter stack) per implemented optimized rung.
const MEMORY_PROFILE: ProviderMemoryProfile = ProviderMemoryProfile {
    gates: MemoryProfileGates::within(route_gate),
    fixtures: MemoryProfileFixtures::routes(&[MemoryFixtureRoute::TEXT_TO_IMAGE
        .with_phases(MemoryFixturePhases::Always)
        .with_overlay(MemoryFixtureOverlay::WhenAdapters(ADAPTER_OVERLAY_KEY))])
    .implemented_only(),
    ..ProviderMemoryProfile::STANDARD
};

/// The depth route's profile: the same gate, its own single-phase request surface.
const DEPTH_MEMORY_PROFILE: ProviderMemoryProfile = ProviderMemoryProfile {
    fixtures: MemoryProfileFixtures::routes(&[MemoryFixtureRoute::new(
        MemoryFixtureMode::Other(DEPTH_MEMORY_MODE),
        0,
    )
    .with_overlay(MemoryFixtureOverlay::WhenAdapters(ADAPTER_OVERLAY_KEY))])
    .implemented_only(),
    ..MEMORY_PROFILE
};

/// The restoration route's profile: the same gate, its own single-phase request surface.
const RESTORE_MEMORY_PROFILE: ProviderMemoryProfile = ProviderMemoryProfile {
    fixtures: MemoryProfileFixtures::routes(&[MemoryFixtureRoute::new(
        MemoryFixtureMode::Other(RESTORE_MEMORY_MODE),
        0,
    )
    .with_overlay(MemoryFixtureOverlay::WhenAdapters(ADAPTER_OVERLAY_KEY))])
    .implemented_only(),
    ..MEMORY_PROFILE
};

fn task_profile(task: IrisTask) -> &'static ProviderMemoryProfile {
    match task {
        IrisTask::Generation => &MEMORY_PROFILE,
        IrisTask::Depth => &DEPTH_MEMORY_PROFILE,
        IrisTask::Restoration => &RESTORE_MEMORY_PROFILE,
    }
}

fn route_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> CoreResult<()> {
    let task = task_of(&contract.provider_id)?;
    let id = provider_id(task);
    if context.mode != memory_mode(task) {
        return Err(CoreError::Unsupported(format!(
            "{id}: this route's request surface is {:?}; got {:?}",
            memory_mode(task).as_key(),
            context.mode.as_key()
        )));
    }
    if context.geometry.reference_count > 0 {
        return Err(CoreError::Unsupported(format!(
            "{id}: the route takes no reference images"
        )));
    }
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
    // Depth estimates and restores one image per request; only generation batches.
    if !task.uses_text_encoder() && context.geometry.batch != 1 {
        return Err(CoreError::Unsupported(format!(
            "{id}: one image per request, got a batch of {}",
            context.geometry.batch
        )));
    }
    Ok(())
}

/// The geometry a depth request is admitted at: the grid the model actually runs on (the source
/// resized to the request's resolution cap and snapped to the patch), one image, no reference —
/// the source is the task's subject, not a conditioning reference. Same semantics as the Candle
/// twin's helper of the same name.
pub fn depth_memory_geometry(plan: &DepthInputPlan) -> MemoryGeometry {
    MemoryGeometry {
        width: plan.model_width,
        height: plan.model_height,
        batch: 1,
        frames: 1,
        reference_count: 0,
    }
}

/// The geometry a restoration request is admitted at: the size the model runs at
/// (`RestorationPlan::processing` — the output, or the output enlarged to one tile on its short
/// side), which is what the host fusion canvases scale with. One image, no reference.
pub fn restoration_memory_geometry(plan: &RestorationPlan) -> MemoryGeometry {
    MemoryGeometry {
        width: plan.processing.width,
        height: plan.processing.height,
        batch: 1,
        frames: 1,
        reference_count: 0,
    }
}

/// Pixels of the largest single backbone forward a restoration plan runs: the whole padded image
/// when it fits one tile, else one `tile × tile` tile — the bound the unconditional tiling puts on
/// the accelerator activation, whatever the output size.
pub fn restoration_forward_pixels(plan: &RestorationPlan) -> u64 {
    if plan.single_pass() {
        u64::from(plan.padded.width) * u64::from(plan.padded.height)
    } else {
        u64::from(plan.tile) * u64::from(plan.tile)
    }
}

/// One provider-owned valid context per implemented optimized rung. Depth and restoration
/// implement none, so they publish none.
pub(crate) fn registered_valid_fixture(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> CoreResult<Vec<MemoryBehaviorFixture>> {
    // An unknown route publishes nothing for a strategy the profile gates out, and is refused
    // otherwise — the order the hand-rolled copy had (gate first, then the route lookup).
    match task_of(&contract.provider_id) {
        Ok(task) => gen_core::standard_registered_valid_fixture(
            task_profile(task),
            spec,
            contract,
            strategy,
        ),
        Err(error) => {
            gen_core::standard_registered_valid_fixture(&MEMORY_PROFILE, spec, contract, strategy)
                .and_then(|fixtures| fixtures.is_empty().then_some(fixtures).ok_or(error))
        }
    }
}

/// The overlay identity of a behavior fixture built for a spec that loads an adapter stack.
pub const ADAPTER_OVERLAY_KEY: &str = "lora";

/// Images a generation request renders: one per prompt of a prompt batch, `count` times.
pub fn request_images(request: &GenerationRequest) -> u64 {
    request.prompt_batch.len().max(1) as u64 * u64::from(request.count)
}

/// R1 component lifetimes from the target Iris route's declared [`ResidencySurface`].
pub(crate) fn iris_component_lifetimes(provider_id: &str) -> CoreResult<ComponentLifetimes> {
    let surface = match task_of(provider_id)? {
        IrisTask::Generation => crate::model::route().structure.residency,
        IrisTask::Depth => crate::model::route_depth().structure.residency,
        IrisTask::Restoration => crate::model::route_restore().structure.residency,
    };
    Ok(ComponentLifetimes::from_residency_surface(&surface))
}

/// Request-level image-count bound that the shared geometry check cannot see: a prompt batch
/// denoises its rows **together** (one batched solve per `count` repetition) and every repetition's
/// samples stay live until final conversion, so admitted `MemoryGeometry::batch` bounds
/// [`request_images`].
fn generation_request_validator(
    admitted_images: u32,
) -> impl Fn(&GenerationRequest) -> CoreResult<()> + 'static {
    move |request| {
        let images = request_images(request);
        if images > u64::from(admitted_images) {
            return Err(CoreError::Unsupported(format!(
                "{MODEL_ID}: the request renders {images} images ({} prompts x count {}) but was \
                 admitted for {admitted_images}; a prompt batch denoises its rows together, so \
                 each one is a batch row of the admitted geometry",
                request.prompt_batch.len().max(1),
                request.count,
            )));
        }
        Ok(())
    }
}

/// The executable admission seam (`SW-7014`). Generation opens the shared MLX execution plan whose
/// request validator bounds the request's images by the admitted batch and whose non-destructive
/// merge writes the admitted `GenerationMemory` onto the request that [`crate::model::Iris3b`]
/// honours. Depth and restoration take no `GenerationRequest`: an admitted resident request opens no
/// execution handle, and an optimized one (bounded attention since `SW-7439`, or a rung-4 window)
/// opens the plan without a request validator.
pub(crate) fn registered_prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    prepare_execution_with_cleanup(
        spec,
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::None,
    )
}

pub(crate) fn prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    prepare_execution_with_cleanup(
        spec,
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::Device,
    )
}

fn prepare_execution_with_cleanup(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    cleanup: mlx_gen::request_scope::MlxScopeCleanup,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    let hook = match cleanup {
        mlx_gen::request_scope::MlxScopeCleanup::None => admitted_execution_none,
        mlx_gen::request_scope::MlxScopeCleanup::Device => admitted_execution_device,
    };
    gen_core::standard_prepare_execution(&MEMORY_PROFILE, MODEL_ID, spec, contract, context, hook)
}

fn admitted_execution_none(
    family_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    loaded_tier: MemoryNumericTier,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    admitted_execution(
        family_id,
        spec,
        contract,
        context,
        loaded_tier,
        mlx_gen::request_scope::MlxScopeCleanup::None,
    )
}

fn admitted_execution_device(
    family_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    loaded_tier: MemoryNumericTier,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    admitted_execution(
        family_id,
        spec,
        contract,
        context,
        loaded_tier,
        mlx_gen::request_scope::MlxScopeCleanup::Device,
    )
}

fn admitted_execution(
    _family_id: &'static str,
    _spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
    cleanup: mlx_gen::request_scope::MlxScopeCleanup,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    let task = task_of(&contract.provider_id)?;
    let optimized = context.selection.strategy.is_optimized();
    if !task.uses_text_encoder() && !optimized {
        return Ok(None);
    }
    let id = provider_id(task);
    let blocks = contract
        .architecture_facts
        .transformer_blocks
        .map_or(u32::MAX as usize, |blocks| blocks as usize);
    let lifetimes = iris_component_lifetimes(id)?;
    let mut plan = mlx_gen::request_scope::MlxExecutionPlan::from_contract(id, contract, context)?
        .with_component_lifetimes(Some(lifetimes))
        .with_transformer_blocks(blocks)?;
    plan.authorize_selected_geometry_decode(contract, context)?;
    if task.uses_text_encoder() {
        plan = plan.with_request_validator(generation_request_validator(context.geometry.batch));
    }
    Ok(Some(plan.into_handle(cleanup)))
}

/// Resolve the request-scoped attention plan for encoder-free Iris routes (`iris_3b_depth` and
/// `iris_3b_restore`, `SW-7439` / OPT-12). Enforces rung-4 transformer-window checks against
/// `is_streamed`, rejects stray parameters when `chunk_attention` / `stream_transformer_blocks`
/// are false, and refuses out-of-domain chunk sizes or window parameters when enabled.
pub(crate) fn downstream_attention_plan<'a>(
    provider_id: &str,
    memory: Option<gen_core::GenerationMemory>,
    is_streamed: bool,
    cancel: &'a gen_core::CancelFlag,
) -> mlx_gen::Result<mlx_gen::AttentionPlan<'a>> {
    let Some(memory) = memory else {
        return Ok(mlx_gen::AttentionPlan::UNBOUNDED);
    };
    if memory.stage_residency {
        return Err(mlx_gen::Error::Unsupported(format!(
            "{provider_id}: staged residency is structurally not applicable on this encoder-free route"
        )));
    }
    if memory.tile_vae_decode
        || memory.decode_tile_edge.is_some()
        || memory.decode_overlap.is_some()
    {
        return Err(mlx_gen::Error::Unsupported(format!(
            "{provider_id}: bounded decode is structurally not applicable on this pixel-space route"
        )));
    }
    if !memory.stream_transformer_blocks {
        if memory.transformer_window_size.is_some() || memory.transformer_window_component.is_some()
        {
            return Err(mlx_gen::Error::Unsupported(format!(
                "{provider_id}: transformer window parameters were provided with stream_transformer_blocks=false"
            )));
        }
    } else {
        if !is_streamed {
            return Err(mlx_gen::Error::Unsupported(format!(
                "{provider_id}: bounded transformer residency requires LoadShape::DeferredMaterialization"
            )));
        }
        if let Some(size) = memory.transformer_window_size {
            if !crate::stream::TRANSFORMER_WINDOW_SIZES.contains(&size) {
                return Err(mlx_gen::Error::Unsupported(format!(
                    "{provider_id}: transformer_window_size={size} is outside {:?}",
                    crate::stream::TRANSFORMER_WINDOW_SIZES
                )));
            }
        }
        if let Some(comp) = memory.transformer_window_component {
            if !ENCODER_FREE_WINDOW_COMPONENTS.contains(&comp) {
                return Err(mlx_gen::Error::Unsupported(format!(
                    "{provider_id}: transformer_window_component={comp:?} is unsupported (expected {:?})",
                    ENCODER_FREE_WINDOW_COMPONENTS
                )));
            }
        }
    }
    if !memory.chunk_attention {
        if memory.attention_chunk_size.is_some() {
            return Err(mlx_gen::Error::Unsupported(format!(
                "{provider_id}: attention_chunk_size was provided with chunk_attention=false"
            )));
        }
        return Ok(mlx_gen::AttentionPlan::UNBOUNDED);
    }
    let chunk = memory.attention_chunk_size.unwrap_or(ATTENTION_CHUNK_SIZE);
    if chunk != ATTENTION_CHUNK_SIZE {
        return Err(mlx_gen::Error::Unsupported(format!(
            "{provider_id}: attention chunk size {chunk} is outside the published domain [{ATTENTION_CHUNK_SIZE}]"
        )));
    }
    Ok(mlx_gen::AttentionPlan::budgeted(mlx_gen::AttentionBudget::CONSTRAINED).with_cancel(cancel))
}

/// The registry-load surface the two encoder-free routes witness: the one dense tier (their
/// packed tiers are separate exports), eagerly materialized and deferred (rung 4), under both
/// offload policies (advisory there: those tasks have one heavy component).
pub fn memory_contract_surface_specs() -> Vec<MemoryContractSurfaceSpec> {
    crate::model::route_depth()
        .memory_contract_surface_specs()
        .expect("iris_3b_depth declares memory_contract")
}

/// The registry-load surface of generation (sc-26266): the dense tier and the two affine tiers
/// the loader packs, eagerly materialized and deferred (rung 4), under both offload policies.
pub fn generation_memory_contract_surface_specs() -> Vec<MemoryContractSurfaceSpec> {
    crate::model::route()
        .memory_contract_surface_specs()
        .expect("iris_3b declares memory_contract")
}

/// Generation: the pre-load contract and admission check of `iris_3b`.
pub const MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: MODEL_ID,
    contract: |spec| memory_strategy_contract(MODEL_ID, spec),
    safety_check,
};
/// Depth: the pre-load contract and admission check of `iris_3b_depth`.
pub const DEPTH_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: DEPTH_MODEL_ID,
    contract: |spec| memory_strategy_contract(DEPTH_MODEL_ID, spec),
    safety_check,
};
/// Restoration: the pre-load contract and admission check of `iris_3b_restore`.
pub const RESTORE_MEMORY_REGISTRATION: gen_core::MemoryRegistration =
    gen_core::MemoryRegistration {
        provider_id: RESTORE_MODEL_ID,
        contract: |spec| memory_strategy_contract(RESTORE_MODEL_ID, spec),
        safety_check,
    };

/// Generation: the R1/execution admission registration (`SW-7014`).
pub const MEMORY_EXECUTION_REGISTRATION: MemoryExecutionRegistration =
    MemoryExecutionRegistration {
        provider_id: MODEL_ID,
        valid_fixtures: registered_valid_fixture,
        prepare_execution: registered_prepare_execution,
    };
/// Depth: the R1/execution registration (`SW-7014`).
pub const DEPTH_MEMORY_EXECUTION_REGISTRATION: MemoryExecutionRegistration =
    MemoryExecutionRegistration {
        provider_id: DEPTH_MODEL_ID,
        valid_fixtures: registered_valid_fixture,
        prepare_execution: registered_prepare_execution,
    };
/// Restoration: the R1/execution registration (`SW-7014`).
pub const RESTORE_MEMORY_EXECUTION_REGISTRATION: MemoryExecutionRegistration =
    MemoryExecutionRegistration {
        provider_id: RESTORE_MODEL_ID,
        valid_fixtures: registered_valid_fixture,
        prepare_execution: registered_prepare_execution,
    };

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core_iris::restoration::{plan, Dims, RestorationOptions, TileGeometry};
    use mlx_gen::gen_core::weightsmeta::{
        safetensors_path_tensor_headers, SafetensorsTensorHeader,
    };
    use mlx_gen::gen_core::{
        GenerationMemory, InputSizing, MemoryFormulaKind, MemoryStrategySupport,
    };
    use mlx_gen::{AdapterKind, AdapterSpec, Quant, WeightsSource};
    use std::path::PathBuf;

    const TASKS: [IrisTask; 3] = [IrisTask::Generation, IrisTask::Depth, IrisTask::Restoration];

    fn fixtures() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
    }

    /// A spec no loader could open: the weights-free surface.
    fn sentinel() -> LoadSpec {
        LoadSpec::new(WeightsSource::Dir("/iris-not-on-disk".into()))
    }

    fn weights_free(task: IrisTask) -> MemoryProviderContract {
        weights_free_memory_strategy_contract(provider_id(task), &sentinel()).unwrap()
    }

    /// The committed miniature resources of `task`.
    fn tiny_spec(task: IrisTask) -> LoadSpec {
        match task {
            IrisTask::Generation => {
                let mut spec =
                    LoadSpec::new(WeightsSource::Dir(fixtures().join("tiny-snapshot/iris")));
                spec.components.insert(
                    gen_core_iris::TEXT_ENCODER_COMPONENT.into(),
                    WeightsSource::Dir(fixtures().join("tiny-snapshot/text_encoder")),
                );
                spec
            }
            IrisTask::Depth => LoadSpec::new(WeightsSource::Dir(fixtures().join("tiny-depth"))),
            IrisTask::Restoration => LoadSpec::new(WeightsSource::Dir(
                fixtures().join("tiny-snapshot/upscaler"),
            )),
        }
    }

    fn loaded(task: IrisTask, spec: &LoadSpec) -> MemoryProviderContract {
        memory_strategy_contract(provider_id(task), spec).unwrap()
    }

    fn support(contract: &MemoryProviderContract, strategy: MemoryStrategy) -> String {
        match &contract.capability(strategy).unwrap().support {
            MemoryStrategySupport::Implemented => "implemented",
            MemoryStrategySupport::StructurallyNotApplicable { .. } => "not-applicable",
            MemoryStrategySupport::Missing => "missing",
        }
        .to_owned()
    }

    /// A context a caller would present for `strategy` on `task`'s own route.
    fn context(
        task: IrisTask,
        contract: &MemoryProviderContract,
        strategy: MemoryStrategy,
    ) -> MemoryRunContext {
        gen_core::standard_memory_behavior_context(
            contract,
            strategy,
            mlx_gen::request_scope::loaded_tier(&sentinel()),
            MemoryBehaviorRoute {
                mode: memory_mode(task),
                reference_count: 0,
                use_pid: false,
                has_phases: task.uses_text_encoder(),
                overlay: None,
            },
        )
        .unwrap()
    }

    fn sum(path: &Path, bytes: impl Fn(&SafetensorsTensorHeader) -> u64) -> u64 {
        safetensors_path_tensor_headers(path)
            .unwrap()
            .iter()
            .map(bytes)
            .sum()
    }

    fn elements(header: &SafetensorsTensorHeader) -> u64 {
        header.shape.iter().map(|&d| d as u64).product()
    }

    /// Independent allocation oracle: the loader owns each tensor/buffer separately. Do not call
    /// the production retained-byte helpers here, or a missing rounding term would self-validate.
    fn allocation_oracle(bytes: u64) -> u64 {
        let page = crate::retention::PAGE_BYTES;
        if bytes <= page {
            bytes
        } else {
            bytes.div_ceil(page) * page
        }
    }

    #[test]
    fn packed_resident_rounds_the_three_buffers_separately() {
        for input in [128usize, 192] {
            let out = 128usize;
            let header = SafetensorsTensorHeader {
                name: "projection.weight".into(),
                dtype: gen_core::weightsmeta::Dtype::F32,
                shape: vec![out, input],
                data_bytes: (out * input * 4) as u64,
            };
            let codes = (out * input) as u64; // Q8, one byte per input element.
            let table = (out * (input / 64) * 2) as u64; // independent BF16 scale/bias arrays.
            let expected = allocation_oracle(codes) + allocation_oracle(table) * 2;
            let actual = backbone_bytes_from_headers(
                &[header],
                Precision::Bf16,
                crate::nn::BackboneQuant::for_load(Some(Quant::Q8)).unwrap(),
                |_| true,
            )
            .unwrap();
            assert_eq!(actual, expected);
            assert_ne!(
                expected,
                allocation_oracle(codes + table * 2),
                "a rounded concatenation is not the three allocations returned by quantize"
            );
        }
    }

    /// The ladder each route publishes, on every surface it witnesses.
    ///
    /// *Mutations that red this:* declaring `StagedResidency` implemented on an encoder-free task
    /// (the shared conformance refuses a staged rung with no lifecycle phases); declaring it
    /// `Missing` on generation; withdrawing the bounded-attention hook; declaring rung 4 on an
    /// eager surface, or withdrawing it from a deferred one.
    #[test]
    fn each_route_declares_exactly_the_rungs_its_engine_runs() {
        let dense = memory_contract_surface_specs();
        // *Mutation that reds this:* re-adding an eager-only filter (the deferred surfaces the
        // streamed loaders take disappear), or dropping the bf16 filter of the encoder-free routes.
        let mut selectors: Vec<_> = dense.iter().map(|s| s.selector.id()).collect();
        selectors.sort();
        assert_eq!(
            selectors,
            [
                "bf16:resident:deferred",
                "bf16:resident:eager",
                "bf16:sequential:deferred",
                "bf16:sequential:eager",
            ]
        );
        // sc-26266: generation witnesses the two affine tiers its loader packs as well, under both
        // load shapes.
        let generation = generation_memory_contract_surface_specs();
        let mut selectors: Vec<_> = generation.iter().map(|s| s.selector.id()).collect();
        selectors.sort();
        assert_eq!(selectors.len(), 12, "{selectors:?}");
        for tier in ["bf16", "q4", "q8"] {
            for policy in ["resident", "sequential"] {
                for shape in ["deferred", "eager"] {
                    let id = format!("{tier}:{policy}:{shape}");
                    assert!(
                        selectors.iter().any(|s| *s == id),
                        "{id} missing from {selectors:?}"
                    );
                }
            }
        }
        for task in TASKS {
            let surfaces = if task == IrisTask::Generation {
                &generation
            } else {
                &dense
            };
            for surface in surfaces {
                if task != IrisTask::Generation {
                    assert_eq!(surface.selector.tier, MemoryContractSurfaceTier::Bf16);
                }
                let contract =
                    weights_free_memory_strategy_contract(provider_id(task), &surface.spec)
                        .unwrap();
                gen_core_testkit::memory_strategy_conformance(&contract);
                assert_eq!(contract.provider_id, provider_id(task));
                assert_eq!(contract.load_shape, surface.spec.load_shape);
                let calibration = contract.calibration.as_ref().unwrap();
                assert_eq!(
                    calibration.fingerprint,
                    calibration_fingerprint_for(
                        task,
                        surface.spec.precision,
                        surface.spec.quantize
                    )
                );
                assert_eq!(calibration.load_shape, surface.spec.load_shape);
                assert_eq!(contract.asset_facts, MemoryAssetFacts::default());

                let staged = if task == IrisTask::Generation {
                    "implemented"
                } else {
                    "not-applicable"
                };
                let streamed = surface.spec.load_shape == LoadShape::DeferredMaterialization;
                let declared: Vec<String> = MemoryStrategy::ALL
                    .into_iter()
                    .map(|strategy| support(&contract, strategy))
                    .collect();
                assert_eq!(
                    declared,
                    [
                        "implemented",
                        staged,
                        "not-applicable",
                        "implemented",
                        if streamed { "implemented" } else { "missing" },
                    ],
                    "{} [{}]",
                    provider_id(task),
                    surface.selector.id()
                );
                // No hook is declared for a rung that is not implemented.
                assert!(!contract.lifecycle.decode_tiling);
                assert!(contract.lifecycle.attention_chunking);
                assert_eq!(
                    contract.lifecycle.transformer_window_materialization,
                    streamed
                );
                assert_eq!(
                    contract.lifecycle.synchronized_phase_release,
                    task == IrisTask::Generation
                );
                assert_eq!(contract.phase_facts.is_some(), task == IrisTask::Generation);
            }
        }
    }

    /// *Mutation that reds this:* giving two tasks one fingerprint, or a string the persisted
    /// evidence grammar refuses (two `vN` tokens, an upper-case token).
    #[test]
    fn fingerprints_are_valid_and_distinct_per_task() {
        let mut seen = std::collections::BTreeSet::new();
        for task in TASKS {
            let fingerprint = calibration_fingerprint(task);
            gen_core::validate_calibration_fingerprint(fingerprint).unwrap();
            assert!(seen.insert(fingerprint), "{fingerprint} is shared");
            assert!(seen.insert(provider_id(task)));
        }
        assert_eq!(memory_mode(IrisTask::Depth).as_key(), "depth");
        assert_eq!(memory_mode(IrisTask::Restoration).as_key(), "restoration");
        assert_eq!(memory_mode(IrisTask::Generation), MemoryMode::TextToImage);
        // The exact strings both backends' consumers key on (the Candle twin's differ only in the
        // backend token).
        assert_eq!(
            TASKS.map(calibration_fingerprint),
            [
                "iris-3b-mlx-derived-2026-10-12-v1",
                "iris-3b-depth-mlx-derived-2026-10-12-v1",
                "iris-3b-restore-mlx-derived-2026-10-12-v1",
            ]
        );
    }

    /// sc-22731 for Iris: the calibration identity is keyed on (task, artifact tier). A context
    /// recorded against one tier's contract never passes the registered safety check of another
    /// tier's load (q8 never satisfies q4 and vice versa), while the same tier passes. Dense bf16
    /// keeps its retained string; every tier string is valid and distinct.
    #[test]
    fn a_record_of_one_tier_never_satisfies_another_tiers_request() {
        use gen_core::{
            standard_memory_behavior_context, MemoryBehaviorRoute, MemoryNumericTier, Quant,
        };
        for task in TASKS {
            let mut seen = std::collections::BTreeSet::new();
            for (precision, quant) in [
                (Precision::Bf16, None),
                (Precision::Fp32, None),
                (Precision::Bf16, Some(Quant::Q8)),
                (Precision::Bf16, Some(Quant::Q4)),
            ] {
                let fingerprint = calibration_fingerprint_for(task, precision, quant);
                gen_core::validate_calibration_fingerprint(&fingerprint).unwrap();
                assert!(
                    seen.insert(fingerprint),
                    "{task:?}: tiers share an identity"
                );
            }
            assert_eq!(
                calibration_fingerprint_for(task, Precision::Bf16, None),
                calibration_fingerprint(task),
                "the dense bf16 cell keeps its retained string"
            );
            let spec = |quant: Option<Quant>| {
                let mut spec = sentinel();
                spec.quantize = quant;
                spec
            };
            let contract = |quant| {
                weights_free_memory_strategy_contract(provider_id(task), &spec(quant)).unwrap()
            };
            let record = |quant| {
                standard_memory_behavior_context(
                    &contract(quant),
                    MemoryStrategy::Resident,
                    MemoryNumericTier {
                        precision: Precision::Bf16,
                        quant,
                        component_precision_floors: &[],
                    },
                    MemoryBehaviorRoute {
                        mode: memory_mode(task),
                        reference_count: 0,
                        use_pid: false,
                        has_phases: task.uses_text_encoder(),
                        overlay: None,
                    },
                )
                .unwrap()
            };
            // The published contract identity IS the per-tier one, so persisted evidence keyed on
            // it can never be matched across tiers.
            let identity = |quant: Option<Quant>| contract(quant).calibration.unwrap().fingerprint;
            for quant in [None, Some(Quant::Q8), Some(Quant::Q4)] {
                assert_eq!(
                    identity(quant),
                    calibration_fingerprint_for(task, Precision::Bf16, quant)
                );
            }
            assert_ne!(identity(Some(Quant::Q8)), identity(Some(Quant::Q4)));
            let check = |record_tier, request_tier| {
                safety_check(
                    &spec(request_tier),
                    &contract(request_tier),
                    &record(record_tier),
                )
            };
            for (a, b) in [
                (Some(Quant::Q8), Some(Quant::Q4)),
                (Some(Quant::Q4), Some(Quant::Q8)),
            ] {
                assert!(
                    matches!(check(a, b), MemorySafetyDecision::Reject { .. }),
                    "{task:?}: a {a:?} record satisfied a {b:?} request"
                );
                assert_eq!(check(b, b), MemorySafetyDecision::Accept, "{task:?} {b:?}");
            }
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn desktop_dense_load_quantization_has_its_own_eager_calibration_identity() {
        use gen_core::{standard_memory_behavior_context, MemoryBehaviorRoute, Quant};

        let scratch = tempfile::tempdir().unwrap();
        let aligned_tower = write_aligned_tiny_text_encoder(scratch.path());
        let mut spec = tiny_spec(IrisTask::Generation);
        spec.components.insert(
            gen_core_iris::TEXT_ENCODER_COMPONENT.into(),
            WeightsSource::Dir(aligned_tower),
        );

        for quant in [Quant::Q4, Quant::Q8] {
            let eager_spec = spec.clone().with_quant(quant);
            let contract = memory_strategy_contract(MODEL_ID, &eager_spec).unwrap();
            let packed_fingerprint =
                calibration_fingerprint_for(IrisTask::Generation, Precision::Bf16, Some(quant));
            let identity = contract.calibration.as_ref().unwrap();
            assert_eq!(
                identity.fingerprint,
                format!("{packed_fingerprint}-dense-load-quantized")
            );
            assert_eq!(identity.load_shape, LoadShape::EagerMaterialization);
            assert_eq!(
                support(&contract, MemoryStrategy::StagedResidency),
                "implemented"
            );
            assert_eq!(
                support(&contract, MemoryStrategy::BoundedAttention),
                "implemented"
            );
            assert_eq!(
                support(&contract, MemoryStrategy::BoundedTransformerResidency),
                "missing"
            );

            for strategy in [MemoryStrategy::Resident, MemoryStrategy::BoundedAttention] {
                let mut context = standard_memory_behavior_context(
                    &contract,
                    strategy,
                    MemoryNumericTier {
                        precision: Precision::Bf16,
                        quant: Some(quant),
                        component_precision_floors: &[],
                    },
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
                    safety_check(&eager_spec, &contract, &context),
                    MemorySafetyDecision::Accept
                ));
                context.calibration_fingerprint = packed_fingerprint.clone();
                assert!(matches!(
                    safety_check(&eager_spec, &contract, &context),
                    MemorySafetyDecision::Reject { .. }
                ));
            }
            let deferred = eager_spec.with_load_shape(LoadShape::DeferredMaterialization);
            assert!(memory_strategy_contract(MODEL_ID, &deferred)
                .unwrap_err()
                .to_string()
                .contains("re-quantize"));
        }
    }

    /// Every route names the Q4/Q8 tiers under bf16 compute only (sc-26266; the encoder-free tasks
    /// through their packed exports, epic 16774), and only generation installs adapters. A dense
    /// encoder-free export asked for at a packed tier has a contract with NO calibration identity
    /// (its loader refuses it; the iOS catalog refuses it as an artifact). Every other spec has no
    /// contract, weights-free or loaded.
    ///
    /// *Mutations that red this:* dropping either arm of `refuse_unloadable_quant`; dropping the
    /// identity check in `export_contract`.
    #[test]
    fn a_spec_no_loader_opens_has_no_contract() {
        let refused =
            |id: &str, result: CoreResult<MemoryProviderContract>, field: &str| match result {
                Err(CoreError::Unsupported(message)) => {
                    assert!(message.contains(field), "{id}: {message}")
                }
                other => panic!("{id}: expected a typed refusal, got {other:?}"),
            };
        let scratch = tempfile::tempdir().unwrap();
        let aligned_tower = write_aligned_tiny_text_encoder(scratch.path());
        for task in TASKS {
            let id = provider_id(task);
            let mut resources = tiny_spec(task);
            if task == IrisTask::Generation {
                // The released miniature tower has no affine group (see
                // `a_quantized_generation_load_prices_the_packed_projections`).
                resources.components.insert(
                    gen_core_iris::TEXT_ENCODER_COMPONENT.into(),
                    WeightsSource::Dir(aligned_tower.clone()),
                );
            }
            for quant in [Quant::Q4, Quant::Q8] {
                let weights_free =
                    weights_free_memory_strategy_contract(id, &sentinel().with_quant(quant));
                let loaded = memory_strategy_contract(id, &resources.clone().with_quant(quant));
                gen_core_testkit::memory_strategy_conformance(&weights_free.unwrap());
                let loaded = loaded.unwrap();
                if task != IrisTask::Generation {
                    assert!(
                        loaded.calibration.is_none(),
                        "{id}: the dense export at {quant:?} must publish no identity"
                    );
                }
            }
            refused(
                id,
                weights_free_memory_strategy_contract(id, &sentinel().with_quant(Quant::Nvfp4)),
                "quantize",
            );
            let mut fp32 = sentinel().with_quant(Quant::Q8);
            fp32.precision = Precision::Fp32;
            refused(
                id,
                weights_free_memory_strategy_contract(id, &fp32),
                "precision",
            );
            let mut adapted = sentinel();
            adapted.adapters = vec![AdapterSpec::new(
                fixtures().join("iris_lora.safetensors"),
                1.0,
                AdapterKind::Lora,
            )];
            let result = weights_free_memory_strategy_contract(id, &adapted);
            if task == IrisTask::Generation {
                result.unwrap();
            } else {
                match result {
                    Err(CoreError::Unsupported(message)) => {
                        assert!(message.contains("adapters"), "{message}")
                    }
                    other => panic!("{id}: expected a typed refusal, got {other:?}"),
                }
            }
        }
        assert!(weights_free_memory_strategy_contract("iris_3b_unknown", &sentinel()).is_err());
    }

    /// A deferred-materialization load publishes rung 4 on every route — weights-free and against
    /// real resources — at the one published window, with generation's three component scopes and
    /// the encoder-free routes' backbone scope; its calibration identity keeps the tier's
    /// fingerprint and carries the deferred shape on its typed axis. An eager load keeps rung 4
    /// `Missing`. A streamed load refuses an adapter stack, and (generation) a dense artifact asked
    /// for at a packed tier.
    ///
    /// *Mutations that red this:* keying rung 4 on anything but the load shape; dropping the
    /// window domain or a component scope; folding the load shape into the fingerprint; removing
    /// `refuse_streamed_adapters` or the streamed requantization refusal.
    #[test]
    fn a_deferred_load_shape_publishes_bounded_transformer_residency() {
        use gen_core::TransformerComponent;
        for task in TASKS {
            let id = provider_id(task);
            for contract in [
                weights_free_memory_strategy_contract(
                    id,
                    &sentinel().with_load_shape(LoadShape::DeferredMaterialization),
                )
                .unwrap(),
                memory_strategy_contract(
                    id,
                    &tiny_spec(task).with_load_shape(LoadShape::DeferredMaterialization),
                )
                .unwrap(),
            ] {
                gen_core_testkit::memory_strategy_conformance(&contract);
                assert_eq!(contract.load_shape, LoadShape::DeferredMaterialization);
                let calibration = contract.calibration.as_ref().unwrap();
                assert_eq!(calibration.load_shape, LoadShape::DeferredMaterialization);
                assert_eq!(calibration.fingerprint, calibration_fingerprint(task));
                let rung4 = contract
                    .capability(MemoryStrategy::BoundedTransformerResidency)
                    .unwrap();
                assert_eq!(rung4.support, MemoryStrategySupport::Implemented);
                assert_eq!(rung4.parameters.transformer_window_sizes, [1]);
                let components = if task == IrisTask::Generation {
                    vec![
                        TransformerComponent::Dit,
                        TransformerComponent::TextEncoder,
                        TransformerComponent::Both,
                    ]
                } else {
                    vec![TransformerComponent::Dit]
                };
                assert_eq!(rung4.parameters.transformer_window_components, components);
                assert!(contract.lifecycle.transformer_window_materialization);
                // The cheapest declared selection streams both components at window 1.
                let space = contract
                    .selection_space(
                        MemoryStrategy::BoundedTransformerResidency,
                        mlx_gen::request_scope::loaded_tier(&sentinel()),
                        false,
                    )
                    .unwrap();
                let last = space.last().unwrap();
                assert_eq!(last.parameters.transformer_window_size, Some(1));
                assert_eq!(
                    last.parameters.transformer_window_component,
                    components.last().copied()
                );
            }
            let eager = weights_free(task);
            assert_eq!(eager.load_shape, LoadShape::EagerMaterialization);
            assert_eq!(
                eager.calibration.as_ref().unwrap().load_shape,
                LoadShape::EagerMaterialization
            );
            assert_eq!(
                support(&eager, MemoryStrategy::BoundedTransformerResidency),
                "missing"
            );
        }
        let mut adapted =
            tiny_spec(IrisTask::Generation).with_load_shape(LoadShape::DeferredMaterialization);
        adapted.adapters = vec![AdapterSpec::new(
            fixtures().join("iris_lora.safetensors"),
            1.0,
            AdapterKind::Lora,
        )];
        match memory_strategy_contract(MODEL_ID, &adapted) {
            Err(CoreError::Unsupported(message)) => {
                assert!(message.contains("adapters"), "{message}")
            }
            other => panic!("expected a typed refusal, got {other:?}"),
        }
        let requantized = tiny_spec(IrisTask::Generation)
            .with_load_shape(LoadShape::DeferredMaterialization)
            .with_quant(Quant::Q4);
        match memory_strategy_contract(MODEL_ID, &requantized) {
            Err(CoreError::Unsupported(message)) => {
                assert!(message.contains("re-quantize"), "{message}")
            }
            other => panic!("expected a typed refusal, got {other:?}"),
        }
    }

    /// A prompt batch denoises its rows together, so the admitted batch bounds
    /// `prompts x count`, not `count` alone.
    ///
    /// *Mutation that reds this:* opening the bare `MlxExecutionPlan` without the batch check (it checks only
    /// `count <= batch`, so a four-prompt request is admitted on a one-image admission).
    #[test]
    fn the_generation_scope_bounds_a_prompt_batch_by_the_admitted_batch() {
        let spec = sentinel();
        let contract = weights_free(IrisTask::Generation);
        let configure = |admitted: u32, prompts: usize, count: u32| {
            let mut context = context(
                IrisTask::Generation,
                &contract,
                MemoryStrategy::StagedResidency,
            );
            context.geometry.batch = admitted;
            let mut request = MemoryBehaviorFixture::new(context.clone()).request;
            request.count = count;
            request.prompt_batch = (0..prompts).map(|i| format!("prompt {i}")).collect();
            assert_eq!(
                request_images(&request),
                prompts.max(1) as u64 * u64::from(count)
            );
            let mut handle = registered_prepare_execution(&spec, &contract, &context)
                .unwrap()
                .unwrap();
            let result = handle.apply_to_request(&mut request);
            handle.finish(MemoryRunOutcome::Complete).unwrap();
            result.map(|()| request.memory)
        };
        // No prompt batch is one row per `count`.
        assert!(configure(1, 0, 1).unwrap().unwrap().stage_residency);
        assert!(configure(4, 0, 4).is_ok());
        assert!(configure(4, 4, 1).is_ok());
        assert!(configure(4, 2, 2).is_ok());
        for (admitted, prompts, count) in [(1, 4, 1), (4, 2, 3), (4, 5, 1), (3, 2, 2)] {
            match configure(admitted, prompts, count) {
                Err(CoreError::Unsupported(message)) => {
                    assert!(message.contains("prompt batch"), "{message}")
                }
                other => panic!(
                    "{prompts} prompts x count {count} on a batch of {admitted} must be \
                     refused, got {other:?}"
                ),
            }
        }
    }

    /// The overlay identity of a behavior fixture: `"lora"` when the spec loads an adapter stack,
    /// absent otherwise — the key the Candle twin uses, so one adapted route has one identity on
    /// both lanes.
    ///
    /// *Mutation that reds this:* publishing `overlay: None` for an adapted spec.
    #[test]
    fn an_adapted_load_keys_its_fixture_by_the_adapter_overlay() {
        let contract = weights_free(IrisTask::Generation);
        let overlay = |spec: &LoadSpec| {
            registered_valid_fixture(spec, &contract, MemoryStrategy::StagedResidency)
                .unwrap()
                .remove(0)
                .context
                .overlay
        };
        assert_eq!(overlay(&sentinel()), None);
        let mut adapted = sentinel();
        adapted.adapters = vec![AdapterSpec::new(
            fixtures().join("iris_lokr.safetensors"),
            1.0,
            AdapterKind::Lokr,
        )];
        assert_eq!(overlay(&adapted).as_deref(), Some("lora"));
        assert_eq!(ADAPTER_OVERLAY_KEY, "lora");
    }

    /// The admission geometry of the encoder-free routes, and the one-tile bound of a tiled
    /// restoration.
    ///
    /// *Mutations that red this:* admitting depth at the source size instead of the model grid;
    /// admitting restoration at the output instead of the processing size; pricing a tiled
    /// forward at the whole padded image.
    #[test]
    fn the_encoder_free_routes_are_admitted_at_the_size_the_model_runs() {
        let depth = depth_memory_geometry(&DepthInputPlan {
            source_width: 4000,
            source_height: 3000,
            model_width: 1024,
            model_height: 768,
        });
        assert_eq!(
            (
                depth.width,
                depth.height,
                depth.batch,
                depth.frames,
                depth.reference_count
            ),
            (1024, 768, 1, 1, 0)
        );

        let restore = |width, height, scale| {
            plan(
                Dims::new(width, height),
                &RestorationOptions {
                    scale,
                    input_sizing: InputSizing::Original,
                    color_fix: true,
                },
                TileGeometry::RELEASE,
                "iris_3b_restore",
            )
            .unwrap()
        };
        // 600 x 400 at 4x is 2400 x 1600: larger than one release tile on both sides, so tiled.
        let tiled = restore(600, 400, 4.0);
        assert!(!tiled.single_pass());
        let geometry = restoration_memory_geometry(&tiled);
        assert_eq!(
            (geometry.width, geometry.height),
            (tiled.processing.width, tiled.processing.height)
        );
        assert_eq!((geometry.width, geometry.height), (2400, 1600));
        assert_eq!(
            (geometry.batch, geometry.frames, geometry.reference_count),
            (1, 1, 0)
        );
        assert_eq!(restoration_forward_pixels(&tiled), 1024 * 1024);
        assert!(
            restoration_forward_pixels(&tiled)
                < u64::from(tiled.padded.width) * u64::from(tiled.padded.height)
        );

        // 100 x 50 at 2x is 200 x 100: enlarged so its short side is one tile, and the long side
        // then exceeds a tile, so the admitted size is the processing size, not the output.
        let enlarged = restore(100, 50, 2.0);
        assert!(enlarged.enlarged);
        let geometry = restoration_memory_geometry(&enlarged);
        assert_eq!(
            (geometry.width, geometry.height),
            (enlarged.processing.width, enlarged.processing.height)
        );
        assert_ne!(
            (geometry.width, geometry.height),
            (enlarged.output.width, enlarged.output.height)
        );

        // A square one-tile image runs as a single forward over the whole padded image. Under the
        // planner's law that image is always exactly one tile (the short side is enlarged to a
        // tile and a single pass needs both padded sides within one), so the single-pass arm and
        // the tiled arm of `restoration_forward_pixels` agree by construction: the function is
        // the one-tile bound on every plan. The arm is kept to state the bound in the plan's own
        // terms, as the Candle twin does; a mutation of it alone is therefore not observable.
        let single = restore(256, 256, 4.0);
        assert!(single.single_pass());
        assert_eq!((single.padded.width, single.padded.height), (1024, 1024));
        assert_eq!(
            restoration_forward_pixels(&single),
            u64::from(single.padded.width) * u64::from(single.padded.height)
        );

        // A loaded encoder-free model checks against the precision it computes in.
        for task in [IrisTask::Depth, IrisTask::Restoration] {
            let contract = weights_free(task);
            let own = context(task, &contract, MemoryStrategy::Resident);
            assert_eq!(
                loaded_safety_check(Precision::Bf16, None, &contract, &own),
                MemorySafetyDecision::Accept
            );
            assert!(matches!(
                loaded_safety_check(Precision::Fp32, None, &contract, &own),
                MemorySafetyDecision::Reject { .. }
            ));
        }
    }

    /// The route gate behind the shared handshake.
    ///
    /// *Mutations that red this:* removing the mode check (another task's context is admitted);
    /// passing `None` for the loaded tier (the precision flip is admitted); removing the batch
    /// gate on the encoder-free tasks.
    #[test]
    fn the_safety_check_admits_its_own_route_and_rejects_the_others() {
        let spec = sentinel();
        for task in TASKS {
            let contract = weights_free(task);
            let own = context(task, &contract, MemoryStrategy::Resident);
            assert_eq!(
                safety_check(&spec, &contract, &own),
                MemorySafetyDecision::Accept,
                "{}",
                provider_id(task)
            );
            let rejects = |context: &MemoryRunContext, what: &str| {
                assert!(
                    matches!(
                        safety_check(&spec, &contract, context),
                        MemorySafetyDecision::Reject { .. }
                    ),
                    "{}: {what} must be rejected",
                    provider_id(task)
                );
            };
            for other in TASKS.into_iter().filter(|other| *other != task) {
                let mut foreign = own.clone();
                foreign.mode = memory_mode(other);
                rejects(&foreign, "another task's mode");
            }
            let mut precision = own.clone();
            precision.selection.tier.precision = Precision::Fp32;
            rejects(&precision, "a tier the spec did not load");
            let mut reference = own.clone();
            reference.geometry.reference_count = 1;
            reference.has_reference = true;
            rejects(&reference, "a reference image");
            let mut pid = own.clone();
            pid.use_pid = true;
            rejects(&pid, "a PiD decode");
            let mut clip = own.clone();
            clip.geometry.frames = 2;
            rejects(&clip, "a multi-frame geometry");

            let mut batch = own.clone();
            batch.geometry.batch = 2;
            if task == IrisTask::Generation {
                assert_eq!(
                    safety_check(&spec, &contract, &batch),
                    MemorySafetyDecision::Accept
                );
            } else {
                rejects(&batch, "a batch of two");
                // The staged rung does not exist on an encoder-free route.
                let mut staged = own.clone();
                staged.selection.strategy = MemoryStrategy::StagedResidency;
                rejects(&staged, "a staged selection");
            }
        }
    }

    /// The executable seam: generation's scope writes the staged selection onto the request that
    /// `Iris3b::generate` reads; the encoder-free routes admit their resident baseline with no
    /// scope and publish no optimized fixture.
    ///
    /// *Mutations that red this:* returning `Ok(None)` for generation; declaring
    /// `ResidentRequestMemory::ExplicitResident` (a resident selection would then write a block);
    /// opening a scope for depth or restoration.
    #[test]
    fn the_generation_scope_stages_the_request_and_the_encoder_free_routes_open_none() {
        let spec = sentinel();
        let contract = weights_free(IrisTask::Generation);
        for strategy in MemoryStrategy::ALL {
            let fixtures = registered_valid_fixture(&spec, &contract, strategy).unwrap();
            assert_eq!(
                fixtures.len(),
                usize::from(matches!(
                    strategy,
                    MemoryStrategy::StagedResidency | MemoryStrategy::BoundedAttention
                )),
                "{strategy:?}"
            );
        }
        let mut fixture =
            registered_valid_fixture(&spec, &contract, MemoryStrategy::StagedResidency)
                .unwrap()
                .remove(0);
        assert_eq!(fixture.context.mode, MemoryMode::TextToImage);
        let mut handle = registered_prepare_execution(&spec, &contract, &fixture.context)
            .unwrap()
            .expect("generation opens a memory execution handle");
        assert_eq!(fixture.request.memory, None);
        handle.apply_to_request(&mut fixture.request).unwrap();
        assert_eq!(
            fixture.request.memory,
            Some(GenerationMemory {
                stage_residency: true,
                ..Default::default()
            })
        );
        assert!(crate::model::stage_residency_for(&spec, &fixture.request));
        assert_eq!(handle.execution().decode_tile, None);
        let mut bounded_decode = fixture.context.clone();
        bounded_decode.selection.strategy = MemoryStrategy::BoundedDecode;
        bounded_decode.selection.parameters.decode_tile_edge = Some(1024);
        bounded_decode.selection.parameters.decode_overlap = Some(64);
        assert!(registered_prepare_execution(&spec, &contract, &bounded_decode).is_err());
        handle.finish(MemoryRunOutcome::Complete).unwrap();

        // A resident selection leaves the request untouched: the load policy decides.
        let resident = context(IrisTask::Generation, &contract, MemoryStrategy::Resident);
        let mut request = MemoryBehaviorFixture::new(resident.clone()).request;
        let mut handle = registered_prepare_execution(&spec, &contract, &resident)
            .unwrap()
            .unwrap();
        handle.apply_to_request(&mut request).unwrap();
        assert_eq!(request.memory, None);
        assert!(!crate::model::stage_residency_for(&spec, &request));
        handle.finish(MemoryRunOutcome::Complete).unwrap();

        for task in [IrisTask::Depth, IrisTask::Restoration] {
            let contract = weights_free(task);
            for strategy in MemoryStrategy::ALL {
                let fixtures = registered_valid_fixture(&spec, &contract, strategy).unwrap();
                if strategy == MemoryStrategy::BoundedAttention {
                    assert!(!fixtures.is_empty(), "{task:?} supports BoundedAttention");
                } else {
                    assert!(fixtures.is_empty(), "{task:?}: {strategy:?}");
                }
            }
            let own = context(task, &contract, MemoryStrategy::Resident);
            assert!(registered_prepare_execution(&spec, &contract, &own)
                .unwrap()
                .is_none());
            let mut foreign = own;
            foreign.mode = MemoryMode::TextToImage;
            assert!(registered_prepare_execution(&spec, &contract, &foreign).is_err());
        }
    }

    /// Synthetic admission coordinates, NOT device measurements. The shared handshake must
    /// enforce the caller's budget and parameter domain before a loader can run.
    #[test]
    fn bounded_selection_reaches_request_and_budget_refuses_next_fixture_edge() {
        let spec = sentinel().with_quant(Quant::Q4);
        let contract = weights_free_memory_strategy_contract(MODEL_ID, &spec).unwrap();
        let mut at = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::BoundedAttention,
            mlx_gen::request_scope::loaded_tier(&spec),
            MemoryBehaviorRoute {
                mode: MemoryMode::TextToImage,
                reference_count: 0,
                use_pid: false,
                has_phases: true,
                overlay: None,
            },
        )
        .unwrap();
        at.selection.parameters.stage_residency = Some(true);
        let mut request = MemoryBehaviorFixture::new(at.clone()).request;
        let mut handle = registered_prepare_execution(&spec, &contract, &at)
            .unwrap()
            .unwrap();
        handle.apply_to_request(&mut request).unwrap();
        let controls = request.memory.unwrap();
        assert!(controls.stage_residency && controls.chunk_attention);
        assert_eq!(controls.attention_chunk_size, Some(ATTENTION_CHUNK_SIZE));
        handle.finish(MemoryRunOutcome::Complete).unwrap();
        at.budget = gen_core::MemoryBudget {
            total_bytes: 4096 << 20,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        };
        let mut largest = None;
        for (edge, synthetic_mib) in [(512, 3000_u64), (768, 3900), (1024, 4300)] {
            at.geometry.width = edge;
            at.geometry.height = edge;
            at.predicted_peak_bytes = synthetic_mib << 20;
            if edge <= 768 {
                assert_eq!(
                    safety_check(&spec, &contract, &at),
                    MemorySafetyDecision::Accept
                );
                largest = Some(edge);
            } else {
                assert!(matches!(
                    safety_check(&spec, &contract, &at),
                    MemorySafetyDecision::Reject { .. }
                ));
                assert!(registered_prepare_execution(&spec, &contract, &at).is_err());
            }
        }
        assert_eq!(largest, Some(768));
        at.predicted_peak_bytes = 1;
        at.selection.parameters.attention_chunk_size = Some(17);
        assert!(matches!(
            safety_check(&spec, &contract, &at),
            MemorySafetyDecision::Reject { .. }
        ));
    }

    /// The explicit catalog carries all three routes through the shared seams and conforms.
    ///
    /// *Mutations that red this:* dropping any registration in `register_providers`; registering
    /// depth or restoration through `register_memory_strategy` (the builder refuses an id with no
    /// generator); withdrawing the weights-free patch axis (an MLX surface must declare one).
    #[test]
    fn the_catalog_registers_all_three_routes_and_conforms() {
        let registry = crate::provider_registry().unwrap();
        let ids: Vec<_> = registry
            .memory_strategy_registrations()
            .map(|registration| registration.provider_id)
            .collect();
        assert_eq!(ids, ["iris_3b", "iris_3b_depth", "iris_3b_restore"]);
        for id in &ids {
            assert!(
                registry
                    .route_record(id)
                    .is_some_and(|route| route.structure.memory_contract.is_some()),
                "{id}: route must declare structure.memory_contract"
            );
        }
        let executions: Vec<_> = registry
            .memory_execution_registrations()
            .map(|registration| registration.provider_id)
            .collect();
        assert_eq!(executions, ids);

        let surfaces = registry.memory_contract_surfaces().unwrap();
        // Generation: three tiers x two policies x two load shapes (sc-26266, rung 4); depth and
        // restoration: bf16 x two policies x two load shapes.
        assert_eq!(surfaces.len(), 3 * 2 * 2 + 2 * 2 + 2 * 2);
        assert_eq!(
            surfaces
                .iter()
                .filter(|surface| surface.selector.load_shape == LoadShape::DeferredMaterialization)
                .count(),
            surfaces.len() / 2
        );
        // Depth is a provider-specific API and restoration a transform: both are composed routes.
        for surface in &surfaces {
            assert_eq!(
                surface.composed,
                surface.contract.provider_id != "iris_3b",
                "{}",
                surface.contract.provider_id
            );
        }
        gen_core_testkit::memory_contract_surface_registry_conformance(&registry);
        let coverage =
            gen_core_testkit::memory_contract_surface_registry_facts_conformance(&registry, None);
        assert_eq!(coverage.surfaces_checked, 20);
        for load_shape in [
            LoadShape::EagerMaterialization,
            LoadShape::DeferredMaterialization,
        ] {
            let spec = sentinel().with_load_shape(load_shape);
            gen_core_testkit::memory_strategy_registry_conformance(&registry, &spec);
            gen_core_testkit::memory_execution_registry_conformance(&registry, &spec);
        }
        // Measurement-only carrier: nothing derived is filed as an activation anchor.
        assert_eq!(
            registry.activation_memory_bytes_1024("iris_3b").unwrap(),
            None
        );
    }

    /// A materialized snapshot prices what each loader holds, at the width it holds it.
    ///
    /// *Mutations that red this:* pricing the backbone `Stored` (the bf16 load would charge the
    /// f32 file); casting the text position table; pricing the vision tower; pricing the text
    /// encoder at the backbone's precision; folding the empty prompt into the backbone.
    #[test]
    fn a_materialized_snapshot_prices_what_each_loader_holds() {
        let matrix = |header: &SafetensorsTensorHeader| {
            header.shape.len() >= 2 && !header.name.ends_with("y_pos_embedding")
        };
        for task in TASKS {
            let spec = tiny_spec(task);
            let weights = match &spec.weights {
                WeightsSource::Dir(dir) => dir.join("model.safetensors"),
                WeightsSource::File(_) => unreachable!(),
            };
            let matrix_elements = sum(&weights, |h| if matrix(h) { elements(h) } else { 0 });
            let stored_rest = sum(&weights, |h| if matrix(h) { 0 } else { h.data_bytes });
            assert!(matrix_elements > 0 && stored_rest > 0);
            let headers = safetensors_path_tensor_headers(&weights).unwrap();
            // Loader::linear casts the bias of each matrix projection to its compute dtype;
            // other vectors and the position table stay stored. Round each resulting allocation.
            let projection_biases: std::collections::BTreeSet<_> = headers
                .iter()
                .filter(|h| h.shape.len() == 2)
                .filter_map(|h| h.name.strip_suffix(".weight"))
                .map(|name| format!("{name}.bias"))
                .collect();
            let backbone_at = |width| {
                sum(&weights, |h| {
                    allocation_oracle(if matrix(h) || projection_biases.contains(&h.name) {
                        elements(h) * width
                    } else {
                        h.data_bytes
                    })
                })
            };
            assert_ne!(
                backbone_at(2),
                matrix_elements * 2 + stored_rest,
                "this fixture distinguishes raw artifact payload from retained allocations"
            );

            let bf16 = loaded(task, &spec);
            gen_core_testkit::memory_strategy_conformance(&bf16);
            gen_core_testkit::assert_memory_contract_facts_conform(&bf16);
            let facts = bf16.asset_facts;
            assert_eq!(facts.transformer_bytes, backbone_at(2));
            assert_eq!(facts.decoder_bytes, 0, "pixel space");
            assert_eq!(facts.overlay_bytes, 0);
            assert_eq!(
                facts.base_bytes,
                facts.conditioning_bytes + facts.transformer_bytes
            );

            let mut fp32_spec = spec.clone();
            fp32_spec.precision = Precision::Fp32;
            let fp32 = loaded(task, &fp32_spec);
            assert_eq!(fp32.asset_facts.transformer_bytes, backbone_at(4));
            // The conditioning never follows the backbone's precision: the text tower is bf16
            // whatever the backbone computes in, and the empty prompt is stored f32.
            assert_eq!(
                fp32.asset_facts.conditioning_bytes,
                facts.conditioning_bytes
            );
            assert_eq!(fp32.architecture_facts.activation_dtype_width, Some(4));
            assert_eq!(bf16.architecture_facts.activation_dtype_width, Some(2));

            match task {
                IrisTask::Generation => {
                    let tower = fixtures().join("tiny-snapshot/text_encoder/model.safetensors");
                    let language = sum(&tower, |h| {
                        if h.name.starts_with("model.language_model.") {
                            elements(h)
                        } else {
                            0
                        }
                    });
                    let everything = sum(&tower, elements);
                    assert!(language < everything, "the fixture carries a vision tower");
                    assert_eq!(facts.conditioning_bytes, language * 2);
                }
                _ => {
                    let prompt = weights.with_file_name("empty_prompt.safetensors");
                    assert_eq!(facts.conditioning_bytes, sum(&prompt, |h| h.data_bytes));
                }
            }

            // The architecture axes are the checkpoint's own config, not the weights-free grid.
            let config = IrisConfig::from_dir(weights.parent().unwrap()).unwrap();
            let axes = bf16.architecture_facts;
            assert_eq!(axes.attention_heads, Some(config.model.num_heads as u32));
            assert_eq!(axes.transformer_blocks, Some(config.model.depth as u32));
            assert_eq!(axes.patch_size, Some(config.model.patch_size as u32));
            assert_eq!(
                axes.head_dim,
                Some((config.model.hidden_size / config.model.num_heads) as u32)
            );
            assert_eq!(axes.latent_channels, None);
            assert_eq!(axes.vae_spatial_scale, None);
            assert_eq!(
                weights_free(task).architecture_facts.patch_size,
                Some(gen_core_iris::SIZE_MULTIPLE)
            );
            assert_eq!(weights_free(task).architecture_facts.attention_heads, None);

            // The loaded contract is the weights-free declaration plus facts, nothing else.
            let mut declaration = bf16.clone();
            declaration.asset_facts = MemoryAssetFacts::default();
            declaration.architecture_facts = weights_free(task).architecture_facts;
            assert_eq!(
                declaration,
                weights_free_memory_strategy_contract(provider_id(task), &spec).unwrap()
            );
        }
    }

    /// The miniature text tower with an MLP width every affine group divides (its released 48 does
    /// not, so the miniature has no quantized tier): `config.json` with `intermediate_size: 64` and
    /// a `model.safetensors` of the same keys with the MLP shapes widened, zero-filled. Pricing
    /// reads headers only. Returns the snapshot directory.
    fn write_aligned_tiny_text_encoder(root: &Path) -> PathBuf {
        let source = fixtures().join("tiny-snapshot/text_encoder");
        let dir = root.join("text_encoder");
        std::fs::create_dir_all(&dir).unwrap();
        for entry in std::fs::read_dir(&source).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_owned();
            if name != "model.safetensors" && name != "config.json" {
                std::fs::copy(&path, dir.join(name)).unwrap();
            }
        }
        let mut config: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(source.join("config.json")).unwrap())
                .unwrap();
        assert_eq!(config["text_config"]["intermediate_size"], 48);
        config["text_config"]["intermediate_size"] = 64.into();
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();

        let mut header = serde_json::Map::new();
        let mut offset = 0_usize;
        for tensor in safetensors_path_tensor_headers(source.join("model.safetensors")).unwrap() {
            let mut shape = tensor.shape.clone();
            if tensor.name.contains(".mlp.gate_proj.") || tensor.name.contains(".mlp.up_proj.") {
                shape[0] = 64;
            } else if tensor.name.contains(".mlp.down_proj.") {
                shape[1] = 64;
            }
            let bytes = shape.iter().product::<usize>() * 4;
            header.insert(
                tensor.name.clone(),
                serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [offset, offset + bytes]}),
            );
            offset += bytes;
        }
        let header = serde_json::Value::Object(header).to_string().into_bytes();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.resize(file.len() + offset, 0);
        std::fs::write(dir.join("model.safetensors"), file).unwrap();
        dir
    }

    /// sc-26266: a quantized generation load prices what its loaders hold at the tier — every
    /// backbone projection packed (the unaligned ones over a zero-padded input), the text tower's
    /// attention/MLP projections packed at its group size, everything else as on the dense tier —
    /// and an adapted load prices the same packed backbone (the tier is one layout whatever the
    /// adapters; the stack is an overlay). Expectations are recomputed here from the headers, not
    /// through the provider's helpers.
    ///
    /// *Mutations that red this:* pricing a quantized load at bf16; quantizing the token
    /// embedding; dropping the padding (with or without adapters); a scale/bias table at the
    /// wrong width.
    #[test]
    fn a_quantized_generation_load_prices_the_packed_projections() {
        let scratch = tempfile::tempdir().unwrap();
        let tower = write_aligned_tiny_text_encoder(scratch.path());
        let mut spec = tiny_spec(IrisTask::Generation);
        spec.components.insert(
            gen_core_iris::TEXT_ENCODER_COMPONENT.into(),
            WeightsSource::Dir(tower.clone()),
        );
        let packed = |out: u64, padded_in: u64, bits: u64, group: u64| {
            out * padded_in * bits / 8 + out * (padded_in / group) * 4
        };
        let backbone = fixtures().join("tiny-snapshot/iris/model.safetensors");
        let headers = safetensors_path_tensor_headers(&backbone).unwrap();
        let projection_biases: std::collections::BTreeSet<_> = headers
            .iter()
            .filter(|h| h.shape.len() == 2)
            .filter_map(|h| h.name.strip_suffix(".weight"))
            .map(|name| format!("{name}.bias"))
            .collect();
        let backbone_at = |bits: Option<u64>, pad: bool| {
            sum(&backbone, |h| match (h.shape.as_slice(), bits) {
                ([out, input], Some(bits))
                    if h.name.ends_with(".weight") && *input >= 64 && (input % 64 == 0 || pad) =>
                {
                    let out = *out as u64;
                    let padded = input.div_ceil(64) as u64 * 64;
                    let codes = allocation_oracle(out * padded * bits / 8);
                    let scales = allocation_oracle(out * (padded / 64) * 2);
                    let biases = allocation_oracle(out * (padded / 64) * 2);
                    codes + scales + biases
                }
                (shape, _)
                    if (shape.len() >= 2 && !h.name.ends_with("y_pos_embedding"))
                        || projection_biases.contains(&h.name) =>
                {
                    allocation_oracle(elements(h) * 2)
                }
                _ => allocation_oracle(h.data_bytes),
            })
        };
        let tower_at = |bits: Option<u64>| {
            sum(&tower.join("model.safetensors"), |h| {
                if !h.name.starts_with("model.language_model.") {
                    return 0;
                }
                match (h.shape.as_slice(), bits) {
                    ([out, input], Some(bits))
                        if h.name.ends_with(".weight")
                            && !h.name.ends_with("embed_tokens.weight") =>
                    {
                        // The miniature's hidden width (32) is not a multiple of 64.
                        packed(*out as u64, *input as u64, bits, 32)
                    }
                    _ => elements(h) * 2,
                }
            })
        };
        // The miniature carries an unaligned projection (the 170-wide SwiGLU down projections),
        // so padding is observable.
        assert!(backbone_at(Some(4), true) < backbone_at(Some(4), false));

        let bf16 = loaded(IrisTask::Generation, &spec);
        assert_eq!(bf16.asset_facts.transformer_bytes, backbone_at(None, true));
        assert_eq!(bf16.asset_facts.conditioning_bytes, tower_at(None));
        let mut previous = bf16.asset_facts;
        for (quant, bits) in [(Quant::Q8, 8), (Quant::Q4, 4)] {
            let contract = loaded(IrisTask::Generation, &spec.clone().with_quant(quant));
            gen_core_testkit::memory_strategy_conformance(&contract);
            gen_core_testkit::assert_memory_contract_facts_conform(&contract);
            let facts = contract.asset_facts;
            assert_eq!(
                facts.transformer_bytes,
                backbone_at(Some(bits), true),
                "{quant:?}"
            );
            assert_eq!(facts.conditioning_bytes, tower_at(Some(bits)), "{quant:?}");
            assert_eq!(
                facts.base_bytes,
                facts.transformer_bytes + facts.conditioning_bytes
            );
            assert!(
                facts.transformer_bytes < previous.transformer_bytes,
                "{quant:?}"
            );
            assert!(
                facts.conditioning_bytes < previous.conditioning_bytes,
                "{quant:?}"
            );
            previous = facts;
        }

        let mut adapted = spec.clone().with_quant(Quant::Q4);
        adapted.adapters = vec![AdapterSpec::new(
            fixtures().join("iris_lora.safetensors"),
            1.0,
            AdapterKind::Lora,
        )];
        assert_eq!(
            loaded(IrisTask::Generation, &adapted)
                .asset_facts
                .transformer_bytes,
            backbone_at(Some(4), true)
        );

        // The released miniature tower has no affine group, so it has no quantized tier.
        match memory_strategy_contract(
            MODEL_ID,
            &tiny_spec(IrisTask::Generation).with_quant(Quant::Q4),
        ) {
            Err(CoreError::Unsupported(message)) => {
                assert!(message.contains("group size"), "{message}")
            }
            other => panic!("expected a typed refusal, got {other:?}"),
        }
    }

    /// The loaded tier names the quantization (sc-26266), so a selection at another tier — or a
    /// dense load handed a quantized selection — is rejected by the shared handshake.
    ///
    /// *Mutation that reds this:* `loaded_tier` dropping `spec.quantize`.
    #[test]
    fn a_selection_must_name_the_tier_the_generator_loaded() {
        let route = || MemoryBehaviorRoute {
            mode: MemoryMode::TextToImage,
            reference_count: 0,
            use_pid: false,
            has_phases: true,
            overlay: None,
        };
        for quant in [None, Some(Quant::Q8), Some(Quant::Q4)] {
            let mut spec = sentinel();
            spec.quantize = quant;
            let contract = weights_free_memory_strategy_contract(MODEL_ID, &spec).unwrap();
            for selected in [None, Some(Quant::Q8), Some(Quant::Q4)] {
                let mut at = sentinel();
                at.quantize = selected;
                let context = gen_core::standard_memory_behavior_context(
                    &contract,
                    MemoryStrategy::Resident,
                    mlx_gen::request_scope::loaded_tier(&at),
                    route(),
                )
                .unwrap();
                let decision = safety_check(&spec, &contract, &context);
                if selected == quant {
                    assert_eq!(decision, MemorySafetyDecision::Accept, "{quant:?}");
                } else {
                    assert!(
                        matches!(decision, MemorySafetyDecision::Reject { .. }),
                        "{quant:?} load, {selected:?} selection"
                    );
                }
            }
        }
    }

    /// An adapter stack is an overlay, never base bytes: the factors at their file size, plus the
    /// full `[out, in]` delta of every LoKr module at the compute width.
    ///
    /// *Mutations that red this:* dropping the materialized-delta component; pricing the deltas at
    /// a fixed bf16 width; adding the overlay into `base_bytes`.
    #[test]
    fn an_adapter_stack_is_priced_as_typed_overlay_components() {
        let clean = loaded(IrisTask::Generation, &tiny_spec(IrisTask::Generation));
        assert!(matches!(
            clean.formula,
            MemoryFormulaKind::PhaseEnvelope { .. }
        ));
        let with = |file: &str, kind: AdapterKind, precision: Precision| {
            let mut spec = tiny_spec(IrisTask::Generation);
            spec.precision = precision;
            spec.adapters = vec![AdapterSpec::new(fixtures().join(file), 1.0, kind)];
            let contract = loaded(IrisTask::Generation, &spec);
            gen_core_testkit::memory_strategy_conformance(&contract);
            contract
        };
        let components = |contract: &MemoryProviderContract| match &contract.formula {
            MemoryFormulaKind::ComponentPhaseEnvelope {
                variables,
                resident_components,
                ..
            } => {
                assert!(variables.contains(&MemoryFormulaVariable::OverlayBytes));
                resident_components
                    .iter()
                    .map(|component| (component.id.clone(), component.resident_bytes))
                    .collect::<Vec<_>>()
            }
            other => panic!("an adapter load must declare typed components, got {other:?}"),
        };

        let lora_file = mlx_gen::safetensors_path_bytes(fixtures().join("iris_lora.safetensors"));
        assert!(lora_file > 0);
        let lora = with("iris_lora.safetensors", AdapterKind::Lora, Precision::Bf16);
        assert_eq!(
            components(&lora),
            [(ADAPTER_RESIDUALS_COMPONENT_ID.to_owned(), lora_file)]
        );
        assert_eq!(lora.asset_facts.overlay_bytes, lora_file);
        assert_eq!(lora.asset_facts.base_bytes, clean.asset_facts.base_bytes);

        // The fixture's four LoKr modules target the same projections as the LoRA fixture:
        // `[64, 64]`, `[64, 64]`, `[512, 64]` and `[64, 32]` — every one dense, so every one is
        // reconstructed in full.
        let delta_elements = 64 * 64 + 64 * 64 + 512 * 64 + 64 * 32;
        let lokr_file = mlx_gen::safetensors_path_bytes(fixtures().join("iris_lokr.safetensors"));
        for (precision, width) in [(Precision::Bf16, 2), (Precision::Fp32, 4)] {
            let lokr = with("iris_lokr.safetensors", AdapterKind::Lokr, precision);
            assert_eq!(
                components(&lokr),
                [
                    (ADAPTER_RESIDUALS_COMPONENT_ID.to_owned(), lokr_file),
                    (
                        ADAPTER_DELTAS_COMPONENT_ID.to_owned(),
                        delta_elements * width
                    ),
                ]
            );
            assert_eq!(
                lokr.asset_facts.overlay_bytes,
                lokr_file + delta_elements * width
            );
        }
    }

    #[test]
    fn downstream_attention_plan_validates_rung4_window_controls() {
        let cancel = gen_core::CancelFlag::new();
        for provider_id in [DEPTH_MODEL_ID, RESTORE_MODEL_ID] {
            let valid_stream = gen_core::GenerationMemory {
                stream_transformer_blocks: true,
                transformer_window_size: Some(1),
                transformer_window_component: Some(gen_core::TransformerComponent::Dit),
                ..Default::default()
            };
            // Refused on an eager (non-streamed) backbone.
            let err = downstream_attention_plan(provider_id, Some(valid_stream), false, &cancel)
                .expect_err("eager load must refuse stream_transformer_blocks");
            assert!(
                err.to_string().contains("DeferredMaterialization"),
                "{provider_id}: {err}"
            );

            // Accepted on a deferred (streamed) backbone, both with and without chunk_attention.
            assert!(
                downstream_attention_plan(provider_id, Some(valid_stream), true, &cancel).is_ok()
            );
            let mut valid_with_attn = valid_stream;
            valid_with_attn.chunk_attention = true;
            assert!(
                downstream_attention_plan(provider_id, Some(valid_with_attn), true, &cancel)
                    .is_ok()
            );

            // Invalid window size refused.
            let bad_size = gen_core::GenerationMemory {
                stream_transformer_blocks: true,
                transformer_window_size: Some(2),
                ..Default::default()
            };
            assert!(downstream_attention_plan(provider_id, Some(bad_size), true, &cancel).is_err());

            // Unsupported component refused on encoder-free routes.
            for bad_comp in [
                gen_core::TransformerComponent::TextEncoder,
                gen_core::TransformerComponent::Both,
            ] {
                let mem = gen_core::GenerationMemory {
                    stream_transformer_blocks: true,
                    transformer_window_component: Some(bad_comp),
                    ..Default::default()
                };
                assert!(
                    downstream_attention_plan(provider_id, Some(mem), true, &cancel).is_err(),
                    "{provider_id}: {bad_comp:?} must be rejected"
                );
            }

            // Stray window params with stream_transformer_blocks=false refused.
            let stray_size = gen_core::GenerationMemory {
                transformer_window_size: Some(1),
                ..Default::default()
            };
            assert!(
                downstream_attention_plan(provider_id, Some(stray_size), true, &cancel).is_err()
            );
            let stray_comp = gen_core::GenerationMemory {
                transformer_window_component: Some(gen_core::TransformerComponent::Dit),
                ..Default::default()
            };
            assert!(
                downstream_attention_plan(provider_id, Some(stray_comp), true, &cancel).is_err()
            );
        }
    }
}
