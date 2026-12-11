//! Ideogram 4 / Ideogram 4 Turbo MLX memory-strategy contract (sc-22732, epic sc-22723 E1/E4).
//!
//! Before this module the crate published **no** [`MemoryProviderContract`] at all: the generator
//! inherited `Generator::memory_strategy_contract`'s default `-> None`, so all six
//! `<route>:<tier>:mlx` cells the worker can load were unmeasurable — the SceneWorks memory-anchor
//! capture arm reads `contract.calibration` off the LOADED generator and refuses a contract without
//! one.
//!
//! # What this engine can actually execute
//!
//! Every rung below is decided from Ideogram's own code, never inherited from a sibling crate:
//!
//! * **[`MemoryStrategy::Resident`]** — the warm whole-model residency
//!   (`crate::model::build_residency` under [`OffloadPolicy::Resident`]). Always executable.
//! * **[`MemoryStrategy::StagedResidency`]** — executable exactly under
//!   [`OffloadPolicy::Sequential`]. See [`stages_residency`] for the code path and why the load-time
//!   policy, not the request, is the discriminator.
//! * **[`MemoryStrategy::BoundedDecode`]** — `Implemented`: spatial VAE decode tiling via
//!   `Flux2Vae::decode_tiled_nhwc` (`GlobalGroupNorm`) on the shared `KL2D_FLUX2_TILING_LAW`
//!   domain (`512`, `640`, `768`, overlap `64`).
//! * **[`MemoryStrategy::BoundedAttention`]** — `Implemented`: constrained query-row chunked
//!   attention via single-owner `mlx_gen::attention::AttentionOp` at `ATTENTION_CHUNK_SIZE`.
//! * **[`MemoryStrategy::BoundedTransformerResidency`]** — `Implemented` on
//!   `Sequential + DeferredMaterialization`: single-owner `mlx_gen::block_stack::MlxBlockStack`
//!   streaming over `IdeogramBlockStream` (`layers.*`, window sizes `1` and `4`).
//!
//! # Production calibration identity
//!
//! [`production_calibration_fingerprint`] is the pure TABLE, keyed on (route, proven artifact tier);
//! `production_calibration_identity` is the BINDING, which proves the tier against the safetensors
//! headers on disk before any string is published. Six distinct cells: two routes x three tiers,
//! because the three tiers of one route are three different resident sets and one anchor cannot
//! price all three. Nothing is preserved here — this crate has never published a calibration
//! identity, so there is no measured cell to retire.
//!
//! Offload policy and load shape are deliberately NOT inputs to the string:
//! [`MemoryCalibrationIdentity::load_shape`] carries the materialization axis separately.
//!
//! The weights-free registry-conformance surface keeps its own [`STATIC_BEHAVIOR_FINGERPRINT`]
//! namespace, which can never equal a production string.

use mlx_gen::gen_core::{
    standard_safety_check, ComponentLifetimes, Error as CoreError, MemoryCalibrationIdentity,
    MemoryFingerprintTable, MemoryFixturePhases, MemoryFixtureRoute, MemoryFormulaVariable,
    MemoryNumericTier, MemoryPrerequisiteScope, MemoryProfileFixtures, MemoryProfileGates,
    MemoryProviderContract, MemoryRunContext, MemoryRunHandle, MemorySafetyDecision,
    MemoryStrategy, ProviderMemoryProfile, Result as CoreResult, RouteAttentionMemorySpec,
    RouteBlockStackMemorySpec, RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec,
    RouteControlOverlayRule, RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec,
    RouteMemoryBackendSpec, RouteMemoryContractSpec, RouteMemoryDerivationMode,
    RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemoryRuntimeFacts,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RoutePhaseFactsSpec, RoutePrerequisiteEdge,
    RoutePrerequisiteEmission, RouteStagedResidencyMode, RouteStaticArchitectureFacts,
    RouteSynchronizedPhaseRelease, RouteWindowOverlayPolicy, RouteWindowSequentialOffload,
    StagedWeightSchedule, TransformerComponent,
};
use mlx_gen::{
    GenerationRequest, LoadShape, LoadSpec, OffloadPolicy, Precision, Quant, TilingConfig,
    WeightsSource,
};

use crate::config::Ideogram4DitConfig;

mod dev_assets;

/// Enumerate the validated Dev source files the caller can seal before deriving admission facts.
pub fn memory_admission_files(spec: &LoadSpec) -> CoreResult<Vec<std::path::PathBuf>> {
    let snapshot = crate::loader::DevSnapshot::from_spec(spec)?;
    Ok(snapshot.admission_files()?)
}

/// Cross-backend bounded-decode tile edge (matches `candle-gen-ideogram`).
pub const DECODE_TILE_EDGE: u32 = 512;
/// Cross-backend bounded-decode overlap (matches `candle-gen-ideogram`).
pub const DECODE_OVERLAP: u32 = 64;
/// Cross-backend bounded-attention score budget (matches `candle-gen-ideogram` and MLX constrained budget).
pub const ATTENTION_CHUNK_SIZE: u32 = 64 * 1024 * 1024;
const _: () =
    assert!(ATTENTION_CHUNK_SIZE == mlx_gen::attention::CONSTRAINED_ATTN_SCORES_BUDGET as u32);
/// Cross-backend transformer streaming window size (matches `candle-gen-ideogram`).
pub const TRANSFORMER_WINDOW_SIZE: u32 = 4;

const IDEOGRAM_DECODE_EDGES: &[u32] = &[768, 640, DECODE_TILE_EDGE];
const IDEOGRAM_DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
const IDEOGRAM_ATTENTION_CHUNKS: &[u32] = &[ATTENTION_CHUNK_SIZE];
const IDEOGRAM_WINDOW_SIZES: &[u32] = &[1, TRANSFORMER_WINDOW_SIZE];
const IDEOGRAM_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];
const IDEOGRAM_ADDITIONAL_PREREQUISITES: &[RoutePrerequisiteEdge] = &[RoutePrerequisiteEdge {
    strategy: MemoryStrategy::BoundedTransformerResidency,
    prerequisite: MemoryStrategy::StagedResidency,
    scope: MemoryPrerequisiteScope::EngagedInSameRequest,
    emission: RoutePrerequisiteEmission::Always,
}];

fn ideogram_decode_routes(provider_id: &str) -> CoreResult<mlx_gen_pid::DecodeRoutes> {
    mlx_gen_pid::DecodeRoutes::new_core(
        provider_id,
        IDEOGRAM_DECODE_EDGES.iter().copied(),
        DECODE_OVERLAP,
    )
}

fn apply_ideogram_pid_routes(
    contract: &mut MemoryProviderContract,
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<()> {
    if spec.pid.is_none() {
        return Ok(());
    }
    let routes = ideogram_decode_routes(provider_id)?;
    contract.pid_decode_routes = Some(mlx_gen::gen_core::MemoryPidDecodeRoutes {
        native: mlx_gen::gen_core::MemoryDecodeRouteDomain {
            tile_edges: routes.native_edges().to_vec(),
            tile_overlap: DECODE_OVERLAP,
        },
        pid: mlx_gen::gen_core::MemoryDecodeRouteDomain {
            tile_edges: mlx_gen_pid::DecodeRoutes::pid_edges(),
            tile_overlap: mlx_gen_pid::DecodeRoutes::pid_overlap(),
        },
    });
    if let Some(bounded_decode) = contract
        .strategies
        .iter_mut()
        .find(|capability| capability.strategy == MemoryStrategy::BoundedDecode)
    {
        bounded_decode.parameters.decode_tile_edges = routes.published_edges();
        bounded_decode.parameters.decode_overlaps = routes.published_overlaps();
    }
    Ok(())
}

/// Source-owned identity of the **weights-free registry-conformance** surface.
///
/// It exists so the declaration walk — which never opens a weight file and therefore never proves an
/// artifact tier — can build a run context (`standard_memory_behavior_context` requires *some*
/// identity) without any measured claim attaching to it. It is expanded per surface exactly the way
/// `mlx_gen_lens::memory_strategy::static_behavior_identity` expands its own, and it can never equal
/// a [`production_calibration_fingerprint`] string.
pub const STATIC_BEHAVIOR_FINGERPRINT: &str = "ideogram4-mlx-registry-behavior-v1";

/// Fail closed on an id this crate does not register: the rungs below are claims about the Ideogram
/// engine specifically, and nothing else is entitled to them.
fn validate_provider(provider_id: &str) -> CoreResult<()> {
    if matches!(
        provider_id,
        crate::MODEL_ID | crate::MODEL_ID_TURBO | crate::dev::MODEL_ID
    ) {
        Ok(())
    } else {
        Err(CoreError::Unsupported(format!(
            "unknown Ideogram provider {provider_id}"
        )))
    }
}

/// The kebab route token for a registered provider id, or `None` for an id this crate does not own.
fn route_label(provider_id: &str) -> Option<&'static str> {
    MEMORY_PROFILE.fingerprint?.route(provider_id)
}

/// The Ideogram MLX memory profile (sc-27307): the requested tier with no provider gate, one
/// text-to-image fixture per implemented optimized rung (staged when it engages rung 1 — rung 1 IS
/// the phase schedule here), and the production fingerprint spelling.
const MEMORY_PROFILE: ProviderMemoryProfile = ProviderMemoryProfile {
    gates: MemoryProfileGates::within(ideogram_route_gate),
    fixtures: MemoryProfileFixtures::routes(&[
        MemoryFixtureRoute::TEXT_TO_IMAGE.with_phases(MemoryFixturePhases::WhenStaged)
    ])
    .implemented_only(),
    fingerprint: Some(MemoryFingerprintTable {
        template: "{route}-{tier}-mlx-shared-ladder-v1",
        routes: &[
            (crate::MODEL_ID, "ideogram-4"),
            (crate::MODEL_ID_TURBO, "ideogram-4-turbo"),
            (crate::dev::MODEL_ID, "ideogram-4-6-dev"),
        ],
        pins: &[],
    }),
    ..ProviderMemoryProfile::STANDARD
};

/// The label a PROVEN artifact tier carries inside a production calibration string.
///
/// The input is the tier of the snapshot on disk — never [`LoadSpec::quantize`] — so a tier this
/// family does not ship is unnameable rather than silently collapsed onto a neighbour.
fn calibration_tier_label(artifact_tier: Option<Quant>) -> Option<&'static str> {
    match artifact_tier {
        None => Some("bf16"),
        Some(Quant::Q4) => Some("q4"),
        Some(Quant::Q8) => Some("q8"),
        Some(_) => None,
    }
}

/// Whether this load STAGES the render phases, i.e. whether rung 1 is executable.
///
/// `crate::model::build_residency` dispatches `spec.offload_policy` through
/// `Residency::from_policy`, whose `Sequential`
/// arm builds a `sequential` owner with `default_stage_residency = true` and whose `Resident` arm
/// warms the pair and leaves that flag `false`. `crate::model::Ideogram4::generate_impl` then
/// drives `Residency::run`, which forwards `self.default_stage_residency` as the staging authority
/// and encodes → materializes the embeds → **drops the text encoder** → loads the two DiTs + VAE,
/// bounding peak to `max(TE, DiTs+VAE)`.
///
/// So the load-time policy, not the request, is the discriminator: Ideogram has no
/// `Residency::stage_driver` call site and `generate_impl` never reads `req.memory`. Declaring rung 1 on
/// a `Resident` load would advertise a per-request lever this engine cannot pull; declaring it on a
/// `Sequential` load states exactly what that load already does.
pub fn stages_residency(spec: &LoadSpec) -> bool {
    matches!(spec.offload_policy, OffloadPolicy::Sequential)
}

/// Whether this load is a **clean base** load: the route's own components and nothing else.
///
/// `crate::model::load_heavy_owned` applies `spec.adapters` onto the conditional DiT and
/// `crate::model::load_pid` loads `spec.pid`, and both add resident bytes for the whole render, so
/// an overlay is a different resident set than any clean-base anchor priced.
///
/// The bundled TurboTime LoRA is deliberately NOT covered by this test. It is installed from
/// `root.join(TURBO_LORA_FILE)` inside `load_heavy_owned` — it never travels through
/// `spec.adapters` — so it is part of the turbo route's own identity rather than a user overlay, and
/// the turbo cells stay publishable.
pub(crate) fn clean_base(spec: &LoadSpec) -> bool {
    spec.adapters.is_empty() && spec.components.is_empty() && dev_overlays_supported(spec)
}

/// DevSnapshot independently authenticates tier-specific named components.
pub(crate) fn dev_overlays_supported(spec: &LoadSpec) -> bool {
    spec.pid.is_none()
        && spec.control.is_none()
        && spec.extra_controls.is_empty()
        && spec.ip_adapter.is_none()
        && spec.identity.is_none()
        && spec.text_encoder.is_none()
}

/// The component subdirectories whose packed width proves the tier.
///
/// `crate::convert::prequantize_turnkey` packs exactly these three and passes the VAE, tokenizer
/// and scheduler through dense, so they are the whole of the tier evidence a snapshot carries.
/// `unconditional_transformer/` is absent on a turbo snapshot and is skipped there.
const TIER_COMPONENTS: [&str; 3] = ["transformer", "unconditional_transformer", "text_encoder"];

/// The tier the snapshot on disk actually **is**, read from the seam the Ideogram loaders themselves
/// packed-detect on.
///
/// **There is no quantization marker to read.** `crate::quant` states that `lin`/`embedding`
/// auto-detect packing by the presence of `{base}.scales`, with "no `quantization` manifest to
/// read", and `crate::convert::prequantize_turnkey` only *copies* the dense source's
/// `config.json` through verbatim (`convert.rs`, the `for comp in [...]` loop) — it never calls
/// `mlx_gen::quant::write_quantized_config`. A probe on `config.json` would therefore read every
/// shipped packed tier as dense. The width is instead inferred from the u32 codes / `.scales` shape
/// ratio at `crate::quant::GROUP_SIZE`, exactly as [`mlx_gen::quant::packed_bits`] infers it at
/// load, which is the same rule `mlx-gen-sana` applies for the same reason.
///
/// The outer `Option` is "is there an artifact to name at all": `None` for a non-directory source,
/// which this engine refuses to load anyway (`crate::model::load` → `snapshot_dir`). The inner
/// `Option<Quant>` is the tier itself, `None` meaning dense/bf16.
///
/// `Err` fails closed on anything that is not a readable shipped tier: an unreadable or empty
/// component, a packed base with no `.weight` codes, a codes/scales ratio that is not an exact
/// shipped width, or two components that disagree.
fn resolved_artifact_tier(spec: &LoadSpec) -> mlx_gen::Result<Option<Option<Quant>>> {
    let WeightsSource::Dir(root) = &spec.weights else {
        return Ok(None);
    };
    let mut resolved: Option<(&str, Option<Quant>)> = None;
    for component in TIER_COMPONENTS {
        let dir = root.join(component);
        // A turbo snapshot ships no unconditional DiT; an absent optional component is not evidence.
        if component == "unconditional_transformer" && !dir.exists() {
            continue;
        }
        let width = component_packed_width(&dir, component)?;
        match resolved {
            None => resolved = Some((component, width)),
            Some((_, seen)) if seen == width => {}
            Some((earlier, seen)) => {
                return Err(mlx_gen::Error::Unsupported(format!(
                    "ideogram artifact tier: `{component}` is {width:?} but `{earlier}` is {seen:?}"
                )))
            }
        }
    }
    let (_, width) = resolved.ok_or_else(|| {
        mlx_gen::Error::Unsupported(format!(
            "ideogram artifact tier: {} carries no readable component to read a tier from",
            root.display()
        ))
    })?;
    Ok(Some(width))
}

/// The packed width of one component directory, or `None` when it is dense.
fn component_packed_width(
    dir: &std::path::Path,
    component: &str,
) -> mlx_gen::Result<Option<Quant>> {
    let fail = |detail: String| {
        mlx_gen::Error::Unsupported(format!(
            "ideogram artifact tier: {} — {detail}",
            dir.display()
        ))
    };
    let headers = mlx_gen::gen_core::weightsmeta::safetensors_path_tensor_headers(dir)
        .map_err(|error| fail(format!("no readable `{component}` weights ({error})")))?;
    if headers.is_empty() {
        return Err(fail(format!(
            "`{component}` has no weights to read a tier from"
        )));
    }
    let shapes: std::collections::HashMap<&str, &[usize]> = headers
        .iter()
        .map(|tensor| (tensor.name.as_str(), tensor.shape.as_slice()))
        .collect();
    let mut width = None;
    for tensor in &headers {
        let Some(base) = tensor.name.strip_suffix(".scales") else {
            continue;
        };
        let codes = shapes
            .get(format!("{base}.weight").as_str())
            .ok_or_else(|| fail(format!("`{base}.scales` has no `{base}.weight` codes")))?;
        let bits = packed_width_from_shapes(codes, &tensor.shape)
            .ok_or_else(|| fail(format!("`{base}` is not an exact 4- or 8-bit pack")))?;
        match width {
            None => width = Some(bits),
            Some(seen) if seen == bits => {}
            Some(seen) => {
                return Err(fail(format!(
                    "packed bases disagree on their width: `{base}` is {bits:?}, an earlier base \
                     is {seen:?}"
                )))
            }
        }
    }
    Ok(width)
}

/// [`mlx_gen::quant::packed_bits`] on header shapes alone: `scales` is `[out, in / GROUP_SIZE]` and
/// the u32 codes are `[out, in * bits / 32]`, so `bits = code_cols * 32 / (scale_cols * GROUP_SIZE)`
/// when that division is exact and lands on a shipped width.
fn packed_width_from_shapes(codes: &[usize], scales: &[usize]) -> Option<Quant> {
    let (&[out, code_cols], &[scale_rows, scale_cols]) = (codes, scales) else {
        return None;
    };
    if out != scale_rows {
        return None;
    }
    let group = usize::try_from(crate::quant::GROUP_SIZE).ok()?;
    let in_dim = scale_cols.checked_mul(group)?;
    let packed_width = code_cols.checked_mul(32)?;
    if in_dim == 0 || packed_width % in_dim != 0 {
        return None;
    }
    match packed_width / in_dim {
        4 => Some(Quant::Q4),
        8 => Some(Quant::Q8),
        _ => None,
    }
}

/// Production calibration identity TABLE of the two Ideogram routes, keyed on (route, **proven
/// artifact tier**) — sc-22732, epic sc-22723 E1/E4.
///
/// This is the table, not the binding: only `production_calibration_identity`, which proves the tier
/// against the snapshot on disk first, may turn one of these strings into a contract identity.
///
/// Six distinct cells. Nothing is preserved: this crate has never published a calibration identity,
/// so no measured cell is being retired here.
///
/// Offload policy and load shape are deliberately NOT inputs:
/// [`MemoryCalibrationIdentity::load_shape`] carries the materialization axis separately, and both
/// policies of one (route, tier) open the same resident set.
pub fn production_calibration_fingerprint(
    provider_id: &str,
    artifact_tier: Option<Quant>,
) -> Option<String> {
    if provider_id == crate::dev::MODEL_ID && artifact_tier.is_some() {
        let tier = match artifact_tier? {
            Quant::Q4 => "q4",
            Quant::Q8 => "q8",
            _ => return None,
        };
        return Some(format!(
            "ideogram4-mlx-registry-behavior-v1-dev-bf16-{tier}-affine-g64"
        ));
    }
    MEMORY_PROFILE
        .fingerprint?
        .fingerprint(provider_id, calibration_tier_label(artifact_tier)?)
}

/// The identity a loaded Ideogram generator publishes, bound to the artifact it opens.
///
/// Five fail-closed gates, in order, with **no short-circuit ahead of the tier proof**:
///
/// 1. the id must be one this crate registers;
/// 2. the load must be a [`clean_base`] one — a user adapter stack or a PiD overlay is a resident
///    set no clean-base anchor measured. The bundled TurboTime LoRA is exempt by construction: it
///    never reaches `spec.adapters`;
/// 3. execution precision must be [`Precision::Bf16`], which is the only precision
///    `crate::model::load` / `crate::model::load_turbo` accept at all;
/// 4. the artifact tier must be readable — through `.ok().flatten()?`, so an unreadable or
///    self-inconsistent snapshot WITHHOLDS the identity instead of failing the LOAD
///    (`crate::model::load` propagates [`memory_strategy_contract`]'s error into the load); and
/// 5. `spec.quantize` must be the tier the artifact already **is**. This engine quantizes DENSE AT
///    LOAD in place — `build_residency`'s text closure calls `text.quantize(q.bits())` and
///    `load_heavy_owned` calls `heavy.quantize(q.bits())` after the dense load — so a dense snapshot
///    opened with `quantize = Some(Q4)` is a genuine runtime requantization whose peak no anchor
///    measured. `warn_if_sequential_requantize` records the sharper form of the same fact: under
///    `Sequential` + `quantize` the model is re-quantized on EVERY generate. The request knob can
///    therefore never stand in for the artifact.
fn production_calibration_identity(
    provider_id: &str,
    spec: &LoadSpec,
) -> Option<MemoryCalibrationIdentity> {
    if route_label(provider_id).is_none() || !clean_base(spec) || spec.precision != Precision::Bf16
    {
        return None;
    }
    let artifact_tier = resolved_artifact_tier(spec).ok().flatten()?;
    if artifact_tier != spec.quantize {
        return None;
    }
    production_calibration_fingerprint(provider_id, artifact_tier)
        .map(|fingerprint| MemoryCalibrationIdentity::new(fingerprint, spec.load_shape))
}

/// Architecture axes of the one DiT both Ideogram routes run (epic SC-22657, E2).
///
/// Mirrored from [`Ideogram4DitConfig::v4`] and the `crate::pipeline` stride constants, which are
/// the configuration the loaders actually build from — the Rust modules never parse a snapshot
/// `config.json`.
///
/// `latent_channels` is divided out of `in_channels` because the DiT config states the 2x2-packed
/// view: `in_channels = latent_channels * PATCH^2` (128 = 32 * 4) for the 32-channel FLUX.2
/// autoencoder Ideogram decodes through.
///
/// `vae_temporal_scale` stays `None`: that autoencoder is an image autoencoder with no temporal
/// axis, and a structurally absent axis is declared absent, never zero.
///
/// The activation width is the half width unconditionally, because
/// `crate::model::load`/`crate::model::load_turbo` reject every precision but
/// [`Precision::Bf16`], so no f32 route is served.
fn architecture_facts() -> mlx_gen::gen_core::MemoryArchitectureFacts {
    let dit = Ideogram4DitConfig::v4();
    let patch = crate::pipeline::PATCH as i32;
    mlx_gen::gen_core::MemoryArchitectureFacts {
        attention_heads: mlx_gen::architecture_facts::axis(dit.num_heads),
        head_dim: mlx_gen::architecture_facts::axis(dit.head_dim),
        transformer_blocks: mlx_gen::architecture_facts::axis(dit.num_layers),
        patch_size: mlx_gen::architecture_facts::axis(patch),
        latent_channels: mlx_gen::architecture_facts::axis(dit.in_channels / (patch * patch)),
        vae_spatial_scale: mlx_gen::architecture_facts::axis(crate::pipeline::AE_SCALE),
        vae_temporal_scale: None,
        activation_dtype_width: Some(mlx_gen::architecture_facts::HALF_ACTIVATION_WIDTH),
        attention_score_budget_elements: None,
    }
}

const IDEOGRAM_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
];

const IDEOGRAM_CALIBRATION_PINS: &[(&str, &str)] = &[
    (
        "bf16",
        "ideogram4-mlx-registry-behavior-v1-{route}-bf16-dense-{policy}",
    ),
    (
        "fp32",
        "ideogram4-mlx-registry-behavior-v1-{route}-fp32-dense-{policy}",
    ),
];

/// Declarative [`RouteMemoryContractSpec`] for `ideogram_4` and `ideogram_4_turbo`.
pub(crate) fn memory_contract_spec(route_label: &'static str) -> RouteMemoryContractSpec {
    let arch = architecture_facts();
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardMlx,
        backend: RouteMemoryBackendSpec::MlxMetal {
            bounded_wired_residency: true,
            lazy_or_mmap_materialization: true,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
        staged_residency: RouteStagedResidencyMode::FromResidencySurface,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::WhenStagedImplemented,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: IDEOGRAM_DECODE_EDGES,
            overlaps: IDEOGRAM_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: IDEOGRAM_ATTENTION_CHUNKS,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: IDEOGRAM_WINDOW_SIZES,
            components: IDEOGRAM_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::StagedSequential,
            require_streamable_weight_plan: true,
            overlay_policy: RouteWindowOverlayPolicy::AllowAny,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: IDEOGRAM_ADDITIONAL_PREREQUISITES,
        default_engagement_exclusions: &[],
        resident_request_memory: mlx_gen::gen_core::ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: IDEOGRAM_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: true,
            include_decode_tile_when_implemented: true,
            include_overlay_when_resident_overlay_present: false,
            formula_phases_override: None,
            static_resident_components: &[],
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Template {
                template: "ideogram4-mlx-registry-behavior-v1-{route}-bf16-{tier}-{policy}",
                route_label,
                pins: IDEOGRAM_CALIBRATION_PINS,
            },
            production_default: RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::Static(RouteStaticArchitectureFacts {
            attention_heads: arch.attention_heads,
            head_dim: arch.head_dim,
            transformer_blocks: arch.transformer_blocks,
            patch_size: arch.patch_size,
            latent_channels: arch.latent_channels,
            vae_spatial_scale: arch.vae_spatial_scale,
            vae_temporal_scale: arch.vae_temporal_scale,
            activation_dtype_width: arch.activation_dtype_width,
        }),
        phase_facts: Some(RoutePhaseFactsSpec {
            staged_weights: StagedWeightSchedule::TwoStage,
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
        pinned_load_shape: None,
        lifecycle_phases_override: None,
    }
}

fn route_for_provider(provider_id: &str) -> CoreResult<mlx_gen::gen_core::RouteRecord> {
    match provider_id {
        crate::MODEL_ID => Ok(crate::model::route_quality()),
        crate::MODEL_ID_TURBO => Ok(crate::model::route_turbo()),
        crate::dev::MODEL_ID => Ok(crate::dev::route()),
        _ => Err(CoreError::Unsupported(format!(
            "unknown Ideogram provider {provider_id}"
        ))),
    }
}

pub(crate) fn runtime_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<RouteMemoryRuntimeFacts> {
    validate_provider(provider_id)?;
    if provider_id == crate::dev::MODEL_ID {
        let snapshot = crate::loader::DevSnapshot::from_spec(spec)?;
        return dev_runtime_facts(spec, &snapshot);
    }
    Ok(runtime_facts_for_components(
        crate::model::component_footprint(spec)?,
        production_calibration_identity(provider_id, spec),
    ))
}

pub(crate) fn dev_runtime_facts(
    spec: &LoadSpec,
    snapshot: &crate::loader::DevSnapshot,
) -> CoreResult<RouteMemoryRuntimeFacts> {
    let mut facts = dev_assets::runtime_facts(spec, snapshot)?;
    facts.calibration_override = Some(dev_calibration_identity(spec));
    dev_overlay_facts(spec, facts)
}

/// DevSnapshot has already authenticated the optional affine package components.
fn dev_calibration_identity(spec: &LoadSpec) -> Option<MemoryCalibrationIdentity> {
    if !spec.adapters.is_empty() || !dev_overlays_supported(spec) {
        return None;
    }
    production_calibration_fingerprint(crate::dev::MODEL_ID, spec.quantize)
        .map(|fingerprint| MemoryCalibrationIdentity::new(fingerprint, spec.load_shape))
}

fn dev_overlay_facts(
    spec: &LoadSpec,
    mut facts: RouteMemoryRuntimeFacts,
) -> CoreResult<RouteMemoryRuntimeFacts> {
    use mlx_gen::gen_core::{
        adapter_stack_upcast_resident_bytes, AdapterResidencyMode, MemoryComponentKind,
        MemoryComponentResidency, MemoryResidentComponent, UpcastLoraCopy,
    };
    // Block streaming stages the base weights, while every installed FP32 factor stays resident.
    let bytes = adapter_stack_upcast_resident_bytes(
        &spec.adapters,
        AdapterResidencyMode::Additive,
        4,
        UpcastLoraCopy::PerForward,
    )
    .ok_or_else(|| CoreError::Unsupported("cannot size the requested Dev LoRA stack".into()))?;
    if bytes > 0 {
        facts.asset_facts.overlay_bytes = bytes;
        facts.include_overlay_variable = Some(true);
        facts.resident_components.push(MemoryResidentComponent {
            id: "ideogram_4_6_dev_lora".into(),
            kind: MemoryComponentKind::AdapterStack,
            resident_bytes: bytes,
            bounded_by: None,
            residency: MemoryComponentResidency::WholeRender,
        });
    }
    Ok(facts)
}

fn runtime_facts_for_components(
    footprint: mlx_gen::PerComponentBytes,
    calibration: Option<MemoryCalibrationIdentity>,
) -> RouteMemoryRuntimeFacts {
    RouteMemoryRuntimeFacts {
        asset_facts: mlx_gen::gen_core::MemoryAssetFacts {
            base_bytes: footprint
                .text_encoder
                .saturating_add(footprint.dit)
                .saturating_add(footprint.vae),
            conditioning_bytes: footprint.text_encoder,
            transformer_bytes: footprint.dit,
            decoder_bytes: footprint.vae,
            overlay_bytes: 0,
        },
        calibration_override: Some(calibration),
        ..Default::default()
    }
}

/// The production contract a LOADED Ideogram generator publishes.
pub fn memory_strategy_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<MemoryProviderContract> {
    let mut contract = route_for_provider(provider_id)?
        .derive_memory_contract(spec, RouteMemoryDerivationMode::Production)?;
    apply_ideogram_pid_routes(&mut contract, provider_id, spec)?;
    Ok(contract)
}

/// Declaration-equivalent contract for weights-free registry conformance: identical structure,
/// parameter domains and prerequisites, with no asset facts and no filesystem traversal.
///
/// It cannot prove an artifact tier, so it publishes the source-owned
/// [`STATIC_BEHAVIOR_FINGERPRINT`] surface identity rather than a production string.
pub fn weights_free_memory_strategy_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<MemoryProviderContract> {
    route_for_provider(provider_id)?.weights_free_memory_contract(spec)
}

fn ideogram_route_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _tier: MemoryNumericTier,
) -> CoreResult<()> {
    validate_provider(&contract.provider_id)?;
    if contract.engages(context.selection.strategy, MemoryStrategy::BoundedDecode) {
        ideogram_decode_routes(&contract.provider_id)?
            .validate(
                context.use_pid,
                context.selection.parameters.decode_tile_edge,
                context.selection.parameters.decode_overlap,
            )
            .map_err(CoreError::Unsupported)?;
    }
    Ok(())
}

pub(crate) fn safety_check(
    contract: &MemoryProviderContract,
    precision: Precision,
    quant: Option<Quant>,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    standard_safety_check(
        &MEMORY_PROFILE,
        contract,
        context,
        MemoryNumericTier {
            precision,
            quant,
            component_precision_floors: &[],
        },
    )
}

pub(crate) fn registered_safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    mlx_gen::gen_core::standard_registered_safety_check(&MEMORY_PROFILE, spec, contract, context)
}

pub(crate) fn registered_valid_fixture(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> CoreResult<Vec<mlx_gen::gen_core::MemoryBehaviorFixture>> {
    mlx_gen::gen_core::standard_registered_valid_fixture(&MEMORY_PROFILE, spec, contract, strategy)
}

/// The refusal a bounded-decode selection earns on this provider.
pub(crate) fn component_lifetimes(provider_id: &str) -> CoreResult<ComponentLifetimes> {
    Ok(ComponentLifetimes::from_residency_surface(
        &route_for_provider(provider_id)?.structure.residency,
    ))
}

fn prepare_execution_with_cleanup(
    provider_id: &'static str,
    safety: MemorySafetyDecision,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    cleanup: mlx_gen::request_scope::MlxScopeCleanup,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    let lifetimes = component_lifetimes(provider_id)?;
    let blocks = Ideogram4DitConfig::v4().num_layers.max(0) as usize;
    mlx_gen::request_scope::prepare_mlx_execution_with_cleanup(
        safety,
        cleanup,
        provider_id,
        contract,
        context,
        move |plan| {
            plan.with_component_lifetimes(Some(lifetimes))
                .with_transformer_blocks(blocks)
        },
    )
}

pub(crate) fn registered_prepare_execution(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    prepare_execution_with_cleanup(
        provider_id,
        registered_safety_check(spec, contract, context),
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::None,
    )
}

pub(crate) fn prepare_execution(
    provider_id: &'static str,
    contract: &MemoryProviderContract,
    precision: Precision,
    quant: Option<Quant>,
    context: &MemoryRunContext,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    prepare_execution_with_cleanup(
        provider_id,
        safety_check(contract, precision, quant, context),
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::Device,
    )
}

/// Whether a load spec is eligible for transformer block streaming (rung 4): requires
/// `Sequential` residency and `DeferredMaterialization` load shape.
pub(crate) fn ideogram_streamable(spec: &LoadSpec) -> bool {
    stages_residency(spec) && spec.load_shape == LoadShape::DeferredMaterialization
}

/// Rung 3: constrained query-row attention plan for bounded attention requests.
pub(crate) use mlx_gen::request_scope::constrained_attention_plan as attention_plan;

/// Rung 4: resolve the requested transformer streaming window cadence, validating against
/// `IDEOGRAM_WINDOW_SIZES` and failing closed when the load spec is not streamable.
pub(crate) fn transformer_window(
    provider_id: &str,
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> mlx_gen::Result<Option<usize>> {
    let window = mlx_gen::request_scope::requested_transformer_window(
        provider_id,
        req.memory,
        TransformerComponent::Dit,
        IDEOGRAM_WINDOW_COMPONENTS,
        TRANSFORMER_WINDOW_SIZE,
        |size| {
            mlx_gen::request_scope::validate_calibrated_window(
                provider_id,
                size,
                IDEOGRAM_WINDOW_SIZES,
            )
        },
    )?;
    if window.is_some()
        && (!ideogram_streamable(spec)
            || !mlx_gen::request_scope::requested_stage_residency(
                req.memory,
                stages_residency(spec),
            ))
    {
        return Err(mlx_gen::Error::Unsupported(format!(
            "{provider_id}: transformer block streaming requires Sequential offload, \
             DeferredMaterialization load shape, and StagedResidency"
        )));
    }
    Ok(window)
}

/// Rung 2: resolve spatial VAE decode tiling against `KL2D_FLUX2_TILING_LAW` and Ideogram's
/// published `(tile_edge, overlap)` domain.
pub(crate) fn decode_tiling(
    provider_id: &str,
    req: &GenerationRequest,
) -> mlx_gen::Result<Option<TilingConfig>> {
    mlx_gen::request_scope::requested_decode_tiling_with_law(
        provider_id,
        &mlx_gen::gen_core::KL2D_FLUX2_TILING_LAW,
        req.memory,
        IDEOGRAM_DECODE_EDGES,
        DECODE_TILE_EDGE,
        DECODE_OVERLAP,
        |_, _| {
            if req.cancel.is_cancelled() {
                Err(mlx_gen::Error::Canceled)
            } else {
                Ok(())
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core::MemoryStrategySupport;
    use mlx_gen::{AdapterKind, AdapterSpec, LoadShape};

    const PROVIDERS: [&str; 2] = [crate::MODEL_ID, crate::MODEL_ID_TURBO];

    /// A structurally valid safetensors file with a zeroed body.
    ///
    /// `safetensors_path_tensor_headers` reads only the header, but it validates it in full: every
    /// tensor's `data_offsets` span must equal its shape product times its dtype width, the spans
    /// must be contiguous from the header end, and they must fit the file. A header-only stub is
    /// therefore not enough — the payload has to be allocated even though it is never read.
    fn write_safetensors(path: &std::path::Path, tensors: &[(&str, &str, &[usize])]) {
        let width = |dtype: &str| match dtype {
            "BF16" => 2_usize,
            "U32" | "F32" => 4,
            other => panic!("unhandled fixture dtype {other}"),
        };
        let mut offset = 0_usize;
        let mut header = serde_json::Map::new();
        for (name, dtype, shape) in tensors {
            let bytes = shape.iter().product::<usize>() * width(dtype);
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, offset + bytes],
                }),
            );
            offset += bytes;
        }
        let encoded = serde_json::to_vec(&header).unwrap();
        let mut bytes = (encoded.len() as u64).to_le_bytes().to_vec();
        bytes.extend(encoded);
        bytes.resize(bytes.len() + offset, 0);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    /// One heavy component directory at `tier`, in the shape `crate::convert` writes: a packed
    /// tier carries the `{base}.weight` (U32 codes) / `.scales` / `.biases` triple and NO
    /// quantization marker, because the converter writes none.
    fn write_component(dir: &std::path::Path, tier: &str, base: &str) {
        let scale_cols = 1;
        let in_dim = scale_cols * crate::quant::GROUP_SIZE as usize;
        let tensors: Vec<(String, &str, Vec<usize>)> = match tier {
            "bf16" => vec![(format!("{base}.weight"), "BF16", vec![2, in_dim])],
            "q4" | "q8" => {
                let bits = if tier == "q4" { 4 } else { 8 };
                vec![
                    (format!("{base}.weight"), "U32", vec![2, in_dim * bits / 32]),
                    (format!("{base}.scales"), "BF16", vec![2, scale_cols]),
                    (format!("{base}.biases"), "BF16", vec![2, scale_cols]),
                ]
            }
            other => panic!("unknown tier {other}"),
        };
        let borrowed: Vec<(&str, &str, &[usize])> = tensors
            .iter()
            .map(|(name, dtype, shape)| (name.as_str(), *dtype, shape.as_slice()))
            .collect();
        write_safetensors(&dir.join("model.safetensors"), &borrowed);
    }

    /// A converted Ideogram snapshot for `provider` at `tier`: exactly the component dirs the
    /// loaders open. No `config.json` marker anywhere — matching the proof this crate implements.
    fn fixture(provider: &str, tier: &str) -> (tempfile::TempDir, std::path::PathBuf) {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join("snapshot");
        write_component(&root.join("transformer"), tier, "blocks.0.attn.qkv");
        write_component(
            &root.join("text_encoder"),
            tier,
            "layers.0.self_attn.q_proj",
        );
        if provider == crate::MODEL_ID {
            write_component(
                &root.join("unconditional_transformer"),
                tier,
                "blocks.0.attn.qkv",
            );
        }
        write_safetensors(
            &root.join("vae/model.safetensors"),
            &[("decoder.conv_out.weight", "BF16", &[2, 2])],
        );
        std::fs::create_dir_all(root.join("tokenizer")).unwrap();
        std::fs::write(root.join("tokenizer/tokenizer.json"), b"{}").unwrap();
        (temp, root)
    }

    #[test]
    fn dev_overlay_prices_the_installed_fp32_factors_even_when_streaming_the_base() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let adapter = root.join("adapter.safetensors");
        write_safetensors(
            &adapter,
            &[
                (
                    "transformer.final_layer.linear.lora_A.weight",
                    "BF16",
                    &[4, 4608],
                ),
                (
                    "transformer.final_layer.linear.lora_B.weight",
                    "BF16",
                    &[128, 4],
                ),
            ],
        );
        let spec = spec_for(root, None).with_adapters(vec![AdapterSpec::new(
            adapter,
            1.0,
            AdapterKind::Lora,
        )]);
        for load in [
            spec.clone(),
            spec.with_offload_policy(OffloadPolicy::Sequential)
                .with_load_shape(LoadShape::DeferredMaterialization),
        ] {
            let facts = dev_overlay_facts(
                &load,
                runtime_facts_for_components(Default::default(), None),
            )
            .unwrap();
            let contract = crate::dev::route()
                .derive_memory_contract_with_overrides(
                    &load,
                    RouteMemoryDerivationMode::Production,
                    facts,
                )
                .unwrap();
            let bytes = (4608 + 128) * 4 * 4;
            assert_eq!(contract.asset_facts.overlay_bytes, bytes);
            assert!(contract.formula.uses(MemoryFormulaVariable::OverlayBytes));
            assert!(contract
                .resident_components()
                .iter()
                .any(|c| c.resident_bytes == bytes && c.bounded_by.is_none()));
        }
    }

    fn spec_for(root: &std::path::Path, quant: Option<Quant>) -> LoadSpec {
        let mut spec = LoadSpec::new(WeightsSource::Dir(root.to_path_buf()));
        spec.quantize = quant;
        spec
    }

    /// sc-22732 (epic sc-22723, E1 measurable / E4 production loader): every (route, tier) cell the
    /// worker can load publishes its own production calibration identity, under the worker's own
    /// `Resident + Eager` load shape and under the staged `Sequential + Deferred` one, so a memory
    /// anchor has something to bind. All six cells published NOTHING before this story — the crate
    /// had no contract at all.
    ///
    /// *Mutations this kills:* dropping the `{tier}` token from
    /// [`production_calibration_fingerprint`] (the six strings collapse to two and `published`
    /// rejects the repeat); dropping the route token (they collapse to three); keying the string on
    /// the offload policy or load shape (the two specs per cell would disagree); publishing the
    /// weights-free registry string in production (`assert_ne!` against `weights_free`); and
    /// deleting the `artifact_tier != spec.quantize` refusal, which the wrong-quant loop catches —
    /// this engine quantizes dense at load, so a snapshot opened at a tier it is not is a runtime
    /// requantization no anchor measured.
    #[test]
    fn every_route_and_tier_publishes_its_own_production_identity() {
        // The six strings verbatim. They are published downstream as the anchor plan's cell keys,
        // so a rename is a breaking change and has to be made deliberately here.
        const CELLS: [(&str, &str, &str); 6] = [
            (
                crate::MODEL_ID,
                "bf16",
                "ideogram-4-bf16-mlx-shared-ladder-v1",
            ),
            (crate::MODEL_ID, "q4", "ideogram-4-q4-mlx-shared-ladder-v1"),
            (crate::MODEL_ID, "q8", "ideogram-4-q8-mlx-shared-ladder-v1"),
            (
                crate::MODEL_ID_TURBO,
                "bf16",
                "ideogram-4-turbo-bf16-mlx-shared-ladder-v1",
            ),
            (
                crate::MODEL_ID_TURBO,
                "q4",
                "ideogram-4-turbo-q4-mlx-shared-ladder-v1",
            ),
            (
                crate::MODEL_ID_TURBO,
                "q8",
                "ideogram-4-turbo-q8-mlx-shared-ladder-v1",
            ),
        ];

        let mut published = std::collections::BTreeSet::new();
        for provider in PROVIDERS {
            for (tier, quant) in [
                ("bf16", None),
                ("q4", Some(Quant::Q4)),
                ("q8", Some(Quant::Q8)),
            ] {
                let expected = production_calibration_fingerprint(provider, quant).unwrap();
                assert!(expected.contains(tier), "{provider} {tier}: {expected}");
                assert_eq!(
                    expected,
                    CELLS
                        .iter()
                        .find(|(id, label, _)| *id == provider && *label == tier)
                        .unwrap()
                        .2,
                    "{provider} {tier} renamed its published cell key"
                );
                let (_temp, root) = fixture(provider, tier);
                for (offload, load_shape) in [
                    (OffloadPolicy::Resident, LoadShape::EagerMaterialization),
                    (
                        OffloadPolicy::Sequential,
                        LoadShape::DeferredMaterialization,
                    ),
                ] {
                    let spec = spec_for(&root, quant)
                        .with_offload_policy(offload)
                        .with_load_shape(load_shape);
                    let weights_free = weights_free_memory_strategy_contract(provider, &spec)
                        .unwrap()
                        .calibration
                        .unwrap()
                        .fingerprint;
                    assert_ne!(expected, weights_free, "{provider} {tier}");
                    let contract = memory_strategy_contract(provider, &spec).unwrap();
                    let identity = contract.calibration.as_ref().unwrap_or_else(|| {
                        panic!("{provider} {tier} {load_shape:?} publishes no identity")
                    });
                    assert_eq!(identity.fingerprint, expected, "{provider} {tier}");
                    assert_eq!(identity.load_shape, load_shape);
                    assert!(
                        contract.conformance_errors().is_empty(),
                        "{provider} {tier}: {:?}",
                        contract.conformance_errors()
                    );
                }

                // The request knob never outranks the artifact: every tier the snapshot is NOT.
                for wrong in [None, Some(Quant::Q4), Some(Quant::Q8)] {
                    if wrong == quant {
                        continue;
                    }
                    assert!(
                        memory_strategy_contract(provider, &spec_for(&root, wrong))
                            .unwrap()
                            .calibration
                            .is_none(),
                        "{provider} {tier} must publish nothing for a {wrong:?} load quant"
                    );
                }
                assert!(
                    published.insert(expected.clone()),
                    "{provider} {tier} repeats another cell's identity: {expected}"
                );
            }
        }
        // Six distinct strings: two routes x three tiers. A route-only or tier-only key collapses
        // this.
        assert_eq!(published.len(), PROVIDERS.len() * 3);
    }

    /// The weights-free identity lives in its own namespace and is distinct from EVERY production
    /// string, on every registry surface.
    ///
    /// *Mutation this kills:* handing `production_calibration_identity(..)` to
    /// [`weights_free_memory_strategy_contract`] — a registry-conformance context would then satisfy
    /// the calibration handshake of a real load.
    #[test]
    fn the_weights_free_identity_is_never_a_production_string() {
        let production: std::collections::BTreeSet<String> = PROVIDERS
            .into_iter()
            .flat_map(|provider| {
                [None, Some(Quant::Q4), Some(Quant::Q8)]
                    .into_iter()
                    .map(move |quant| production_calibration_fingerprint(provider, quant).unwrap())
            })
            .collect();
        assert_eq!(production.len(), 6);

        let mut seen = std::collections::BTreeSet::new();
        for surface in mlx_gen::gen_core::mlx_memory_contract_surface_specs() {
            for provider in PROVIDERS {
                let contract =
                    weights_free_memory_strategy_contract(provider, &surface.spec).unwrap();
                assert!(
                    contract.conformance_errors().is_empty(),
                    "{provider} {}: {:?}",
                    surface.selector.id(),
                    contract.conformance_errors()
                );
                let fingerprint = contract.calibration.as_ref().unwrap().fingerprint.clone();
                assert!(
                    fingerprint.starts_with(STATIC_BEHAVIOR_FINGERPRINT),
                    "{fingerprint}"
                );
                assert!(!production.contains(&fingerprint), "{fingerprint}");
                assert!(
                    seen.insert(format!("{fingerprint}:{:?}", surface.spec.load_shape)),
                    "static behavior identity {fingerprint} is reused across surfaces"
                );
            }
        }
        assert_eq!(seen.len(), 2 * 12);
    }

    /// An overlay is a different resident set than the clean-base cell an anchor prices, so it
    /// publishes nothing — while the turbo route's BUNDLED TurboTime LoRA, which never travels
    /// through `spec.adapters`, leaves the turbo cells intact.
    ///
    /// *Mutation this kills:* dropping `spec.adapters.is_empty()` (or `spec.pid.is_none()`) from
    /// [`clean_base`].
    #[test]
    fn an_overlay_withholds_the_identity_but_the_bundled_turbo_lora_does_not() {
        for provider in PROVIDERS {
            let (_temp, root) = fixture(provider, "q4");
            let clean = spec_for(&root, Some(Quant::Q4));
            // The turbo snapshot carries its bundled LoRA on disk, not on the spec: the turbo cell
            // publishes exactly like the base cell.
            assert_eq!(
                memory_strategy_contract(provider, &clean)
                    .unwrap()
                    .calibration
                    .unwrap()
                    .fingerprint,
                production_calibration_fingerprint(provider, Some(Quant::Q4)).unwrap()
            );

            let mut adapted = clean.clone();
            adapted.adapters.push(AdapterSpec::new(
                root.join("user_lora.safetensors"),
                1.0,
                AdapterKind::Lora,
            ));
            assert!(
                memory_strategy_contract(provider, &adapted)
                    .unwrap()
                    .calibration
                    .is_none(),
                "{provider}: a user adapter stack must publish no identity"
            );

            let mut pid = clean;
            pid.pid = Some(mlx_gen::PidWeights {
                checkpoint: WeightsSource::File(root.join("pid.safetensors")),
                gemma: WeightsSource::Dir(root.join("gemma")),
            });
            assert!(
                memory_strategy_contract(provider, &pid)
                    .unwrap()
                    .calibration
                    .is_none(),
                "{provider}: a PiD overlay must publish no identity"
            );
        }
    }

    #[test]
    fn dev_calibration_accepts_affine_source_components_and_excludes_adapters() {
        let root = std::path::Path::new("installed-model");
        for (tier, quant) in [("q4", Quant::Q4), ("q8", Quant::Q8)] {
            let source = |member| WeightsSource::Dir(root.join(member));
            let spec = LoadSpec::new(source("bf16"))
                .with_quant(quant)
                .with_component("text_encoder", source("text_encoder"))
                .with_component("transformer", source("transformer"))
                .with_component("ideogram_4_6_affine_pack", source("pack"));
            assert_eq!(
                dev_calibration_identity(&spec).unwrap().fingerprint,
                format!("ideogram4-mlx-registry-behavior-v1-dev-bf16-{tier}-affine-g64"),
            );
            let adapted = spec.with_adapters(vec![AdapterSpec::new(
                root.join("adapter.safetensors"),
                1.0,
                AdapterKind::Lora,
            )]);
            assert!(dev_calibration_identity(&adapted).is_none());
        }
    }

    /// A snapshot whose components disagree about their packed width WITHHOLDS the identity and
    /// does NOT fail the load — `crate::model::load` propagates this builder's error, so an
    /// escaping error would turn a loadable snapshot into a refused one.
    ///
    /// *Mutation this kills:* `resolved_artifact_tier(spec).ok().flatten()?` ->
    /// `.unwrap().flatten()?` (the error escapes and `memory_strategy_contract` returns `Err`).
    #[test]
    fn a_disagreeing_snapshot_withholds_the_identity_without_failing_the_load() {
        for provider in PROVIDERS {
            let (_temp, root) = fixture(provider, "q4");
            // The text encoder is repacked at q8 while the DiT stays q4: the two proofs disagree.
            write_component(
                &root.join("text_encoder"),
                "q8",
                "layers.0.self_attn.q_proj",
            );
            let spec = spec_for(&root, Some(Quant::Q4));
            assert!(
                resolved_artifact_tier(&spec).is_err(),
                "{provider}: the tier probe keeps its hard error"
            );
            let contract = memory_strategy_contract(provider, &spec)
                .unwrap_or_else(|error| panic!("{provider} must still load: {error}"));
            assert!(contract.calibration.is_none(), "{provider}");
            assert!(contract.conformance_errors().is_empty(), "{provider}");
        }
    }

    /// Every rung on the Ideogram ladder is declared exactly where the engine executes it:
    /// Resident + BoundedDecode + BoundedAttention everywhere, StagedResidency under Sequential,
    /// and BoundedTransformerResidency under Sequential + DeferredMaterialization.
    #[test]
    fn the_published_ladder_is_the_ladder_the_engine_executes() {
        for provider in PROVIDERS {
            let (_temp, root) = fixture(provider, "bf16");
            for (policy, staged) in [
                (OffloadPolicy::Resident, false),
                (OffloadPolicy::Sequential, true),
            ] {
                for (load_shape, deferred) in [
                    (LoadShape::EagerMaterialization, false),
                    (LoadShape::DeferredMaterialization, true),
                ] {
                    let streamable = staged && deferred;
                    let spec = spec_for(&root, None)
                        .with_offload_policy(policy)
                        .with_load_shape(load_shape);
                    let contract = memory_strategy_contract(provider, &spec).unwrap();
                    assert_eq!(
                        contract
                            .capability(MemoryStrategy::Resident)
                            .unwrap()
                            .support,
                        MemoryStrategySupport::Implemented
                    );
                    assert_eq!(
                        contract
                            .capability(MemoryStrategy::StagedResidency)
                            .unwrap()
                            .support
                            == MemoryStrategySupport::Implemented,
                        staged,
                        "{provider} {policy:?} {load_shape:?}"
                    );
                    assert_eq!(contract.lifecycle.synchronized_phase_release, staged);
                    for always_implemented in [
                        MemoryStrategy::BoundedDecode,
                        MemoryStrategy::BoundedAttention,
                    ] {
                        assert_eq!(
                            contract.capability(always_implemented).unwrap().support,
                            MemoryStrategySupport::Implemented,
                            "{provider} {policy:?} {load_shape:?} {always_implemented:?}"
                        );
                    }
                    assert_eq!(
                        contract
                            .capability(MemoryStrategy::BoundedTransformerResidency)
                            .unwrap()
                            .support
                            == MemoryStrategySupport::Implemented,
                        streamable,
                        "{provider} {policy:?} {load_shape:?}"
                    );
                    assert!(contract.lifecycle.decode_tiling);
                    assert!(contract.lifecycle.attention_chunking);
                    assert_eq!(
                        contract.lifecycle.transformer_window_materialization,
                        streamable
                    );
                    assert!(contract.conformance_errors().is_empty());
                }
            }
        }
    }

    #[test]
    fn an_unregistered_provider_is_never_handed_an_ideogram_ladder() {
        let (_temp, root) = fixture(crate::MODEL_ID, "bf16");
        let spec = spec_for(&root, None);
        for provider in PROVIDERS {
            assert!(memory_strategy_contract(provider, &spec).is_ok());
            assert!(weights_free_memory_strategy_contract(provider, &spec).is_ok());
        }
        for provider in ["ideogram_5", "flux2", "", "Ideogram_4"] {
            assert!(
                memory_strategy_contract(provider, &spec).is_err(),
                "{provider}"
            );
            assert!(
                weights_free_memory_strategy_contract(provider, &spec).is_err(),
                "{provider}"
            );
            assert!(production_calibration_fingerprint(provider, None).is_none());
        }
    }

    #[test]
    fn transformer_window_rejects_unstaged_requests_and_non_streamable_specs() {
        let streamable = LoadSpec::new(WeightsSource::Dir("/nonexistent/ideogram".into()))
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(LoadShape::DeferredMaterialization);
        let eager = LoadSpec::new(WeightsSource::Dir("/nonexistent/ideogram".into()))
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(LoadShape::EagerMaterialization);
        let resident = LoadSpec::new(WeightsSource::Dir("/nonexistent/ideogram".into()))
            .with_offload_policy(OffloadPolicy::Resident)
            .with_load_shape(LoadShape::DeferredMaterialization);

        let staged_req = GenerationRequest {
            memory: Some(mlx_gen::gen_core::GenerationMemory {
                stage_residency: true,
                stream_transformer_blocks: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        let unstaged_req = GenerationRequest {
            memory: Some(mlx_gen::gen_core::GenerationMemory {
                stage_residency: false,
                stream_transformer_blocks: true,
                ..Default::default()
            }),
            ..Default::default()
        };

        for provider in PROVIDERS {
            assert_eq!(
                transformer_window(provider, &streamable, &staged_req).unwrap(),
                Some(TRANSFORMER_WINDOW_SIZE as usize)
            );
            assert!(matches!(
                transformer_window(provider, &streamable, &unstaged_req),
                Err(mlx_gen::Error::Unsupported(_))
            ));
            assert!(matches!(
                transformer_window(provider, &eager, &staged_req),
                Err(mlx_gen::Error::Unsupported(_))
            ));
            assert!(matches!(
                transformer_window(provider, &resident, &staged_req),
                Err(mlx_gen::Error::Unsupported(_))
            ));
        }
    }
}

/// sc-27307: every published production calibration fingerprint, byte for byte, so moving the
/// spelling onto the shared `MemoryFingerprintTable` cannot restamp a record.
#[cfg(test)]
mod sc27307_fingerprint_pins {
    use super::*;

    #[test]
    fn every_fingerprint_cell_is_pinned() {
        for (provider, quant, expected) in [
            (
                crate::MODEL_ID,
                None,
                Some("ideogram-4-bf16-mlx-shared-ladder-v1"),
            ),
            (
                crate::MODEL_ID,
                Some(Quant::Q4),
                Some("ideogram-4-q4-mlx-shared-ladder-v1"),
            ),
            (
                crate::MODEL_ID,
                Some(Quant::Q8),
                Some("ideogram-4-q8-mlx-shared-ladder-v1"),
            ),
            (crate::MODEL_ID, Some(Quant::Nvfp4), None),
            (
                crate::MODEL_ID_TURBO,
                None,
                Some("ideogram-4-turbo-bf16-mlx-shared-ladder-v1"),
            ),
            (
                crate::MODEL_ID_TURBO,
                Some(Quant::Q4),
                Some("ideogram-4-turbo-q4-mlx-shared-ladder-v1"),
            ),
            (
                crate::MODEL_ID_TURBO,
                Some(Quant::Q8),
                Some("ideogram-4-turbo-q8-mlx-shared-ladder-v1"),
            ),
            ("ideogram_unknown", Some(Quant::Q4), None),
        ] {
            assert_eq!(
                production_calibration_fingerprint(provider, quant).as_deref(),
                expected
            );
        }
    }

    #[test]
    fn sw_7014_ideogram_execution_registry_conforms() {
        let registry = crate::provider_registry().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/ideogram".into()))
            .with_offload_policy(OffloadPolicy::Sequential);
        gen_core_testkit::memory_execution_registry_conformance(&registry, &spec);
    }
}
