//! Shared image-memory ladder for SD3.5 Large, Large Turbo, and Medium on MLX/Metal.
//!
//! # Per-variant rung audit (SC-18606)
//!
//! Every rung below was audited against each variant's own engine code, not inferred family-wide
//! from Large:
//!
//! * **StagedResidency** — `model::build_residency` routes all three variants through the same
//!   [`mlx_gen::residency::Residency::from_policy`] seam, so `Sequential` bounds peak to
//!   `max(triple-TE, MMDiT+VAE)` identically for Large, Large-Turbo, and Medium.
//! * **BoundedDecode** — the 16-channel VAE is loaded by `loader::load_vae` with no variant
//!   parameter at all; the decode tile domain is therefore literally the same object for all three.
//! * **BoundedAttention** — `attention_plan` threads one [`AttentionPlan`](mlx_gen::attention::AttentionPlan) into
//!   `JointBlock::forward`, which applies it to the joint double-stream attention **and** to
//!   Medium's MMDiT-X image-stream-only `attn2` branch. SD3.5 has no RoPE, and its per-head
//!   qk-RMSNorm is applied after the BHSD reshape inside the attention itself, so chunking the
//!   score computation does not move any normalization out of its per-head domain.
//! * **BoundedTransformerResidency** — `block_stream::Sd3BlockStream` is arch-parametric: it
//!   materializes `arch.num_layers` blocks (38 Large/Turbo, 24 Medium) at `arch.num_heads`
//!   (38 / 38 / 24) and `arch.head_dim`, and asks `arch.is_dual_attention_block` per index so
//!   Medium's leading 13 dual-attention blocks rebuild with their `attn2` + 9-chunk `norm1`. Its
//!   per-index construction is the same `JointBlock::from_weights` call the resident
//!   `Sd3Transformer::from_weights` makes, so a streamed window is byte-identical to the resident
//!   block for every variant. The mechanism was never Large-specific; only the snapshot admission
//!   was, which `artifact_inventory::stream_inventory` now resolves per variant.
//!
//! What stays Large-only is one **string**, not implementation: the exact content-pinned SC-15522
//! artifact remains the sole carrier of [`MEMORY_CALIBRATION_FINGERPRINT`].
//!
//! # Production calibration identity (sc-22730, epic sc-22723 E1/E4)
//!
//! Every clean base load of a SHIPPED SceneWorks turnkey publishes a production calibration identity
//! keyed on the route AND the proven artifact tier — see [`production_calibration_fingerprint`] for
//! the table and `production_calibration_identity` for the binding. Until sc-22730 the identity existed only for
//! that one content-pinned Large BF16 snapshot, so all nine `<route>:<tier>:mlx` cells the worker can
//! actually load published none and no memory anchor could bind to them: the SceneWorks capture arm
//! reads `contract.calibration` off the LOADED generator and refuses a contract without one.
//!
//! The identity is independent of `OffloadPolicy` and `LoadShape` — the worker's still-image path
//! loads `Resident + EagerMaterialization` — and it is bound to the artifact, never to the request
//! knob: `artifact_inventory::shipped_turnkey_tier` proves the pinned repository, revision and tier
//! subdir and then cross-checks the transformer's packed triples against the `quantization` manifest
//! the converter wrote, and a snapshot opened with a `quantize` that is not its own tier (a genuine
//! runtime requantization, since this engine quantizes dense at load) publishes nothing — including
//! the dense content-pinned SC-15522 snapshot, whose measured string is a `bf16` cell of the same
//! table and is unreachable under a quant knob. A load that is not
//! a shipped turnkey — an anonymous structurally admitted snapshot — still publishes no calibration
//! and is admitted only under explicit
//! [`mlx_gen::gen_core::MemoryOptimizationAuthority::Estimated`] authority (SC-18093). Weights-free
//! registry conformance keeps its own [`STATIC_BEHAVIOR_FINGERPRINT`] family, which never equals a
//! production string.

use mlx_gen::gen_core::{
    self, ComponentLifetimes, Error as CoreError, LoadShape, LoadSpec, MemoryAssetFacts,
    MemoryCalibrationIdentity, MemoryFormulaVariable, MemoryMode, MemoryPrerequisiteScope,
    MemoryProviderContract, MemoryRunContext, MemoryRunHandle, MemorySafetyDecision,
    MemoryStrategy, ResidentRequestMemory, RouteMemoryRuntimeFacts, TransformerComponent,
};
use mlx_gen::tiling::TilingConfig;
use mlx_gen::{GenerationRequest, OffloadPolicy};

use crate::config::{Sd3Variant, LARGE_NUM_LAYERS, MEDIUM_NUM_LAYERS};

pub const MEMORY_CALIBRATION_FINGERPRINT: &str = "sd3-5-large-bf16-mlx-shared-ladder-2026-08-03-v1";
pub const CALIBRATED_REVISION: &str = crate::artifact_inventory::CALIBRATED_REVISION;
/// Static behavior identity of the weights-free registry surface.
///
/// Advanced to `v2` by SC-18606: the surface itself changed (Large-Turbo and Medium moved from
/// resident-only to the full published ladder), so a consumer holding a `v1` handshake must be
/// refused rather than silently graded against a different declaration. This is a source-owned
/// behavior identity and is deliberately distinct from the measured
/// [`MEMORY_CALIBRATION_FINGERPRINT`].
pub const STATIC_BEHAVIOR_FINGERPRINT: &str = "sd3-5-mlx-registry-behavior-v2";
pub const DECODE_TILE_EDGE: u32 = 512;
pub const DECODE_TILE_EDGES: &[u32] = &[768, 640, 512];
pub const DECODE_OVERLAP: u32 = 128;
pub const ATTENTION_CHUNK_SIZE: u32 = mlx_gen::attention::CONSTRAINED_ATTN_SCORES_BUDGET as u32;
pub const TRANSFORMER_WINDOW_SIZE: u32 = 1;

fn variant_for(provider_id: &str) -> mlx_gen::gen_core::Result<Sd3Variant> {
    match provider_id {
        crate::MODEL_ID => Ok(Sd3Variant::Large),
        crate::TURBO_MODEL_ID => Ok(Sd3Variant::LargeTurbo),
        crate::MEDIUM_MODEL_ID => Ok(Sd3Variant::Medium),
        _ => Err(CoreError::Unsupported(format!(
            "unknown SD3.5 memory provider {provider_id}"
        ))),
    }
}

/// Architecture axes for one SD3.5 variant (epic SC-22657, E2).
///
/// This crate mirrors the reference `transformer/config.json` as [`Sd3Arch`] — resolved per variant
/// by [`Sd3Variant::arch`] — and the reference `vae/config.json` as the `crate::vae` constants, so
/// those constants are the config every route here is built from. Large and Large-Turbo share the
/// 38-block MMDiT; Medium is the 24-block MMDiT-X.
///
/// `vae_temporal_scale` stays `None`: SD3.5's AutoencoderKL is an image autoencoder with no
/// temporal axis, and a structurally absent axis is declared absent, never zero.
fn architecture_facts(variant: Sd3Variant) -> mlx_gen::gen_core::MemoryArchitectureFacts {
    let arch = variant.arch();
    mlx_gen::gen_core::MemoryArchitectureFacts {
        attention_heads: mlx_gen::architecture_facts::axis(arch.num_heads),
        // Declared directly by the config rather than divided out: `hidden()` IS
        // `num_heads * head_dim` here, so the quotient would only restate the input.
        head_dim: mlx_gen::architecture_facts::axis(arch.head_dim),
        transformer_blocks: mlx_gen::architecture_facts::axis(arch.num_layers),
        patch_size: mlx_gen::architecture_facts::axis(arch.patch_size),
        latent_channels: mlx_gen::architecture_facts::axis(crate::vae::SD3_VAE_LATENT_CHANNELS),
        vae_spatial_scale: mlx_gen::architecture_facts::axis(crate::vae::SD3_VAE_SCALE_FACTOR),
        vae_temporal_scale: None,
        // The MMDiT computes f32 activations over its bf16 weights (`transformer.rs`), so 4 is the
        // activation width even though the checkpoint is 16-bit.
        activation_dtype_width: Some(mlx_gen::architecture_facts::FLOAT32_ACTIVATION_WIDTH),
        attention_score_budget_elements: None,
    }
}

fn provider_static(provider_id: &str) -> mlx_gen::gen_core::Result<&'static str> {
    Ok(variant_for(provider_id)?.id())
}

fn clean(spec: &LoadSpec) -> bool {
    spec.adapters.is_empty()
        && spec.control.is_none()
        && spec.extra_controls.is_empty()
        && spec.ip_adapter.is_none()
        && spec.identity.is_none()
        && spec.text_encoder.is_none()
}

pub(crate) fn structurally_streamable(spec: &LoadSpec) -> bool {
    spec.offload_policy == OffloadPolicy::Sequential
        && spec.load_shape == LoadShape::DeferredMaterialization
        && matches!(
            spec.quantize,
            None | Some(mlx_gen::Quant::Q4 | mlx_gen::Quant::Q8)
        )
        && clean(spec)
        && matches!(spec.weights, mlx_gen::WeightsSource::Dir(_))
}

const SD3_DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
const SD3_ATTENTION_CHUNK_SIZES: &[u32] = &[ATTENTION_CHUNK_SIZE];
const SD3_TRANSFORMER_WINDOW_SIZES: &[u32] = &[TRANSFORMER_WINDOW_SIZE];
const SD3_TRANSFORMER_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];
const SD3_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::DecodeTileArea,
    MemoryFormulaVariable::AttentionChunkSize,
    MemoryFormulaVariable::TransformerWindowSize,
];
const SD3_ADDITIONAL_PREREQUISITES: &[gen_core::RoutePrerequisiteEdge] =
    &[gen_core::RoutePrerequisiteEdge {
        strategy: MemoryStrategy::BoundedTransformerResidency,
        prerequisite: MemoryStrategy::StagedResidency,
        scope: MemoryPrerequisiteScope::EngagedInSameRequest,
        emission: gen_core::RoutePrerequisiteEmission::WhenStrategyImplemented,
    }];

/// Declarative [`gen_core::RouteMemoryContractSpec`] for an SD3.5 variant.
pub(crate) fn memory_contract_spec(variant: Sd3Variant) -> gen_core::RouteMemoryContractSpec {
    let arch = architecture_facts(variant);
    let route_label = match variant {
        Sd3Variant::Large => "sd3-5-large",
        Sd3Variant::LargeTurbo => "sd3-5-large-turbo",
        Sd3Variant::Medium => "sd3-5-medium",
    };
    gen_core::RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: gen_core::RouteMemorySurfaceUniverse::StandardMlx,
        backend: gen_core::RouteMemoryBackendSpec::MLX_STANDARD,
        staged_residency: gen_core::RouteStagedResidencyMode::FromResidencySurface,
        synchronized_phase_release: gen_core::RouteSynchronizedPhaseRelease::WhenStagedImplemented,
        codec: gen_core::RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: SD3_DECODE_OVERLAPS,
            clean_base_only: true,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: gen_core::RouteAttentionMemorySpec::Chunked {
            chunk_sizes: SD3_ATTENTION_CHUNK_SIZES,
            clean_base_only: true,
            requires_staged_residency: false,
        },
        block_stack: gen_core::RouteBlockStackMemorySpec::Streamable {
            window_sizes: SD3_TRANSFORMER_WINDOW_SIZES,
            components: SD3_TRANSFORMER_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: gen_core::RouteWindowSequentialOffload::StagedSequential,
            require_streamable_weight_plan: false,
            overlay_policy: gen_core::RouteWindowOverlayPolicy::DisallowAllOverlays,
            withheld_reason: None,
            // The product Q4/Q8 artifacts already contain packed blocks. Production admission
            // independently verifies the requested packing against the on-disk tensor headers.
            dense_only: false,
        },
        additional_prerequisites: SD3_ADDITIONAL_PREREQUISITES,
        default_engagement_exclusions: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: gen_core::RouteMemoryFormulaSpec {
            mode: gen_core::RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: SD3_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_decode_tile_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            formula_phases_override: None,
            static_resident_components: &[],
        },
        calibration: gen_core::RouteCalibrationSpec {
            weights_free: gen_core::RouteCalibrationSource::Template {
                template: "sd3-5-mlx-registry-behavior-v2-{route}",
                route_label,
                pins: &[],
            },
            production_default: gen_core::RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: gen_core::RouteMemoryArchitectureSpec::Static(
            gen_core::RouteStaticArchitectureFacts {
                attention_heads: arch.attention_heads,
                head_dim: arch.head_dim,
                transformer_blocks: arch.transformer_blocks,
                patch_size: arch.patch_size,
                latent_channels: arch.latent_channels,
                vae_spatial_scale: arch.vae_spatial_scale,
                vae_temporal_scale: arch.vae_temporal_scale,
                activation_dtype_width: arch.activation_dtype_width,
            },
        ),
        phase_facts: Some(gen_core::RoutePhaseFactsSpec {
            staged_weights: gen_core::StagedWeightSchedule::TwoStage,
            architecture: None,
            decoder_workspace: None,
        }),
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
        pinned_load_shape: None,
        lifecycle_phases_override: None,
    }
}

fn route_for(provider_id: &str) -> mlx_gen::gen_core::Result<gen_core::RouteRecord> {
    match variant_for(provider_id)? {
        Sd3Variant::Large => Ok(crate::model::route_large()),
        Sd3Variant::LargeTurbo => Ok(crate::model::route_turbo()),
        Sd3Variant::Medium => Ok(crate::model::route_medium()),
    }
}

pub(crate) fn runtime_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> mlx_gen::gen_core::Result<RouteMemoryRuntimeFacts> {
    variant_for(provider_id)?;
    let stream = crate::artifact_inventory::stream_inventory(provider_id, spec)
        .map_err(mlx_gen::gen_core::Error::from)?;
    // Read the admitting inventory's OWN predicate rather than "some lookup returned something":
    // binding the measured fingerprint to anything but a content-pinned artifact is the failure
    // this guards. A Resident or Eager load cannot stream, but the exact Large artifact still
    // carries the measured identity for the rungs it does reach, so fall back to the direct query.
    let calibrated = match &stream {
        Some(inventory) => inventory.is_calibrated(),
        None => crate::artifact_inventory::calibrated_inventory(provider_id, spec)
            .map_err(mlx_gen::gen_core::Error::from)?
            .is_some_and(|inventory| inventory.is_calibrated()),
    };
    let streamable = stream.is_some();
    let calibration = production_calibration_identity(provider_id, spec, calibrated);
    let footprint = crate::model::component_footprint(spec)?;
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: MemoryAssetFacts {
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
        streamable_override: Some(streamable),
        ..Default::default()
    })
}

/// The label a PROVEN artifact tier carries inside a production calibration string.
///
/// The input is the tier of the transformer on disk — never `LoadSpec::quantize` — so a tier this
/// family does not ship is unnameable rather than silently collapsed onto a neighbour.
fn calibration_tier_label(artifact_tier: Option<mlx_gen::Quant>) -> Option<&'static str> {
    match artifact_tier {
        None => Some("bf16"),
        Some(mlx_gen::Quant::Q4) => Some("q4"),
        Some(mlx_gen::Quant::Q8) => Some("q8"),
        Some(_) => None,
    }
}

/// Production calibration identity table of the clean SD3.5 base routes, keyed on
/// (route, proven artifact tier, whether the artifact is the content-pinned SC-15522 snapshot)
/// (sc-22730, epic sc-22723 E1/E4).
///
/// This is the TABLE, not the binding: only `production_calibration_identity` — which proves the
/// tier against the artifact on disk first — may turn one of these strings into a contract identity.
///
/// The measured [`MEMORY_CALIBRATION_FINGERPRINT`] is folded in HERE rather than short-circuited
/// ahead of the tier proof, and it occupies exactly one cell: the content-pinned SC-15522 Large
/// snapshot at its own `bf16` tier. That snapshot is dense by content pin
/// (`artifact_inventory::FILES` names no `.scales` tensor), so a `quantize = Some(_)` load of it is
/// a runtime requantization (`crate::model::load_heavy` quantizes dense at load) whose peak the
/// bf16 evidence never measured — the caller passes the artifact tier, so that load reaches no
/// string at all. Every shipped SceneWorks turnkey publishes
/// `sd3-5-<route>-<tier>-mlx-shared-ladder-v1`: nine distinct cells, because the three tiers of one
/// route are three different resident sets and one anchor cannot price all three.
///
/// Offload policy and load shape are deliberately NOT inputs:
/// `MemoryCalibrationIdentity::load_shape` carries the materialization axis separately.
pub fn production_calibration_fingerprint(
    provider_id: &str,
    artifact_tier: Option<mlx_gen::Quant>,
    calibrated: bool,
) -> Option<String> {
    let table = MEMORY_PROFILE.fingerprint?;
    table.route(provider_id)?;
    let tier = calibration_tier_label(artifact_tier)?;
    match (calibrated, provider_id, artifact_tier) {
        // The one measured cell. Its evidence is bf16 Large and nothing else.
        (true, crate::MODEL_ID, None) => Some(MEMORY_CALIBRATION_FINGERPRINT.to_owned()),
        // A content-pinned snapshot is not a shipped turnkey, so it may never borrow a turnkey
        // string; any other calibrated shape is unnameable and fails closed.
        (true, _, _) => None,
        (false, _, _) => table.fingerprint(provider_id, tier),
    }
}

/// The identity a loaded SD3.5 route publishes, bound to the artifact it opens.
///
/// Before sc-22730 this was `calibrated.then(…)`: only the exact SC-15522 Large BF16 snapshot ever
/// carried an identity, so the SceneWorks turnkeys the worker actually loads — every tier of Large,
/// and every tier of Large-Turbo and Medium — published none, and a memory anchor had nothing to
/// bind (the capture arm reads `contract.calibration` off the loaded generator and refuses a
/// contract without one).
///
/// Two gates, both fail-closed:
///
/// * the load must be a clean base load ([`clean`]) at bf16 execution precision — an overlay or an
///   external text encoder is a different resident set that no anchor measured; and
/// * `spec.quantize` must be the tier the artifact on disk already is — proven for a turnkey by
///   `artifact_inventory::shipped_turnkey_tier`, and by the content pin itself for the SC-15522
///   snapshot (dense: `artifact_inventory::FILES` names no `.scales` tensor, so its tier is `bf16`).
///   This engine quantizes DENSE AT LOAD (`crate::model::load_heavy`), so ANY snapshot opened with a
///   `quantize` that is not its own tier is a genuine runtime requantization whose peak is nobody's
///   anchor — the calibrated snapshot included — while a packed turnkey opened at its own tier is
///   the checked no-op the worker performs (`resolve_quant` → `reconcile_resolved_tier_quant` settle
///   the load quant onto the resolved tier subdir).
///
/// Withholding is never fatal: an unparseable or self-inconsistent turnkey marker yields no identity
/// instead of failing the LOAD (`crate::model::load_heavy` propagates `contract_for`'s error).
/// `artifact_inventory::shipped_turnkey_tier` keeps its hard error for callers that want it.
fn production_calibration_identity(
    provider_id: &str,
    spec: &LoadSpec,
    calibrated: bool,
) -> Option<MemoryCalibrationIdentity> {
    if !clean(spec) || spec.precision != mlx_gen::Precision::Bf16 {
        return None;
    }
    let artifact_tier = if calibrated {
        None
    } else {
        crate::artifact_inventory::shipped_turnkey_tier(provider_id, spec)
            .ok()
            .flatten()?
    };
    if artifact_tier != spec.quantize {
        return None;
    }
    production_calibration_fingerprint(provider_id, artifact_tier, calibrated)
        .map(|fingerprint| MemoryCalibrationIdentity::new(fingerprint, spec.load_shape))
}

/// Production contract for a loaded (or loadable) SD3.5 route.
///
/// Rungs 1-3 need no artifact admission at all — they are residency policy, VAE tiling, and an
/// attention budget — so all three variants publish them from the load selector alone. Rung 4 needs
/// a stable transformer subtree and is resolved through
/// [`crate::artifact_inventory::stream_inventory`], the same seam
/// [`crate::model::load_heavy`](crate::model) uses to attach the block stream, so the declared rung
/// and the engaged rung cannot disagree.
///
/// Calibration is decided separately by `production_calibration_identity`, which is bound to the
/// artifact rather than to the rung: rung 4 stays gated on `streamable`, the identity does not.
pub(crate) fn contract_for(
    provider_id: &str,
    spec: &LoadSpec,
) -> mlx_gen::gen_core::Result<MemoryProviderContract> {
    route_for(provider_id)?.memory_contract_for_route(spec)
}

/// Weights-free registry-surface contract: the declaration downstream capability facts read.
///
/// It has no filesystem to consult, so rung 4 is published from the structural selector predicate
/// alone — identical for all three variants, since the block-stream mechanism is arch-parametric.
/// The calibration identity here is the source-owned [`STATIC_BEHAVIOR_FINGERPRINT`], made distinct
/// per provider so one variant's handshake can never be replayed against another's.
#[cfg(test)]
pub(crate) fn weights_free_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> mlx_gen::gen_core::Result<MemoryProviderContract> {
    route_for(provider_id)?.weights_free_memory_contract(spec)
}

/// The SD3.5 MLX memory profile (sc-27307): requested tier, the route gate inside the shared
/// pipeline, ordinary text-to-image and single-reference img2img fixtures per implemented rung,
/// and the turnkey fingerprint spelling. Sequential load policy stages component lifetimes
/// independently of user-authored denoising phases.
const MEMORY_PROFILE: mlx_gen::gen_core::ProviderMemoryProfile =
    mlx_gen::gen_core::ProviderMemoryProfile {
        gates: mlx_gen::gen_core::MemoryProfileGates::within(route_gate),
        fixtures: mlx_gen::gen_core::MemoryProfileFixtures::routes(&[
            mlx_gen::gen_core::MemoryFixtureRoute::TEXT_TO_IMAGE,
            mlx_gen::gen_core::MemoryFixtureRoute::new(
                mlx_gen::gen_core::MemoryFixtureMode::ImageToImage,
                1,
            ),
        ])
        .implemented_only(),
        fingerprint: Some(mlx_gen::gen_core::MemoryFingerprintTable {
            template: "sd3-5-{route}-{tier}-mlx-shared-ladder-v1",
            routes: &[
                (crate::MODEL_ID, "large"),
                (crate::TURBO_MODEL_ID, "large-turbo"),
                (crate::MEDIUM_MODEL_ID, "medium"),
            ],
            pins: &[],
        }),
        ..mlx_gen::gen_core::ProviderMemoryProfile::STANDARD
    };

fn route_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: mlx_gen::gen_core::MemoryNumericTier,
) -> mlx_gen::gen_core::Result<()> {
    let route_ok = matches!(context.mode, MemoryMode::TextToImage)
        && context.geometry.reference_count == 0
        || matches!(context.mode, MemoryMode::ImageToImage)
            && context.geometry.reference_count == 1;
    if !route_ok {
        return Err(CoreError::Unsupported(
            "sd3 memory route must be text-to-image or single-reference img2img".to_owned(),
        ));
    }
    if context.use_pid {
        return Err(CoreError::Unsupported(
            "sd3 does not implement PiD decode".to_owned(),
        ));
    }
    if contract.engages(context.selection.strategy, MemoryStrategy::BoundedDecode) {
        match (
            context.selection.parameters.decode_tile_edge,
            context.selection.parameters.decode_overlap,
        ) {
            (Some(edge), Some(overlap)) => validate_decode(edge, overlap)?,
            _ => return Err(decode_domain_error()),
        }
    }
    if contract.engages(
        context.selection.strategy,
        MemoryStrategy::BoundedTransformerResidency,
    ) && !contract.lifecycle.transformer_window_materialization
    {
        return Err(CoreError::Unsupported(
            "sd3 transformer streaming requires a staged Sequential + DeferredMaterialization \
             route over an admitted, unchanging transformer snapshot subtree"
                .to_owned(),
        ));
    }
    Ok(())
}

pub(crate) fn safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    mlx_gen::gen_core::standard_registered_safety_check(&MEMORY_PROFILE, spec, contract, context)
}

pub(crate) fn registered_fixture(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> mlx_gen::gen_core::Result<Vec<mlx_gen::gen_core::MemoryBehaviorFixture>> {
    mlx_gen::gen_core::standard_registered_valid_fixture(&MEMORY_PROFILE, spec, contract, strategy)
}

pub(crate) fn component_lifetimes(
    provider_id: &str,
) -> mlx_gen::gen_core::Result<ComponentLifetimes> {
    Ok(ComponentLifetimes::from_residency_surface(
        &route_for(provider_id)?.structure.residency,
    ))
}

fn prepare_execution_with_cleanup(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    cleanup: mlx_gen::request_scope::MlxScopeCleanup,
) -> mlx_gen::gen_core::Result<Option<MemoryRunHandle<'static>>> {
    let provider = provider_static(&contract.provider_id)?;
    let lifetimes = component_lifetimes(provider)?;
    let blocks = match variant_for(provider)? {
        Sd3Variant::Large | Sd3Variant::LargeTurbo => LARGE_NUM_LAYERS,
        Sd3Variant::Medium => MEDIUM_NUM_LAYERS,
    };
    mlx_gen::request_scope::prepare_mlx_execution_with_cleanup(
        safety_check(spec, contract, context),
        cleanup,
        provider,
        contract,
        context,
        move |plan| {
            plan.with_component_lifetimes(Some(lifetimes))
                .with_transformer_blocks(blocks)
        },
    )
}

pub(crate) fn registered_prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> mlx_gen::gen_core::Result<Option<MemoryRunHandle<'static>>> {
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
) -> mlx_gen::gen_core::Result<Option<MemoryRunHandle<'static>>> {
    prepare_execution_with_cleanup(
        spec,
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::Device,
    )
}

/// Rung 3: the shared constrained-budget plan (an unselected request keeps the exact historical
/// unbounded, uncancellable plan).
pub(crate) use mlx_gen::request_scope::constrained_attention_plan as attention_plan;

fn decode_domain_error() -> CoreError {
    CoreError::Unsupported("sd3 decode tile geometry is outside the calibrated domain".to_owned())
}

/// The calibrated decode tiling domain, checked at admission (the safety check and the request
/// scope) and again at execution ([`decode_tiling`]) — so a caller that bypasses admission cannot run
/// a tile geometry whose peak was never measured (the sdxl/anima execution-time check).
fn validate_decode(edge: u32, overlap: u32) -> mlx_gen::gen_core::Result<()> {
    mlx_gen::request_scope::validate_r2_decode_domain(
        "sd3",
        &mlx_gen::gen_core::KL2D_16CH_TILING_LAW,
        DECODE_TILE_EDGES,
        DECODE_OVERLAP,
        Some(edge),
        Some(overlap),
    )
    .map_err(|_| decode_domain_error())
}

pub(crate) fn transformer_window(req: &GenerationRequest) -> mlx_gen::Result<Option<usize>> {
    mlx_gen::request_scope::requested_transformer_window(
        "sd3",
        req.memory,
        TransformerComponent::Dit,
        &[TransformerComponent::Dit],
        TRANSFORMER_WINDOW_SIZE,
        |size| {
            mlx_gen::request_scope::validate_calibrated_window(
                "sd3",
                size,
                &[TRANSFORMER_WINDOW_SIZE],
            )
        },
    )
}

pub(crate) fn decode_tiling(req: &GenerationRequest) -> mlx_gen::Result<Option<TilingConfig>> {
    mlx_gen::request_scope::requested_decode_tiling(
        req.memory,
        DECODE_TILE_EDGE,
        DECODE_OVERLAP,
        |edge, overlap| validate_decode(edge, overlap).map_err(mlx_gen::Error::from),
    )
}

/// Price the reduced-grid plain single-source `img2img` live-set plan with `low_res_start` for
/// any SD3.5 variant (`sd3_5_large`, `sd3_5_large_turbo`, `sd3_5_medium`) (`§6.13`, `M3`, `SW-6946`).
///
/// Accounts for:
/// - raw source RGB8 pixel buffer (`source_width * source_height * 3` B)
/// - fitted phase-0 normalized float32 input (`low_width * low_height * 3 * 4` B)
/// - VAE encode workspace at the phase-0 grid
/// - retained clean initial latent at the phase-0 grid (`16 * (low_h / 8) * (low_w / 8) * 4` B)
/// - seeded phase-0 noise + blend buffers at full-pass `sigmas[start_step]`
/// - phase-0 first forward at `(low_width, low_height)`
/// - node-`start_step + K` 6-buffer fp32 transition ceiling to `(full_width, full_height)`
pub fn price_sd3_low_res_img2img_live_set_plan(
    contract: &MemoryProviderContract,
    low_res_plan: &mlx_gen::gen_core::ResolvedLowResStartPlan,
    source_width: u32,
    source_height: u32,
    full_sigmas: &[f32],
    start_step: usize,
) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::memory_strategy::LowResImg2ImgInitCodecPricing> {
    provider_static(&contract.provider_id)?;
    let facts = contract.asset_facts;
    let cond_weights = facts.conditioning_bytes.max(1024 * 1024 * 1024);
    let vae_weights = facts.decoder_bytes.max(160 * 1024 * 1024);
    let dit_weights = facts.transformer_bytes.max(3 * 1024 * 1024 * 1024);
    let low_area =
        u64::from(low_res_plan.low_width).saturating_mul(u64::from(low_res_plan.low_height));
    let full_area =
        u64::from(low_res_plan.full_width).saturating_mul(u64::from(low_res_plan.full_height));
    let vae_encode_workspace_bytes = low_area.saturating_mul(256).max(32 * 1024 * 1024);
    let phase0_first_forward_workspace_bytes = low_area.saturating_mul(768).max(128 * 1024 * 1024);
    let phase1_forward_workspace_bytes = full_area.saturating_mul(768).max(384 * 1024 * 1024);
    let decode_workspace_bytes = full_area.saturating_mul(384).max(96 * 1024 * 1024);

    mlx_gen::gen_core::memory_strategy::price_low_res_img2img_request_live_set_plan(
        mlx_gen::gen_core::memory_strategy::MemoryBudgetDomain::UnifiedMemory,
        low_res_plan,
        source_width,
        source_height,
        1,
        16,
        8,
        cond_weights,
        vae_weights,
        vae_encode_workspace_bytes,
        dit_weights,
        phase0_first_forward_workspace_bytes,
        phase1_forward_workspace_bytes,
        vae_weights,
        decode_workspace_bytes,
        full_sigmas,
        start_step,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::attention::AttentionBudget;
    use mlx_gen::gen_core::{MemoryOptimizationAuthority, MemoryStrategySupport};

    /// sc-27440: the execution seams re-check the calibrated domain, so a request that bypassed
    /// admission cannot run an unmeasured window or tile geometry; the defaults still pass.
    #[test]
    fn execution_seams_refuse_out_of_domain_window_and_tiling() {
        let request = |memory: mlx_gen::gen_core::GenerationMemory| GenerationRequest {
            memory: Some(memory),
            ..Default::default()
        };
        let window = |size: Option<u32>| mlx_gen::gen_core::GenerationMemory {
            stream_transformer_blocks: true,
            transformer_window_size: size,
            ..Default::default()
        };
        assert_eq!(
            transformer_window(&request(window(None))).unwrap(),
            Some(TRANSFORMER_WINDOW_SIZE as usize)
        );
        let err =
            transformer_window(&request(window(Some(TRANSFORMER_WINDOW_SIZE + 1)))).unwrap_err();
        assert!(
            matches!(&err, mlx_gen::Error::Unsupported(m) if m.contains("calibrated domain")),
            "{err:?}"
        );

        let tiling =
            |edge: Option<u32>, overlap: Option<u32>| mlx_gen::gen_core::GenerationMemory {
                tile_vae_decode: true,
                decode_tile_edge: edge,
                decode_overlap: overlap,
                ..Default::default()
            };
        assert!(decode_tiling(&request(tiling(None, None)))
            .unwrap()
            .is_some());
        for &edge in DECODE_TILE_EDGES {
            assert!(
                decode_tiling(&request(tiling(Some(edge), Some(DECODE_OVERLAP))))
                    .unwrap()
                    .is_some()
            );
        }
        for (edge, overlap) in [(Some(1024), None), (None, Some(64))] {
            let err = decode_tiling(&request(tiling(edge, overlap))).unwrap_err();
            assert!(
                matches!(&err, mlx_gen::Error::Unsupported(m) if m.contains("calibrated domain")),
                "{edge:?}/{overlap:?}: {err:?}"
            );
        }
    }

    /// Every registered SD3.5 route, so no test can silently cover only the calibrated variant.
    pub(crate) const PROVIDERS: [&str; 3] = [
        crate::MODEL_ID,
        crate::TURBO_MODEL_ID,
        crate::MEDIUM_MODEL_ID,
    ];

    /// One named, independently applied mutation of an otherwise-accepted run context.
    type LadderPointMutation = (&'static str, fn(&mut MemoryRunContext));

    fn streamable_spec(root: &std::path::Path) -> LoadSpec {
        LoadSpec::new(mlx_gen::WeightsSource::Dir(root.to_path_buf()))
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(LoadShape::DeferredMaterialization)
    }

    /// A snapshot whose `transformer/` subtree exists and is stable. Deliberately NOT a real
    /// checkpoint: the structural admission pins identity, never content, so this is the exact
    /// shape the Turbo/Medium production route admits.
    fn transformer_snapshot() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("transformer")).unwrap();
        std::fs::write(
            dir.path()
                .join("transformer/diffusion_pytorch_model.safetensors"),
            b"sd3-structural-admission-fixture",
        )
        .unwrap();
        std::fs::write(dir.path().join("transformer/config.json"), b"{}").unwrap();
        dir
    }

    /// AC (SC-22662): each registered SD3.5 route publishes the axes of the MMDiT it actually runs —
    /// Large and Large-Turbo the 38-block plain MMDiT, Medium the 24-block MMDiT-X — and each
    /// contract passes the shared facts conformance check.
    #[test]
    fn architecture_facts_follow_each_variants_own_arch_constants() {
        let spec = streamable_spec(std::path::Path::new("/nonexistent"));
        let large = mlx_gen::gen_core::MemoryArchitectureFacts {
            attention_heads: Some(38),
            head_dim: Some(64),
            transformer_blocks: Some(38),
            patch_size: Some(2),
            latent_channels: Some(16),
            vae_spatial_scale: Some(8),
            vae_temporal_scale: None,
            // f32 activations over bf16 weights.
            activation_dtype_width: Some(4),
            attention_score_budget_elements: None,
        };
        let medium = mlx_gen::gen_core::MemoryArchitectureFacts {
            attention_heads: Some(24),
            transformer_blocks: Some(24),
            ..large
        };
        for (provider, expected) in [
            (crate::MODEL_ID, large),
            (crate::TURBO_MODEL_ID, large),
            (crate::MEDIUM_MODEL_ID, medium),
        ] {
            let contract = weights_free_contract(provider, &spec).unwrap();
            assert_eq!(
                contract.architecture_facts, expected,
                "{provider} architecture facts"
            );
            assert!(contract.architecture_facts.has_declared_architecture_axis());
            gen_core_testkit::assert_memory_contract_facts_conform(&contract);
        }
    }

    #[test]
    fn every_variant_publishes_the_same_structural_ladder_on_the_registry_surface() {
        let spec = streamable_spec(std::path::Path::new("/nonexistent"));
        let mut fingerprints = std::collections::BTreeSet::new();
        for provider in PROVIDERS {
            let contract = weights_free_contract(provider, &spec).unwrap();
            for strategy in MemoryStrategy::ALL {
                assert_eq!(
                    contract.capability(strategy).unwrap().support,
                    MemoryStrategySupport::Implemented,
                    "{provider} must publish the full ladder on the streamable selector"
                );
            }
            assert_eq!(
                contract
                    .capability(MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .parameters
                    .transformer_window_components,
                vec![TransformerComponent::Dit],
                "{provider}"
            );
            assert_eq!(
                contract
                    .capability(MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .parameters
                    .transformer_window_sizes,
                vec![TRANSFORMER_WINDOW_SIZE],
                "{provider}"
            );
            assert!(contract.conformance_errors().is_empty(), "{provider}");
            let identity = contract.calibration.as_ref().unwrap();
            assert!(
                identity
                    .fingerprint
                    .starts_with(STATIC_BEHAVIOR_FINGERPRINT),
                "{provider} must publish the source-owned behavior identity, got {}",
                identity.fingerprint
            );
            assert_ne!(
                identity.fingerprint, MEMORY_CALIBRATION_FINGERPRINT,
                "{provider} must not present the measured fingerprint weights-free"
            );
            assert!(
                fingerprints.insert(identity.fingerprint.clone()),
                "{provider} repeats another variant's behavior identity"
            );
        }
        assert_eq!(fingerprints.len(), PROVIDERS.len());
    }

    #[test]
    fn rung_four_is_declared_only_on_the_sequential_deferred_tier_selectors() {
        for provider in PROVIDERS {
            for offload_policy in [OffloadPolicy::Resident, OffloadPolicy::Sequential] {
                for load_shape in [
                    LoadShape::EagerMaterialization,
                    LoadShape::DeferredMaterialization,
                ] {
                    for quant in [None, Some(mlx_gen::Quant::Q4), Some(mlx_gen::Quant::Q8)] {
                        let mut spec = LoadSpec::new(mlx_gen::WeightsSource::Dir("/none".into()))
                            .with_offload_policy(offload_policy)
                            .with_load_shape(load_shape);
                        spec.quantize = quant;
                        let contract = weights_free_contract(provider, &spec).unwrap();
                        // The structural registry surface includes shipped packed tiers, while
                        // production admission additionally verifies the exact artifact packing.
                        let expected = offload_policy == OffloadPolicy::Sequential
                            && load_shape == LoadShape::DeferredMaterialization;
                        assert_eq!(
                            contract
                                .capability(MemoryStrategy::BoundedTransformerResidency)
                                .unwrap()
                                .support,
                            if expected {
                                MemoryStrategySupport::Implemented
                            } else {
                                MemoryStrategySupport::Missing
                            },
                            "{provider} {offload_policy:?} {load_shape:?} {quant:?}"
                        );
                        assert_eq!(
                            contract
                                .capability(MemoryStrategy::StagedResidency)
                                .unwrap()
                                .support,
                            if offload_policy == OffloadPolicy::Sequential {
                                MemoryStrategySupport::Implemented
                            } else {
                                MemoryStrategySupport::Missing
                            },
                            "{provider} {offload_policy:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn production_rung_four_is_reachable_for_every_variant_under_estimate_authority() {
        let snapshot = transformer_snapshot();
        let spec = streamable_spec(snapshot.path());
        for provider in PROVIDERS {
            let production = contract_for(provider, &spec).unwrap();
            assert_eq!(
                production
                    .capability(MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .support,
                MemoryStrategySupport::Implemented,
                "{provider} production route must admit rung 4 over a stable transformer subtree"
            );
            assert!(
                production.calibration.is_none(),
                "{provider}: a structurally admitted snapshot carries no measured evidence"
            );

            // The behavior fixture is built from the registry surface (which owns the static
            // handshake) and then re-graded against the PRODUCTION contract under the estimate
            // authority SC-18093 requires of an uncalibrated optimized rung.
            let surface = weights_free_contract(provider, &spec).unwrap();
            let mut fixture =
                registered_fixture(&spec, &surface, MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .remove(0);
            assert_eq!(fixture.context.mode, MemoryMode::TextToImage, "{provider}");
            assert!(!fixture.context.has_phases, "{provider}");
            assert!(fixture.request.features.phases.is_none(), "{provider}");
            let mut reference =
                registered_fixture(&spec, &surface, MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .remove(1);
            assert_eq!(
                reference.context.mode,
                MemoryMode::ImageToImage,
                "{provider}"
            );
            assert!(!reference.context.has_phases, "{provider}");
            assert!(reference.request.features.phases.is_none(), "{provider}");
            reference.context.optimization_authority = MemoryOptimizationAuthority::Estimated;
            assert_eq!(
                safety_check(&spec, &production, &reference.context),
                MemorySafetyDecision::Accept,
                "{provider} ordinary img2img"
            );
            fixture.context.optimization_authority = MemoryOptimizationAuthority::Estimated;
            assert_eq!(
                safety_check(&spec, &production, &fixture.context),
                MemorySafetyDecision::Accept,
                "{provider}"
            );

            let mut handle = registered_prepare_execution(&spec, &production, &fixture.context)
                .unwrap()
                .unwrap_or_else(|| panic!("{provider} must open a rung-4 execution handle"));
            handle.apply_to_request(&mut fixture.request).unwrap();

            // Reachability, not declaration: the request the scope wrote must drive the engine's
            // own window/tiling/attention consumers.
            let memory = fixture.request.memory.expect("configured memory controls");
            assert!(memory.stream_transformer_blocks, "{provider}");
            assert!(memory.stage_residency, "{provider}");
            assert_eq!(
                transformer_window(&fixture.request).unwrap(),
                Some(TRANSFORMER_WINDOW_SIZE as usize),
                "{provider}"
            );
            assert!(
                decode_tiling(&fixture.request).unwrap().is_some(),
                "{provider}"
            );
            assert_ne!(
                attention_plan(&fixture.request).budget,
                AttentionBudget::UNBOUNDED,
                "{provider} must bound attention when the scope engages rung 3"
            );
            handle
                .finish(mlx_gen::gen_core::MemoryRunOutcome::Complete)
                .unwrap();
        }
    }

    /// Dense header fixture with zero-element tensors and no payload. The packed fixture below
    /// contains actual tiny affine-code and scale shapes for the shared header validator.
    fn write_header_only_safetensors(path: &std::path::Path, names: &[&str]) {
        let mut header = serde_json::Map::new();
        for name in names {
            header.insert(
                (*name).to_owned(),
                serde_json::json!({ "dtype": "BF16", "shape": [0], "data_offsets": [0, 0] }),
            );
        }
        let encoded = serde_json::to_vec(&header).unwrap();
        let mut bytes = (encoded.len() as u64).to_le_bytes().to_vec();
        bytes.extend(encoded);
        std::fs::write(path, bytes).unwrap();
    }

    fn write_packed_safetensors(path: &std::path::Path, bits: usize) {
        let columns = 64 * bits / 32;
        let code_bytes = columns * 4;
        let header = serde_json::json!({
            "blocks.0.proj.weight": {"dtype":"U32", "shape":[1,columns], "data_offsets":[0,code_bytes]},
            "blocks.0.proj.scales": {"dtype":"BF16", "shape":[1,1], "data_offsets":[code_bytes,code_bytes+2]},
            "blocks.0.proj.biases": {"dtype":"BF16", "shape":[1,1], "data_offsets":[code_bytes+2,code_bytes+4]},
        });
        let encoded = serde_json::to_vec(&header).unwrap();
        let mut bytes = (encoded.len() as u64).to_le_bytes().to_vec();
        bytes.extend(encoded);
        bytes.resize(bytes.len() + code_bytes + 4, 0);
        std::fs::write(path, bytes).unwrap();
    }

    /// One shipped SceneWorks turnkey tier directory, at the exact HF-cache path
    /// `artifact_inventory::SHIPPED_TURNKEYS` pins for `provider_id`.
    fn turnkey_fixture(provider_id: &str, tier: &str) -> (tempfile::TempDir, std::path::PathBuf) {
        let (_, repository, revision) = crate::artifact_inventory::SHIPPED_TURNKEYS
            .iter()
            .find(|(id, _, _)| *id == provider_id)
            .unwrap();
        let temp = tempfile::tempdir().unwrap();
        let root = temp
            .path()
            .join(format!("models--SceneWorks--{repository}"))
            .join("snapshots")
            .join(revision)
            .join(tier);
        for component in [
            "transformer",
            "text_encoder",
            "text_encoder_2",
            "text_encoder_3",
            "vae",
        ] {
            std::fs::create_dir_all(root.join(component)).unwrap();
        }
        let packed = matches!(tier, "q4" | "q8");
        let transformer = root.join("transformer/diffusion_pytorch_model.safetensors");
        if packed {
            write_packed_safetensors(&transformer, if tier == "q4" { 4 } else { 8 });
        } else {
            write_header_only_safetensors(&transformer, &["blocks.0.proj.weight"]);
        }
        let config = if packed {
            serde_json::json!({ "quantization": { "bits": if tier == "q4" { 4 } else { 8 }, "group_size": 64 } })
        } else {
            serde_json::json!({})
        };
        std::fs::write(
            root.join("transformer/config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        (temp, root)
    }

    fn turnkey_spec(root: &std::path::Path, quant: Option<mlx_gen::Quant>) -> LoadSpec {
        // The worker's MLX still-image shape: Resident + EagerMaterialization are the `LoadSpec`
        // defaults and it never overrides either (`image_jobs/base.rs`, no `memory_route_registry`
        // rule and no `mlx.memoryStrategyContract` for sd3), with the load quant settled onto the
        // resolved tier subdir.
        let mut spec = LoadSpec::new(mlx_gen::WeightsSource::Dir(root.to_path_buf()));
        if let Some(quant) = quant {
            spec = spec.with_quant(quant);
        }
        spec
    }

    #[test]
    fn prepacked_window_admission_matches_the_requested_quantized_artifact() {
        for provider in PROVIDERS {
            for (tier, quant, wrong) in [
                ("q4", mlx_gen::Quant::Q4, mlx_gen::Quant::Q8),
                ("q8", mlx_gen::Quant::Q8, mlx_gen::Quant::Q4),
            ] {
                let (_temp, root) = turnkey_fixture(provider, tier);
                let matching = streamable_spec(&root).with_quant(quant);
                assert!(
                    crate::artifact_inventory::stream_inventory(provider, &matching)
                        .unwrap()
                        .is_some()
                );
                assert_eq!(
                    contract_for(provider, &matching)
                        .unwrap()
                        .capability(MemoryStrategy::BoundedTransformerResidency)
                        .unwrap()
                        .support,
                    MemoryStrategySupport::Implemented
                );
                let crossed = streamable_spec(&root).with_quant(wrong);
                assert!(
                    crate::artifact_inventory::stream_inventory(provider, &crossed)
                        .unwrap()
                        .is_none()
                );
                assert_eq!(
                    contract_for(provider, &crossed)
                        .unwrap()
                        .capability(MemoryStrategy::BoundedTransformerResidency)
                        .unwrap()
                        .support,
                    MemoryStrategySupport::Missing
                );
            }
        }
    }

    /// sc-22730 (epic sc-22723, E1 measurable / E4 production loader): every shipped SD3.5 turnkey
    /// tier the worker can load publishes its route's production calibration identity, under the
    /// worker's own load shape and under the staged/deferred one, so a memory anchor has something
    /// to bind. Nine cells (three routes x three tiers) had none before.
    ///
    /// *Mutations this kills:* restoring `calibrated.then(…)` (every turnkey goes back to `None`);
    /// keying the string on the offload policy or the load shape (the six specs below would
    /// disagree); DROPPING the tier from the key (the nine strings collapse to three and the
    /// distinctness assert fails); replaying one route's string on another; publishing the
    /// weights-free registry string in production; and dropping the artifact proof — the last two
    /// blocks load a dense turnkey with a quant knob and a packed turnkey at the wrong tier, both of
    /// which are runtime requantizations no anchor measured.
    #[test]
    fn every_shipped_turnkey_tier_publishes_its_routes_production_identity() {
        let mut published = std::collections::BTreeSet::new();
        for provider in PROVIDERS {
            let weights_free = format!(
                "{STATIC_BEHAVIOR_FINGERPRINT}-{}",
                provider.replace('_', "-")
            );
            for (tier, quant) in [
                ("bf16", None),
                ("q4", Some(mlx_gen::Quant::Q4)),
                ("q8", Some(mlx_gen::Quant::Q8)),
            ] {
                let expected = production_calibration_fingerprint(provider, quant, false).unwrap();
                assert!(expected.contains(tier), "{provider} {tier}: {expected}");
                assert_ne!(expected, weights_free);
                assert_ne!(expected, MEMORY_CALIBRATION_FINGERPRINT);
                let (_temp, root) = turnkey_fixture(provider, tier);
                assert_eq!(
                    crate::artifact_inventory::shipped_turnkey_tier(
                        provider,
                        &turnkey_spec(&root, quant)
                    )
                    .unwrap(),
                    Some(quant),
                );
                for (offload, load_shape) in [
                    (OffloadPolicy::Resident, LoadShape::EagerMaterialization),
                    (
                        OffloadPolicy::Sequential,
                        LoadShape::DeferredMaterialization,
                    ),
                ] {
                    let spec = turnkey_spec(&root, quant)
                        .with_offload_policy(offload)
                        .with_load_shape(load_shape);
                    let contract = contract_for(provider, &spec).unwrap();
                    let identity = contract.calibration.as_ref().unwrap_or_else(|| {
                        panic!("{provider} {tier} {load_shape:?} publishes none")
                    });
                    assert_eq!(identity.fingerprint, expected, "{provider} {tier}");
                    assert_eq!(identity.load_shape, load_shape);
                    assert!(contract.conformance_errors().is_empty());
                }

                // The request knob never outranks the artifact: every tier the snapshot is NOT.
                for wrong in [None, Some(mlx_gen::Quant::Q4), Some(mlx_gen::Quant::Q8)] {
                    if wrong == quant {
                        continue;
                    }
                    assert!(
                        contract_for(provider, &turnkey_spec(&root, wrong))
                            .unwrap()
                            .calibration
                            .is_none(),
                        "{provider} {tier} must publish nothing for a {wrong:?} load quant"
                    );
                }

                // Another route's artifact is not this route's cell.
                for other in PROVIDERS.into_iter().filter(|other| *other != provider) {
                    assert!(
                        crate::artifact_inventory::shipped_turnkey_tier(
                            other,
                            &turnkey_spec(&root, quant)
                        )
                        .unwrap()
                        .is_none(),
                        "{other} must not claim {provider}'s turnkey"
                    );
                }
                assert!(
                    published.insert(expected.clone()),
                    "{provider} {tier} repeats another cell's identity: {expected}"
                );
            }
        }
        // Nine distinct strings: three routes x three tiers. A route-only key collapses this to 3.
        assert_eq!(published.len(), PROVIDERS.len() * 3);
    }

    /// sc-22730 review (blocker): the calibrated arm is NOT a short-circuit ahead of the tier proof.
    /// The content-pinned SC-15522 snapshot is dense — `artifact_inventory::FILES` names no
    /// `.scales` tensor — so its tier is `bf16`, and a `quantize = Some(_)` load of it is a runtime
    /// requantization (`crate::model::load_heavy` quantizes dense at load) that the bf16 evidence
    /// never measured. It must publish nothing, and it must not fall back to a turnkey string
    /// either.
    ///
    /// *Mutation this kills:* restoring `if calibrated { return Some(MemoryCalibrationIdentity::
    /// new(MEMORY_CALIBRATION_FINGERPRINT, spec.load_shape)) }` ahead of the tier proof — both quant
    /// knobs then publish the bf16-measured string.
    #[test]
    fn the_calibrated_arm_withholds_the_measured_identity_under_a_quant_knob() {
        let temp = tempfile::tempdir().unwrap();
        let identity = production_calibration_identity(
            crate::MODEL_ID,
            &turnkey_spec(temp.path(), None),
            true,
        )
        .expect("the dense content-pinned snapshot at its own bf16 tier is the one cell");
        assert_eq!(identity.fingerprint, MEMORY_CALIBRATION_FINGERPRINT);
        for quant in [mlx_gen::Quant::Q4, mlx_gen::Quant::Q8] {
            assert!(
                production_calibration_identity(
                    crate::MODEL_ID,
                    &turnkey_spec(temp.path(), Some(quant)),
                    true
                )
                .is_none(),
                "a {quant:?} load of the dense content-pinned snapshot requantizes at load and \
                 must publish nothing"
            );
            assert!(
                production_calibration_fingerprint(crate::MODEL_ID, Some(quant), true).is_none(),
                "a calibrated {quant:?} cell must not borrow the turnkey table's string"
            );
        }
        // The measured string is reachable only from the Large calibrated bf16 cell.
        for provider in [crate::TURBO_MODEL_ID, crate::MEDIUM_MODEL_ID] {
            assert!(
                production_calibration_fingerprint(provider, None, true).is_none(),
                "{provider} has no calibrated cell"
            );
        }
    }

    /// sc-22730 review (minor): a self-inconsistent or unparseable `transformer/config.json` at a
    /// pinned turnkey path WITHHOLDS the identity rather than failing the LOAD —
    /// `crate::model::load_heavy` propagates `contract_for`'s error, so an escaping error turns a
    /// loadable snapshot into a refused one. `artifact_inventory::shipped_turnkey_tier` keeps the
    /// hard error for callers that want it.
    ///
    /// *Mutation this kills:* `shipped_turnkey_tier(..).ok().flatten()?` -> `.unwrap().flatten()?`
    /// (the error escapes and `contract_for` never returns a contract at all).
    #[test]
    fn an_inconsistent_turnkey_marker_withholds_the_identity_without_failing_the_load() {
        // The path names q4 but the tensors on disk are dense: the two proofs disagree.
        let (_disagree_temp, disagreeing) = turnkey_fixture(crate::MODEL_ID, "q4");
        write_header_only_safetensors(
            &disagreeing.join("transformer/diffusion_pytorch_model.safetensors"),
            &["blocks.0.proj.weight"],
        );
        // Both are packed but the declared Q4 would otherwise admit a real Q8 tensor layout.
        let (_crossed_temp, crossed) = turnkey_fixture(crate::MODEL_ID, "q4");
        write_packed_safetensors(
            &crossed.join("transformer/diffusion_pytorch_model.safetensors"),
            8,
        );
        // The marker itself does not parse.
        let (_unparseable_temp, unparseable) = turnkey_fixture(crate::TURBO_MODEL_ID, "q8");
        std::fs::write(unparseable.join("transformer/config.json"), b"{ not json").unwrap();

        for (label, provider, root, quant) in [
            (
                "dense tensors under a q4 path",
                crate::MODEL_ID,
                &disagreeing,
                mlx_gen::Quant::Q4,
            ),
            (
                "Q8 tensor headers under a Q4 manifest",
                crate::MODEL_ID,
                &crossed,
                mlx_gen::Quant::Q4,
            ),
            (
                "unparseable quantization marker",
                crate::TURBO_MODEL_ID,
                &unparseable,
                mlx_gen::Quant::Q8,
            ),
        ] {
            let spec = turnkey_spec(root, Some(quant));
            assert!(
                crate::artifact_inventory::shipped_turnkey_tier(provider, &spec).is_err(),
                "{label}: artifact_inventory keeps its hard error"
            );
            let contract = contract_for(provider, &spec)
                .unwrap_or_else(|error| panic!("{label} must not fail the load: {error}"));
            assert!(
                contract.calibration.is_none(),
                "{label} must publish no calibration identity"
            );
            assert!(
                crate::artifact_inventory::stream_inventory(provider, &spec)
                    .unwrap()
                    .is_none(),
                "{label} must not attach a packed window"
            );
            assert!(contract.conformance_errors().is_empty(), "{label}");
        }
    }

    #[test]
    fn only_the_content_pinned_large_artifact_binds_the_measured_fingerprint() {
        let snapshot = transformer_snapshot();
        let spec = streamable_spec(snapshot.path());
        for provider in PROVIDERS {
            let contract = contract_for(provider, &spec).unwrap();
            assert!(
                contract.calibration.is_none(),
                "{provider} must not present measured calibration for an unpinned snapshot"
            );
        }
        // The exact admission is keyed on the SC-15522 revision component, so no temp directory can
        // ever satisfy it — including one that names the Large provider.
        assert!(
            crate::artifact_inventory::calibrated_inventory(crate::MODEL_ID, &spec)
                .unwrap()
                .is_none()
        );
        for provider in [crate::TURBO_MODEL_ID, crate::MEDIUM_MODEL_ID] {
            assert!(
                crate::artifact_inventory::calibrated_inventory(provider, &spec)
                    .unwrap()
                    .is_none(),
                "{provider} must never reach the Large content pin"
            );
        }
    }

    #[test]
    fn structural_admission_fails_closed_on_every_unstreamable_axis_and_on_mutation() {
        let snapshot = transformer_snapshot();
        let good = streamable_spec(snapshot.path());
        let inventory = crate::artifact_inventory::stream_inventory(crate::MEDIUM_MODEL_ID, &good)
            .unwrap()
            .expect("a stable transformer subtree is admissible");
        assert!(!inventory.is_calibrated());
        inventory.ensure_unchanged().unwrap();
        std::fs::write(
            snapshot
                .path()
                .join("transformer/diffusion_pytorch_model.safetensors"),
            b"a different checkpoint entirely",
        )
        .unwrap();
        assert!(
            inventory.ensure_unchanged().is_err(),
            "a transformer file replaced under an admitted window must fail closed"
        );

        let empty = tempfile::tempdir().unwrap();
        let no_transformer = streamable_spec(empty.path());
        // A single-file source is refused earlier still: SD3.5 needs the diffusers multi-component
        // tree, so the per-component footprint rejects it before any rung is considered.
        let single_file = LoadSpec::new(mlx_gen::WeightsSource::File(
            snapshot.path().join("transformer/config.json"),
        ))
        .with_offload_policy(OffloadPolicy::Sequential)
        .with_load_shape(LoadShape::DeferredMaterialization);
        for provider in PROVIDERS {
            assert!(
                crate::artifact_inventory::stream_inventory(provider, &single_file)
                    .unwrap()
                    .is_none(),
                "{provider}: a single-file source must not admit the block window"
            );
            assert!(
                contract_for(provider, &single_file).is_err(),
                "{provider}: a single-file source is not a loadable SD3.5 route at all"
            );
        }

        let mut cases = vec![
            ("no transformer subtree", no_transformer),
            (
                "resident policy",
                streamable_spec(snapshot.path()).with_offload_policy(OffloadPolicy::Resident),
            ),
            (
                "eager shape",
                streamable_spec(snapshot.path()).with_load_shape(LoadShape::EagerMaterialization),
            ),
            (
                "requested runtime quantization on an unproven dense source",
                streamable_spec(snapshot.path()).with_quant(mlx_gen::Quant::Q4),
            ),
        ];
        let mut control = streamable_spec(snapshot.path());
        control.control = Some(mlx_gen::WeightsSource::File("/control.safetensors".into()));
        cases.push(("control overlay", control));
        let mut adapters = streamable_spec(snapshot.path());
        adapters.adapters.push(mlx_gen::AdapterSpec {
            path: "/lora.safetensors".into(),
            scale: 1.0,
            kind: mlx_gen::AdapterKind::Lora,
            pass_scales: None,
            moe_expert: None,
        });
        cases.push(("adapter overlay", adapters));

        for (label, spec) in cases {
            for provider in PROVIDERS {
                assert!(
                    crate::artifact_inventory::stream_inventory(provider, &spec)
                        .unwrap()
                        .is_none(),
                    "{provider}: {label} must not admit the block window"
                );
                let contract = contract_for(provider, &spec).unwrap();
                assert_eq!(
                    contract
                        .capability(MemoryStrategy::BoundedTransformerResidency)
                        .unwrap()
                        .support,
                    MemoryStrategySupport::Missing,
                    "{provider}: {label}"
                );
            }
        }
    }

    #[test]
    fn the_block_window_materializes_each_variants_own_topology() {
        use crate::config::Sd3Variant;

        let snapshot = transformer_snapshot();
        let spec = streamable_spec(snapshot.path());
        for (variant, blocks, heads, dual_blocks) in [
            (Sd3Variant::Large, LARGE_NUM_LAYERS, 38, 0),
            (Sd3Variant::LargeTurbo, LARGE_NUM_LAYERS, 38, 0),
            (Sd3Variant::Medium, MEDIUM_NUM_LAYERS, 24, 13),
        ] {
            let inventory = crate::artifact_inventory::stream_inventory(variant.id(), &spec)
                .unwrap()
                .unwrap();
            let arch = variant.arch();
            let stream = crate::residency::Sd3BlockStream::new(inventory, arch, None);
            assert_eq!(stream.blocks(), blocks, "{}", variant.id());
            assert_eq!(arch.num_heads, heads, "{}", variant.id());
            assert_eq!(
                (0..blocks)
                    .filter(|index| arch.is_dual_attention_block(*index))
                    .count(),
                dual_blocks,
                "{} must rebuild its own MMDiT-X dual-attention blocks",
                variant.id()
            );
            // SD3.5 has no RoPE: the window carries only per-head qk-RMSNorm, which is applied
            // inside the attention after the BHSD reshape and so needs the variant's own head
            // count to reconstruct a block.
            assert_eq!(arch.hidden(), heads * arch.head_dim, "{}", variant.id());
        }
    }

    #[test]
    fn unsupported_ladder_points_are_refused_for_every_variant() {
        let snapshot = transformer_snapshot();
        let spec = streamable_spec(snapshot.path());
        for provider in PROVIDERS {
            let production = contract_for(provider, &spec).unwrap();
            let surface = weights_free_contract(provider, &spec).unwrap();
            let base =
                registered_fixture(&spec, &surface, MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .remove(0)
                    .context;

            // Without explicit estimate authority an uncalibrated optimized rung is inadmissible.
            assert!(
                matches!(
                    safety_check(&spec, &production, &base),
                    MemorySafetyDecision::Reject { .. }
                ),
                "{provider}: calibrated authority must not survive against an uncalibrated contract"
            );

            let accepted = {
                let mut context = base.clone();
                context.optimization_authority = MemoryOptimizationAuthority::Estimated;
                context
            };
            assert_eq!(
                safety_check(&spec, &production, &accepted),
                MemorySafetyDecision::Accept,
                "{provider}"
            );

            // Mutate each ladder point INDIVIDUALLY: an all-at-once mutation would only prove the
            // set is guarded, not each member.
            let mutations: [LadderPointMutation; 6] = [
                ("decode tile edge", |context| {
                    context.selection.parameters.decode_tile_edge = Some(1024);
                }),
                ("decode overlap", |context| {
                    context.selection.parameters.decode_overlap = Some(64);
                }),
                ("attention chunk size", |context| {
                    context.selection.parameters.attention_chunk_size = Some(7);
                }),
                ("transformer window size", |context| {
                    context.selection.parameters.transformer_window_size = Some(2);
                }),
                ("transformer window component", |context| {
                    context.selection.parameters.transformer_window_component =
                        Some(TransformerComponent::TextEncoder);
                }),
                ("PiD decode", |context| {
                    context.use_pid = true;
                }),
            ];
            for (label, mutate) in mutations {
                let mut context = accepted.clone();
                mutate(&mut context);
                assert!(
                    matches!(
                        safety_check(&spec, &production, &context),
                        MemorySafetyDecision::Reject { .. }
                    ),
                    "{provider}: {label} outside the declared domain must be refused"
                );
                assert!(
                    registered_prepare_execution(&spec, &production, &context).is_err(),
                    "{provider}: {label} must not open an execution handle"
                );
            }
        }
    }

    #[test]
    fn unknown_providers_are_refused_by_both_contract_factories() {
        let spec = streamable_spec(std::path::Path::new("/nonexistent"));
        assert!(weights_free_contract("sd3_5_imaginary", &spec).is_err());
        assert!(contract_for("sd3_5_imaginary", &spec).is_err());
    }

    #[test]
    fn overlays_fail_closed_for_quality_sensitive_rungs() {
        let spec = LoadSpec::new(mlx_gen::WeightsSource::Dir("/nonexistent".into()))
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(LoadShape::DeferredMaterialization)
            .with_control(mlx_gen::WeightsSource::File("/nonexistent/control".into()));
        let contract = weights_free_contract(crate::MODEL_ID, &spec).unwrap();
        assert_eq!(
            contract
                .capability(MemoryStrategy::BoundedDecode)
                .unwrap()
                .support,
            MemoryStrategySupport::Missing
        );
        assert_eq!(
            contract
                .capability(MemoryStrategy::BoundedAttention)
                .unwrap()
                .support,
            MemoryStrategySupport::Missing
        );
        assert_eq!(
            contract
                .capability(MemoryStrategy::BoundedTransformerResidency)
                .unwrap()
                .support,
            MemoryStrategySupport::Missing
        );
    }
}

/// sc-27307: every production calibration fingerprint this family can publish, pinned byte for
/// byte across the move to a [`mlx_gen::gen_core::MemoryFingerprintTable`].
#[cfg(test)]
mod fingerprint_pin_tests {
    use super::*;

    #[test]
    fn production_calibration_fingerprints_are_pinned() {
        let mut seen = Vec::new();
        for calibrated in [false, true] {
            for provider in [
                crate::MODEL_ID,
                crate::TURBO_MODEL_ID,
                crate::MEDIUM_MODEL_ID,
                "not_sd3",
            ] {
                for quant in [
                    None,
                    Some(mlx_gen::Quant::Q4),
                    Some(mlx_gen::Quant::Q8),
                    Some(mlx_gen::Quant::Nvfp4),
                ] {
                    seen.push(production_calibration_fingerprint(
                        provider, quant, calibrated,
                    ));
                }
            }
        }
        let some = |s: &str| Some(s.to_owned());
        let mut expected = vec![
            some("sd3-5-large-bf16-mlx-shared-ladder-v1"),
            some("sd3-5-large-q4-mlx-shared-ladder-v1"),
            some("sd3-5-large-q8-mlx-shared-ladder-v1"),
            None,
            some("sd3-5-large-turbo-bf16-mlx-shared-ladder-v1"),
            some("sd3-5-large-turbo-q4-mlx-shared-ladder-v1"),
            some("sd3-5-large-turbo-q8-mlx-shared-ladder-v1"),
            None,
            some("sd3-5-medium-bf16-mlx-shared-ladder-v1"),
            some("sd3-5-medium-q4-mlx-shared-ladder-v1"),
            some("sd3-5-medium-q8-mlx-shared-ladder-v1"),
            None,
            None,
            None,
            None,
            None,
        ];
        expected.push(some("sd3-5-large-bf16-mlx-shared-ladder-2026-08-03-v1"));
        expected.extend(std::iter::repeat_n(None, 15));
        assert_eq!(seen, expected);
    }
}
