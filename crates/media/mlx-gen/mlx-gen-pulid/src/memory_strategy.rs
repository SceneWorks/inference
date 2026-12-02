//! Shared image-memory ladder for the bespoke PuLID-FLUX MLX route.
//!
//! ## Envelope vs. structure in the request route gate (sc-20569 twin)
//!
//! The route gate carries two kinds of clause and they must not be confused — the same distinction
//! SC-20569 established for mlx-gen-sensenova (PR #699) and PR #700 mirrored into mlx-gen-flux. A
//! **structural** clause (the loaded mode/reference/overlay match, PiD requested without a loaded
//! PiD overlay, request phases) states what THIS loaded route can do at all — no authority changes
//! that — and stays fail-closed unconditionally. The **envelope** clause (the calibrated-geometry
//! block) states what the `2026-08-04` PuLID-FLUX Q4 campaign MEASURED: 1024x1024, batch 1, one
//! frame. That is a statement about which evidence exists, not about what the engine can render.
//!
//! The PuLID descriptor accepts `256..=2048` per side, and the SceneWorks image lane deliberately
//! does NOT enforce a model's advertised `limits.resolutions` (sc-12384): `ImageRequest` only
//! sanity-clamps `width`/`height` to `256..=4096` and hands them to the engine as-is, so any
//! API/MCP caller may name an off-cell but engine-legal geometry for a `pulid_flux_dev`
//! `character_image` job. This clause fired on ANY optimized-rung selection regardless of
//! authority, so such a request was hard-refused instead of being admitted on the caller's
//! estimate. Only a context that also claims measured evidence
//! (`optimization_authority == Calibrated`) is held to the measured cell; an `Estimated` claim —
//! exactly what `AdmissionPath::Legacy` in the SceneWorks fit gate carries for an out-of-envelope
//! request — must degrade to that legacy/estimated admission instead of refusing.
//!
//! Every clause inside the route gate therefore builds a `CoreError::Msg`, not
//! `CoreError::Unsupported`. `standard_memory_strategy_safety_check` stringifies a route-gate error
//! into `MemorySafetyDecision::Reject` immediately (`error.to_string()`), so nothing downstream can
//! read the type, while `begin_with` types the surviving string as `Unsupported` once at the
//! request boundary. Building `Unsupported` inside the closure too doubled the prefix into
//! `unsupported: unsupported: …` — the same secondary defect SC-20569 fixed in mlx-gen-sensenova.

use std::path::{Path, PathBuf};

#[allow(unused_imports)]
use mlx_gen::gen_core::{
    standard_registered_safety_check, ArtifactSeal, ComponentLifetimes, Error as CoreError,
    MemoryBehaviorFixture, MemoryBehaviorRoute, MemoryCalibrationIdentity, MemoryComponentKind,
    MemoryComponentResidency, MemoryFingerprintPin, MemoryFingerprintTable, MemoryFormulaKind,
    MemoryFormulaVariable, MemoryMode, MemoryNumericTier, MemoryOptimizationAuthority,
    MemoryPrerequisiteScope, MemoryProfileGates, MemoryProviderContract, MemoryRequestScope,
    MemoryResidentComponent, MemoryRunContext, MemoryRunHandle, MemorySafetyDecision,
    MemoryStrategy, ProviderMemoryProfile, ResidentRequestMemory, Result as CoreResult,
    RouteAttentionMemorySpec, RouteBlockStackMemorySpec, RouteCalibrationSource,
    RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule, RouteFormulaEnvelopeMode,
    RouteMemoryArchitectureSpec, RouteMemoryBackendSpec, RouteMemoryContractSpec,
    RouteMemoryDerivationMode, RouteMemoryFormulaSpec, RouteMemoryLoadRules,
    RouteMemoryRuntimeFacts, RouteMemorySurfaceUniverse, RouteOverlayDirRule, RoutePhaseFactsSpec,
    RoutePrerequisiteEdge, RoutePrerequisiteEmission, RouteStagedResidencyMode,
    RouteStaticArchitectureFacts, RouteSynchronizedPhaseRelease, RouteWindowOverlayPolicy,
    RouteWindowSequentialOffload, StagedWeightSchedule, TransformerComponent,
};
use mlx_gen::{LoadSpec, WeightsSource};

pub const MEMORY_CALIBRATION_FINGERPRINT: &str =
    "pulid-flux-dev-q4-mlx-shared-ladder-2026-08-04-v1";
/// Source-owned weights-free behavior identity. Version route/fixture semantics here without
/// restamping the real-weight calibration above.
const STATIC_CALIBRATION: &str = "pulid-flux-static-registry-behavior-v2";

/// Production calibration identity of the PuLID-FLUX route, keyed on the loaded FLUX.1-dev
/// backbone tier (sc-22726, epic sc-22723 E1/E4).
///
/// The route rides the FLUX.1-dev backbone, so its identity follows the backbone's per-tier
/// scheme: the measured `2026-08-04` Q4 key [`MEMORY_CALIBRATION_FINGERPRINT`] is returned
/// unchanged for q4, and every other shipped tier is `pulid-flux-dev-<tier>-mlx-shared-ladder-v1`.
/// Like the backbone's, it is independent of `OffloadPolicy` and `LoadShape` — the worker's
/// `character_image` load is `Resident + EagerMaterialization`. `None` only when the backbone
/// itself has no base cell (a non-bf16 precision, a foreign tier, or an extra overlay beside the
/// identity stack).
///
/// This is the (tier) table for the request knob; `adapt` publishes it only when the backbone's
/// production contract published its own identity, which is where the tier is proven against the
/// loaded snapshot's markers and packed content (a dense snapshot requantized at load time gets
/// no backbone identity and therefore no PuLID identity either).
pub fn production_calibration_fingerprint(spec: &LoadSpec) -> Option<String> {
    let base = backbone_spec(spec);
    if !mlx_gen_flux::memory_strategy::has_base_cell(mlx_gen_flux::FLUX1_DEV_ID, &base) {
        return None;
    }
    let tier = mlx_gen_flux::memory_strategy::calibration_tier_label(&base)?;
    Some(MEMORY_PROFILE.fingerprint?.render("flux-dev", tier))
}

pub const ATTENTION_CHUNK_SIZE: u32 = mlx_gen_flux::memory_strategy::ATTENTION_CHUNK_SIZE;
pub const DECODE_TILE_EDGES: &[u32] = mlx_gen_flux::memory_strategy::DECODE_TILE_EDGES;
pub const DECODE_OVERLAP: u32 = mlx_gen_flux::memory_strategy::DECODE_OVERLAP;

const EXPECTED: &[&str] = &[
    "92c41c3af322b02e58e1b32842e4601e08c8f16ec1fe80089dbe957df510f51d",
    "69417ca25d214f5e93704475f3e2a7e235fd1f1bf4a5acdf3f39ec69b51513cd",
    "7b40147a85771139e70a8d9fe6be27ffcf32f4c911770ef24b5b05c29f534eda",
    "9deff2fef8fe1b3e357a99c01f28cc478dd8acbeab0d3749d252f6d69990ee39",
    "c6b6f092ab266b13593ae0fbbc21c4546877577f6b1d2ae707f25d62ee767cac",
];

fn path(source: &WeightsSource) -> &Path {
    match source {
        WeightsSource::File(path) | WeightsSource::Dir(path) => path,
    }
}

fn identity_paths(spec: &LoadSpec) -> CoreResult<Vec<PathBuf>> {
    let identity = spec.identity.as_ref().ok_or_else(|| {
        CoreError::Unsupported("pulid_flux: exact contract requires identity weights".into())
    })?;
    let encoder = identity
        .encoder
        .as_ref()
        .ok_or_else(|| CoreError::Unsupported("pulid_flux: missing identity encoder".into()))?;
    let eva = identity
        .eva
        .as_ref()
        .ok_or_else(|| CoreError::Unsupported("pulid_flux: missing EVA tower".into()))?;
    let face = identity
        .face_dir
        .as_ref()
        .ok_or_else(|| CoreError::Unsupported("pulid_flux: missing face_dir".into()))?;
    Ok(vec![
        path(encoder).into(),
        path(eva).into(),
        path(face).join("scrfd_10g.safetensors"),
        path(face).join("arcface_iresnet100.safetensors"),
        path(face).join("bisenet_parsing.safetensors"),
    ])
}

#[derive(Clone)]
pub(crate) struct IdentityArtifactInventory {
    /// Each identity artifact's configured path and its shared [`ArtifactSeal`], whose content
    /// digest was proven once at admission.
    files: Vec<(PathBuf, ArtifactSeal)>,
    bytes: u64,
    exact_calibration: bool,
}

impl IdentityArtifactInventory {
    pub(crate) fn bytes(&self) -> u64 {
        self.bytes
    }

    pub(crate) fn is_exact_calibration(&self) -> bool {
        self.exact_calibration
    }

    /// Cheap replacement check of every admitted artifact: entry, parent chain, resolution and
    /// target (including `ctime`, which any content write moves). Content is not re-read.
    pub(crate) fn ensure_unchanged(&self) -> CoreResult<()> {
        for (path, seal) in &self.files {
            seal.ensure_unchanged().map_err(|error| {
                CoreError::Unsupported(format!(
                    "pulid_flux: pinned identity artifact changed after admission: {}: {error}",
                    path.display()
                ))
            })?;
        }
        Ok(())
    }
}

/// Whether the loader materializes each `identity_paths` entry as f32, in that exact order:
/// PuLID encoder, EVA tower, SCRFD, ArcFace, BiSeNet.
///
/// `load_pulid_flux` does `pulid.cast_all(Dtype::Float32)` on the encoder and `load_eva` does the
/// same for the EVA tower (`pulid_flux.rs`), while the three face models are handed to
/// `FaceAnalysis` with no cast at all and therefore stay at their stored width. Pricing all five
/// from `metadata().len()` underprices the first two by exactly 2x whenever the artifact ships
/// f16/bf16 — the same defect class sc-15839 fixed for the SDXL VAE, whose
/// `resolve_vae_weight_file` doc names `ResidentProjection::Float32` as the remedy.
const IDENTITY_MATERIALIZED_AS_F32: [bool; 5] = [true, true, false, false, false];

/// Bytes one admitted identity artifact occupies on device, at the width the loader materializes
/// it in rather than the width it is stored in.
fn materialized_identity_bytes(path: &Path, upcast_to_f32: bool) -> CoreResult<u64> {
    let projection = if upcast_to_f32 {
        mlx_gen::asset_facts::ResidentProjection::Float32
    } else {
        mlx_gen::asset_facts::ResidentProjection::Stored
    };
    mlx_gen::asset_facts::projected_safetensors_bytes(path, |_| projection)
}

pub(crate) fn admitted_identity_inventory(
    spec: &LoadSpec,
) -> CoreResult<IdentityArtifactInventory> {
    let mut bytes = 0_u64;
    let mut exact_calibration = true;
    let files = identity_paths(spec)?
        .into_iter()
        .zip(EXPECTED.iter().copied())
        .zip(IDENTITY_MATERIALIZED_AS_F32)
        .map(|((path, expected), upcast_to_f32)| {
            let seal = ArtifactSeal::pin(&path).map_err(|error| {
                CoreError::Unsupported(format!(
                    "pulid_flux: pin {} during admission: {error}",
                    path.display()
                ))
            })?;
            Ok((path, seal, expected, upcast_to_f32))
        })
        .collect::<CoreResult<Vec<_>>>()?;
    for (_, seal, expected, upcast_to_f32) in &files {
        exact_calibration &= seal
            .content_sha256_hex()
            .is_some_and(|digest| digest == *expected);
        bytes = bytes.saturating_add(materialized_identity_bytes(
            seal.canonical_target_path(),
            *upcast_to_f32,
        )?);
    }
    let inventory = IdentityArtifactInventory {
        files: files
            .into_iter()
            .map(|(path, seal, _, _)| (path, seal))
            .collect(),
        bytes,
        exact_calibration,
    };
    // Header reads above must not have raced a replacement of the sealed files.
    inventory.ensure_unchanged()?;
    Ok(inventory)
}

pub(crate) fn backbone_spec(spec: &LoadSpec) -> LoadSpec {
    let mut base = spec.clone();
    base.identity = None;
    base
}

/// Provider-local identity of the typed resident identity stack (EVA-CLIP, IDFormer and the face
/// models). Stable across loads: the route holds exactly one such stack.
pub(crate) const IDENTITY_COMPONENT_ID: &str = "pulid_identity_stack";

const PULID_DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
const PULID_ATTENTION_CHUNKS: &[u32] = &[ATTENTION_CHUNK_SIZE];
const PULID_WINDOW_SIZES: &[u32] = &[mlx_gen_flux::memory_strategy::TRANSFORMER_WINDOW_SIZE];
const PULID_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];
const PULID_PREREQUISITES: &[RoutePrerequisiteEdge] = &[RoutePrerequisiteEdge {
    strategy: MemoryStrategy::BoundedTransformerResidency,
    prerequisite: MemoryStrategy::StagedResidency,
    scope: MemoryPrerequisiteScope::EngagedInSameRequest,
    emission: RoutePrerequisiteEmission::Always,
}];
const PULID_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::OverlayBytes,
    MemoryFormulaVariable::DecodeTileArea,
    MemoryFormulaVariable::TransformerWindowSize,
];

fn static_architecture_facts() -> RouteStaticArchitectureFacts {
    RouteStaticArchitectureFacts {
        attention_heads: Some(24),
        head_dim: Some(128),
        transformer_blocks: Some(57),
        patch_size: Some(2),
        latent_channels: Some(16),
        vae_spatial_scale: mlx_gen_flux::memory_strategy::vae_spatial_scale(),
        vae_temporal_scale: None,
        activation_dtype_width: Some(mlx_gen::architecture_facts::FLOAT32_ACTIVATION_WIDTH),
    }
}

pub(crate) fn pulid_memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardMlx,
        backend: RouteMemoryBackendSpec::MLX_STANDARD,
        staged_residency: RouteStagedResidencyMode::FromResidencySurface,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::WhenStagedImplemented,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: PULID_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: PULID_ATTENTION_CHUNKS,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: PULID_WINDOW_SIZES,
            components: PULID_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::StagedSequential,
            require_streamable_weight_plan: true,
            overlay_policy: RouteWindowOverlayPolicy::AllowAny,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: PULID_PREREQUISITES,
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: PULID_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: false,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Fixed(STATIC_CALIBRATION),
            production_default: RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::Static(static_architecture_facts()),
        phase_facts: Some(RoutePhaseFactsSpec {
            staged_weights: StagedWeightSchedule::TwoStage,
            architecture: None,
            decoder_workspace: None,
        }),
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: true,
            require_dir_in_production: true,
            required_precision: Some(mlx_gen::Precision::Bf16),
            validate_supported_quants_from_weight_plan: true,
            allow_adapters: true,
            allow_control: RouteControlOverlayRule::FromWeightPlan,
            allow_extra_controls: false,
            allow_ip_adapter: RouteOverlayDirRule::DirOnlyWhenCleanBase,
            allow_pid_when_clean_base: true,
            allow_identity: true,
            allow_external_text_encoder: false,
            allow_named_components: false,
        },
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

pub(crate) fn validate_load(provider_id: &str, spec: &LoadSpec) -> CoreResult<()> {
    if provider_id != crate::pulid_flux::MODEL_ID {
        return Err(CoreError::Unsupported(format!(
            "unknown PuLID-FLUX provider {provider_id}"
        )));
    }
    let _ = identity_paths(spec)?;
    Ok(())
}

fn runtime_facts_with_identity(
    spec: &LoadSpec,
    identity_bytes: u64,
    exact_calibration: bool,
) -> CoreResult<RouteMemoryRuntimeFacts> {
    let base = backbone_spec(spec);
    let backbone_contract =
        mlx_gen_flux::memory_strategy::memory_strategy_contract(mlx_gen_flux::FLUX1_DEV_ID, &base)?;
    let mut asset_facts = backbone_contract.asset_facts;
    let mut resident_components = backbone_contract.resident_components().to_vec();
    if identity_bytes > 0 {
        asset_facts.overlay_bytes = asset_facts.overlay_bytes.saturating_add(identity_bytes);
        resident_components.push(MemoryResidentComponent {
            id: IDENTITY_COMPONENT_ID.to_owned(),
            kind: MemoryComponentKind::IdentityEncoder,
            resident_bytes: identity_bytes,
            bounded_by: None,
            residency: MemoryComponentResidency::WholeRender,
        });
    }
    let calibration = if exact_calibration && backbone_contract.calibration.is_some() {
        // sc-22726: per-tier and shape-independent, like the backbone identity it replaces.
        production_calibration_fingerprint(spec)
            .map(|fingerprint| MemoryCalibrationIdentity::new(fingerprint, spec.load_shape))
    } else {
        None
    };
    Ok(RouteMemoryRuntimeFacts {
        asset_facts,
        resident_components,
        replace_resident_components: true,
        include_overlay_variable: None,
        calibration_override: Some(calibration),
        streamable_override: Some(
            backbone_contract
                .lifecycle
                .transformer_window_materialization,
        ),
        phase_facts_override: None,
        architecture_facts_override: None,
        resolved_quant_override: None,
    })
}

pub(crate) fn runtime_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<RouteMemoryRuntimeFacts> {
    if provider_id != crate::pulid_flux::MODEL_ID {
        return Err(CoreError::Unsupported(format!(
            "unknown PuLID-FLUX provider {provider_id}"
        )));
    }
    let inventory = admitted_identity_inventory(spec)?;
    runtime_facts_with_identity(spec, inventory.bytes(), inventory.is_exact_calibration())
}

pub fn contract_for(spec: &LoadSpec) -> CoreResult<MemoryProviderContract> {
    crate::pulid_flux::route_pulid_flux().memory_contract_for_route(spec)
}

pub(crate) fn contract_with_inventory(
    spec: &LoadSpec,
    inventory: &IdentityArtifactInventory,
) -> CoreResult<MemoryProviderContract> {
    let runtime =
        runtime_facts_with_identity(spec, inventory.bytes(), inventory.is_exact_calibration())?;
    crate::pulid_flux::route_pulid_flux().derive_memory_contract_with_overrides(
        spec,
        RouteMemoryDerivationMode::Production,
        runtime,
    )
}

pub fn weights_free_contract(spec: &LoadSpec) -> CoreResult<MemoryProviderContract> {
    crate::pulid_flux::route_pulid_flux().weights_free_memory_contract(spec)
}

pub fn safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    standard_registered_safety_check(&MEMORY_PROFILE, spec, contract, context)
}

/// The PuLID-FLUX MLX memory profile (sc-27307): the requested tier, the identity-route gate, and the
/// fingerprint spelling of its one FLUX.1-dev backbone route.
const MEMORY_PROFILE: ProviderMemoryProfile = ProviderMemoryProfile {
    gates: MemoryProfileGates::within(route_gate),
    fingerprint: Some(MemoryFingerprintTable {
        template: "pulid-{route}-{tier}-mlx-shared-ladder-v1",
        routes: &[(crate::pulid_flux::MODEL_ID, "flux-dev")],
        pins: &[MemoryFingerprintPin {
            route: "flux-dev",
            tier: "q4",
            fingerprint: MEMORY_CALIBRATION_FINGERPRINT,
        }],
    }),
    ..ProviderMemoryProfile::STANDARD
};

fn route_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> CoreResult<()> {
    if context.mode != MemoryMode::ImageToImage
        || context.geometry.reference_count != 1
        || context.use_pid
        || context.has_phases
        || context.overlay.as_deref() != Some("identity")
    {
        return Err(CoreError::Msg("pulid_flux: memory route requires one identity reference, overlay=identity, native VAE decode, and no request phases".into()));
    }
    // sc-20569 twin: `claims_measured_evidence` is the same envelope/structure discriminator the
    // SenseNova and FLUX route gates use. An optimized rung admitted behind a legacy/estimated
    // authority has NOT claimed to be graded against the measured cell, so it must degrade to
    // admission instead of refusing; only a `Calibrated` claim off the measured cell fails
    // closed, because admitting THAT would grade a request against evidence captured at a
    // different geometry.
    let claims_measured_evidence =
        context.optimization_authority == MemoryOptimizationAuthority::Calibrated;
    if contract
        .calibration
        .as_ref()
        .is_some_and(|id| id.fingerprint == MEMORY_CALIBRATION_FINGERPRINT)
        && context.selection.strategy.is_optimized()
        && claims_measured_evidence
        && (context.geometry.width != 1024
            || context.geometry.height != 1024
            || context.geometry.batch != 1
            || context.geometry.frames != 1)
    {
        return Err(CoreError::Msg(
            "pulid_flux: calibrated geometry is exactly 1024x1024, batch 1, one frame/reference"
                .into(),
        ));
    }
    Ok(())
}

pub fn registered_fixture(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> CoreResult<Vec<MemoryBehaviorFixture>> {
    if !strategy.is_optimized() {
        return Ok(Vec::new());
    }
    let context = mlx_gen::gen_core::standard_memory_behavior_context(
        contract,
        strategy,
        mlx_gen::request_scope::loaded_tier(spec),
        MemoryBehaviorRoute {
            mode: MemoryMode::ImageToImage,
            reference_count: 1,
            use_pid: false,
            has_phases: false,
            overlay: Some("identity".into()),
        },
    )?;
    let mut fixture = MemoryBehaviorFixture::new(context);
    fixture.request.prompt = "weights-free PuLID memory behavior".into();
    Ok(vec![fixture])
}

pub(crate) fn component_lifetimes() -> ComponentLifetimes {
    ComponentLifetimes::from_residency_surface(
        &crate::pulid_flux::route_pulid_flux().structure.residency,
    )
}

fn prepare_with_cleanup(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    cleanup: mlx_gen::request_scope::MlxScopeCleanup,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    let lifetimes = component_lifetimes();
    mlx_gen::request_scope::prepare_mlx_execution_with_cleanup(
        safety_check(spec, contract, context),
        cleanup,
        crate::pulid_flux::MODEL_ID,
        contract,
        context,
        move |plan| {
            Ok(plan
                .with_component_lifetimes(Some(lifetimes))
                .with_transformer_blocks(57)?)
        },
    )
}

pub fn registered_prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    prepare_with_cleanup(
        spec,
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::None,
    )
}

pub fn prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    prepare_with_cleanup(
        spec,
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::Device,
    )
}

pub fn registered_begin_request(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<Box<dyn MemoryRequestScope>>> {
    mlx_gen::gen_core::standard_begin_request(
        &MEMORY_PROFILE,
        crate::pulid_flux::MODEL_ID,
        spec,
        contract,
        context,
        registered_scope,
    )
}

fn registered_scope(
    _provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> CoreResult<Option<Box<dyn MemoryRequestScope>>> {
    begin_with(
        spec,
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::None,
    )
}

pub fn begin_request(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<Box<dyn MemoryRequestScope>>> {
    begin_with(
        spec,
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::Device,
    )
}

fn begin_with(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    cleanup: mlx_gen::request_scope::MlxScopeCleanup,
) -> CoreResult<Option<Box<dyn MemoryRequestScope>>> {
    // The one place a refused route becomes a TYPED error. `MemorySafetyDecision::Reject` carries an
    // already-rendered string, so the route gate deliberately hands back plain reasons (see
    // `safety_check`) and the `unsupported: ` prefix is applied exactly once, here.
    mlx_gen::request_scope::begin_scope(safety_check(spec, contract, context), cleanup, move || {
        let mut config = mlx_gen::request_scope::MlxRequestScopeConfig::new(
            crate::pulid_flux::MODEL_ID,
            context.geometry,
            contract.generation_memory(&context.selection),
            false,
            57,
            |_pid, edge, overlap| {
                if DECODE_TILE_EDGES.contains(&edge) && overlap == DECODE_OVERLAP {
                    Ok(())
                } else {
                    Err(CoreError::Unsupported(format!(
                        "pulid_flux: decode tile {edge}/{overlap} is outside the production domain"
                    )))
                }
            },
        )?;
        config.attention_chunk_size = Some(ATTENTION_CHUNK_SIZE);
        config.transformer_window =
            mlx_gen::request_scope::selected_transformer_window(contract, context);
        Ok(config)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::{IdentityWeights, LoadShape, OffloadPolicy, Quant};

    fn spec() -> LoadSpec {
        let mut spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()))
            .with_quant(Quant::Q4)
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(LoadShape::DeferredMaterialization);
        spec.identity = Some(IdentityWeights {
            encoder: Some(WeightsSource::File("/encoder".into())),
            eva: Some(WeightsSource::File("/eva".into())),
            face_dir: Some(WeightsSource::Dir("/face".into())),
        });
        spec
    }

    /// AC (SC-22662): PuLID-FLUX owns no denoiser — it borrows FLUX.1-dev's contract and rewrites
    /// the provider id — so the FLUX DiT's axes must survive that adaptation intact, and the adapted
    /// contract must pass the shared facts conformance check.
    #[test]
    fn architecture_facts_ride_through_from_the_flux_backbone() {
        let spec = spec();
        let contract = weights_free_contract(&spec).unwrap();
        let backbone = mlx_gen_flux::memory_strategy::weights_free_memory_strategy_contract(
            mlx_gen_flux::FLUX1_DEV_ID,
            &backbone_spec(&spec),
        )
        .unwrap();
        assert_eq!(
            contract.architecture_facts, backbone.architecture_facts,
            "adapting the contract must not drop the backbone's declared axes"
        );
        assert_eq!(
            contract.architecture_facts,
            mlx_gen::gen_core::MemoryArchitectureFacts {
                attention_heads: Some(24),
                head_dim: Some(128),
                // 19 joint + 38 single FLUX.1 blocks.
                transformer_blocks: Some(57),
                patch_size: Some(2),
                latent_channels: Some(16),
                vae_spatial_scale: Some(8),
                vae_temporal_scale: None,
                activation_dtype_width: Some(4),
            }
        );
        assert!(contract.architecture_facts.has_declared_architecture_axis());
        gen_core_testkit::assert_memory_contract_facts_conform(&contract);
    }

    #[test]
    fn bespoke_contract_declares_every_rung_and_identity_route() {
        let spec = spec();
        let contract = weights_free_contract(&spec).unwrap();
        assert_eq!(contract.provider_id, crate::pulid_flux::MODEL_ID);
        assert_eq!(
            contract.calibration.as_ref().unwrap().fingerprint,
            "pulid-flux-static-registry-behavior-v2"
        );
        assert_eq!(
            MEMORY_CALIBRATION_FINGERPRINT, "pulid-flux-dev-q4-mlx-shared-ladder-2026-08-04-v1",
            "source-owned route correction must not restamp measured evidence"
        );
        assert!(contract.conformance_errors().is_empty());
        for strategy in MemoryStrategy::ALL {
            assert!(matches!(
                contract.capability(strategy).unwrap().support,
                mlx_gen::gen_core::MemoryStrategySupport::Implemented
            ));
        }
        let fixture = registered_fixture(
            &spec,
            &contract,
            MemoryStrategy::BoundedTransformerResidency,
        )
        .unwrap()
        .remove(0);
        assert_eq!(
            safety_check(&spec, &contract, &fixture.context),
            MemorySafetyDecision::Accept
        );
        assert!(!fixture.context.has_phases);
        assert!(fixture.request.features.phases.is_none());
        assert_eq!(fixture.request.width, fixture.context.geometry.width);
        assert_eq!(fixture.request.height, fixture.context.geometry.height);
        assert_eq!(fixture.request.count, fixture.context.geometry.batch);
        assert_eq!(fixture.request.use_pid(), fixture.context.use_pid);
        assert!(matches!(
            fixture.request.conditioning.as_slice(),
            [mlx_gen::Conditioning::Reference { .. }]
        ));
        crate::pulid_flux::descriptor()
            .capabilities
            .validate_request(crate::pulid_flux::MODEL_ID, &fixture.request)
            .unwrap();

        let mut wrong = fixture.context.clone();
        wrong.overlay = None;
        assert!(matches!(
            safety_check(&spec, &contract, &wrong),
            MemorySafetyDecision::Reject { .. }
        ));

        let mut phases = fixture.context;
        phases.has_phases = true;
        assert!(matches!(
            safety_check(&spec, &contract, &phases),
            MemorySafetyDecision::Reject { .. }
        ));
        assert!(registered_begin_request(&spec, &contract, &phases).is_err());
    }

    /// Engine-legal, off-measured-cell geometries a real `pulid_flux_dev` request can name. The
    /// SceneWorks manifest advertises only `1024x1024` in `limits.resolutions`, but the image lane
    /// deliberately does NOT enforce that list (sc-12384): `ImageRequest` sanity-clamps
    /// `width`/`height` to `256..=4096` and hands them to the engine, and this descriptor accepts
    /// `256..=2048` per side. So every pair below reaches the route gate from an API/MCP caller.
    const OFF_CELL_GEOMETRIES: [(u32, u32); 4] =
        [(768, 768), (1024, 1024), (1280, 720), (720, 1280)];

    /// `pulid_flux_dev`'s manifest `limits.count`. SceneWorks pins the provider-facing `batch` to
    /// one forward pass today — `pulid_memory_inputs` hard-sets `count: 1` and `request_batch`
    /// returns 1 (sc-16194), because a multi-image job is a sequential loop — but the gate is a
    /// provider-owned seam and any caller may set it, so the degrade is proven across the full
    /// advertised count axis rather than at the worker's current pin.
    const MANIFEST_COUNTS: [u32; 3] = [1, 2, 4];

    fn calibrated_contract(spec: &LoadSpec) -> MemoryProviderContract {
        let mut contract = weights_free_contract(spec).unwrap();
        contract.calibration = Some(MemoryCalibrationIdentity::new(
            MEMORY_CALIBRATION_FINGERPRINT,
            spec.load_shape,
        ));
        contract
    }

    fn identity_route() -> MemoryBehaviorRoute {
        MemoryBehaviorRoute {
            mode: MemoryMode::ImageToImage,
            reference_count: 1,
            use_pid: false,
            has_phases: false,
            overlay: Some("identity".into()),
        }
    }

    fn route_context(
        spec: &LoadSpec,
        contract: &MemoryProviderContract,
        strategy: MemoryStrategy,
    ) -> MemoryRunContext {
        mlx_gen::gen_core::standard_memory_behavior_context(
            contract,
            strategy,
            mlx_gen::request_scope::loaded_tier(spec),
            identity_route(),
        )
        .unwrap()
    }

    /// sc-20569 twin (mlx-gen-pulid): every engine-legal geometry/count off the measured
    /// 1024x1024/batch-1/frame-1 cell used to be refused unconditionally by the calibrated-geometry
    /// envelope clause whenever an optimized rung was selected, regardless of authority. A context
    /// that does NOT claim measured evidence — `AdmissionPath::Legacy` in the SceneWorks fit gate,
    /// whether it synthesized an estimate ladder or froze to the resident baseline — must be
    /// ADMITTED at every such cell, and must be able to open a request scope.
    #[test]
    fn off_cell_geometry_and_count_degrade_to_legacy_admission() {
        let spec = spec();
        let contract = calibrated_contract(&spec);

        let mut admitted = 0;
        for (width, height) in OFF_CELL_GEOMETRIES {
            for batch in MANIFEST_COUNTS {
                for (authority, strategy) in [
                    (
                        MemoryOptimizationAuthority::Estimated,
                        MemoryStrategy::BoundedAttention,
                    ),
                    (
                        MemoryOptimizationAuthority::Estimated,
                        MemoryStrategy::BoundedTransformerResidency,
                    ),
                    (
                        MemoryOptimizationAuthority::Resident,
                        MemoryStrategy::Resident,
                    ),
                ] {
                    let label =
                        format!("{width}x{height} batch {batch} {authority:?}/{strategy:?}");
                    let mut context = route_context(&spec, &contract, strategy);
                    context.optimization_authority = authority;
                    context.geometry.width = width;
                    context.geometry.height = height;
                    context.geometry.batch = batch;
                    assert_eq!(
                        safety_check(&spec, &contract, &context),
                        MemorySafetyDecision::Accept,
                        "{label}"
                    );
                    assert!(
                        registered_begin_request(&spec, &contract, &context)
                            .unwrap_or_else(|error| panic!("{label}: {error}"))
                            .is_some(),
                        "{label}"
                    );
                    admitted += 1;
                }
            }
        }
        assert_eq!(
            admitted,
            OFF_CELL_GEOMETRIES.len() * MANIFEST_COUNTS.len() * 3,
            "four geometries x three counts x three legacy dispositions"
        );
    }

    /// A `Calibrated` claim off the measured cell must STILL fail closed — admitting it would grade
    /// the request against evidence captured at a different geometry. This is the other half of the
    /// conditioning: dropping `claims_measured_evidence` makes the degrade test above pass on its
    /// own, so this test is what pins the clause to the authority rather than deleting it.
    #[test]
    fn a_measured_claim_off_the_campaign_cell_still_refuses() {
        let spec = spec();
        let contract = calibrated_contract(&spec);
        for (width, height, batch, frames) in [
            (768, 768, 1, 1),
            (1280, 720, 1, 1),
            (1024, 1024, 2, 1),
            (1024, 1024, 1, 2),
        ] {
            let mut context = route_context(
                &spec,
                &contract,
                MemoryStrategy::BoundedTransformerResidency,
            );
            assert_eq!(
                context.optimization_authority,
                MemoryOptimizationAuthority::Calibrated,
                "the behavior context must claim measured evidence by default"
            );
            context.geometry.width = width;
            context.geometry.height = height;
            context.geometry.batch = batch;
            context.geometry.frames = frames;
            let label = format!("{width}x{height} batch {batch} frames {frames}");
            assert!(
                matches!(
                    safety_check(&spec, &contract, &context),
                    MemorySafetyDecision::Reject { reason }
                        if reason.contains("calibrated geometry is exactly 1024x1024")
                ),
                "{label}: a measured claim off the campaign cell must fail closed"
            );
            assert!(
                registered_begin_request(&spec, &contract, &context).is_err(),
                "{label}"
            );
        }
    }

    /// The degrade must not weaken the STRUCTURAL refusals. No amount of estimate authority makes a
    /// clean PuLID load answer a text-to-image request, run without its identity reference, drop the
    /// `identity` overlay, admit PiD it never loaded, or run a multi-phase trajectory. Each axis is
    /// mutated on its own so every guard is asked its own question.
    #[test]
    fn structural_refusals_are_not_weakened_by_the_legacy_degrade() {
        let spec = spec();
        let contract = calibrated_contract(&spec);
        let mut legacy = route_context(&spec, &contract, MemoryStrategy::BoundedAttention);
        legacy.optimization_authority = MemoryOptimizationAuthority::Estimated;
        legacy.geometry.width = 768;
        legacy.geometry.height = 768;
        // The unmutated legacy context is admitted, so each rejection below is attributable to the
        // one axis it mutates rather than to the off-cell geometry it carries.
        assert_eq!(
            safety_check(&spec, &contract, &legacy),
            MemorySafetyDecision::Accept
        );

        let mut wrong_mode = legacy.clone();
        wrong_mode.mode = MemoryMode::TextToImage;
        let mut no_reference = legacy.clone();
        no_reference.geometry.reference_count = 0;
        no_reference.has_reference = false;
        let mut no_overlay = legacy.clone();
        no_overlay.overlay = None;
        let mut use_pid = legacy.clone();
        use_pid.use_pid = true;
        let mut has_phases = legacy.clone();
        has_phases.has_phases = true;
        for (label, context) in [
            ("wrong_mode", wrong_mode),
            ("no_reference", no_reference),
            ("no_overlay", no_overlay),
            ("use_pid", use_pid),
            ("has_phases", has_phases),
        ] {
            assert!(
                matches!(
                    safety_check(&spec, &contract, &context),
                    MemorySafetyDecision::Reject { reason }
                        if reason.contains("memory route requires one identity reference")
                ),
                "{label}: structural refusal must survive the legacy degrade"
            );
            assert!(
                registered_begin_request(&spec, &contract, &context).is_err(),
                "{label}"
            );
        }
    }

    /// sc-20569 twin secondary: `begin_with` used to double-stringify a route-gate refusal —
    /// `standard_memory_strategy_safety_check` renders the route gate's error into
    /// `MemorySafetyDecision::Reject` once (`error.to_string()`), and `begin_with` typed that
    /// already-rendered string as `Unsupported` again, printing
    /// `unsupported: unsupported: pulid_flux: …`. Exactly one prefix must reach the caller.
    #[test]
    fn a_route_refusal_surfaces_the_unsupported_prefix_exactly_once() {
        let spec = spec();
        let contract = calibrated_contract(&spec);
        let mut context = route_context(
            &spec,
            &contract,
            MemoryStrategy::BoundedTransformerResidency,
        );
        context.geometry.width = 768;
        context.geometry.height = 768;
        let error = match registered_begin_request(&spec, &contract, &context) {
            Ok(_) => panic!("a measured claim off the campaign cell must still refuse"),
            Err(error) => error.to_string(),
        };
        assert_eq!(
            error.matches("unsupported: ").count(),
            1,
            "the rendered refusal must carry one `unsupported: ` prefix: {error}"
        );
        assert!(
            error.starts_with(&format!("unsupported: {}: ", crate::pulid_flux::MODEL_ID)),
            "{error}"
        );
    }

    #[test]
    fn registry_publishes_exact_twelve_surface_ladder() {
        use mlx_gen::gen_core::{
            LoadShape, MemoryContractSurfaceTier, MemoryStrategySupport, OffloadPolicy,
        };
        use std::collections::BTreeSet;

        let registry = crate::provider_registry().unwrap();
        let surfaces = registry.memory_contract_surfaces().unwrap();
        assert_eq!(surfaces.len(), 12);
        let selectors: BTreeSet<_> = surfaces
            .iter()
            .map(|surface| surface.selector.id())
            .collect();
        let expected: BTreeSet<_> = [
            "bf16:resident:eager",
            "bf16:resident:deferred",
            "bf16:sequential:eager",
            "bf16:sequential:deferred",
            "q4:resident:eager",
            "q4:resident:deferred",
            "q4:sequential:eager",
            "q4:sequential:deferred",
            "q8:resident:eager",
            "q8:resident:deferred",
            "q8:sequential:eager",
            "q8:sequential:deferred",
        ]
        .into_iter()
        .collect();
        assert_eq!(selectors, expected);

        let mut resident = 0;
        let mut staged = 0;
        let mut bounded_transformer = 0;
        for surface in surfaces {
            assert_eq!(surface.contract.provider_id, crate::pulid_flux::MODEL_ID);
            assert!(matches!(
                surface.resolved_artifact_tier(),
                MemoryContractSurfaceTier::Bf16
                    | MemoryContractSurfaceTier::Q4
                    | MemoryContractSurfaceTier::Q8
            ));
            let sequential = surface.selector.offload_policy == OffloadPolicy::Sequential;
            let deferred = surface.selector.load_shape == LoadShape::DeferredMaterialization;
            let implemented = |strategy| {
                surface.contract.capability(strategy).unwrap().support
                    == MemoryStrategySupport::Implemented
            };
            resident += usize::from(implemented(MemoryStrategy::Resident));
            staged += usize::from(implemented(MemoryStrategy::StagedResidency));
            bounded_transformer +=
                usize::from(implemented(MemoryStrategy::BoundedTransformerResidency));
            assert!(implemented(MemoryStrategy::Resident));
            assert_eq!(implemented(MemoryStrategy::StagedResidency), sequential);
            assert_eq!(
                implemented(MemoryStrategy::BoundedTransformerResidency),
                sequential && deferred
            );
        }
        assert_eq!(resident, 12);
        assert_eq!(staged, 6);
        assert_eq!(bounded_transformer, 3);
    }

    /// Write a minimal single-tensor safetensors file so the header-only resident projection can
    /// price it. `dtype` is the safetensors dtype string and must agree with `width`, because
    /// `safetensors_file_tensor_locations` refuses a header whose payload length is not
    /// `element_count * dtype.size()`.
    fn write_identity_artifact(path: &Path, dtype: &str, elements: usize, width: usize) {
        let data_bytes = elements * width;
        let mut header = format!(
            "{{\"weight\":{{\"dtype\":\"{dtype}\",\"shape\":[{elements}],\"data_offsets\":[0,{data_bytes}]}}}}"
        )
        .into_bytes();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.resize(bytes.len() + data_bytes, 0);
        std::fs::write(path, bytes).unwrap();
    }

    /// Write a multi-tensor safetensors file with zeroed payload; `(name, dtype, shape)` per tensor.
    fn write_safetensors(path: &Path, tensors: &[(&str, &str, &[usize])]) {
        let mut offset = 0_usize;
        let mut entries = Vec::new();
        for (name, dtype, shape) in tensors {
            let width = match *dtype {
                "U32" => 4,
                "BF16" => 2,
                other => panic!("unexpected fixture dtype {other}"),
            };
            let bytes = shape.iter().product::<usize>() * width;
            let shape = shape
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",");
            entries.push(format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{shape}],\"data_offsets\":[{offset},{}]}}",
                offset + bytes
            ));
            offset += bytes;
        }
        let mut header = format!("{{{}}}", entries.join(",")).into_bytes();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.resize(bytes.len() + offset, 0);
        std::fs::write(path, bytes).unwrap();
    }

    /// A FLUX.1-dev backbone snapshot whose four components all encode `quant`: a packed Q4/Q8
    /// triple under a `{"quantization":{"bits":..,"group_size":64}}` marker, or one dense bf16
    /// weight under an empty config. Header-valid, so the backbone's production contract can prove
    /// the artifact tier the way it does for the worker's resident load.
    fn write_backbone_snapshot(root: &Path, quant: Option<Quant>) {
        for component in ["text_encoder", "text_encoder_2", "transformer", "vae"] {
            let dir = root.join(component);
            std::fs::create_dir_all(&dir).unwrap();
            let base = if component == "vae" {
                "probe.attn.to_q"
            } else {
                "probe"
            };
            let weight = format!("{base}.weight");
            let scales = format!("{base}.scales");
            let biases = format!("{base}.biases");
            match quant {
                Some(quant) => {
                    let packed = [2, quant.bits() as usize * 2];
                    write_safetensors(
                        &dir.join("model.safetensors"),
                        &[
                            (weight.as_str(), "U32", &packed),
                            (scales.as_str(), "BF16", &[2, 1]),
                            (biases.as_str(), "BF16", &[2, 1]),
                        ],
                    );
                    std::fs::write(
                        dir.join("config.json"),
                        format!(
                            r#"{{"quantization":{{"bits":{},"group_size":64}}}}"#,
                            quant.bits()
                        ),
                    )
                    .unwrap();
                }
                None => {
                    write_safetensors(
                        &dir.join("model.safetensors"),
                        &[(weight.as_str(), "BF16", &[2, 64])],
                    );
                    std::fs::write(dir.join("config.json"), "{}").unwrap();
                }
            }
        }
    }

    /// Element counts and stored dtypes for the five identity artifacts, in `identity_paths` order.
    /// The encoder and the EVA tower ship at half precision — exactly the case that used to be
    /// underpriced.
    const ARTIFACTS: [(&str, usize, usize); 5] = [
        ("F16", 100, 2),
        ("BF16", 50, 2),
        ("F16", 40, 2),
        ("F32", 10, 4),
        ("F16", 20, 2),
    ];

    /// Build a noncanonical-but-well-formed identity stack under `root`, point `spec` at it, and
    /// return the encoder path so a caller can mutate it.
    fn identity_fixture(root: &Path, spec: &mut LoadSpec) -> PathBuf {
        let face = root.join("face");
        std::fs::create_dir_all(&face).unwrap();
        let encoder = root.join("encoder.safetensors");
        let eva = root.join("eva.safetensors");
        let paths = [
            encoder.clone(),
            eva.clone(),
            face.join("scrfd_10g.safetensors"),
            face.join("arcface_iresnet100.safetensors"),
            face.join("bisenet_parsing.safetensors"),
        ];
        for (path, (dtype, elements, width)) in paths.iter().zip(ARTIFACTS) {
            write_identity_artifact(path, dtype, elements, width);
        }
        spec.identity = Some(IdentityWeights {
            encoder: Some(WeightsSource::File(encoder.clone())),
            eva: Some(WeightsSource::File(eva)),
            face_dir: Some(WeightsSource::Dir(face)),
        });
        encoder
    }

    #[test]
    fn noncanonical_identity_is_admitted_uncalibrated_and_pinned() {
        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp.path().to_path_buf();
        let mut spec = spec();
        let encoder = identity_fixture(&root, &mut spec);
        let inventory = admitted_identity_inventory(&spec).unwrap();
        assert!(!inventory.is_exact_calibration());
        inventory.ensure_unchanged().unwrap();

        write_identity_artifact(&encoder, "F16", 101, 2);
        assert!(inventory.ensure_unchanged().is_err());
    }

    /// Feature-end review (SC-22667, E1): identity bytes must be priced at the width the loader
    /// **materializes**, not the width the artifact is stored in. `load_pulid_flux` casts the PuLID
    /// encoder and `load_eva` casts the EVA tower to f32 unconditionally, while the three face
    /// models keep their stored width — so a `metadata().len()` sum underprices the stack by
    /// exactly the encoder's and EVA's half-precision deficit.
    ///
    /// Mutation that fails this: setting `IDENTITY_MATERIALIZED_AS_F32` to `[false; 5]` (or going
    /// back to `admitted_path.metadata()?.len()`) makes `bytes()` the stored sum, 460, not 760.
    #[test]
    fn identity_bytes_are_priced_at_the_width_the_loader_materializes() {
        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp.path().to_path_buf();
        let mut spec = spec();
        identity_fixture(&root, &mut spec);
        let inventory = admitted_identity_inventory(&spec).unwrap();

        let stored: u64 = ARTIFACTS
            .iter()
            .map(|(_, elements, width)| (elements * width) as u64)
            .sum();
        assert_eq!(stored, 460);
        assert_eq!(
            inventory.bytes(),
            // encoder 100 x f32 + EVA 50 x f32 + the three face models at their stored width.
            400 + 200 + 80 + 40 + 40,
            "the upcast encoder and EVA tower must be priced at 4 bytes per element"
        );
        assert!(
            inventory.bytes() > stored,
            "pricing from stored bytes underprices an f16/bf16 identity stack"
        );
    }

    /// Feature-end review (SC-22667, E1): the identity stack is an auxiliary network beside the
    /// FLUX.1 base. On the loaded path (`contract_with_inventory`, an exact-calibration inventory)
    /// its bytes land once in `overlay_bytes` and in one typed `IdentityEncoder` resident
    /// component, and `base_bytes` stays exactly the sum of the three base-model fields.
    ///
    /// Mutation that fails this: `adapt` doing `base_bytes += identity_bytes` with no component (the
    /// shape under review) — `check_memory_contract_asset_facts` then reports `base_bytes (12+4096)`
    /// != `conditioning + transformer + decoder (12)`, `overlay_bytes` stays 0 and no resident
    /// component is declared.
    #[test]
    fn loaded_identity_bytes_are_an_overlay_component_and_base_stays_its_own_sum() {
        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp.path().to_path_buf();
        // A FLUX.1 snapshot the backbone footprint can price: `component_footprint` stats the
        // `.safetensors` bytes under each component directory.
        for (component, bytes) in [("text_encoder", 3_u8), ("transformer", 5), ("vae", 4)] {
            std::fs::create_dir_all(root.join(component)).unwrap();
            std::fs::write(
                root.join(component).join("model.safetensors"),
                vec![0_u8; usize::from(bytes)],
            )
            .unwrap();
        }
        let mut spec = LoadSpec::new(WeightsSource::Dir(root))
            .with_quant(Quant::Q4)
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(LoadShape::DeferredMaterialization);
        spec.identity = Some(IdentityWeights {
            encoder: Some(WeightsSource::File("/encoder".into())),
            eva: Some(WeightsSource::File("/eva".into())),
            face_dir: Some(WeightsSource::Dir("/face".into())),
        });
        let inventory = IdentityArtifactInventory {
            files: Vec::new(),
            bytes: 4096,
            exact_calibration: true,
        };

        let contract = contract_with_inventory(&spec, &inventory).unwrap();
        assert_eq!(contract.asset_facts.conditioning_bytes, 3);
        assert_eq!(contract.asset_facts.transformer_bytes, 5);
        assert_eq!(contract.asset_facts.decoder_bytes, 4);
        assert_eq!(
            contract.asset_facts.base_bytes,
            3 + 5 + 4,
            "the base total must be its own decomposition, without the identity stack"
        );
        assert_eq!(contract.asset_facts.overlay_bytes, 4096);
        let components = contract.resident_components();
        assert_eq!(components.len(), 1);
        assert_eq!(components[0].id, IDENTITY_COMPONENT_ID);
        assert_eq!(components[0].kind, MemoryComponentKind::IdentityEncoder);
        assert_eq!(components[0].resident_bytes, 4096);
        assert_eq!(
            components[0].residency,
            MemoryComponentResidency::WholeRender
        );
        gen_core_testkit::check_memory_contract_asset_facts(&contract)
            .unwrap_or_else(|errors| panic!("asset facts: {errors:?}"));
        assert!(
            contract.conformance_errors().is_empty(),
            "{:?}",
            contract.conformance_errors()
        );

        // SC-22667: an inventory whose pinned SHAs have drifted still LOADS the whole identity
        // stack — `admitted_identity_inventory` only records the flag, nothing refuses the load —
        // so it must publish exactly the same bytes. Hash exactness is evidence about measurement,
        // and it now gates only the `calibration` field.
        //
        // Mutation that fails this: restoring the `inventory.is_exact_calibration().then(..)` gate
        // in `contract_with_inventory`, which returns `overlay_bytes == 0` and no component here
        // while the loader materializes 4096 B of identity weights.
        let drifted = IdentityArtifactInventory {
            files: Vec::new(),
            bytes: 4096,
            exact_calibration: false,
        };
        let drifted = contract_with_inventory(&spec, &drifted).unwrap();
        assert_eq!(drifted.asset_facts.base_bytes, 3 + 5 + 4);
        assert_eq!(
            drifted.asset_facts.overlay_bytes, 4096,
            "a drifted identity stack is still resident and must still be priced"
        );
        assert_eq!(drifted.resident_components().len(), 1);
        assert_eq!(
            drifted.asset_facts, contract.asset_facts,
            "pinned-hash drift must not move a single byte of the published asset facts"
        );
        assert_eq!(
            drifted.resident_components(),
            contract.resident_components()
        );
        gen_core_testkit::check_memory_contract_asset_facts(&drifted)
            .unwrap_or_else(|errors| panic!("asset facts: {errors:?}"));
        assert!(
            drifted.calibration.is_none(),
            "only the calibration identity may be withheld on pinned-hash drift"
        );
    }

    /// sc-22726 (epic sc-22723 E1/E4): the loaded route publishes a production calibration
    /// identity per backbone tier, for the worker's `Resident + EagerMaterialization`
    /// `character_image` load as well as the deferred evidence shape; the q4 string is the
    /// retained `2026-08-04` measured key and the weights-free identity never names a production
    /// cell.
    ///
    /// Mutation that fails this: restoring `Some(MemoryCalibrationIdentity::new(
    /// MEMORY_CALIBRATION_FINGERPRINT, ..))` in `adapt` (q8/bf16 then collide with the q4 key), or
    /// the backbone's old `Sequential + DeferredMaterialization + exact composite` gate (every
    /// resident cell and every non-q4 cell drop to `None`), or deleting the backbone's
    /// `artifact_tier != spec.quantize` refusal (the requantized dense snapshot below publishes
    /// the measured q4 key).
    #[test]
    fn loaded_route_publishes_its_per_tier_identity_for_every_worker_load_shape() {
        let exact = IdentityArtifactInventory {
            files: Vec::new(),
            bytes: 4096,
            exact_calibration: true,
        };
        let expected: [(Option<Quant>, &str); 3] = [
            (Some(Quant::Q4), MEMORY_CALIBRATION_FINGERPRINT),
            (Some(Quant::Q8), "pulid-flux-dev-q8-mlx-shared-ladder-v1"),
            (None, "pulid-flux-dev-bf16-mlx-shared-ladder-v1"),
        ];
        let mut published = std::collections::BTreeSet::new();
        for (quant, fingerprint) in expected {
            for (offload_policy, load_shape) in [
                (OffloadPolicy::Resident, LoadShape::EagerMaterialization),
                (
                    OffloadPolicy::Sequential,
                    LoadShape::DeferredMaterialization,
                ),
            ] {
                let root_tmp = tempfile::tempdir().unwrap();
                let root = root_tmp.path().to_path_buf();
                write_backbone_snapshot(&root, quant);
                let mut spec = LoadSpec::new(WeightsSource::Dir(root.clone()))
                    .with_offload_policy(offload_policy)
                    .with_load_shape(load_shape);
                if let Some(quant) = quant {
                    spec = spec.with_quant(quant);
                }
                spec.identity = Some(IdentityWeights {
                    encoder: Some(WeightsSource::File("/encoder".into())),
                    eva: Some(WeightsSource::File("/eva".into())),
                    face_dir: Some(WeightsSource::Dir("/face".into())),
                });
                assert_eq!(
                    production_calibration_fingerprint(&spec).as_deref(),
                    Some(fingerprint),
                    "{quant:?} {offload_policy:?} {load_shape:?}"
                );
                let contract = contract_with_inventory(&spec, &exact).unwrap();
                let identity = contract.calibration.as_ref().unwrap_or_else(|| {
                    panic!("{quant:?} {offload_policy:?} {load_shape:?}: no identity")
                });
                assert_eq!(identity.fingerprint, fingerprint);
                assert_eq!(identity.load_shape, load_shape);
                assert!(
                    contract.conformance_errors().is_empty(),
                    "{:?}",
                    contract.conformance_errors()
                );
                let fixture = weights_free_contract(&spec).unwrap();
                assert_ne!(fixture.calibration.unwrap().fingerprint, fingerprint);
                // The identity is bound to the backbone artifact, not the request knob: the same
                // route over a dense snapshot the loader would requantize to `quant` publishes
                // nothing, even though the tier table still answers for the knob.
                if let Some(quant) = quant {
                    let dense_tmp = tempfile::tempdir().unwrap();
                    let dense_root = dense_tmp.path().to_path_buf();
                    write_backbone_snapshot(&dense_root, None);
                    let mut requantized = spec.clone();
                    requantized.weights = WeightsSource::Dir(dense_root);
                    assert_eq!(
                        production_calibration_fingerprint(&requantized).as_deref(),
                        Some(fingerprint)
                    );
                    let contract = contract_with_inventory(&requantized, &exact).unwrap();
                    assert!(
                        contract.calibration.is_none(),
                        "{quant:?} {offload_policy:?} {load_shape:?} over a dense snapshot published {:?}",
                        contract.calibration
                    );
                }
            }
            published.insert(fingerprint);
        }
        assert_eq!(
            published.len(),
            expected.len(),
            "two tiers share one identity"
        );
        assert!(!published.contains(STATIC_CALIBRATION));
        assert_eq!(
            MEMORY_CALIBRATION_FINGERPRINT,
            "pulid-flux-dev-q4-mlx-shared-ladder-2026-08-04-v1"
        );
    }
}

/// sc-27307: every published production calibration fingerprint, byte for byte, so moving the
/// spelling onto the shared `MemoryFingerprintTable` cannot restamp a record.
#[cfg(test)]
mod sc27307_fingerprint_pins {
    use super::*;

    #[test]
    fn every_fingerprint_cell_is_pinned() {
        let base = LoadSpec::new(WeightsSource::Dir("/sc27307-pulid-pin".into()));
        assert_eq!(
            production_calibration_fingerprint(&base).as_deref(),
            Some("pulid-flux-dev-bf16-mlx-shared-ladder-v1")
        );
        assert_eq!(
            production_calibration_fingerprint(&base.clone().with_quant(mlx_gen::Quant::Q4))
                .as_deref(),
            Some("pulid-flux-dev-q4-mlx-shared-ladder-2026-08-04-v1")
        );
        assert_eq!(
            production_calibration_fingerprint(&base.clone().with_quant(mlx_gen::Quant::Q8))
                .as_deref(),
            Some("pulid-flux-dev-q8-mlx-shared-ladder-v1")
        );
        assert_eq!(
            production_calibration_fingerprint(&base.with_quant(mlx_gen::Quant::Nvfp4)),
            None
        );
    }

    #[test]
    fn sw_7014_pulid_execution_registry_conforms() {
        let registry = crate::provider_registry().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/pulid".into()))
            .with_quant(mlx_gen::Quant::Q4)
            .with_offload_policy(mlx_gen::OffloadPolicy::Sequential)
            .with_load_shape(mlx_gen::LoadShape::DeferredMaterialization);
        gen_core_testkit::memory_execution_registry_conformance(&registry, &spec);
    }
}
