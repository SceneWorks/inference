//! Versioned, hardware-free capability export schema (`sga.capabilities/2`), canonical
//! deterministic serializer, semantic equality checker, and runtime-vs-export disagreement
//! refusal (`SW-6980`: `REG-3`, `HOOK-4`, `M8`, `AC1`).
//!
//! This module is deliberately **tensor-free** and **host-metadata-free**:
//! - [`CapabilitiesExportV2`] contains pure semantic capability truth derived from linked
//!   primary [`RouteRecord`] and registry declarations — **zero** git SHA, pin hash,
//!   timestamp, or host filesystem path.
//! - [`CapabilitiesExportV2::to_canonical_json_bytes`] produces deterministic UTF-8 JSON with
//!   recursively sorted keys so identical semantic contents across a pin change emit identical
//!   bytes and require no artifact refresh (`M8`).
//! - [`verify_runtime_against_export`] enforces `REG-3`: the worker's linked engine remains
//!   authoritative at runtime and refuses with a typed [`ExportDisagreementError`] when its
//!   linked registry disagrees with an exported capability document.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::approximation::{
    ApproximationSurface, CharacterizationBinding, FeatureCacheDomain, TokenPruningDomain,
};
use crate::audio_embed::AudioEmbedderDescriptor;
use crate::audio_transform::{AudioTransformDescriptor, AudioTransformKind};
use crate::caption::CaptionerDescriptor;
use crate::conditioning_module::{
    BoundaryRebuildSupport, ConditioningGeometryClass, ConditioningModuleSpec,
};
use crate::control::AcceptedControlKinds;
use crate::core_llm::{self, ConstraintKind, TextLlmDescriptor};
use crate::execution_domains::{
    CfgBatching, CfgBatchingDomain, ExecutionSurface, ExecutionValueDomain, PrefixKvCacheDomain,
    PrefixKvCacheMode,
};
use crate::feature::{
    FeatureApplicability, FeatureMemoryEffect, Pass0ConditioningRequirement, TransitionResidency,
};
use crate::generator::{
    AudioEditMode, Capabilities, ComponentPrecisionFloor, ConditioningKind, ControlKind,
    FamilyExtensionKind, Modality, ModelDescriptor, SizeFloor, StagedResidencyAvailability,
    StepSupport,
};
use crate::image_embed::ImageEmbedderDescriptor;
use crate::latent::{
    latent_spaces_compatible, LatentNormalization, LatentPatchLayout, LatentSpace,
    LatentTemporalLaw, DECODER_OPTIONS,
};
use crate::memory_strategy::MemoryStrategy;
use crate::pag::PagCapability;
use crate::registry::{
    CheckpointAdapterRegistration, CheckpointBackend, ImportedModelOperation,
    ImportedModelRegistration, ImportedModelSource, ProviderRegistry,
};
use crate::route::{
    AdapterInstallPolicy, ModelBinding, PreviewSupport, ProductLimits, RenderPlanScope,
    ResidencyPhaseKind, ResidencyPhaseNode, RouteDefaults, RouteMemoryDerivationMode, RouteRecord,
    RouteStagedResidencyMode, SeedAndBatchSemantics, SeedScheme, WeightSourceKind,
};
use crate::runtime::Quant;
use crate::text_embed::TextEmbedderDescriptor;
use crate::train::TrainerDescriptor;
use crate::transcribe::TranscriberDescriptor;
use crate::transform::TransformDescriptor;
use crate::voice_embed::VoiceEmbedderDescriptor;
use crate::{Error, Result};

/// Canonical schema version string for `sga.capabilities/2` build products (`REG-3`).
pub const CAPABILITIES_EXPORT_SCHEMA_VERSION: &str = "sga.capabilities/2";

/// Shipping feature-set identifiers covered by hosted descriptor-only capability exports (`AC1`).
pub const FEATURE_SET_MACOS_MLX: &str = "macos-mlx";
pub const FEATURE_SET_IOS_MEDIA: &str = "ios-media";
pub const FEATURE_SET_IOS_LLM_ONLY: &str = "ios-llm-only";
pub const FEATURE_SET_CANDLE_CUDA: &str = "candle-cuda";
pub const FEATURE_SET_CANDLE_CPU: &str = "candle-cpu";

/// Top-level versioned, hardware-free capability export (`sga.capabilities/2`).
///
/// Every field represents pure semantic registry capability truth. No git commit SHA, pin hash,
/// wall-clock timestamp, or machine/host path is permitted anywhere in this document (`M8`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CapabilitiesExportV2 {
    /// Always [`CAPABILITIES_EXPORT_SCHEMA_VERSION`] (`"sga.capabilities/2"`).
    pub schema_version: String,
    /// Primary tensor backend (`"mlx"` or `"candle"`).
    pub backend: String,
    /// Target platform label (`"macos"`, `"ios"`, `"cuda"`, `"cpu"`).
    pub platform: String,
    /// Shipping feature set label (e.g. `"macos-mlx"`, `"ios-media"`, `"ios-llm-only"`,
    /// `"candle-cuda"`, `"candle-cpu"`).
    pub feature_set: String,
    /// Audio lane tensor backend when this feature set ships an audio lane (`Some("candle")`),
    /// or `None` when no audio lane is composed (e.g. iOS or LLM-only profiles).
    pub audio_backend: Option<String>,
    /// Advanced quantization tiers surfaced beyond standard `q4`/`q8` (e.g. `["nvfp4"]` on
    /// `candle-cuda`, empty on `candle-cpu` / `macos-mlx` / `ios-*`).
    pub advanced_quant_tiers: Vec<String>,
    /// Explicitly rejected quantization tiers on this platform (`tier -> refusal reason`).
    pub rejected_quants: BTreeMap<String, String>,
    /// Registered main-lane snapshot preparer backends.
    pub snapshot_preparer_backends: Vec<String>,
    /// Registered audio-lane snapshot preparer backends.
    pub audio_snapshot_preparer_backends: Vec<String>,

    /// Media generation routes keyed by `route_id`.
    pub routes: BTreeMap<String, ExportedRouteV2>,
    /// Audio generation routes keyed by `route_id`.
    pub audio_routes: BTreeMap<String, ExportedRouteV2>,
    /// Conditioned / composed feature sub-routes keyed by `route_id`.
    pub feature_routes: BTreeMap<String, ExportedFeatureRouteV2>,
    /// Text-LLM and vector (StarVector) entrypoints keyed by provider `id`.
    pub llm_models: BTreeMap<String, ExportedLlmEntry>,
    /// Media trainers keyed by trainer `id`.
    pub trainers: BTreeMap<String, ExportedTrainerEntry>,
    /// Media captioners (image → text) keyed by captioner `id`.
    pub captioners: BTreeMap<String, ExportedCaptionerEntry>,
    /// Audio transcribers (audio → text) keyed by transcriber `id`.
    pub transcribers: BTreeMap<String, ExportedTranscriberEntry>,
    /// Embedders separated by modality (image, text, voice, audio).
    pub embedders: ExportedEmbeddersV2,
    /// MiniMax-H3 RefMod extractors keyed by extractor `id` (SW-6056). Absent in exports that
    /// predate the provider kind, which therefore read as "no extractor".
    #[serde(default)]
    pub refmod_extractors: BTreeMap<String, ExportedRefModExtractorEntry>,
    /// Non-prompt transforms separated by modality (image, audio).
    pub transforms: ExportedTransformsV2,
    /// Imported model routes derived from checkpoint adapters.
    pub imported_models: Vec<ExportedImportedModelEntry>,
    /// Portable checkpoint adapters registered on this backend keyed by `adapter_id`.
    pub checkpoint_adapters: BTreeMap<String, ExportedCheckpointAdapterEntry>,
    /// Platform-owned bespoke utility crates and descriptor-less memory route waivers.
    pub bespoke_waivers: ExportedBespokeSurfaceV2,
    /// Versioned whole-job work and retained-output limits (`§6.15`, `SW-7046`).
    /// Defaults to [`crate::WholeJobWorkLimits::v1`] when reading exports generated before `SW-7046`.
    #[serde(default = "crate::WholeJobWorkLimits::v1")]
    pub whole_job_work_limits: crate::WholeJobWorkLimits,
}

impl CapabilitiesExportV2 {
    /// Convert to a canonical `serde_json::Value` with recursively sorted object keys.
    pub fn to_canonical_json_value(&self) -> Result<serde_json::Value> {
        let raw = serde_json::to_value(self)
            .map_err(|err| Error::Msg(format!("failed to serialize sga.capabilities/2: {err}")))?;
        Ok(canonicalize_json_value(raw))
    }

    /// Serialize to deterministic canonical UTF-8 JSON bytes (pretty-printed, recursively sorted
    /// object keys, trailing newline).
    pub fn to_canonical_json_bytes(&self) -> Result<Vec<u8>> {
        let canonical = self.to_canonical_json_value()?;
        let mut bytes = serde_json::to_vec_pretty(&canonical).map_err(|err| {
            Error::Msg(format!("failed to encode sga.capabilities/2 JSON: {err}"))
        })?;
        bytes.push(b'\n');
        Ok(bytes)
    }

    /// Parse and validate a `sga.capabilities/2` JSON document.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let parsed: Self = serde_json::from_slice(bytes)
            .map_err(|err| Error::Msg(format!("failed to parse sga.capabilities/2 JSON: {err}")))?;
        if parsed.schema_version != CAPABILITIES_EXPORT_SCHEMA_VERSION {
            return Err(Error::Msg(format!(
                "unsupported capability export schema_version {:?}; expected {:?}",
                parsed.schema_version, CAPABILITIES_EXPORT_SCHEMA_VERSION
            )));
        }
        Ok(parsed)
    }

    /// Pure SHA-256 hex digest of the canonical semantic JSON bytes.
    ///
    /// Computed on demand and deliberately never embedded inside the JSON payload (`M8`).
    pub fn semantic_digest_hex(&self) -> Result<String> {
        let bytes = self.to_canonical_json_bytes()?;
        let digest = Sha256::digest(&bytes);
        let mut hex = String::with_capacity(digest.len() * 2);
        for byte in digest {
            use std::fmt::Write as _;
            let _ = write!(&mut hex, "{byte:02x}");
        }
        Ok(hex)
    }

    /// Sorted route IDs of exported audio diffusion/flow routes retained for `ENG-16` (`FEAT-2`
    /// chained denoise) acceptance while `ENG-16` remains open (`SW-7021`, `ENG-14`, `E4`).
    pub fn audio_chain_candidate_route_ids(&self) -> Vec<&str> {
        self.audio_routes
            .values()
            .filter(|route| route.is_retained_for_eng16_audio_chain_acceptance())
            .map(|route| route.route_id.as_str())
            .collect()
    }

    /// Sorted route IDs of non-diffusion/AR audio routes explicitly excluded from diffusion
    /// recipe and `ENG-16` chained-denoise acceptance (`SW-7021`, `ENG-14`).
    pub fn non_diffusion_audio_route_ids(&self) -> Vec<&str> {
        self.audio_routes
            .values()
            .filter(|route| route.is_non_diffusion_audio())
            .map(|route| route.route_id.as_str())
            .collect()
    }
}

/// Recursively canonicalize any `serde_json::Value` so every object's keys are in deterministic
/// lexicographical order.
pub fn canonicalize_json_value(value: serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let sorted: BTreeMap<String, serde_json::Value> = map
                .into_iter()
                .map(|(k, v)| (k, canonicalize_json_value(v)))
                .collect();
            let mut out = serde_json::Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k, v);
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.into_iter().map(canonicalize_json_value).collect())
        }
        other => other,
    }
}

/// Pure semantic equality check between two `sga.capabilities/2` exports (`M8`, `AC1`).
///
/// Equal semantic contents across a pin change require no artifact refresh or measured rerun.
pub fn semantic_equal(a: &CapabilitiesExportV2, b: &CapabilitiesExportV2) -> bool {
    match (a.to_canonical_json_bytes(), b.to_canonical_json_bytes()) {
        (Ok(left), Ok(right)) => left == right,
        _ => a == b,
    }
}

/// Parse two `sga.capabilities/2` JSON documents and compare their canonical semantic bytes (`M8`).
pub fn canonical_bytes_equal(a: &[u8], b: &[u8]) -> Result<bool> {
    let left = CapabilitiesExportV2::from_json_bytes(a)?.to_canonical_json_bytes()?;
    let right = CapabilitiesExportV2::from_json_bytes(b)?.to_canonical_json_bytes()?;
    Ok(left == right)
}

// -------------------------------------------------------------------------------------------------
// Runtime-vs-Export Disagreement Refusal (`REG-3`)
// -------------------------------------------------------------------------------------------------

/// Typed classification of a disagreement between a worker's live linked registry and an exported
/// `sga.capabilities/2` document (`REG-3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExportDisagreementKind {
    SchemaVersionMismatch,
    PlatformMismatch,
    BackendMismatch,
    FeatureSetMismatch,
    AudioBackendMismatch,
    AdvancedQuantTiersMismatch,
    RejectedQuantsMismatch,
    SnapshotPreparersMismatch,
    MissingRouteInRuntime,
    ExtraRouteInRuntime,
    RouteFeatureApplicabilityMismatch,
    RouteDefinitionMismatch,
    MissingAudioRouteInRuntime,
    ExtraAudioRouteInRuntime,
    AudioRouteDefinitionMismatch,
    FeatureRoutesMismatch,
    LlmModelsMismatch,
    TrainersMismatch,
    CaptionersMismatch,
    TranscribersMismatch,
    EmbeddersMismatch,
    RefModExtractorsMismatch,
    TransformsMismatch,
    ImportedModelsMismatch,
    CheckpointAdaptersMismatch,
    BespokeWaiversMismatch,
    WholeJobWorkLimitsMismatch,
}

/// One concrete typed disagreement between the authoritative runtime catalog and a build export.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportDisagreement {
    pub kind: ExportDisagreementKind,
    pub subject: String,
    pub detail: String,
}

/// Typed refusal returned when a worker's linked engine disagrees with an exported capability
/// document (`REG-3`).
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "linked runtime disagrees with capability export ({} disagreement(s)): {}",
    self.disagreements.len(),
    self.summary()
)]
pub struct ExportDisagreementError {
    pub disagreements: Vec<ExportDisagreement>,
}

impl ExportDisagreementError {
    pub fn summary(&self) -> String {
        self.disagreements
            .iter()
            .take(5)
            .map(|d| format!("{:?}[{}]: {}", d.kind, d.subject, d.detail))
            .collect::<Vec<_>>()
            .join("; ")
    }
}

/// Verify that a live linked runtime's export matches an expected `sga.capabilities/2` document.
///
/// Per `REG-3`, the worker's linked engine is authoritative at runtime; on any disagreement this
/// returns a typed [`ExportDisagreementError`] rather than silently proceeding.
pub fn verify_runtime_against_export(
    runtime: &CapabilitiesExportV2,
    expected: &CapabilitiesExportV2,
) -> std::result::Result<(), ExportDisagreementError> {
    let mut disagreements = Vec::new();

    if runtime.schema_version != expected.schema_version {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::SchemaVersionMismatch,
            subject: "schema_version".into(),
            detail: format!(
                "runtime {:?} != export {:?}",
                runtime.schema_version, expected.schema_version
            ),
        });
    }
    if runtime.platform != expected.platform {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::PlatformMismatch,
            subject: "platform".into(),
            detail: format!(
                "runtime {:?} != export {:?}",
                runtime.platform, expected.platform
            ),
        });
    }
    if runtime.backend != expected.backend {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::BackendMismatch,
            subject: "backend".into(),
            detail: format!(
                "runtime {:?} != export {:?}",
                runtime.backend, expected.backend
            ),
        });
    }
    if runtime.feature_set != expected.feature_set {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::FeatureSetMismatch,
            subject: "feature_set".into(),
            detail: format!(
                "runtime {:?} != export {:?}",
                runtime.feature_set, expected.feature_set
            ),
        });
    }
    if runtime.audio_backend != expected.audio_backend {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::AudioBackendMismatch,
            subject: "audio_backend".into(),
            detail: format!(
                "runtime {:?} != export {:?}",
                runtime.audio_backend, expected.audio_backend
            ),
        });
    }
    if runtime.advanced_quant_tiers != expected.advanced_quant_tiers {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::AdvancedQuantTiersMismatch,
            subject: "advanced_quant_tiers".into(),
            detail: format!(
                "runtime {:?} != export {:?}",
                runtime.advanced_quant_tiers, expected.advanced_quant_tiers
            ),
        });
    }
    if runtime.rejected_quants != expected.rejected_quants {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::RejectedQuantsMismatch,
            subject: "rejected_quants".into(),
            detail: "rejected quantization surface differs".into(),
        });
    }
    if runtime.snapshot_preparer_backends != expected.snapshot_preparer_backends
        || runtime.audio_snapshot_preparer_backends != expected.audio_snapshot_preparer_backends
    {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::SnapshotPreparersMismatch,
            subject: "snapshot_preparer_backends".into(),
            detail: format!(
                "runtime main={:?} audio={:?} != export main={:?} audio={:?}",
                runtime.snapshot_preparer_backends,
                runtime.audio_snapshot_preparer_backends,
                expected.snapshot_preparer_backends,
                expected.audio_snapshot_preparer_backends
            ),
        });
    }

    diff_route_maps(
        &runtime.routes,
        &expected.routes,
        ExportDisagreementKind::MissingRouteInRuntime,
        ExportDisagreementKind::ExtraRouteInRuntime,
        ExportDisagreementKind::RouteFeatureApplicabilityMismatch,
        ExportDisagreementKind::RouteDefinitionMismatch,
        &mut disagreements,
    );
    diff_route_maps(
        &runtime.audio_routes,
        &expected.audio_routes,
        ExportDisagreementKind::MissingAudioRouteInRuntime,
        ExportDisagreementKind::ExtraAudioRouteInRuntime,
        ExportDisagreementKind::RouteFeatureApplicabilityMismatch,
        ExportDisagreementKind::AudioRouteDefinitionMismatch,
        &mut disagreements,
    );

    if runtime.feature_routes != expected.feature_routes {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::FeatureRoutesMismatch,
            subject: "feature_routes".into(),
            detail: format!(
                "runtime has {} feature route(s), export has {}",
                runtime.feature_routes.len(),
                expected.feature_routes.len()
            ),
        });
    }
    if runtime.llm_models != expected.llm_models {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::LlmModelsMismatch,
            subject: "llm_models".into(),
            detail: format!(
                "runtime ids {:?} != export ids {:?}",
                runtime.llm_models.keys().collect::<Vec<_>>(),
                expected.llm_models.keys().collect::<Vec<_>>()
            ),
        });
    }
    if runtime.trainers != expected.trainers {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::TrainersMismatch,
            subject: "trainers".into(),
            detail: format!(
                "runtime ids {:?} != export ids {:?}",
                runtime.trainers.keys().collect::<Vec<_>>(),
                expected.trainers.keys().collect::<Vec<_>>()
            ),
        });
    }
    if runtime.captioners != expected.captioners {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::CaptionersMismatch,
            subject: "captioners".into(),
            detail: "captioner descriptors differ".into(),
        });
    }
    if runtime.transcribers != expected.transcribers {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::TranscribersMismatch,
            subject: "transcribers".into(),
            detail: "transcriber descriptors differ".into(),
        });
    }
    if runtime.embedders != expected.embedders {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::EmbeddersMismatch,
            subject: "embedders".into(),
            detail: "embedder descriptors differ".into(),
        });
    }
    if runtime.refmod_extractors != expected.refmod_extractors {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::RefModExtractorsMismatch,
            subject: "refmod_extractors".into(),
            detail: format!(
                "runtime ids {:?} != export ids {:?}",
                runtime.refmod_extractors.keys().collect::<Vec<_>>(),
                expected.refmod_extractors.keys().collect::<Vec<_>>()
            ),
        });
    }
    if runtime.transforms != expected.transforms {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::TransformsMismatch,
            subject: "transforms".into(),
            detail: "transform descriptors differ".into(),
        });
    }
    if runtime.imported_models != expected.imported_models {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::ImportedModelsMismatch,
            subject: "imported_models".into(),
            detail: "imported model routes differ".into(),
        });
    }
    if runtime.checkpoint_adapters != expected.checkpoint_adapters {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::CheckpointAdaptersMismatch,
            subject: "checkpoint_adapters".into(),
            detail: "checkpoint adapters differ".into(),
        });
    }
    if runtime.bespoke_waivers != expected.bespoke_waivers {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::BespokeWaiversMismatch,
            subject: "bespoke_waivers".into(),
            detail: "bespoke utility crates or waivers differ".into(),
        });
    }
    if runtime.whole_job_work_limits != expected.whole_job_work_limits {
        disagreements.push(ExportDisagreement {
            kind: ExportDisagreementKind::WholeJobWorkLimitsMismatch,
            subject: "whole_job_work_limits".into(),
            detail: format!(
                "runtime {:?} != export {:?}",
                runtime.whole_job_work_limits, expected.whole_job_work_limits
            ),
        });
    }

    if disagreements.is_empty() {
        Ok(())
    } else {
        Err(ExportDisagreementError { disagreements })
    }
}

fn diff_route_maps(
    runtime: &BTreeMap<String, ExportedRouteV2>,
    expected: &BTreeMap<String, ExportedRouteV2>,
    missing_kind: ExportDisagreementKind,
    extra_kind: ExportDisagreementKind,
    feature_kind: ExportDisagreementKind,
    definition_kind: ExportDisagreementKind,
    out: &mut Vec<ExportDisagreement>,
) {
    let all_keys: BTreeSet<&String> = runtime.keys().chain(expected.keys()).collect();
    for key in all_keys {
        match (runtime.get(key), expected.get(key)) {
            (None, Some(_)) => out.push(ExportDisagreement {
                kind: missing_kind,
                subject: key.clone(),
                detail: format!("route '{key}' is present in export but absent in linked runtime"),
            }),
            (Some(_), None) => out.push(ExportDisagreement {
                kind: extra_kind,
                subject: key.clone(),
                detail: format!("route '{key}' is present in linked runtime but absent in export"),
            }),
            (Some(rt), Some(exp)) if rt != exp => {
                if rt.features != exp.features {
                    out.push(ExportDisagreement {
                        kind: feature_kind,
                        subject: key.clone(),
                        detail: format!(
                            "route '{key}' computed HOOK-4 feature applicability differs between linked runtime and export"
                        ),
                    });
                }
                let mut rt_without_features = rt.clone();
                let mut exp_without_features = exp.clone();
                rt_without_features.features.clear();
                exp_without_features.features.clear();
                if rt_without_features != exp_without_features {
                    out.push(ExportDisagreement {
                        kind: definition_kind,
                        subject: key.clone(),
                        detail: format!(
                            "route '{key}' capabilities, defaults, limits, or modes differ between linked runtime and export"
                        ),
                    });
                }
            }
            _ => {}
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Exported Route Schema (`ExportedRouteV2`)
// -------------------------------------------------------------------------------------------------

/// Complete exported specification for one generation route (media or audio).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportedRouteV2 {
    pub route_id: String,
    pub family: String,
    pub backend: String,
    pub modality: String,
    pub mac_only: bool,
    pub modes: Vec<String>,
    pub denoiser: ExportedModelBindingV2,
    pub defaults: ExportedRouteDefaultsV2,
    pub limits: ExportedProductLimitsV2,
    pub solvers: Vec<String>,
    pub schedules: Vec<String>,
    pub guidance: ExportedGuidanceSurfaceV2,
    pub conditioning: ExportedConditioningSurfaceV2,
    pub adapters: ExportedAdapterSurfaceV2,
    pub quant: ExportedQuantSurfaceV2,
    pub preview: String,
    pub decoders: ExportedDecoderSurfaceV2,
    pub seed_and_batch: ExportedSeedAndBatchV2,
    /// Computed `HOOK-4` Feature applicability, refusal reasons, and parameter limits, sorted by
    /// `feature_id`.
    pub features: Vec<ExportedFeatureApplicabilityV2>,
    pub memory: ExportedMemorySurfaceV2,
    pub weight_plan: ExportedWeightPlanV2,
    /// Complete computed `Capabilities` surface so every SceneWorks consumer can migrate without
    /// losing any field.
    pub capabilities: ExportedCapabilitiesV2,
    /// The checkpoint variants this route may load, each with the capability surface its loaded
    /// provider serves. Absent on a route with one checkpoint identity (and in older exports).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_variants: Option<ExportedCheckpointVariantsV2>,
}

/// The checkpoint variants of one exported route (`RouteBindings::with_checkpoint_variants`).
///
/// A consumer that selects a variant reads that variant's `capabilities` instead of the route-level
/// surface for every capability the variant changes, for example `capabilities.nag` to refuse
/// Normalized Attention Guidance on a variant that cannot serve it before enqueue. A consumer that
/// selects none runs `default`, and reads `variants[default]` for what that load serves: the
/// route-level `capabilities` is the route's pre-load identity, which a provider may declare as its
/// default variant's surface or as the union over its variants (the MLX LTX-2.5 route does the
/// latter), so it is never narrower than any variant but need not equal the default.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportedCheckpointVariantsV2 {
    /// Stable snake_case axis the variant is selected on (e.g. `"transformer_variant"`).
    pub axis: String,
    /// Variant loaded when the consumer selects none; always a key of `variants`.
    pub default: String,
    /// Variant value -> what a provider loaded with that checkpoint serves.
    pub variants: BTreeMap<String, ExportedCheckpointVariantV2>,
}

/// What one checkpoint variant serves.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportedCheckpointVariantV2 {
    /// The complete capability surface of the loaded variant's descriptor.
    pub capabilities: ExportedCapabilitiesV2,
}

impl ExportedCheckpointVariantsV2 {
    /// Export a route's declared [`crate::RouteCheckpointVariants`].
    pub fn from_declaration(variants: &crate::RouteCheckpointVariants) -> Self {
        Self {
            axis: variants.axis.to_string(),
            default: variants.default.to_string(),
            variants: variants
                .variants
                .iter()
                .map(|variant| {
                    (
                        variant.id.to_string(),
                        ExportedCheckpointVariantV2 {
                            capabilities: ExportedCapabilitiesV2::from_capabilities(
                                &(variant.descriptor)().capabilities,
                            ),
                        },
                    )
                })
                .collect(),
        }
    }
}

impl ExportedRouteV2 {
    /// Whether this exported route is an audio diffusion/flow runner route (`modality == "audio"`,
    /// `has_render_plan == true`, non-`non_diffusion` denoiser, non-empty `solvers`).
    pub fn supports_audio_denoise_runner(&self) -> bool {
        self.modality == "audio"
            && self.memory.has_render_plan
            && self.denoiser.kind != "non_diffusion"
            && !self.solvers.is_empty()
    }

    /// Whether this exported route is a non-diffusion/AR audio route (`modality == "audio"`,
    /// `denoiser.kind == "non_diffusion"`, `has_render_plan == false`).
    pub fn is_non_diffusion_audio(&self) -> bool {
        self.modality == "audio"
            && self.denoiser.kind == "non_diffusion"
            && !self.memory.has_render_plan
    }

    /// Whether this exported audio route is structurally retained for `ENG-16` (`FEAT-2` chained
    /// denoise) acceptance while `ENG-16` remains open (`SW-7021`, `ENG-14`, `E4`).
    pub fn is_retained_for_eng16_audio_chain_acceptance(&self) -> bool {
        self.supports_audio_denoise_runner()
            && self
                .features
                .iter()
                .any(|f| f.feature_id == "trajectory_observer" && f.applicable)
    }

    /// Construct an [`ExportedRouteV2`] purely from a primary [`RouteRecord`] and its owning
    /// [`ProviderRegistry`] context (for memory/plan registrations and `HOOK-4` evaluation).
    pub fn from_route_record(
        record: &RouteRecord,
        registry: Option<&ProviderRegistry>,
        control_required: bool,
    ) -> Self {
        let descriptor = record.compute_descriptor();
        let features_map = match registry {
            Some(reg) => reg.generator_feature_applicability(&descriptor),
            None => crate::FeatureRegistry::standard().evaluate_route_record(record),
        };
        let features: Vec<ExportedFeatureApplicabilityV2> = features_map
            .values()
            .map(ExportedFeatureApplicabilityV2::from_feature_applicability)
            .collect();

        let has_memory_contract = record.bindings.memory.contract.is_some()
            || registry.is_some_and(|reg| {
                reg.memory_strategy_registrations()
                    .any(|m| m.provider_id == record.route_id)
            });
        let has_memory_fixture = has_memory_contract
            && record
                .structure
                .memory_contract
                .as_ref()
                .is_some_and(|spec| !spec.resident_only);
        let has_memory_behavior = record.bindings.memory.execution.is_some()
            || registry.is_some_and(|reg| {
                reg.memory_execution_registrations()
                    .any(|m| m.provider_id == record.route_id)
            });
        let has_render_plan = record.bindings.render_plan.is_some()
            || registry.is_some_and(|reg| reg.render_plan_registration(record.route_id).is_some());
        let has_video_plan = record.bindings.video_plan.is_some()
            || registry.is_some_and(|reg| reg.has_video_plan(record.route_id));

        let capabilities = &descriptor.capabilities;
        let staged_residency = staged_residency_for_route(record, capabilities);
        let modes = derive_route_modes(
            record.modality,
            capabilities,
            record.structure.conditioning.pass0_requirement,
            control_required,
        );
        let alternate_decoder_ids = derive_alternate_decoders(
            record.backend,
            record.route_id,
            record.structure.latent_codec.output_latent_space,
        );

        Self {
            route_id: record.route_id.to_string(),
            family: record.family.to_string(),
            backend: record.backend.to_string(),
            modality: modality_name(record.modality).to_string(),
            mac_only: record.mac_only,
            modes,
            denoiser: ExportedModelBindingV2::from_binding(&record.structure.denoiser),
            defaults: ExportedRouteDefaultsV2::from_defaults(&record.defaults),
            limits: ExportedProductLimitsV2::from_limits(&record.limits),
            solvers: capabilities
                .samplers
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            schedules: capabilities
                .schedulers
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            guidance: ExportedGuidanceSurfaceV2 {
                methods: capabilities
                    .supported_guidance_methods
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect(),
                supports_guidance: capabilities.supports_guidance,
                supports_true_cfg: capabilities.supports_true_cfg,
                supports_cfg_interval: capabilities.supports_cfg_interval,
                requires_sigma_shift: capabilities.requires_sigma_shift,
                supports_h3_image_sampler: capabilities.supports_h3_image_sampler,
                pag: capabilities.pag.clone(),
                nag: capabilities.nag,
            },
            conditioning: ExportedConditioningSurfaceV2 {
                kinds: capabilities
                    .conditioning
                    .iter()
                    .copied()
                    .map(conditioning_name)
                    .map(str::to_string)
                    .collect(),
                control_kinds: record
                    .structure
                    .conditioning
                    .control_kinds
                    .as_ref()
                    .map(ExportedControlKindsV2::from_accepted),
                pass0_requirement: pass0_requirement_name(
                    record.structure.conditioning.pass0_requirement,
                )
                .to_string(),
                low_res_start_forbids_reference_conditioning: record
                    .structure
                    .conditioning
                    .pass0_requirement
                    == Pass0ConditioningRequirement::NoiseStartSupported
                    && record
                        .structure
                        .conditioning
                        .low_res_start_forbids_reference_conditioning,
                aligned: derive_conditioning_alignment_for_modules(
                    &capabilities.conditioning,
                    record.structure.conditioning.pass0_requirement,
                    &record.structure.conditioning.module_specs,
                ),
                supports_negative_prompt: capabilities.supports_negative_prompt,
                modules: record
                    .structure
                    .conditioning
                    .modules
                    .iter()
                    .map(|m| (*m).to_string())
                    .collect(),
                module_specs: record
                    .structure
                    .conditioning
                    .module_specs
                    .iter()
                    .map(ExportedConditioningModuleSpecV2::from_spec)
                    .collect(),
            },
            adapters: ExportedAdapterSurfaceV2 {
                supports_lora: capabilities.supports_lora,
                supports_lokr: capabilities.supports_lokr,
                install_policy: adapter_install_policy_name(
                    record.structure.adapters.install_policy,
                )
                .to_string(),
                supports_per_phase: capabilities.supports_phases
                    && (capabilities.supports_lora || capabilities.supports_lokr)
                    && record.structure.adapters.supports_residual_switch(),
            },
            quant: ExportedQuantSurfaceV2 {
                supported_tiers: capabilities
                    .supported_quants
                    .iter()
                    .copied()
                    .map(quant_name)
                    .map(str::to_string)
                    .collect(),
                component_precision_floors: capabilities
                    .component_precision_floors
                    .iter()
                    .copied()
                    .map(ExportedComponentPrecisionFloorV2::from_floor)
                    .collect(),
            },
            preview: preview_support_name(record.structure.output.preview).to_string(),
            decoders: ExportedDecoderSurfaceV2 {
                codec_id: record.structure.latent_codec.codec_id.map(str::to_string),
                output_latent_space: record
                    .structure
                    .latent_codec
                    .output_latent_space
                    .map(ExportedLatentSpaceV2::from_space),
                pixel_stride: record
                    .structure
                    .latent_codec
                    .effective_pixel_stride(record.limits.size_floor),
                token_width: record.structure.latent_codec.effective_token_width(),
                supports_diffusion_decoder: capabilities.supports_diffusion_decoder,
                alternate_decoder_ids,
                tiling_law: record
                    .structure
                    .latent_codec
                    .tiling_law
                    .map(ExportedTilingLawV2::from_tiling_law),
                normalization: record
                    .structure
                    .latent_codec
                    .effective_normalization()
                    .map(ExportedLatentSpaceV2::format_normalization),
            },
            seed_and_batch: ExportedSeedAndBatchV2::from_semantics(&record.seed_and_batch),
            features,
            memory: ExportedMemorySurfaceV2 {
                has_memory_contract,
                has_memory_fixture,
                has_memory_behavior,
                has_render_plan,
                render_plan_scope: has_render_plan
                    .then(|| render_plan_scope_name(record.bindings.render_plan_scope).to_string()),
                has_video_plan,
                supports_sequential_offload: capabilities.supports_sequential_offload,
                unconditionally_engages_staged_residency: staged_residency
                    == StagedResidencyAvailability::UnconditionallyEngaged,
                staged_residency_availability: staged_residency_name(staged_residency).to_string(),
                supports_kv_cache: capabilities.supports_kv_cache,
                request_memory_strategies: capabilities
                    .request_memory_strategies
                    .iter()
                    .copied()
                    .map(memory_strategy_name)
                    .map(str::to_string)
                    .collect(),
                residency_phases: record
                    .structure
                    .residency
                    .lifetime_graph
                    .iter()
                    .map(ExportedResidencyPhaseV2::from_node)
                    .collect(),
            },
            weight_plan: ExportedWeightPlanV2 {
                source_kind: weight_source_kind_name(record.structure.weight_plan.source_kind)
                    .to_string(),
                required_components: record
                    .structure
                    .weight_plan
                    .required_components
                    .iter()
                    .map(|c| (*c).to_string())
                    .collect(),
                requires_control_overlay: record.structure.weight_plan.requires_control_overlay,
                requires_ip_adapter_overlay: record
                    .structure
                    .weight_plan
                    .requires_ip_adapter_overlay,
                requires_identity_overlay: record.structure.weight_plan.requires_identity_overlay,
                supports_ar_load_controls: record.structure.weight_plan.supports_ar_load_controls,
                text_encoders: record
                    .structure
                    .text_encoders
                    .encoders
                    .iter()
                    .map(|e| ExportedTextEncoderV2 {
                        name: e.name.to_string(),
                        max_sequence_length: e.max_sequence_length,
                    })
                    .collect(),
                upsamplers: record
                    .structure
                    .upsamplers
                    .components
                    .iter()
                    .map(|u| (*u).to_string())
                    .collect(),
                has_encoder_contract: record.structure.text_encoders.encoder_contract.is_some(),
            },
            capabilities: ExportedCapabilitiesV2::from_capabilities(capabilities),
            checkpoint_variants: record
                .bindings
                .checkpoint_variants
                .as_ref()
                .map(ExportedCheckpointVariantsV2::from_declaration),
        }
    }

    /// Fallback constructor when a generator exists without a `RouteRecord` (used only by
    /// synthetic test registries; production catalogs enforce 100% `RouteRecord` registration).
    pub fn from_descriptor(
        descriptor: &ModelDescriptor,
        registry: Option<&ProviderRegistry>,
        control_required: bool,
    ) -> Self {
        let capabilities = &descriptor.capabilities;
        let features_map = match registry {
            Some(reg) => reg.generator_feature_applicability(descriptor),
            None => {
                let route =
                    crate::FeatureRouteStructure::from_descriptor_and_plan(descriptor, None);
                crate::FeatureRegistry::standard().evaluate_route(&route)
            }
        };
        let features: Vec<ExportedFeatureApplicabilityV2> = features_map
            .values()
            .map(ExportedFeatureApplicabilityV2::from_feature_applicability)
            .collect();
        let has_memory_contract = registry.is_some_and(|reg| {
            reg.memory_strategy_registrations()
                .any(|m| m.provider_id == descriptor.id)
        });
        let has_memory_fixture = has_memory_contract
            && registry.is_some_and(|reg| {
                reg.route_record(descriptor.id).is_some_and(|r| {
                    r.structure
                        .memory_contract
                        .as_ref()
                        .is_some_and(|spec| !spec.resident_only)
                })
            });
        let has_memory_behavior = registry.is_some_and(|reg| {
            reg.memory_execution_registrations()
                .any(|m| m.provider_id == descriptor.id)
        });
        let has_render_plan =
            registry.is_some_and(|reg| reg.render_plan_registration(descriptor.id).is_some());
        let has_video_plan = registry.is_some_and(|reg| reg.has_video_plan(descriptor.id));
        let modes = derive_route_modes(
            descriptor.modality,
            capabilities,
            capabilities.pass0_requirement,
            control_required,
        );
        let alternate_decoder_ids = derive_alternate_decoders(
            descriptor.backend,
            descriptor.id,
            descriptor.denoiser_output_latent_space,
        );

        Self {
            route_id: descriptor.id.to_string(),
            family: descriptor.family.to_string(),
            backend: descriptor.backend.to_string(),
            modality: modality_name(descriptor.modality).to_string(),
            mac_only: capabilities.mac_only,
            modes,
            denoiser: ExportedModelBindingV2 {
                kind: "unspecified".into(),
                name: descriptor.family.to_string(),
                supports_geometry_change: capabilities.supports_low_res_start,
                supports_renoise_from_clean: capabilities.supports_low_res_start,
                supports_read_only_boundary_estimate: capabilities.supports_low_res_start,
                supports_multiphase_denoise: capabilities.supports_phases,
                supports_expert_switching: false,
                pag: capabilities.pag.clone(),
                nag: capabilities.nag,
            },
            defaults: ExportedRouteDefaultsV2::default(),
            limits: ExportedProductLimitsV2 {
                min_size: capabilities.min_size,
                max_size: capabilities.max_size,
                size_floor: ExportedSizeFloorV2::from_size_floor(capabilities.size_floor),
                supported_steps: ExportedStepSupportV2::from_step_support(
                    &capabilities.supported_steps,
                ),
                max_audio_duration_secs: capabilities.max_audio_duration_secs,
            },
            solvers: capabilities
                .samplers
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            schedules: capabilities
                .schedulers
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            guidance: ExportedGuidanceSurfaceV2 {
                methods: capabilities
                    .supported_guidance_methods
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect(),
                supports_guidance: capabilities.supports_guidance,
                supports_true_cfg: capabilities.supports_true_cfg,
                supports_cfg_interval: capabilities.supports_cfg_interval,
                requires_sigma_shift: capabilities.requires_sigma_shift,
                supports_h3_image_sampler: capabilities.supports_h3_image_sampler,
                pag: capabilities.pag.clone(),
                nag: capabilities.nag,
            },
            conditioning: ExportedConditioningSurfaceV2 {
                kinds: capabilities
                    .conditioning
                    .iter()
                    .copied()
                    .map(conditioning_name)
                    .map(str::to_string)
                    .collect(),
                control_kinds: descriptor
                    .control_kinds
                    .as_ref()
                    .map(ExportedControlKindsV2::from_accepted),
                pass0_requirement: pass0_requirement_name(capabilities.pass0_requirement)
                    .to_string(),
                low_res_start_forbids_reference_conditioning: capabilities.supports_low_res_start
                    && capabilities.pass0_requirement
                        == Pass0ConditioningRequirement::NoiseStartSupported
                    && capabilities
                        .conditioning
                        .contains(&ConditioningKind::Reference)
                    && !capabilities.allows_low_res_start_single_ref_img2img,
                aligned: derive_conditioning_alignment_for_modules(
                    &capabilities.conditioning,
                    capabilities.pass0_requirement,
                    &capabilities.conditioning_modules,
                ),
                supports_negative_prompt: capabilities.supports_negative_prompt,
                modules: Vec::new(),
                module_specs: capabilities
                    .conditioning_modules
                    .iter()
                    .map(ExportedConditioningModuleSpecV2::from_spec)
                    .collect(),
            },
            adapters: ExportedAdapterSurfaceV2 {
                supports_lora: capabilities.supports_lora,
                supports_lokr: capabilities.supports_lokr,
                install_policy: if capabilities.supports_lora || capabilities.supports_lokr {
                    "forward_residual".into()
                } else {
                    "unsupported".into()
                },
                supports_per_phase: capabilities.supports_phases
                    && (capabilities.supports_lora || capabilities.supports_lokr),
            },
            quant: ExportedQuantSurfaceV2 {
                supported_tiers: capabilities
                    .supported_quants
                    .iter()
                    .copied()
                    .map(quant_name)
                    .map(str::to_string)
                    .collect(),
                component_precision_floors: capabilities
                    .component_precision_floors
                    .iter()
                    .copied()
                    .map(ExportedComponentPrecisionFloorV2::from_floor)
                    .collect(),
            },
            preview: if capabilities.supports_preview {
                "latent_projection".into()
            } else {
                "unsupported".into()
            },
            decoders: ExportedDecoderSurfaceV2 {
                codec_id: None,
                output_latent_space: descriptor
                    .denoiser_output_latent_space
                    .map(ExportedLatentSpaceV2::from_space),
                pixel_stride: capabilities.size_floor.explicit_size_multiple(),
                token_width: None,
                supports_diffusion_decoder: capabilities.supports_diffusion_decoder,
                alternate_decoder_ids,
                tiling_law: None,
                normalization: descriptor
                    .denoiser_output_latent_space
                    .map(|space| ExportedLatentSpaceV2::format_normalization(space.normalization)),
            },
            seed_and_batch: ExportedSeedAndBatchV2 {
                seed_scheme: seed_scheme_name(SeedScheme::DeterministicOffset).to_string(),
                image_index_seed_relation: seed_index_relation(SeedScheme::DeterministicOffset)
                    .to_string(),
                max_count: capabilities.max_count,
                supports_prompt_batch: capabilities.supports_prompt_batch,
            },
            features,
            memory: ExportedMemorySurfaceV2 {
                has_memory_contract,
                has_memory_fixture,
                has_memory_behavior,
                has_render_plan,
                render_plan_scope: has_render_plan.then(|| "single_and_multi_pass".into()),
                has_video_plan,
                supports_sequential_offload: capabilities.supports_sequential_offload,
                unconditionally_engages_staged_residency: capabilities
                    .unconditionally_engages_staged_residency,
                staged_residency_availability: staged_residency_name(
                    capabilities.staged_residency_availability(),
                )
                .to_string(),
                supports_kv_cache: capabilities.supports_kv_cache,
                request_memory_strategies: capabilities
                    .request_memory_strategies
                    .iter()
                    .copied()
                    .map(memory_strategy_name)
                    .map(str::to_string)
                    .collect(),
                residency_phases: Vec::new(),
            },
            weight_plan: ExportedWeightPlanV2 {
                source_kind: weight_source_kind_name(WeightSourceKind::SnapshotDirectory)
                    .to_string(),
                required_components: descriptor
                    .required_components
                    .iter()
                    .map(|c| (*c).to_string())
                    .collect(),
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                supports_ar_load_controls: capabilities.supports_ar_load_controls,
                text_encoders: Vec::new(),
                upsamplers: Vec::new(),
                has_encoder_contract: descriptor.encoder_contract.is_some(),
            },
            capabilities: ExportedCapabilitiesV2::from_capabilities(capabilities),
            // Checkpoint variants are a `RouteRecord` binding; a bare descriptor declares none.
            checkpoint_variants: None,
        }
    }
}

/// Conditioned / composed feature sub-route exported alongside standalone generators.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportedFeatureRouteV2 {
    pub route_id: String,
    pub parent_provider_id: Option<String>,
    pub family: String,
    pub backend: String,
    pub modality: String,
    pub has_render_plan: bool,
    pub features: Vec<ExportedFeatureApplicabilityV2>,
    pub capabilities: ExportedCapabilitiesV2,
}

/// Exported denoiser binding summary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportedModelBindingV2 {
    pub kind: String,
    pub name: String,
    pub supports_geometry_change: bool,
    pub supports_renoise_from_clean: bool,
    pub supports_read_only_boundary_estimate: bool,
    pub supports_multiphase_denoise: bool,
    pub supports_expert_switching: bool,
    pub pag: Option<PagCapability>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nag: Option<crate::NagCapability>,
}

impl ExportedModelBindingV2 {
    pub fn from_binding(binding: &ModelBinding) -> Self {
        let name = match binding {
            ModelBinding::FamilyModel(spec) => spec.model_id.to_string(),
            ModelBinding::FamilyDriver(spec) => spec.support.driver_id.to_string(),
            ModelBinding::NonDiffusion { architecture } => (*architecture).to_string(),
        };
        Self {
            kind: binding.kind_str().to_string(),
            name,
            supports_geometry_change: binding.supports_geometry_change(),
            supports_renoise_from_clean: binding.supports_renoise_from_clean(),
            supports_read_only_boundary_estimate: binding.supports_read_only_boundary_estimate(),
            supports_multiphase_denoise: binding.supports_multiphase_denoise(),
            supports_expert_switching: binding.supports_expert_switching(),
            pag: binding.pag().cloned(),
            nag: binding.nag().copied(),
        }
    }
}

/// Owned, serializable form of [`RouteDefaults`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ExportedRouteDefaultsV2 {
    pub steps: Option<u32>,
    pub guidance: Option<f32>,
    pub sampler: Option<String>,
    pub schedule: Option<String>,
    pub shift: Option<f32>,
    pub strength: Option<f32>,
    pub dimensions: Option<(u32, u32)>,
    pub audio_voice: Option<String>,
    pub audio_sample_rate: Option<u32>,
    pub audio_language: Option<String>,
}

impl ExportedRouteDefaultsV2 {
    pub fn from_defaults(defaults: &RouteDefaults) -> Self {
        Self {
            steps: defaults.steps,
            guidance: defaults.guidance,
            sampler: defaults.sampler.map(str::to_string),
            schedule: defaults.schedule.map(str::to_string),
            shift: defaults.shift,
            strength: defaults.strength,
            dimensions: defaults.dimensions,
            audio_voice: defaults.audio_voice.map(str::to_string),
            audio_sample_rate: defaults.audio_sample_rate,
            audio_language: defaults.audio_language.map(str::to_string),
        }
    }
}

/// Owned, serializable form of [`ProductLimits`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportedProductLimitsV2 {
    pub min_size: u32,
    pub max_size: u32,
    pub size_floor: ExportedSizeFloorV2,
    pub supported_steps: ExportedStepSupportV2,
    pub max_audio_duration_secs: Option<f32>,
}

impl ExportedProductLimitsV2 {
    pub fn from_limits(limits: &ProductLimits) -> Self {
        Self {
            min_size: limits.min_size,
            max_size: limits.max_size,
            size_floor: ExportedSizeFloorV2::from_size_floor(limits.size_floor),
            supported_steps: ExportedStepSupportV2::from_step_support(&limits.supported_steps),
            max_audio_duration_secs: limits.max_audio_duration_secs,
        }
    }
}

/// Serializable representation of [`SizeFloor`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExportedSizeFloorV2 {
    RangeChecked,
    RangeCheckedOnGrid { multiple: u32 },
    RangeCheckedOnGridArea { multiple: u32, max_cells: u32 },
    ResolvedDownstream,
    ResolvedDownstreamExplicitGrid { multiple: u32 },
}

impl ExportedSizeFloorV2 {
    pub fn from_size_floor(floor: SizeFloor) -> Self {
        match floor {
            SizeFloor::RangeChecked => Self::RangeChecked,
            SizeFloor::RangeCheckedOnGrid { multiple } => Self::RangeCheckedOnGrid { multiple },
            SizeFloor::RangeCheckedOnGridArea {
                multiple,
                max_cells,
            } => Self::RangeCheckedOnGridArea {
                multiple,
                max_cells,
            },
            SizeFloor::ResolvedDownstream => Self::ResolvedDownstream,
            SizeFloor::ResolvedDownstreamExplicitGrid { multiple } => {
                Self::ResolvedDownstreamExplicitGrid { multiple }
            }
        }
    }
}

/// Serializable representation of [`StepSupport`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExportedStepSupportV2 {
    Unconstrained,
    Exact { values: Vec<u32> },
    Range { min: u32, max: u32 },
}

impl ExportedStepSupportV2 {
    pub fn from_step_support(support: &StepSupport) -> Self {
        match support {
            StepSupport::Unconstrained => Self::Unconstrained,
            StepSupport::Exact(values) => Self::Exact {
                values: values.to_vec(),
            },
            StepSupport::Range { min, max } => Self::Range {
                min: *min,
                max: *max,
            },
        }
    }
}

/// Exported guidance surface for a route.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportedGuidanceSurfaceV2 {
    pub methods: Vec<String>,
    pub supports_guidance: bool,
    pub supports_true_cfg: bool,
    pub supports_cfg_interval: bool,
    pub requires_sigma_shift: bool,
    pub supports_h3_image_sampler: bool,
    pub pag: Option<PagCapability>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nag: Option<crate::NagCapability>,
}

/// Whether a route's conditioning requires pixel-grid alignment with pass-0 geometry or is
/// geometry-free.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConditioningAlignment {
    GridAligned,
    GeometryFree,
}

/// Exported control-kind acceptance policy.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExportedControlKindsV2 {
    Any,
    Only { kinds: Vec<String> },
}

impl ExportedControlKindsV2 {
    pub fn from_accepted(accepted: &AcceptedControlKinds) -> Self {
        match accepted {
            AcceptedControlKinds::Any => Self::Any,
            AcceptedControlKinds::Only(kinds) => Self::Only {
                kinds: kinds.iter().map(control_kind_name).collect(),
            },
        }
    }
}

/// Exported shared conditioning module metadata (`COMP-5` / `SW-7010` / `HOOK-4`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedConditioningModuleSpecV2 {
    pub module_id: String,
    pub kind: String,
    pub geometry_class: String,
    pub boundary_rebuild_supported: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary_rebuild_refusal_reason: Option<String>,
    pub proof_qualified: bool,
}

impl ExportedConditioningModuleSpecV2 {
    pub fn from_spec(spec: &ConditioningModuleSpec) -> Self {
        let geometry_class = match spec.geometry_class() {
            ConditioningGeometryClass::GridAligned => "grid_aligned",
            ConditioningGeometryClass::GeometryFree => "geometry_free",
        };
        let (boundary_rebuild_supported, boundary_rebuild_refusal_reason) =
            match &spec.boundary_rebuild {
                BoundaryRebuildSupport::Supported => (true, None),
                BoundaryRebuildSupport::Unsupported { reason } => (false, Some(reason.clone())),
            };
        Self {
            module_id: spec.module_id.to_string(),
            kind: spec.kind.as_str().to_string(),
            geometry_class: geometry_class.to_string(),
            boundary_rebuild_supported,
            boundary_rebuild_refusal_reason,
            proof_qualified: spec.proof_qualified,
        }
    }
}

/// Exported conditioning surface for a route.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedConditioningSurfaceV2 {
    pub kinds: Vec<String>,
    pub control_kinds: Option<ExportedControlKindsV2>,
    pub pass0_requirement: String,
    pub low_res_start_forbids_reference_conditioning: bool,
    pub aligned: ConditioningAlignment,
    pub supports_negative_prompt: bool,
    pub modules: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub module_specs: Vec<ExportedConditioningModuleSpecV2>,
}

/// Exported runtime adapter surface for a route.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedAdapterSurfaceV2 {
    pub supports_lora: bool,
    pub supports_lokr: bool,
    pub install_policy: String,
    pub supports_per_phase: bool,
}

/// Exported component precision floor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedComponentPrecisionFloorV2 {
    pub component: String,
    pub selected_tier: String,
    pub resident_tier: String,
}

impl ExportedComponentPrecisionFloorV2 {
    pub fn from_floor(floor: ComponentPrecisionFloor) -> Self {
        Self {
            component: floor.component.as_str().to_string(),
            selected_tier: quant_name(floor.selected_tier).to_string(),
            resident_tier: quant_name(floor.resident_tier).to_string(),
        }
    }
}

/// Exported quantization surface for a route.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedQuantSurfaceV2 {
    pub supported_tiers: Vec<String>,
    pub component_precision_floors: Vec<ExportedComponentPrecisionFloorV2>,
}

/// Exported latent space descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedLatentSpaceV2 {
    pub channels: u16,
    pub spatial_compression_height: u16,
    pub spatial_compression_width: u16,
    pub patch_layout: String,
    pub temporal_law: String,
    pub normalization: String,
}

impl ExportedLatentSpaceV2 {
    pub fn format_normalization(norm: LatentNormalization) -> String {
        match norm {
            LatentNormalization::Identity => "identity".to_string(),
            LatentNormalization::Affine {
                scale_bits,
                shift_bits,
            } => format!("affine:{scale_bits:08x}:{shift_bits:08x}"),
            LatentNormalization::PerChannel(stats) => {
                format!("per_channel:{}:ch={}", stats.identity, stats.channels)
            }
            LatentNormalization::LearnedPerChannel { identity } => {
                format!("learned_per_channel:{identity}")
            }
        }
    }

    pub fn from_space(space: &LatentSpace) -> Self {
        let patch_layout = match space.patch_layout {
            LatentPatchLayout::Unpacked => "unpacked".to_string(),
            LatentPatchLayout::Packed {
                patch_height,
                patch_width,
            } => format!("packed_{patch_height}x{patch_width}"),
        };
        let temporal_law = match space.temporal_law {
            LatentTemporalLaw::None => "none",
            LatentTemporalLaw::Causal4x => "causal_4x",
            LatentTemporalLaw::Causal6x => "causal_6x",
            LatentTemporalLaw::Causal8x => "causal_8x",
        };
        let normalization = Self::format_normalization(space.normalization);
        Self {
            channels: space.channels,
            spatial_compression_height: space.spatial_compression.height,
            spatial_compression_width: space.spatial_compression.width,
            patch_layout,
            temporal_law: temporal_law.to_string(),
            normalization,
        }
    }
}

/// Exported codec tiling law metadata (`SW-6997` / `ENG-10`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedTilingLawV2 {
    pub codec_family: String,
    pub spatial_supported: bool,
    pub spatial_scale: u16,
    pub requires_global_group_norm: bool,
    pub quality_class: String,
    pub decode_override: String,
    pub temporal_supported: bool,
    pub temporal_scale: u16,
    pub causal: bool,
    #[serde(default)]
    pub encode_causal: bool,
}

impl ExportedTilingLawV2 {
    pub fn from_tiling_law(law: &crate::latent_codec::TilingLaw) -> Self {
        Self {
            codec_family: law.codec_family.to_string(),
            spatial_supported: law.spatial.supported,
            spatial_scale: law.spatial.spatial_scale,
            requires_global_group_norm: law.spatial.requires_global_group_norm,
            quality_class: law.spatial.quality_class.as_key().to_string(),
            decode_override: law.decode_override.as_key().to_string(),
            temporal_supported: law.temporal.supported,
            temporal_scale: law.temporal.temporal_scale,
            causal: law.temporal.causal,
            encode_causal: law.temporal.encode_causal,
        }
    }
}

/// Exported decoder / latent-codec surface for a route.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedDecoderSurfaceV2 {
    pub codec_id: Option<String>,
    pub output_latent_space: Option<ExportedLatentSpaceV2>,
    pub pixel_stride: Option<u32>,
    pub token_width: Option<u32>,
    pub supports_diffusion_decoder: bool,
    pub alternate_decoder_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tiling_law: Option<ExportedTilingLawV2>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalization: Option<String>,
}

/// Exported seed derivation & batch count semantics for a route.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedSeedAndBatchV2 {
    pub seed_scheme: String,
    pub image_index_seed_relation: String,
    pub max_count: u32,
    pub supports_prompt_batch: bool,
}

impl ExportedSeedAndBatchV2 {
    pub fn from_semantics(sem: &SeedAndBatchSemantics) -> Self {
        Self {
            seed_scheme: seed_scheme_name(sem.seed_scheme).to_string(),
            image_index_seed_relation: seed_index_relation(sem.seed_scheme).to_string(),
            max_count: sem.max_count,
            supports_prompt_batch: sem.supports_prompt_batch,
        }
    }
}

/// Typed `HOOK-4` refusal reason for a non-applicable Feature.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedFeatureRefusalV2 {
    pub code: String,
    pub message: String,
}

/// Owned representation of `FeatureRelations`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedFeatureRelationsV2 {
    pub conflicts_with_features: Vec<String>,
    pub conflicts_with_axes: Vec<String>,
    pub requires_features: Vec<String>,
    pub requires_capabilities: Vec<String>,
    pub before: Vec<String>,
    pub after: Vec<String>,
}

/// Owned representation of `FeatureMemoryEffect`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedFeatureMemoryEffectV2 {
    pub extra_resident_weight_bytes: u64,
    pub transition_residency: String,
    pub introduces_denoise_phase_boundary: bool,
    pub introduces_pass_boundary: bool,
    pub retains_single_pass_schedule: bool,
}

impl ExportedFeatureMemoryEffectV2 {
    pub fn from_effect(effect: &FeatureMemoryEffect) -> Self {
        let transition_residency = match effect.transition_residency {
            TransitionResidency::None => "none",
            TransitionResidency::InDeviceLatentUnpackResizeRepack => {
                "in_device_latent_unpack_resize_repack"
            }
            TransitionResidency::InDeviceLatentRenoise => "in_device_latent_renoise",
            TransitionResidency::PixelRoundTripProducedReference => {
                "pixel_round_trip_produced_reference"
            }
            TransitionResidency::StagedExpertWeightHandoff => "staged_expert_weight_handoff",
        };
        Self {
            extra_resident_weight_bytes: effect.extra_resident_weight_bytes,
            transition_residency: transition_residency.to_string(),
            introduces_denoise_phase_boundary: effect.introduces_denoise_phase_boundary,
            introduces_pass_boundary: effect.introduces_pass_boundary,
            retains_single_pass_schedule: effect.retains_single_pass_schedule,
        }
    }
}

/// Exported `HOOK-4` Feature applicability, refusal reasons, and parameter limits for one route.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportedFeatureApplicabilityV2 {
    pub feature_id: String,
    pub version: u32,
    pub class: String,
    pub applicable: bool,
    pub parameter_schema: serde_json::Value,
    pub relations: ExportedFeatureRelationsV2,
    pub hook_points: Vec<String>,
    pub memory_effect: ExportedFeatureMemoryEffectV2,
    pub reasons: Vec<ExportedFeatureRefusalV2>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conditions: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub conditioned_routes: BTreeMap<String, ExportedFeatureApplicabilityV2>,
}

impl ExportedFeatureApplicabilityV2 {
    pub fn from_feature_applicability(app: &FeatureApplicability) -> Self {
        Self {
            feature_id: app.feature_id.to_string(),
            version: app.version,
            class: app.class.as_str().to_string(),
            applicable: app.applicable,
            parameter_schema: canonicalize_json_value(app.parameter_schema.to_json_map()),
            relations: ExportedFeatureRelationsV2 {
                conflicts_with_features: app
                    .relations
                    .conflicts_with_features
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect(),
                conflicts_with_axes: app
                    .relations
                    .conflicts_with_axes
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect(),
                requires_features: app
                    .relations
                    .requires_features
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect(),
                requires_capabilities: app
                    .relations
                    .requires_capabilities
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect(),
                before: app
                    .relations
                    .before
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect(),
                after: app
                    .relations
                    .after
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect(),
            },
            hook_points: app
                .hook_points
                .iter()
                .map(|p| p.as_str().to_string())
                .collect(),
            memory_effect: ExportedFeatureMemoryEffectV2::from_effect(&app.memory_effect),
            reasons: app
                .reasons
                .iter()
                .map(|r| ExportedFeatureRefusalV2 {
                    code: r.code.as_str().to_string(),
                    message: r.message.clone(),
                })
                .collect(),
            conditions: app.conditions.clone(),
            conditioned_routes: app
                .conditioned_routes
                .iter()
                .map(|(k, v)| (k.clone(), Self::from_feature_applicability(v)))
                .collect(),
        }
    }
}

/// Exported residency lifetime node.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedResidencyPhaseV2 {
    pub phase: String,
    pub components: Vec<String>,
    pub droppable_after_phase: bool,
}

impl ExportedResidencyPhaseV2 {
    pub fn from_node(node: &ResidencyPhaseNode) -> Self {
        let phase = match node.phase {
            ResidencyPhaseKind::PromptEncode => "prompt_encode",
            ResidencyPhaseKind::ConditioningEncode => "conditioning_encode",
            ResidencyPhaseKind::Denoise => "denoise",
            ResidencyPhaseKind::Upsample => "upsample",
            ResidencyPhaseKind::Decode => "decode",
            ResidencyPhaseKind::AudioSynthesize => "audio_synthesize",
        };
        Self {
            phase: phase.to_string(),
            components: node.components.iter().map(|c| (*c).to_string()).collect(),
            droppable_after_phase: node.droppable_after_phase,
        }
    }
}

/// Exported memory contract & residency strategy surface for a route.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedMemorySurfaceV2 {
    pub has_memory_contract: bool,
    pub has_memory_fixture: bool,
    pub has_memory_behavior: bool,
    pub has_render_plan: bool,
    pub render_plan_scope: Option<String>,
    pub has_video_plan: bool,
    pub supports_sequential_offload: bool,
    pub unconditionally_engages_staged_residency: bool,
    pub staged_residency_availability: String,
    pub supports_kv_cache: bool,
    pub request_memory_strategies: Vec<String>,
    pub residency_phases: Vec<ExportedResidencyPhaseV2>,
}

/// Exported text encoder component declaration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedTextEncoderV2 {
    pub name: String,
    pub max_sequence_length: Option<u32>,
}

/// Exported weight plan and component requirements for a route.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedWeightPlanV2 {
    pub source_kind: String,
    pub required_components: Vec<String>,
    pub requires_control_overlay: bool,
    pub requires_ip_adapter_overlay: bool,
    pub requires_identity_overlay: bool,
    pub supports_ar_load_controls: bool,
    pub text_encoders: Vec<ExportedTextEncoderV2>,
    pub upsamplers: Vec<String>,
    pub has_encoder_contract: bool,
}

// -------------------------------------------------------------------------------------------------
// Complete Owned `Capabilities` Mirror (`ExportedCapabilitiesV2`)
// -------------------------------------------------------------------------------------------------

/// Complete owned, serializable representation of [`Capabilities`], preserving every field so
/// SceneWorks consumers can read the full capability contract from `sga.capabilities/2` (`SW-6983`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportedCapabilitiesV2 {
    pub supports_negative_prompt: bool,
    pub supports_guidance: bool,
    pub supports_true_cfg: bool,
    pub conditioning: Vec<String>,
    pub supports_lora: bool,
    pub supports_lokr: bool,
    pub samplers: Vec<String>,
    pub schedulers: Vec<String>,
    pub supported_guidance_methods: Vec<String>,
    pub min_size: u32,
    pub max_size: u32,
    pub max_count: u32,
    pub supported_steps: ExportedStepSupportV2,
    pub mac_only: bool,
    pub size_floor: ExportedSizeFloorV2,
    pub audio_sample_rates: Vec<u32>,
    pub max_audio_duration_secs: Option<f32>,
    pub audio_voices: Vec<String>,
    pub audio_languages: Vec<String>,
    pub audio_edit_modes: Vec<String>,
    pub supports_preview: bool,
    pub supports_hdr: bool,
    pub supports_cfg_interval: bool,
    pub supports_prompt_batch: bool,
    pub supports_caption_overflow_policy: bool,
    pub supports_h3_image_sampler: bool,
    pub max_prompt_tokens: Option<u32>,
    pub max_enhance_tokens: Option<u32>,
    pub supports_alpha_output: bool,
    pub supports_prompt_enhancement: bool,
    pub supports_streaming: bool,
    pub supports_multi_speaker: bool,
    pub max_speakers: Option<u32>,
    pub supports_segmented_lyrics: bool,
    pub supports_repetition_penalty: bool,
    pub supports_reference_region: bool,
    pub supports_output_limiter: bool,
    pub supports_symbolic_song: bool,
    pub supports_audio_artifacts: bool,
    pub supports_song_plan_only: bool,
    pub supports_song_cover: bool,
    pub request_memory_strategies: Vec<String>,
    pub supports_auto_duration: bool,
    pub supports_generated_keyframes: bool,
    pub max_temporal_upsample_rounds: u32,
    pub supports_diffusion_decoder: bool,
    pub supports_conversation_history: bool,
    pub supports_conversation_session: bool,
    pub supported_quants: Vec<String>,
    pub component_precision_floors: Vec<ExportedComponentPrecisionFloorV2>,
    pub supports_ar_load_controls: bool,
    pub supports_kv_cache: bool,
    pub requires_sigma_shift: bool,
    pub supports_sequential_offload: bool,
    pub unconditionally_engages_staged_residency: bool,
    pub execution: ExportedExecutionSurfaceV2,
    pub approximation: ExportedApproximationSurfaceV2,
    pub pag: Option<PagCapability>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nag: Option<crate::NagCapability>,
    pub supports_phases: bool,
    pub supports_low_res_start: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub supports_edit_region: bool,
    pub pass0_requirement: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conditioning_modules: Vec<ExportedConditioningModuleSpecV2>,
    pub allows_low_res_start_single_ref_img2img: bool,
    pub supported_family_extensions: Vec<FamilyExtensionKind>,
}

impl ExportedCapabilitiesV2 {
    pub fn from_capabilities(caps: &Capabilities) -> Self {
        let Capabilities {
            supports_negative_prompt,
            supports_guidance,
            supports_true_cfg,
            conditioning,
            supports_lora,
            supports_lokr,
            samplers,
            schedulers,
            supported_guidance_methods,
            min_size,
            max_size,
            max_count,
            supported_steps,
            mac_only,
            size_floor,
            audio_sample_rates,
            max_audio_duration_secs,
            audio_voices,
            audio_languages,
            audio_edit_modes,
            supports_preview,
            supports_hdr,
            supports_cfg_interval,
            supports_prompt_batch,
            supports_caption_overflow_policy,
            supports_h3_image_sampler,
            max_prompt_tokens,
            max_enhance_tokens,
            supports_alpha_output,
            supports_prompt_enhancement,
            supports_streaming,
            supports_multi_speaker,
            max_speakers,
            supports_segmented_lyrics,
            supports_repetition_penalty,
            supports_reference_region,
            supports_output_limiter,
            supports_symbolic_song,
            supports_audio_artifacts,
            supports_song_plan_only,
            supports_song_cover,
            request_memory_strategies,
            supports_auto_duration,
            supports_generated_keyframes,
            max_temporal_upsample_rounds,
            supports_diffusion_decoder,
            supports_conversation_history,
            supports_conversation_session,
            supported_quants,
            component_precision_floors,
            supports_ar_load_controls,
            supports_kv_cache,
            requires_sigma_shift,
            supports_sequential_offload,
            unconditionally_engages_staged_residency,
            execution,
            approximation,
            pag,
            nag,
            // A per-request resolution of the provider's own sampler defaults, applied by the
            // engine; the exported `nag` carries the route default.
            nag_selected_default: _,
            supports_phases,
            supports_low_res_start,
            supports_edit_region,
            pass0_requirement,
            conditioning_modules,
            allows_low_res_start_single_ref_img2img,
            supported_family_extensions,
        } = caps;

        Self {
            supports_negative_prompt: *supports_negative_prompt,
            supports_guidance: *supports_guidance,
            supports_true_cfg: *supports_true_cfg,
            conditioning: conditioning
                .iter()
                .copied()
                .map(conditioning_name)
                .map(str::to_string)
                .collect(),
            supports_lora: *supports_lora,
            supports_lokr: *supports_lokr,
            samplers: samplers.iter().map(|s| (*s).to_string()).collect(),
            schedulers: schedulers.iter().map(|s| (*s).to_string()).collect(),
            supported_guidance_methods: supported_guidance_methods
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            min_size: *min_size,
            max_size: *max_size,
            max_count: *max_count,
            supported_steps: ExportedStepSupportV2::from_step_support(supported_steps),
            mac_only: *mac_only,
            size_floor: ExportedSizeFloorV2::from_size_floor(*size_floor),
            audio_sample_rates: audio_sample_rates.clone(),
            max_audio_duration_secs: *max_audio_duration_secs,
            audio_voices: audio_voices.iter().map(|v| (*v).to_string()).collect(),
            audio_languages: audio_languages.iter().map(|l| (*l).to_string()).collect(),
            audio_edit_modes: audio_edit_modes
                .iter()
                .copied()
                .map(audio_edit_mode_name)
                .map(str::to_string)
                .collect(),
            supports_preview: *supports_preview,
            supports_hdr: *supports_hdr,
            supports_cfg_interval: *supports_cfg_interval,
            supports_prompt_batch: *supports_prompt_batch,
            supports_caption_overflow_policy: *supports_caption_overflow_policy,
            supports_h3_image_sampler: *supports_h3_image_sampler,
            max_prompt_tokens: *max_prompt_tokens,
            max_enhance_tokens: *max_enhance_tokens,
            supports_alpha_output: *supports_alpha_output,
            supports_prompt_enhancement: *supports_prompt_enhancement,
            supports_streaming: *supports_streaming,
            supports_multi_speaker: *supports_multi_speaker,
            max_speakers: *max_speakers,
            supports_segmented_lyrics: *supports_segmented_lyrics,
            supports_repetition_penalty: *supports_repetition_penalty,
            supports_reference_region: *supports_reference_region,
            supports_output_limiter: *supports_output_limiter,
            supports_symbolic_song: *supports_symbolic_song,
            supports_audio_artifacts: *supports_audio_artifacts,
            supports_song_plan_only: *supports_song_plan_only,
            supports_song_cover: *supports_song_cover,
            request_memory_strategies: request_memory_strategies
                .iter()
                .copied()
                .map(memory_strategy_name)
                .map(str::to_string)
                .collect(),
            supports_auto_duration: *supports_auto_duration,
            supports_generated_keyframes: *supports_generated_keyframes,
            max_temporal_upsample_rounds: *max_temporal_upsample_rounds,
            supports_diffusion_decoder: *supports_diffusion_decoder,
            supports_conversation_history: *supports_conversation_history,
            supports_conversation_session: *supports_conversation_session,
            supported_quants: supported_quants
                .iter()
                .copied()
                .map(quant_name)
                .map(str::to_string)
                .collect(),
            component_precision_floors: component_precision_floors
                .iter()
                .copied()
                .map(ExportedComponentPrecisionFloorV2::from_floor)
                .collect(),
            supports_ar_load_controls: *supports_ar_load_controls,
            supports_kv_cache: *supports_kv_cache,
            requires_sigma_shift: *requires_sigma_shift,
            supports_sequential_offload: *supports_sequential_offload,
            unconditionally_engages_staged_residency: *unconditionally_engages_staged_residency,
            execution: ExportedExecutionSurfaceV2::from_surface(execution),
            approximation: ExportedApproximationSurfaceV2::from_surface(approximation),
            pag: pag.clone(),
            nag: *nag,
            supports_phases: *supports_phases,
            supports_low_res_start: *supports_low_res_start,
            supports_edit_region: *supports_edit_region,
            pass0_requirement: pass0_requirement_name(*pass0_requirement).to_string(),
            conditioning_modules: conditioning_modules
                .iter()
                .map(ExportedConditioningModuleSpecV2::from_spec)
                .collect(),
            allows_low_res_start_single_ref_img2img: *allows_low_res_start_single_ref_img2img,
            supported_family_extensions: supported_family_extensions.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExportedExecutionValueDomainV2 {
    Unsupported,
    AtLeast { floor: u32 },
    Candidates { values: Vec<u32> },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExportedCfgBatchingDomainV2 {
    Unsupported,
    Modes { modes: Vec<String> },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExportedPrefixKvCacheDomainV2 {
    Unsupported,
    Modes { modes: Vec<String> },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedExecutionSurfaceV2 {
    pub graph_eval_cadence_blocks: ExportedExecutionValueDomainV2,
    pub ffn_chunk_rows: ExportedExecutionValueDomainV2,
    pub cfg_batching: ExportedCfgBatchingDomainV2,
    pub prefix_kv_cache: ExportedPrefixKvCacheDomainV2,
}

impl ExportedExecutionSurfaceV2 {
    pub fn from_surface(surface: &ExecutionSurface) -> Self {
        let convert_val = |d: &ExecutionValueDomain| match d {
            ExecutionValueDomain::Unsupported => ExportedExecutionValueDomainV2::Unsupported,
            ExecutionValueDomain::AtLeast(floor) => {
                ExportedExecutionValueDomainV2::AtLeast { floor: floor.get() }
            }
            ExecutionValueDomain::Candidates(values) => {
                ExportedExecutionValueDomainV2::Candidates {
                    values: values.clone(),
                }
            }
        };
        let cfg_batching = match &surface.cfg_batching {
            CfgBatchingDomain::Unsupported => ExportedCfgBatchingDomainV2::Unsupported,
            CfgBatchingDomain::Modes(modes) => ExportedCfgBatchingDomainV2::Modes {
                modes: modes
                    .iter()
                    .map(|m| match m {
                        CfgBatching::Batched => "batched".into(),
                        CfgBatching::Sequential => "sequential".into(),
                    })
                    .collect(),
            },
        };
        let prefix_kv_cache = match &surface.prefix_kv_cache {
            PrefixKvCacheDomain::Unsupported => ExportedPrefixKvCacheDomainV2::Unsupported,
            PrefixKvCacheDomain::Modes(modes) => ExportedPrefixKvCacheDomainV2::Modes {
                modes: modes
                    .iter()
                    .map(|m| match m {
                        PrefixKvCacheMode::Cached => "cached".into(),
                        PrefixKvCacheMode::Prefill => "prefill".into(),
                    })
                    .collect(),
            },
        };
        Self {
            graph_eval_cadence_blocks: convert_val(&surface.graph_eval_cadence_blocks),
            ffn_chunk_rows: convert_val(&surface.ffn_chunk_rows),
            cfg_batching,
            prefix_kv_cache,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExportedFeatureCacheDomainV2 {
    Unsupported,
    Implemented {
        intervals: Vec<u32>,
        max_warmup_steps: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExportedTokenPruningDomainV2 {
    Unsupported,
    Implemented {
        drop_strides: Vec<u32>,
        max_warmup_steps: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedApproximationSurfaceV2 {
    pub denoise_feature_cache: ExportedFeatureCacheDomainV2,
    pub token_pruning: ExportedTokenPruningDomainV2,
    pub characterization_bound: bool,
}

impl ExportedApproximationSurfaceV2 {
    pub fn from_surface(surface: &ApproximationSurface) -> Self {
        let denoise_feature_cache = match &surface.denoise_feature_cache {
            FeatureCacheDomain::Unsupported => ExportedFeatureCacheDomainV2::Unsupported,
            FeatureCacheDomain::Implemented {
                intervals,
                max_warmup_steps,
            } => ExportedFeatureCacheDomainV2::Implemented {
                intervals: intervals.clone(),
                max_warmup_steps: *max_warmup_steps,
            },
        };
        let token_pruning = match &surface.token_pruning {
            TokenPruningDomain::Unsupported => ExportedTokenPruningDomainV2::Unsupported,
            TokenPruningDomain::Implemented {
                drop_strides,
                max_warmup_steps,
            } => ExportedTokenPruningDomainV2::Implemented {
                drop_strides: drop_strides.clone(),
                max_warmup_steps: *max_warmup_steps,
            },
        };
        let characterization_bound =
            matches!(surface.characterization, CharacterizationBinding::Bound(_));
        Self {
            denoise_feature_cache,
            token_pruning,
            characterization_bound,
        }
    }
}

// -------------------------------------------------------------------------------------------------
// Independent Entrypoints (LLM/Vector, Trainers, Captioners, Transcribers, Embedders, Transforms,
// Imported Models, Checkpoint Adapters, Bespoke Waivers)
// -------------------------------------------------------------------------------------------------

/// Exported text-LLM or vector-generation (StarVector) entrypoint (`M8`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportedLlmEntry {
    pub id: String,
    pub family: String,
    pub backend: String,
    /// Distinguishes `"text_llm"` from `"vector"` (StarVector SVG generators).
    pub entrypoint_kind: String,
    pub modality: String,
    pub capabilities: ExportedLlmCapabilitiesV2,
}

impl ExportedLlmEntry {
    pub fn from_descriptor(descriptor: &TextLlmDescriptor) -> Self {
        let is_vector =
            descriptor.family.starts_with("starvector") || descriptor.id.contains("starvector");
        let entrypoint_kind = if is_vector { "vector" } else { "text_llm" };
        let modality = if is_vector {
            "image_to_svg"
        } else if descriptor.capabilities.supports_vision && descriptor.capabilities.supports_audio
        {
            "multimodal_text_vision_audio"
        } else if descriptor.capabilities.supports_vision {
            "vision_language"
        } else {
            "text"
        };
        Self {
            id: descriptor.id.clone(),
            family: descriptor.family.clone(),
            backend: descriptor.backend.clone(),
            entrypoint_kind: entrypoint_kind.to_string(),
            modality: modality.to_string(),
            capabilities: ExportedLlmCapabilitiesV2::from_capabilities(&descriptor.capabilities),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedMtpCapabilitiesV2 {
    pub max_draft_tokens: u32,
    pub recommended_draft_tokens: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportedLlmCapabilitiesV2 {
    pub max_context_tokens: usize,
    pub max_new_tokens: u32,
    pub supports_system_prompt: bool,
    pub supports_vision: bool,
    pub supports_video: bool,
    pub supports_audio: bool,
    pub supports_thinking: bool,
    pub supports_reasoning_effort: bool,
    pub reasoning_efforts: Vec<String>,
    pub supports_preserve_thinking: bool,
    pub supports_tools: bool,
    pub mtp: Option<ExportedMtpCapabilitiesV2>,
    pub speculative: Vec<core_llm::ProposerCapabilities>,
    pub tree_verify: Option<core_llm::TreeVerifyCapabilities>,
    pub prefix_checkpoints: Option<core_llm::PrefixCheckpointCapabilities>,
    pub supported_constraints: Vec<String>,
    #[serde(default)]
    pub supports_lora_adapter: bool,
}

impl ExportedLlmCapabilitiesV2 {
    pub fn from_capabilities(caps: &core_llm::TextLlmCapabilities) -> Self {
        Self {
            max_context_tokens: caps.max_context_tokens,
            max_new_tokens: caps.max_new_tokens,
            supports_system_prompt: caps.supports_system_prompt,
            supports_vision: caps.supports_vision,
            supports_video: caps.supports_video,
            supports_audio: caps.supports_audio,
            supports_thinking: caps.supports_thinking,
            supports_reasoning_effort: caps.supports_reasoning_effort,
            reasoning_efforts: caps
                .reasoning_efforts
                .iter()
                .map(|r| r.as_str().to_string())
                .collect(),
            supports_preserve_thinking: caps.supports_preserve_thinking,
            supports_tools: caps.supports_tools,
            mtp: caps.mtp.map(|m| ExportedMtpCapabilitiesV2 {
                max_draft_tokens: m.max_draft_tokens,
                recommended_draft_tokens: m.recommended_draft_tokens,
            }),
            speculative: caps.speculative.clone(),
            tree_verify: caps.tree_verify,
            prefix_checkpoints: caps.prefix_checkpoints,
            supported_constraints: caps
                .supported_constraints
                .iter()
                .map(|c| match c {
                    ConstraintKind::Json => "json".into(),
                    ConstraintKind::JsonSchema => "json_schema".into(),
                })
                .collect(),
            supports_lora_adapter: caps.supports_lora_adapter,
        }
    }
}

/// Exported media trainer entrypoint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedTrainerEntry {
    pub id: String,
    pub family: String,
    pub backend: String,
    pub modality: String,
    pub supports_lora: bool,
    pub supports_lokr: bool,
    pub supports_control: bool,
    pub supports_full_finetune: bool,
    pub max_reference_images: u32,
    pub supports_weight_noise: bool,
    pub supports_depth_anchoring: bool,
    pub supports_gradient_noise: bool,
    pub supports_resolution_buckets: bool,
    pub supports_subject_mask_loss: bool,
    pub supports_identity_loss: bool,
    pub supports_face_landmark_loss: bool,
    pub supports_body_proportion_loss: bool,
    pub supports_body_shape_loss: bool,
    pub supports_normal_loss: bool,
    pub supports_vae_anchor_loss: bool,
    pub supports_latent_lpips_loss: bool,
    pub supports_training_adapter: bool,
}

impl ExportedTrainerEntry {
    pub fn from_descriptor(descriptor: &TrainerDescriptor) -> Self {
        Self {
            id: descriptor.id.to_string(),
            family: descriptor.family.to_string(),
            backend: descriptor.backend.to_string(),
            modality: modality_name(descriptor.modality).to_string(),
            supports_lora: descriptor.supports_lora,
            supports_lokr: descriptor.supports_lokr,
            supports_control: descriptor.supports_control,
            supports_full_finetune: descriptor.supports_full_finetune,
            max_reference_images: descriptor.max_reference_images,
            supports_weight_noise: descriptor.techniques.weight_noise,
            supports_depth_anchoring: descriptor.techniques.depth_anchoring,
            supports_gradient_noise: descriptor.techniques.gradient_noise,
            supports_resolution_buckets: descriptor.techniques.resolution_buckets,
            supports_subject_mask_loss: descriptor.techniques.subject_mask_loss,
            supports_identity_loss: descriptor.techniques.identity_loss,
            supports_face_landmark_loss: descriptor.techniques.face_landmark_loss,
            supports_body_proportion_loss: descriptor.techniques.body_proportion_loss,
            supports_body_shape_loss: descriptor.techniques.body_shape_loss,
            supports_normal_loss: descriptor.techniques.normal_loss,
            supports_vae_anchor_loss: descriptor.techniques.vae_anchor_loss,
            supports_latent_lpips_loss: descriptor.techniques.latent_lpips_loss,
            supports_training_adapter: descriptor.techniques.training_adapter,
        }
    }
}

/// Exported media captioner (image → text) entrypoint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedCaptionerEntry {
    pub id: String,
    pub family: String,
    pub backend: String,
    pub caption_types: Vec<String>,
    pub caption_lengths: Vec<String>,
    pub supports_custom_prompt: bool,
    pub supports_low_vram: bool,
    pub min_image_size: u32,
    pub max_image_size: u32,
    pub max_prompt_chars: usize,
    pub max_name_chars: usize,
    pub max_extra_options: usize,
    pub max_extra_option_chars: usize,
    pub max_trigger_words: usize,
    pub max_trigger_word_chars: usize,
    pub max_new_tokens: u32,
    pub mac_only: bool,
}

impl ExportedCaptionerEntry {
    pub fn from_descriptor(descriptor: &CaptionerDescriptor) -> Self {
        let c = &descriptor.capabilities;
        Self {
            id: descriptor.id.to_string(),
            family: descriptor.family.to_string(),
            backend: descriptor.backend.to_string(),
            caption_types: c.caption_types.iter().map(|s| (*s).to_string()).collect(),
            caption_lengths: c.caption_lengths.iter().map(|s| (*s).to_string()).collect(),
            supports_custom_prompt: c.supports_custom_prompt,
            supports_low_vram: c.supports_low_vram,
            min_image_size: c.min_image_size,
            max_image_size: c.max_image_size,
            max_prompt_chars: c.max_prompt_chars,
            max_name_chars: c.max_name_chars,
            max_extra_options: c.max_extra_options,
            max_extra_option_chars: c.max_extra_option_chars,
            max_trigger_words: c.max_trigger_words,
            max_trigger_word_chars: c.max_trigger_word_chars,
            max_new_tokens: c.max_new_tokens,
            mac_only: c.mac_only,
        }
    }
}

/// Exported audio transcriber (audio → text) entrypoint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportedTranscriberEntry {
    pub id: String,
    pub family: String,
    pub backend: String,
    pub languages: Vec<String>,
    pub supports_translate: bool,
    pub supports_segment_timestamps: bool,
    pub supports_word_timestamps: bool,
    pub max_audio_seconds: f32,
    pub max_new_tokens: u32,
    pub mac_only: bool,
}

impl ExportedTranscriberEntry {
    pub fn from_descriptor(descriptor: &TranscriberDescriptor) -> Self {
        let c = &descriptor.capabilities;
        Self {
            id: descriptor.id.to_string(),
            family: descriptor.family.to_string(),
            backend: descriptor.backend.to_string(),
            languages: c.languages.iter().map(|s| (*s).to_string()).collect(),
            supports_translate: c.supports_translate,
            supports_segment_timestamps: c.supports_segment_timestamps,
            supports_word_timestamps: c.supports_word_timestamps,
            max_audio_seconds: c.max_audio_seconds,
            max_new_tokens: c.max_new_tokens,
            mac_only: c.mac_only,
        }
    }
}

/// Exported embedders grouped by modality (`M8`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedEmbeddersV2 {
    pub image: BTreeMap<String, ExportedImageEmbedderEntry>,
    pub text: BTreeMap<String, ExportedTextEmbedderEntry>,
    pub voice: BTreeMap<String, ExportedVoiceEmbedderEntry>,
    pub audio: BTreeMap<String, ExportedAudioEmbedderEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedImageEmbedderEntry {
    pub id: String,
    pub family: String,
    pub backend: String,
    pub embedding_dim: usize,
    pub space: String,
    pub mac_only: bool,
}

impl ExportedImageEmbedderEntry {
    pub fn from_descriptor(d: &ImageEmbedderDescriptor) -> Self {
        Self {
            id: d.id.to_string(),
            family: d.family.to_string(),
            backend: d.backend.to_string(),
            embedding_dim: d.embedding_dim,
            space: d.space.to_string(),
            mac_only: d.mac_only,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedTextEmbedderEntry {
    pub id: String,
    pub family: String,
    pub backend: String,
    pub embedding_dim: usize,
    pub space: String,
    pub mac_only: bool,
}

impl ExportedTextEmbedderEntry {
    pub fn from_descriptor(d: &TextEmbedderDescriptor) -> Self {
        Self {
            id: d.id.to_string(),
            family: d.family.to_string(),
            backend: d.backend.to_string(),
            embedding_dim: d.embedding_dim,
            space: d.space.to_string(),
            mac_only: d.mac_only,
        }
    }
}

/// A RefMod extractor's exported surface (SW-6056).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedRefModExtractorEntry {
    pub id: String,
    pub family: String,
    pub backend: String,
    /// Implemented extraction modes (`encode`, `training`).
    pub modes: Vec<String>,
    pub latent_channels: usize,
    pub max_sources: usize,
    pub mac_only: bool,
    /// What an extraction accepts (SW-6062), so the published inventory matches behaviour. Absent
    /// in exports that predate it.
    #[serde(default)]
    pub inputs: ExportedRefModExtractorInputs,
}

/// The inputs every RefMod extractor accepts — one shared pipeline
/// ([`crate::refmod::run_extraction`]) on both backends, so these are the same for each.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedRefModExtractorInputs {
    /// Ordered source kinds (`image`, `video`); a GIF arrives as either (see `gif_frames`).
    pub source_kinds: Vec<String>,
    /// Still/animated-image extensions a folder listing selects (upstream's list, `.gif` included).
    pub image_extensions: Vec<String>,
    /// Video extensions a folder listing selects.
    pub video_extensions: Vec<String>,
    /// How an animated GIF is read: `first` (a still, upstream) or `all` (a video).
    pub gif_frames: Vec<String>,
    /// Subject-mask layouts: none, one broadcast mask, or one mask per source.
    pub mask_layouts: Vec<String>,
    /// Most decoded frames one video source may carry.
    pub max_video_frames: usize,
}

impl ExportedRefModExtractorInputs {
    /// The shared pipeline's accepted inputs.
    pub fn shared() -> Self {
        use crate::refmod::media::{
            RefModGifFrames, RefModMaskLayout, RefModMediaKind, REFMOD_FOLDER_IMAGE_EXTENSIONS,
            REFMOD_FOLDER_VIDEO_EXTENSIONS, REFMOD_MAX_VIDEO_FRAMES,
        };
        fn wire<T: Serialize>(v: T) -> String {
            match serde_json::to_value(v) {
                Ok(serde_json::Value::String(s)) => s,
                Ok(serde_json::Value::Object(o)) => o
                    .get("kind")
                    .and_then(|k| k.as_str())
                    .unwrap_or_default()
                    .to_string(),
                _ => String::new(),
            }
        }
        Self {
            source_kinds: [RefModMediaKind::Image, RefModMediaKind::Video]
                .into_iter()
                .map(wire)
                .collect(),
            image_extensions: REFMOD_FOLDER_IMAGE_EXTENSIONS
                .iter()
                .map(|e| e.to_string())
                .collect(),
            video_extensions: REFMOD_FOLDER_VIDEO_EXTENSIONS
                .iter()
                .map(|e| e.to_string())
                .collect(),
            gif_frames: [RefModGifFrames::First, RefModGifFrames::All]
                .into_iter()
                .map(wire)
                .collect(),
            mask_layouts: [
                RefModMaskLayout::None,
                RefModMaskLayout::Broadcast,
                RefModMaskLayout::PerSource { count: 0 },
            ]
            .into_iter()
            .map(wire)
            .collect(),
            max_video_frames: REFMOD_MAX_VIDEO_FRAMES,
        }
    }
}

impl ExportedRefModExtractorEntry {
    pub fn from_descriptor(d: &crate::refmod::RefModExtractorDescriptor) -> Self {
        Self {
            id: d.id.to_string(),
            family: d.family.to_string(),
            backend: d.backend.to_string(),
            modes: d.modes.iter().map(|m| m.as_str().to_string()).collect(),
            latent_channels: d.latent_channels,
            max_sources: d.max_sources,
            mac_only: d.mac_only,
            inputs: ExportedRefModExtractorInputs::shared(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedVoiceEmbedderEntry {
    pub id: String,
    pub family: String,
    pub backend: String,
    pub embedding_dim: usize,
    pub mac_only: bool,
}

impl ExportedVoiceEmbedderEntry {
    pub fn from_descriptor(d: &VoiceEmbedderDescriptor) -> Self {
        Self {
            id: d.id.to_string(),
            family: d.family.to_string(),
            backend: d.backend.to_string(),
            embedding_dim: d.embedding_dim,
            mac_only: d.mac_only,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedAudioEmbedderEntry {
    pub id: String,
    pub family: String,
    pub backend: String,
    pub embedding_dim: usize,
    pub space: String,
    pub mac_only: bool,
}

impl ExportedAudioEmbedderEntry {
    pub fn from_descriptor(d: &AudioEmbedderDescriptor) -> Self {
        Self {
            id: d.id.to_string(),
            family: d.family.to_string(),
            backend: d.backend.to_string(),
            embedding_dim: d.embedding_dim,
            space: d.space.to_string(),
            mac_only: d.mac_only,
        }
    }
}

/// Exported non-prompt transforms grouped by modality (`M8`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ExportedTransformsV2 {
    pub image: BTreeMap<String, ExportedTransformEntry>,
    pub audio: BTreeMap<String, ExportedAudioTransformEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedInputBudgetV2 {
    pub short_side: u32,
    pub long_side: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExportedTransformEntry {
    pub id: String,
    pub family: String,
    pub backend: String,
    pub scale: bool,
    pub min_edge: bool,
    pub resolution: bool,
    pub max_scale: f32,
    pub is_diffusion: bool,
    pub supports_strength: bool,
    pub mac_only: bool,
    pub default_scale: f32,
    pub input_budget: Option<ExportedInputBudgetV2>,
    pub supports_color_fix: bool,
}

impl ExportedTransformEntry {
    pub fn from_descriptor(d: &TransformDescriptor) -> Self {
        let c = &d.capabilities;
        Self {
            id: d.id.to_string(),
            family: d.family.to_string(),
            backend: d.backend.to_string(),
            scale: c.scale,
            min_edge: c.min_edge,
            resolution: c.resolution,
            max_scale: c.max_scale,
            is_diffusion: c.is_diffusion,
            supports_strength: c.supports_strength,
            mac_only: c.mac_only,
            default_scale: c.default_scale,
            input_budget: c.input_budget.map(|b| ExportedInputBudgetV2 {
                short_side: b.short_side,
                long_side: b.long_side,
            }),
            supports_color_fix: c.supports_color_fix,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedAudioTransformEntry {
    pub id: String,
    pub family: String,
    pub backend: String,
    pub kind: String,
    pub stem_count: u16,
    pub is_diffusion: bool,
    pub supports_strength: bool,
    pub supports_resample: bool,
    pub mac_only: bool,
}

impl ExportedAudioTransformEntry {
    pub fn from_descriptor(d: &AudioTransformDescriptor) -> Self {
        let c = &d.capabilities;
        let kind = match c.kind {
            AudioTransformKind::VoiceConversion => "voice_conversion",
            AudioTransformKind::StemSeparation => "stem_separation",
            AudioTransformKind::SuperResolution => "super_resolution",
        };
        Self {
            id: d.id.to_string(),
            family: d.family.to_string(),
            backend: d.backend.to_string(),
            kind: kind.to_string(),
            stem_count: c.stem_count,
            is_diffusion: c.is_diffusion,
            supports_strength: c.supports_strength,
            supports_resample: c.supports_resample,
            mac_only: c.mac_only,
        }
    }
}

/// Exported imported-model route projection.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ExportedImportedModelEntry {
    pub family: String,
    pub source: String,
    pub operation: String,
    pub provider_id: String,
    pub required_components: Option<Vec<String>>,
    pub inherit_adapters: bool,
}

impl ExportedImportedModelEntry {
    pub fn from_registration(reg: &ImportedModelRegistration) -> Self {
        Self {
            family: reg.family.to_string(),
            source: imported_source_name(reg.source).to_string(),
            operation: imported_operation_name(reg.operation).to_string(),
            provider_id: reg.provider_id.to_string(),
            required_components: reg
                .required_components
                .map(|slice| slice.iter().map(|c| (*c).to_string()).collect()),
            inherit_adapters: reg.inherit_adapters,
        }
    }
}

/// Exported portable checkpoint adapter entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedCheckpointAdapterEntry {
    pub adapter_id: String,
    pub family: String,
    pub compatibility_family: String,
    pub eligible_backends: Vec<String>,
    pub dialects: Vec<ExportedCheckpointDialectV2>,
    pub operations: Vec<String>,
    pub backend_bindings: Vec<ExportedCheckpointBindingV2>,
    pub has_loader_reuse: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedCheckpointDialectV2 {
    pub id: String,
    pub source: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedCheckpointBindingV2 {
    pub backend: String,
    pub source: String,
    pub operation: String,
    pub provider_id: String,
    pub required_components: Option<Vec<String>>,
    pub inherit_adapters: bool,
}

impl ExportedCheckpointAdapterEntry {
    pub fn from_registration(reg: &CheckpointAdapterRegistration) -> Self {
        Self {
            adapter_id: reg.adapter_id.to_string(),
            family: reg.family.to_string(),
            compatibility_family: reg.compatibility_projection.family.to_string(),
            eligible_backends: reg
                .eligible_backends
                .iter()
                .copied()
                .map(checkpoint_backend_name)
                .map(str::to_string)
                .collect(),
            dialects: reg
                .dialects
                .iter()
                .map(|d| ExportedCheckpointDialectV2 {
                    id: d.id.to_string(),
                    source: imported_source_name(d.source).to_string(),
                })
                .collect(),
            operations: reg
                .operations
                .iter()
                .copied()
                .map(imported_operation_name)
                .map(str::to_string)
                .collect(),
            backend_bindings: reg
                .backend_bindings
                .iter()
                .map(|b| ExportedCheckpointBindingV2 {
                    backend: checkpoint_backend_name(b.backend).to_string(),
                    source: imported_source_name(b.source).to_string(),
                    operation: imported_operation_name(b.operation).to_string(),
                    provider_id: b.provider_id.to_string(),
                    required_components: b
                        .required_components
                        .map(|slice| slice.iter().map(|c| (*c).to_string()).collect()),
                    inherit_adapters: b.inherit_adapters,
                })
                .collect(),
            has_loader_reuse: reg.loader_reuse.is_some(),
        }
    }
}

/// Platform-owned bespoke utility crates, crate-API providers, and descriptor-less memory waivers.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedBespokeSurfaceV2 {
    /// Platform-owned utility crates consumed outside `ProviderRegistry::load` (e.g. `depth`,
    /// `face`, `instantid`, `pid`, `pulid`, `sam2`, `sam3`).
    pub utility_crates: Vec<String>,
    /// Crate-API providers not registered in `ProviderRegistry` (e.g. `sheetsage2`).
    pub crate_api_providers: Vec<String>,
    /// Explicit descriptor-less memory route waivers (e.g. Candle PuLID).
    pub memory_route_waivers: Vec<ExportedBespokeMemoryWaiverV2>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExportedBespokeMemoryWaiverV2 {
    pub provider_id: String,
    pub crate_name: String,
    pub owner: String,
    pub reason: String,
}

// -------------------------------------------------------------------------------------------------
// Pure Derivation & Name Helpers
// -------------------------------------------------------------------------------------------------

fn derive_conditioning_alignment_for_modules(
    kinds: &[ConditioningKind],
    pass0: Pass0ConditioningRequirement,
    module_specs: &[ConditioningModuleSpec],
) -> ConditioningAlignment {
    if !module_specs.is_empty() {
        return if module_specs
            .iter()
            .any(|m| m.geometry_class() == ConditioningGeometryClass::GridAligned)
        {
            ConditioningAlignment::GridAligned
        } else {
            ConditioningAlignment::GeometryFree
        };
    }
    derive_conditioning_alignment(kinds, pass0)
}

fn derive_conditioning_alignment(
    kinds: &[ConditioningKind],
    pass0: Pass0ConditioningRequirement,
) -> ConditioningAlignment {
    if matches!(
        pass0,
        Pass0ConditioningRequirement::RequiresControl | Pass0ConditioningRequirement::RequiresEdit
    ) {
        return ConditioningAlignment::GridAligned;
    }
    let has_spatial_grid_input = kinds.iter().any(|k| {
        matches!(
            k,
            ConditioningKind::Control
                | ConditioningKind::Depth
                | ConditioningKind::Mask
                | ConditioningKind::ControlClip
                | ConditioningKind::Keyframe
                | ConditioningKind::VideoClip
        )
    });
    if has_spatial_grid_input {
        ConditioningAlignment::GridAligned
    } else {
        ConditioningAlignment::GeometryFree
    }
}

fn derive_route_modes(
    modality: Modality,
    caps: &Capabilities,
    pass0_requirement: Pass0ConditioningRequirement,
    control_required: bool,
) -> Vec<String> {
    let mut modes = Vec::new();
    let mut push = |mode: &str| {
        if !modes.iter().any(|m| m == mode) {
            modes.push(mode.to_string());
        }
    };
    let supports_noise_start =
        pass0_requirement == Pass0ConditioningRequirement::NoiseStartSupported && !control_required;

    match modality {
        Modality::Image => {
            if supports_noise_start {
                push("text_to_image");
            }
            if caps.accepts(ConditioningKind::Reference) {
                push("image_to_image");
            }
            if caps.accepts(ConditioningKind::ReferenceRgba) {
                push("reference_rgba");
            }
            if caps.accepts(ConditioningKind::MultiReference) {
                push("multi_reference");
            }
            if caps.accepts(ConditioningKind::ReduxRefs) {
                push("redux");
            }
            if caps.accepts(ConditioningKind::Mask) {
                push("inpaint");
            }
            if caps.accepts(ConditioningKind::Control) {
                push("control");
            }
            if caps.accepts(ConditioningKind::Depth) {
                push("depth");
            }
        }
        Modality::Video => {
            if supports_noise_start {
                push("text_to_video");
            }
            if caps.accepts(ConditioningKind::Reference) || caps.accepts(ConditioningKind::Keyframe)
            {
                push("image_to_video");
            }
            if caps.accepts(ConditioningKind::VideoClip)
                || caps.accepts(ConditioningKind::GuideClip)
            {
                push("video_to_video");
            }
            if caps.accepts(ConditioningKind::ControlClip)
                || caps.accepts(ConditioningKind::Control)
            {
                push("control_video");
            }
            if caps.accepts(ConditioningKind::ReferenceAudio) {
                push("audio_to_video");
            }
            if caps.accepts(ConditioningKind::Mask) {
                push("inpaint_video");
            }
        }
        Modality::Both => {
            if supports_noise_start {
                push("text_to_image");
                push("text_to_video");
            }
            if caps.accepts(ConditioningKind::Reference) || caps.accepts(ConditioningKind::Keyframe)
            {
                push("image_to_image");
                push("image_to_video");
            }
            if caps.accepts(ConditioningKind::VideoClip) {
                push("video_to_video");
            }
            if caps.accepts(ConditioningKind::Control)
                || caps.accepts(ConditioningKind::ControlClip)
            {
                push("control");
            }
        }
        Modality::Audio => {
            push("text_to_audio");
            if caps.accepts(ConditioningKind::VideoSync) {
                push("video_to_audio");
            }
            if caps.accepts(ConditioningKind::ReferenceAudio)
                || caps.accepts(ConditioningKind::VoiceEmbedding)
            {
                push("voice_clone");
            }
            if caps.accepts(ConditioningKind::AudioEdit)
                || caps.accepts(ConditioningKind::AudioEditRegions)
                || !caps.audio_edit_modes.is_empty()
            {
                push("audio_edit");
            }
            if caps.supports_multi_speaker {
                push("dialogue");
            }
            if caps.supports_conversation_history || caps.supports_conversation_session {
                push("conversation");
            }
            if caps.supports_symbolic_song {
                push("song");
            }
            if caps.supports_song_cover {
                push("song_cover");
            }
        }
        Modality::Vector => {
            if caps.accepts(ConditioningKind::Reference)
                || caps.accepts(ConditioningKind::ReferenceRgba)
            {
                push("image_to_svg");
            }
            if supports_noise_start {
                push("text_to_svg");
            }
        }
    }

    modes
}

fn derive_alternate_decoders(
    backend: &str,
    route_id: &str,
    output_space: Option<&'static LatentSpace>,
) -> Vec<String> {
    let mut ids: Vec<String> = DECODER_OPTIONS
        .iter()
        .filter(|option| {
            option.eligible_backends.contains(&backend)
                && option.eligible_provider_ids.contains(&route_id)
                && output_space.is_none_or(|space| {
                    latent_spaces_compatible(Some(space), Some(option.input_latent_space))
                })
        })
        .map(|option| option.id.to_string())
        .collect();
    ids.sort();
    ids.dedup();
    ids
}

pub fn modality_name(modality: Modality) -> &'static str {
    match modality {
        Modality::Image => "image",
        Modality::Video => "video",
        Modality::Both => "both",
        Modality::Audio => "audio",
        Modality::Vector => "vector",
    }
}

pub fn quant_name(quant: Quant) -> &'static str {
    match quant {
        Quant::Q4 => "q4",
        Quant::Q8 => "q8",
        Quant::Nvfp4 => "nvfp4",
        Quant::Fp8Rowwise => "fp8r",
    }
}

pub fn conditioning_name(kind: ConditioningKind) -> &'static str {
    match kind {
        ConditioningKind::Reference => "reference",
        ConditioningKind::ReferenceRgba => "referenceRgba",
        ConditioningKind::ReferenceAudio => "referenceAudio",
        ConditioningKind::ReferenceVideo => "referenceVideo",
        ConditioningKind::AudioEdit => "audioEdit",
        ConditioningKind::AudioEditRegions => "audioEditRegions",
        ConditioningKind::VoiceEmbedding => "voiceEmbedding",
        ConditioningKind::MultiReference => "multiReference",
        ConditioningKind::ReduxRefs => "reduxRefs",
        ConditioningKind::Control => "control",
        ConditioningKind::Depth => "depth",
        ConditioningKind::Mask => "mask",
        ConditioningKind::Keyframe => "keyframe",
        ConditioningKind::VideoClip => "videoClip",
        ConditioningKind::ControlClip => "controlClip",
        ConditioningKind::VideoSync => "videoSync",
        ConditioningKind::ConversationHistory => "conversationHistory",
        ConditioningKind::RefModLatent => "refModLatent",
        ConditioningKind::GuideClip => "guideClip",
    }
}

fn control_kind_name(kind: &ControlKind) -> String {
    match kind {
        ControlKind::Pose => "pose".into(),
        ControlKind::Canny => "canny".into(),
        ControlKind::Depth => "depth".into(),
        ControlKind::Other(other) => other.clone(),
    }
}

fn pass0_requirement_name(req: Pass0ConditioningRequirement) -> &'static str {
    match req {
        Pass0ConditioningRequirement::NoiseStartSupported => "noise_start_supported",
        Pass0ConditioningRequirement::RequiresReference => "requires_reference",
        Pass0ConditioningRequirement::RequiresControl => "requires_control",
        Pass0ConditioningRequirement::RequiresEdit => "requires_edit",
    }
}

fn adapter_install_policy_name(policy: AdapterInstallPolicy) -> &'static str {
    match policy {
        AdapterInstallPolicy::Unsupported => "unsupported",
        AdapterInstallPolicy::ForwardResidual => "forward_residual",
        AdapterInstallPolicy::FusedMerge => "fused_merge",
        AdapterInstallPolicy::BaseDenoiserOnly => "base_denoiser_only",
    }
}

fn preview_support_name(preview: PreviewSupport) -> &'static str {
    match preview {
        PreviewSupport::Unsupported => "unsupported",
        PreviewSupport::LatentProjection => "latent_projection",
        PreviewSupport::PixelSpace => "pixel_space",
    }
}

fn render_plan_scope_name(scope: RenderPlanScope) -> &'static str {
    match scope {
        RenderPlanScope::SingleAndMultiPass => "single_and_multi_pass",
        RenderPlanScope::MultiphaseOnly => "multiphase_only",
    }
}

// Catalog registrations attach the executable memory contract to an otherwise identical
// provider RouteRecord. Preserve the public generator descriptor's declared residency surface;
// the SGA memory export is where that enriched contract supplies the actual R1 availability.
fn staged_residency_for_route(
    record: &RouteRecord,
    capabilities: &Capabilities,
) -> StagedResidencyAvailability {
    use StagedResidencyAvailability::{Absent, Selectable, UnconditionallyEngaged};
    let Some(memory) = record.structure.memory_contract.as_ref() else {
        return capabilities.staged_residency_availability();
    };
    if memory.resident_only {
        return Absent;
    }
    match memory.staged_residency {
        RouteStagedResidencyMode::Unsupported
        | RouteStagedResidencyMode::StructurallyNotApplicable(_) => Absent,
        RouteStagedResidencyMode::Unconditional => UnconditionallyEngaged,
        RouteStagedResidencyMode::FromResidencySurface => {
            capabilities.staged_residency_availability()
        }
        _ => {
            let implemented = record
                .memory_contract_surface_specs()
                .is_some_and(|surfaces| {
                    surfaces.into_iter().any(|surface| {
                        record
                            .derive_memory_contract(
                                &surface.spec,
                                RouteMemoryDerivationMode::WeightsFree {
                                    resolved_tier: Some(surface.selector.tier),
                                },
                            )
                            .is_ok_and(|contract| {
                                contract
                                    .capability(MemoryStrategy::StagedResidency)
                                    .is_some_and(|capability| {
                                        capability.support
                                            == crate::MemoryStrategySupport::Implemented
                                    })
                            })
                    })
                });
            if implemented {
                Selectable
            } else {
                Absent
            }
        }
    }
}

fn staged_residency_name(avail: StagedResidencyAvailability) -> &'static str {
    match avail {
        StagedResidencyAvailability::Absent => "absent",
        StagedResidencyAvailability::Selectable => "selectable",
        StagedResidencyAvailability::UnconditionallyEngaged => "unconditionally_engaged",
    }
}

fn memory_strategy_name(strategy: MemoryStrategy) -> &'static str {
    match strategy {
        MemoryStrategy::Resident => "resident",
        MemoryStrategy::StagedResidency => "staged_residency",
        MemoryStrategy::BoundedDecode => "bounded_decode",
        MemoryStrategy::BoundedAttention => "bounded_attention",
        MemoryStrategy::BoundedTransformerResidency => "bounded_transformer_residency",
    }
}

fn weight_source_kind_name(kind: WeightSourceKind) -> &'static str {
    match kind {
        WeightSourceKind::SnapshotDirectory => "snapshot_directory",
        WeightSourceKind::SingleFile => "single_file",
        WeightSourceKind::DirectoryOrFile => "directory_or_file",
    }
}

fn seed_scheme_name(scheme: SeedScheme) -> &'static str {
    match scheme {
        SeedScheme::DeterministicOffset => "deterministic_offset",
        SeedScheme::BackendGlobalSeeded => "backend_global_seeded",
        SeedScheme::DeterministicSynthesis => "deterministic_synthesis",
    }
}

fn seed_index_relation(scheme: SeedScheme) -> &'static str {
    match scheme {
        SeedScheme::DeterministicOffset => "base_seed_plus_index",
        SeedScheme::BackendGlobalSeeded => "sequential_backend_rng",
        SeedScheme::DeterministicSynthesis => "deterministic_no_latent_noise",
    }
}

fn audio_edit_mode_name(mode: AudioEditMode) -> &'static str {
    match mode {
        AudioEditMode::Inpaint => "inpaint",
        AudioEditMode::Repaint => "repaint",
        AudioEditMode::Extend => "extend",
        AudioEditMode::Cover => "cover",
    }
}

fn imported_source_name(source: ImportedModelSource) -> &'static str {
    match source {
        ImportedModelSource::TransformerFile => "transformer_file",
        ImportedModelSource::FusedCheckpoint => "fused_checkpoint",
        ImportedModelSource::TransformerDirectory => "transformer_directory",
        ImportedModelSource::ComfyUiTree => "comfyui_tree",
    }
}

fn imported_operation_name(op: ImportedModelOperation) -> &'static str {
    match op {
        ImportedModelOperation::Generate => "generate",
        ImportedModelOperation::Edit => "edit",
        ImportedModelOperation::Pose => "pose",
        ImportedModelOperation::MultiPhase => "multi_phase",
    }
}

fn checkpoint_backend_name(backend: CheckpointBackend) -> &'static str {
    match backend {
        CheckpointBackend::Mlx => "mlx",
        CheckpointBackend::Candle => "candle",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::latent::FLUX1_LATENT_SPACE;
    use crate::route::{
        AdapterSurface, ConditioningSurface, FamilyModelSpec, LatentCodecDeclaration,
        OutputSurface, ResidencySurface, RouteBindings, RouteStructure, SamplingSurface,
        TextEncoderDeclaration, TextEncoderSurface, WeightPlanDeclaration,
    };

    fn dummy_descriptor() -> ModelDescriptor {
        sample_low_res_route().compute_descriptor()
    }

    fn dummy_load(_: &crate::LoadSpec) -> Result<Box<dyn crate::Generator>> {
        Err(Error::Msg("unused".into()))
    }

    fn dummy_plan(
        _: &crate::LoadSpec,
        _: &crate::GenerationRequest,
    ) -> Result<Option<crate::RenderPlan>> {
        Ok(None)
    }

    fn sample_low_res_route() -> RouteRecord {
        RouteRecord {
            route_id: "sample_flux",
            family: "flux",
            backend: "candle",
            modality: Modality::Image,
            mac_only: false,
            structure: RouteStructure {
                text_encoders: TextEncoderSurface {
                    encoders: vec![TextEncoderDeclaration::new("clip_l", Some(77))],
                    ..Default::default()
                },
                conditioning: ConditioningSurface {
                    kinds: vec![ConditioningKind::Reference],
                    pass0_requirement: Pass0ConditioningRequirement::NoiseStartSupported,
                    supports_negative_prompt: false,
                    ..Default::default()
                },
                sampling: SamplingSurface {
                    samplers: vec!["euler"],
                    schedulers: vec!["linear"],
                    supports_guidance: true,
                    ..Default::default()
                },
                denoiser: ModelBinding::family_model(
                    FamilyModelSpec::new("flux1_mmdit").with_low_res_start(),
                ),
                latent_codec: LatentCodecDeclaration {
                    codec_id: Some("flux1_ae"),
                    output_latent_space: Some(&FLUX1_LATENT_SPACE),
                    pixel_stride: Some(16),
                    token_width: Some(64),
                    supports_diffusion_decoder: false,
                    tiling_law: Some(&crate::latent_codec::KL2D_16CH_TILING_LAW),
                    normalization: None,
                },
                adapters: AdapterSurface::lora_and_lokr(AdapterInstallPolicy::ForwardResidual),
                residency: ResidencySurface {
                    supports_sequential_offload: true,
                    ..Default::default()
                },
                weight_plan: WeightPlanDeclaration {
                    source_kind: WeightSourceKind::SnapshotDirectory,
                    supported_quants: &[Quant::Q4, Quant::Q8],
                    ..Default::default()
                },
                output: OutputSurface {
                    preview: PreviewSupport::LatentProjection,
                    supports_hdr: false,
                    supports_alpha_output: false,
                },
                ..Default::default()
            },
            limits: ProductLimits {
                min_size: 256,
                max_size: 2048,
                size_floor: SizeFloor::RangeCheckedOnGrid { multiple: 16 },
                supported_steps: StepSupport::Unconstrained,
                max_audio_duration_secs: None,
            },
            seed_and_batch: SeedAndBatchSemantics {
                seed_scheme: SeedScheme::DeterministicOffset,
                max_count: 4,
                supports_prompt_batch: false,
            },
            defaults: RouteDefaults {
                steps: Some(25),
                guidance: Some(3.5),
                sampler: Some("euler"),
                schedule: Some("linear"),
                dimensions: Some((1024, 1024)),
                ..Default::default()
            },
            bindings: RouteBindings::generator(dummy_descriptor, dummy_load)
                .with_render_plan(dummy_plan),
        }
    }

    fn sample_export(route: ExportedRouteV2) -> CapabilitiesExportV2 {
        let mut routes = BTreeMap::new();
        routes.insert(route.route_id.clone(), route);
        CapabilitiesExportV2 {
            schema_version: CAPABILITIES_EXPORT_SCHEMA_VERSION.to_string(),
            backend: "candle".into(),
            platform: "cpu".into(),
            feature_set: FEATURE_SET_CANDLE_CPU.into(),
            audio_backend: None,
            advanced_quant_tiers: Vec::new(),
            rejected_quants: BTreeMap::new(),
            snapshot_preparer_backends: vec!["candle".into()],
            audio_snapshot_preparer_backends: Vec::new(),
            routes,
            audio_routes: BTreeMap::new(),
            feature_routes: BTreeMap::new(),
            llm_models: BTreeMap::new(),
            trainers: BTreeMap::new(),
            captioners: BTreeMap::new(),
            transcribers: BTreeMap::new(),
            embedders: ExportedEmbeddersV2::default(),
            refmod_extractors: BTreeMap::new(),
            transforms: ExportedTransformsV2::default(),
            imported_models: Vec::new(),
            checkpoint_adapters: BTreeMap::new(),
            bespoke_waivers: ExportedBespokeSurfaceV2::default(),
            whole_job_work_limits: crate::WholeJobWorkLimits::v1(),
        }
    }

    #[test]
    fn canonical_json_is_deterministic_roundtrips_and_forbids_pin_metadata() {
        let export = sample_export(ExportedRouteV2::from_route_record(
            &sample_low_res_route(),
            None,
            false,
        ));
        let bytes_a = export.to_canonical_json_bytes().unwrap();
        let bytes_b = export.to_canonical_json_bytes().unwrap();
        assert_eq!(
            bytes_a, bytes_b,
            "canonical bytes must be byte-deterministic"
        );
        assert!(canonical_bytes_equal(&bytes_a, &bytes_b).unwrap());

        let reparsed = CapabilitiesExportV2::from_json_bytes(&bytes_a).unwrap();
        assert!(semantic_equal(&export, &reparsed));
        assert_eq!(
            export.semantic_digest_hex().unwrap(),
            reparsed.semantic_digest_hex().unwrap()
        );

        let text = String::from_utf8(bytes_a).unwrap();
        for forbidden in [
            "git_sha",
            "commit_sha",
            "timestamp",
            "generated_at",
            "pin_hash",
        ] {
            assert!(
                !text.contains(forbidden),
                "canonical export bytes must not contain {forbidden} (M8)"
            );
        }
    }

    #[test]
    fn hook4_removing_structural_precondition_flips_exported_feature_applicability() {
        let mut route = sample_low_res_route();
        let before = ExportedRouteV2::from_route_record(&route, None, false);
        let before_lrs = before
            .features
            .iter()
            .find(|f| f.feature_id == "low_res_start")
            .expect("low_res_start present in export");
        assert!(
            before_lrs.applicable,
            "route with all structural preconditions must export low_res_start applicable=true"
        );
        assert!(before_lrs.reasons.is_empty());

        // Remove ONE structural precondition (geometry change on denoiser) with zero table edits.
        route.structure.denoiser = ModelBinding::family_model(FamilyModelSpec::new("flux1_mmdit"));
        let after = ExportedRouteV2::from_route_record(&route, None, false);
        let after_lrs = after
            .features
            .iter()
            .find(|f| f.feature_id == "low_res_start")
            .expect("low_res_start present in export");
        assert!(
            !after_lrs.applicable,
            "removing denoiser geometry_change precondition must flip exported low_res_start to false"
        );
        assert!(
            !after_lrs.reasons.is_empty(),
            "non-applicable exported Feature must carry typed refusal reasons"
        );
    }

    #[test]
    fn verify_runtime_against_export_refuses_disagreements_with_typed_reasons() {
        let route_a = ExportedRouteV2::from_route_record(&sample_low_res_route(), None, false);
        let export_a = sample_export(route_a.clone());
        verify_runtime_against_export(&export_a, &export_a)
            .expect("matching runtime and export must succeed");

        // 1. Missing route in runtime
        let mut missing_runtime = export_a.clone();
        missing_runtime.routes.clear();
        let err = verify_runtime_against_export(&missing_runtime, &export_a).unwrap_err();
        assert!(err
            .disagreements
            .iter()
            .any(|d| d.kind == ExportDisagreementKind::MissingRouteInRuntime));

        // 2. Changed capability/limit on route
        let mut changed_limit = export_a.clone();
        changed_limit
            .routes
            .get_mut("sample_flux")
            .unwrap()
            .limits
            .max_size = 1024;
        let err = verify_runtime_against_export(&changed_limit, &export_a).unwrap_err();
        assert!(err
            .disagreements
            .iter()
            .any(|d| d.kind == ExportDisagreementKind::RouteDefinitionMismatch));

        // 3. Changed HOOK-4 feature applicability
        let mut changed_route = sample_low_res_route();
        changed_route.structure.denoiser =
            ModelBinding::family_model(FamilyModelSpec::new("flux1_mmdit"));
        let export_b = sample_export(ExportedRouteV2::from_route_record(
            &changed_route,
            None,
            false,
        ));
        let err = verify_runtime_against_export(&export_b, &export_a).unwrap_err();
        assert!(err
            .disagreements
            .iter()
            .any(|d| d.kind == ExportDisagreementKind::RouteFeatureApplicabilityMismatch));
    }

    fn sample_nag_variant_descriptor() -> ModelDescriptor {
        let mut descriptor = dummy_descriptor();
        descriptor.capabilities.nag = Some(crate::NagCapability::new(3.5, 1.0).with_workspace(
            crate::NagWorkspace {
                hidden_size: 64,
                intermediate_size: 128,
                text_embedding_width: 32,
                max_text_tokens: 16,
                max_edit_text_tokens: 16,
                activation_element_bytes: 4,
                image_patch_edge: 16,
            },
        ));
        descriptor
    }

    const SAMPLE_CHECKPOINT_VARIANTS: crate::RouteCheckpointVariants =
        crate::RouteCheckpointVariants {
            axis: "transformer_variant",
            default: "guided",
            variants: &[
                crate::RouteCheckpointVariant {
                    id: "guided",
                    descriptor: sample_nag_variant_descriptor,
                },
                crate::RouteCheckpointVariant {
                    id: "plain",
                    descriptor: dummy_descriptor,
                },
            ],
        };

    #[test]
    fn checkpoint_variants_export_each_variant_capability_surface() {
        // A route with one checkpoint identity keeps its serialized form.
        let plain = ExportedRouteV2::from_route_record(&sample_low_res_route(), None, false);
        assert!(plain.checkpoint_variants.is_none());
        let plain_json = serde_json::to_value(&plain).unwrap();
        assert!(plain_json.get("checkpoint_variants").is_none());

        let mut route = sample_low_res_route();
        route.bindings = route
            .bindings
            .with_checkpoint_variants(SAMPLE_CHECKPOINT_VARIANTS);
        assert!(
            crate::route_record_conformance_errors(&route).is_empty(),
            "{:?}",
            crate::route_record_conformance_errors(&route)
        );
        let exported = ExportedRouteV2::from_route_record(&route, None, false);
        let variants = exported
            .checkpoint_variants
            .as_ref()
            .expect("declared checkpoint variants are exported");
        assert_eq!(variants.axis, "transformer_variant");
        assert_eq!(variants.default, "guided");
        assert_eq!(
            variants.variants.keys().collect::<Vec<_>>(),
            ["guided", "plain"]
        );
        assert_eq!(
            variants.variants["guided"].capabilities.nag,
            sample_nag_variant_descriptor().capabilities.nag
        );
        assert_eq!(variants.variants["plain"].capabilities.nag, None);
        // Every other capability is the variant descriptor's own, not the route's.
        assert_eq!(
            variants.variants["plain"].capabilities,
            ExportedCapabilitiesV2::from_capabilities(&dummy_descriptor().capabilities)
        );

        // The wire shape a consumer reads, and a lossless canonical round trip.
        let json = serde_json::to_value(&exported).unwrap();
        assert_eq!(json["checkpoint_variants"]["axis"], "transformer_variant");
        assert_eq!(json["checkpoint_variants"]["default"], "guided");
        assert_eq!(
            json["checkpoint_variants"]["variants"]["guided"]["capabilities"]["nag"]
                ["defaultGuidance"],
            3.5
        );
        assert!(
            json["checkpoint_variants"]["variants"]["plain"]["capabilities"]
                .get("nag")
                .is_none()
        );
        let export = sample_export(exported.clone());
        let reparsed =
            CapabilitiesExportV2::from_json_bytes(&export.to_canonical_json_bytes().unwrap())
                .unwrap();
        assert_eq!(reparsed, export);

        // A runtime whose variant surface drifts from the export is a typed disagreement.
        let mut drifted = export.clone();
        drifted
            .routes
            .get_mut("sample_flux")
            .unwrap()
            .checkpoint_variants
            .as_mut()
            .unwrap()
            .variants
            .get_mut("plain")
            .unwrap()
            .capabilities
            .nag = sample_nag_variant_descriptor().capabilities.nag;
        let err = verify_runtime_against_export(&drifted, &export).unwrap_err();
        assert!(err
            .disagreements
            .iter()
            .any(|d| d.kind == ExportDisagreementKind::RouteDefinitionMismatch));
    }

    #[test]
    fn checkpoint_variant_declarations_are_tier0_checked() {
        fn foreign_descriptor() -> ModelDescriptor {
            let mut descriptor = dummy_descriptor();
            descriptor.id = "other_route";
            descriptor
        }
        let errors = |variants: crate::RouteCheckpointVariants| {
            let mut route = sample_low_res_route();
            route.bindings = route.bindings.with_checkpoint_variants(variants);
            crate::route_record_conformance_errors(&route)
        };
        let has = |errs: &[String], needle: &str| errs.iter().any(|e| e.contains(needle));

        let missing_default = errors(crate::RouteCheckpointVariants {
            default: "absent",
            ..SAMPLE_CHECKPOINT_VARIANTS
        });
        assert!(has(
            &missing_default,
            "default 'absent' is not a declared variant"
        ));

        let single = errors(crate::RouteCheckpointVariants {
            variants: SAMPLE_CHECKPOINT_VARIANTS.variants.split_at(1).0,
            ..SAMPLE_CHECKPOINT_VARIANTS
        });
        assert!(has(&single, "at least two variants"));

        const TWICE: &[crate::RouteCheckpointVariant] = &[
            crate::RouteCheckpointVariant {
                id: "guided",
                descriptor: sample_nag_variant_descriptor,
            },
            crate::RouteCheckpointVariant {
                id: "guided",
                descriptor: dummy_descriptor,
            },
        ];
        let twice = errors(crate::RouteCheckpointVariants {
            variants: TWICE,
            ..SAMPLE_CHECKPOINT_VARIANTS
        });
        assert!(has(&twice, "'guided' is declared twice"));

        const FOREIGN: &[crate::RouteCheckpointVariant] = &[
            crate::RouteCheckpointVariant {
                id: "guided",
                descriptor: sample_nag_variant_descriptor,
            },
            crate::RouteCheckpointVariant {
                id: "plain",
                descriptor: foreign_descriptor,
            },
        ];
        let foreign = errors(crate::RouteCheckpointVariants {
            variants: FOREIGN,
            ..SAMPLE_CHECKPOINT_VARIANTS
        });
        assert!(has(&foreign, "is not a descriptor of this route"));

        let bad_axis = errors(crate::RouteCheckpointVariants {
            axis: "Transformer Variant",
            ..SAMPLE_CHECKPOINT_VARIANTS
        });
        assert!(has(&bad_axis, "is not a valid registry identifier"));
    }

    #[test]
    fn conditioning_alignment_distinguishes_grid_aligned_and_geometry_free() {
        let mut route = sample_low_res_route();
        let free = ExportedRouteV2::from_route_record(&route, None, false);
        assert_eq!(
            free.conditioning.aligned,
            ConditioningAlignment::GeometryFree
        );

        route
            .structure
            .conditioning
            .kinds
            .push(ConditioningKind::Control);
        let aligned = ExportedRouteV2::from_route_record(&route, None, false);
        assert_eq!(
            aligned.conditioning.aligned,
            ConditioningAlignment::GridAligned
        );
    }

    #[test]
    fn derive_route_modes_honors_pass0_requirement_for_image_video_and_both_routes() {
        // Image routes: text_to_image is emitted ONLY when NoiseStartSupported && !control_required.
        let mut img_noise = sample_low_res_route();
        img_noise.modality = Modality::Image;
        img_noise.structure.conditioning.pass0_requirement =
            Pass0ConditioningRequirement::NoiseStartSupported;
        img_noise.structure.conditioning.kinds = vec![ConditioningKind::Reference];
        let exported = ExportedRouteV2::from_route_record(&img_noise, None, false);
        assert_eq!(exported.modes, vec!["text_to_image", "image_to_image"]);

        let exported_ctrl_flag = ExportedRouteV2::from_route_record(&img_noise, None, true);
        assert_eq!(exported_ctrl_flag.modes, vec!["image_to_image"]);

        let mut img_ctrl = sample_low_res_route();
        img_ctrl.modality = Modality::Image;
        img_ctrl.structure.conditioning.pass0_requirement =
            Pass0ConditioningRequirement::RequiresControl;
        img_ctrl.structure.conditioning.kinds = vec![ConditioningKind::Control];
        let exported = ExportedRouteV2::from_route_record(&img_ctrl, None, false);
        assert_eq!(exported.modes, vec!["control"]);

        let mut img_edit = sample_low_res_route();
        img_edit.modality = Modality::Image;
        img_edit.structure.conditioning.pass0_requirement =
            Pass0ConditioningRequirement::RequiresEdit;
        img_edit.structure.conditioning.kinds = vec![
            ConditioningKind::Reference,
            ConditioningKind::MultiReference,
        ];
        let exported = ExportedRouteV2::from_route_record(&img_edit, None, false);
        assert_eq!(exported.modes, vec!["image_to_image", "multi_reference"]);

        let mut img_ref = sample_low_res_route();
        img_ref.modality = Modality::Image;
        img_ref.structure.conditioning.pass0_requirement =
            Pass0ConditioningRequirement::RequiresReference;
        img_ref.structure.conditioning.kinds = vec![ConditioningKind::Reference];
        let exported = ExportedRouteV2::from_route_record(&img_ref, None, false);
        assert_eq!(exported.modes, vec!["image_to_image"]);

        // Video routes: text_to_video is emitted ONLY when NoiseStartSupported && !control_required.
        let mut vid_noise = sample_low_res_route();
        vid_noise.modality = Modality::Video;
        vid_noise.structure.conditioning.pass0_requirement =
            Pass0ConditioningRequirement::NoiseStartSupported;
        vid_noise.structure.conditioning.kinds = vec![ConditioningKind::Reference];
        let exported = ExportedRouteV2::from_route_record(&vid_noise, None, false);
        assert_eq!(exported.modes, vec!["text_to_video", "image_to_video"]);

        let mut vid_ctrl = sample_low_res_route();
        vid_ctrl.modality = Modality::Video;
        vid_ctrl.structure.conditioning.pass0_requirement =
            Pass0ConditioningRequirement::RequiresControl;
        vid_ctrl.structure.conditioning.kinds = vec![ConditioningKind::ControlClip];
        let exported = ExportedRouteV2::from_route_record(&vid_ctrl, None, false);
        assert_eq!(exported.modes, vec!["control_video"]);

        let mut vid_edit = sample_low_res_route();
        vid_edit.modality = Modality::Video;
        vid_edit.structure.conditioning.pass0_requirement =
            Pass0ConditioningRequirement::RequiresEdit;
        vid_edit.structure.conditioning.kinds = vec![ConditioningKind::VideoClip];
        let exported = ExportedRouteV2::from_route_record(&vid_edit, None, false);
        assert_eq!(exported.modes, vec!["video_to_video"]);

        let mut vid_ref = sample_low_res_route();
        vid_ref.modality = Modality::Video;
        vid_ref.structure.conditioning.pass0_requirement =
            Pass0ConditioningRequirement::RequiresReference;
        vid_ref.structure.conditioning.kinds = vec![ConditioningKind::Reference];
        let exported = ExportedRouteV2::from_route_record(&vid_ref, None, false);
        assert_eq!(exported.modes, vec!["image_to_video"]);

        // Both-modality routes (e.g. SeedVR2): omit text_to_image/text_to_video when conditioned-only.
        let mut both_ref = sample_low_res_route();
        both_ref.modality = Modality::Both;
        both_ref.structure.conditioning.pass0_requirement =
            Pass0ConditioningRequirement::RequiresReference;
        both_ref.structure.conditioning.kinds =
            vec![ConditioningKind::Reference, ConditioningKind::VideoClip];
        let exported = ExportedRouteV2::from_route_record(&both_ref, None, false);
        assert_eq!(
            exported.modes,
            vec!["image_to_image", "image_to_video", "video_to_video"]
        );
    }

    #[test]
    fn export_preserves_sw6981_capabilities_and_detects_disagreement() {
        let mut route = sample_low_res_route();
        route.structure.text_encoders.max_enhance_tokens = Some(4096);
        route.structure.conditioning.kinds = vec![ConditioningKind::Reference];
        route
            .structure
            .conditioning
            .low_res_start_forbids_reference_conditioning = true;
        route.structure.weight_plan.supports_ar_load_controls = true;
        route.structure.supported_family_extensions =
            vec![FamilyExtensionKind::Flux3, FamilyExtensionKind::MossImage];

        let exported_route = ExportedRouteV2::from_route_record(&route, None, false);
        assert_eq!(exported_route.capabilities.max_enhance_tokens, Some(4096));
        assert!(
            exported_route
                .conditioning
                .low_res_start_forbids_reference_conditioning
        );
        assert!(
            !exported_route
                .capabilities
                .allows_low_res_start_single_ref_img2img
        );
        assert!(exported_route.weight_plan.supports_ar_load_controls);
        assert!(exported_route.capabilities.supports_ar_load_controls);
        assert_eq!(
            exported_route.capabilities.pass0_requirement,
            "noise_start_supported"
        );
        assert_eq!(
            exported_route.capabilities.supported_family_extensions,
            vec![FamilyExtensionKind::Flux3, FamilyExtensionKind::MossImage]
        );

        let export_a = sample_export(exported_route);
        let bytes = export_a.to_canonical_json_bytes().unwrap();
        let round_tripped = CapabilitiesExportV2::from_json_bytes(&bytes).unwrap();
        assert_eq!(round_tripped, export_a);

        // Mutating each newly wired capability field must trigger RouteDefinitionMismatch.
        let mut diff_enhance = export_a.clone();
        diff_enhance
            .routes
            .get_mut("sample_flux")
            .unwrap()
            .capabilities
            .max_enhance_tokens = Some(2048);
        let err = verify_runtime_against_export(&diff_enhance, &export_a).unwrap_err();
        assert!(err
            .disagreements
            .iter()
            .any(|d| d.kind == ExportDisagreementKind::RouteDefinitionMismatch));

        let mut diff_ext = export_a.clone();
        diff_ext
            .routes
            .get_mut("sample_flux")
            .unwrap()
            .capabilities
            .supported_family_extensions
            .pop();
        let err = verify_runtime_against_export(&diff_ext, &export_a).unwrap_err();
        assert!(err
            .disagreements
            .iter()
            .any(|d| d.kind == ExportDisagreementKind::RouteDefinitionMismatch));

        let mut diff_ar = export_a.clone();
        diff_ar
            .routes
            .get_mut("sample_flux")
            .unwrap()
            .capabilities
            .supports_ar_load_controls = false;
        let err = verify_runtime_against_export(&diff_ar, &export_a).unwrap_err();
        assert!(err
            .disagreements
            .iter()
            .any(|d| d.kind == ExportDisagreementKind::RouteDefinitionMismatch));

        let mut diff_lrs_ref = export_a.clone();
        diff_lrs_ref
            .routes
            .get_mut("sample_flux")
            .unwrap()
            .conditioning
            .low_res_start_forbids_reference_conditioning = false;
        let err = verify_runtime_against_export(&diff_lrs_ref, &export_a).unwrap_err();
        assert!(err
            .disagreements
            .iter()
            .any(|d| d.kind == ExportDisagreementKind::RouteDefinitionMismatch));
    }

    #[test]
    fn exported_tiling_law_preserves_16x_packed_stride_on_flux2_and_flux3() {
        let flux2 =
            ExportedTilingLawV2::from_tiling_law(&crate::latent_codec::KL2D_FLUX2_TILING_LAW);
        assert!(flux2.spatial_supported);
        assert_eq!(flux2.spatial_scale, 16);
        assert_eq!(flux2.quality_class, "exact_global_norm_halo");

        let flux3 =
            ExportedTilingLawV2::from_tiling_law(&crate::latent_codec::KL2D_FLUX3_TILING_LAW);
        assert!(flux3.spatial_supported);
        assert_eq!(flux3.spatial_scale, 16);
        assert_eq!(flux3.quality_class, "exact_global_norm_halo");
        assert_eq!(flux3.decode_override, "native_codec");

        let wan16 =
            ExportedTilingLawV2::from_tiling_law(&crate::latent_codec::WAN_VAE16_TILING_LAW);
        assert!(wan16.temporal_supported);
        assert_eq!(wan16.temporal_scale, 4);
        assert!(!wan16.causal);
        assert!(wan16.encode_causal);

        let wan16_causal =
            ExportedTilingLawV2::from_tiling_law(&crate::latent_codec::WAN_VAE16_CAUSAL_TILING_LAW);
        assert!(wan16_causal.causal);
        assert!(wan16_causal.encode_causal);

        let legacy_json = r#"{
            "codec_family": "wan_vae16",
            "spatial_supported": true,
            "spatial_scale": 8,
            "requires_global_group_norm": false,
            "quality_class": "local_tile_overlap_blend",
            "decode_override": "native_codec",
            "temporal_supported": true,
            "temporal_scale": 4,
            "causal": false
        }"#;
        let decoded: ExportedTilingLawV2 = serde_json::from_str(legacy_json).unwrap();
        assert!(!decoded.causal);
        assert!(!decoded.encode_causal);
    }

    /// HOOK-4 / SW-7010: Stripping conditioning rebuild support or boundary proof qualification
    /// from a conditioned `RouteRecord` flips `low_res_start` availability in `sga.capabilities/2`
    /// from `true` to `false` with typed `DEC-13` refusal reasons and zero table edits.
    #[test]
    fn sw7010_hook4_stripping_conditioning_rebuild_or_proof_flips_export_applicability() {
        let mut ctrl = sample_low_res_route();
        ctrl.route_id = "sample_flux_control";
        ctrl.structure.conditioning.kinds = vec![ConditioningKind::Control];
        ctrl.structure.conditioning.pass0_requirement =
            Pass0ConditioningRequirement::RequiresControl;
        ctrl.structure.conditioning.modules = vec!["flux_controlnet_union"];
        ctrl.structure.conditioning.module_specs = vec![ConditioningModuleSpec::controlnet(
            "flux_controlnet_union",
            BoundaryRebuildSupport::Supported,
        )
        .with_proof_qualified()];

        let qualified_export = ExportedRouteV2::from_route_record(&ctrl, None, false);
        let lrs_qualified = qualified_export
            .features
            .iter()
            .find(|f| f.feature_id == "low_res_start")
            .unwrap();
        assert!(
            lrs_qualified.applicable,
            "qualified control route must export low_res_start applicable=true: {:?}",
            lrs_qualified.reasons
        );
        assert!(qualified_export.capabilities.supports_low_res_start);
        assert_eq!(qualified_export.conditioning.module_specs.len(), 1);
        assert!(qualified_export.conditioning.module_specs[0].proof_qualified);
        assert!(qualified_export.conditioning.module_specs[0].boundary_rebuild_supported);

        // 1. Strip `proof_qualified` -> flips to `applicable: false` with `conditioning_boundary_proof_missing`.
        let mut no_proof = ctrl.clone();
        no_proof.structure.conditioning.module_specs[0].proof_qualified = false;
        let no_proof_export = ExportedRouteV2::from_route_record(&no_proof, None, false);
        let lrs_no_proof = no_proof_export
            .features
            .iter()
            .find(|f| f.feature_id == "low_res_start")
            .unwrap();
        assert!(!lrs_no_proof.applicable);
        assert!(!no_proof_export.capabilities.supports_low_res_start);
        assert!(lrs_no_proof
            .reasons
            .iter()
            .any(|r| r.code == "conditioning_boundary_proof_missing"));

        // 2. Strip `boundary_rebuild` -> flips to `applicable: false` with `conditioning_boundary_rebuild_unsupported`.
        let mut no_rebuild = ctrl.clone();
        no_rebuild.structure.conditioning.module_specs[0].boundary_rebuild =
            BoundaryRebuildSupport::unsupported("legacy fixed-grid controlnet");
        let no_rebuild_export = ExportedRouteV2::from_route_record(&no_rebuild, None, false);
        let lrs_no_rebuild = no_rebuild_export
            .features
            .iter()
            .find(|f| f.feature_id == "low_res_start")
            .unwrap();
        assert!(!lrs_no_rebuild.applicable);
        assert!(!no_rebuild_export.capabilities.supports_low_res_start);
        assert!(lrs_no_rebuild
            .reasons
            .iter()
            .any(|r| r.code == "conditioning_boundary_rebuild_unsupported"));

        // 3. Strip `module_specs` completely -> flips to `applicable: false` with `conflicts_with_pass0_control_conditioning`.
        let mut unmigrated = ctrl.clone();
        unmigrated.structure.conditioning.module_specs.clear();
        let unmigrated_export = ExportedRouteV2::from_route_record(&unmigrated, None, false);
        let lrs_unmigrated = unmigrated_export
            .features
            .iter()
            .find(|f| f.feature_id == "low_res_start")
            .unwrap();
        assert!(!lrs_unmigrated.applicable);
        assert!(lrs_unmigrated
            .reasons
            .iter()
            .any(|r| r.code == "conflicts_with_pass0_control_conditioning"));
    }

    #[test]
    fn sw7010_low_res_start_forbids_reference_conditioning_consistent_across_export_paths() {
        // 1. NoiseStartSupported + Reference + forbids=true: both export paths report true.
        let mut base_forbids = sample_low_res_route();
        base_forbids.structure.conditioning.kinds = vec![ConditioningKind::Reference];
        base_forbids
            .structure
            .conditioning
            .low_res_start_forbids_reference_conditioning = true;
        let from_route = ExportedRouteV2::from_route_record(&base_forbids, None, false);
        let from_desc =
            ExportedRouteV2::from_descriptor(&base_forbids.compute_descriptor(), None, false);
        assert!(
            from_route
                .conditioning
                .low_res_start_forbids_reference_conditioning
        );
        assert_eq!(
            from_route
                .conditioning
                .low_res_start_forbids_reference_conditioning,
            from_desc
                .conditioning
                .low_res_start_forbids_reference_conditioning
        );

        // 2. NoiseStartSupported + Reference + forbids=false (single-ref img2img allowed): both false.
        let mut base_allows = base_forbids.clone();
        base_allows
            .structure
            .conditioning
            .low_res_start_forbids_reference_conditioning = false;
        let from_route = ExportedRouteV2::from_route_record(&base_allows, None, false);
        let from_desc =
            ExportedRouteV2::from_descriptor(&base_allows.compute_descriptor(), None, false);
        assert!(
            !from_route
                .conditioning
                .low_res_start_forbids_reference_conditioning
        );
        assert_eq!(
            from_route
                .conditioning
                .low_res_start_forbids_reference_conditioning,
            from_desc
                .conditioning
                .low_res_start_forbids_reference_conditioning
        );

        // 3. Qualified RequiresReference and RequiresEdit routes: NEVER export
        //    `low_res_start_forbids_reference_conditioning: true` alongside `low_res_start.applicable: true`,
        //    and `from_route_record` matches `from_descriptor` even if the raw flag was inherited.
        let qualified_cases = [
            (
                "sample_pulid",
                Pass0ConditioningRequirement::RequiresReference,
                ConditioningModuleSpec::pulid("pulid_flux").with_proof_qualified(),
            ),
            (
                "sample_flux2_edit",
                Pass0ConditioningRequirement::RequiresEdit,
                ConditioningModuleSpec::reference_concat(
                    "flux2_ref_concat",
                    crate::ReferenceConcatMode::OwnGeometry,
                    BoundaryRebuildSupport::Supported,
                    vec![
                        ConditioningKind::Reference,
                        ConditioningKind::MultiReference,
                    ],
                )
                .with_proof_qualified(),
            ),
        ];
        for (route_id, pass0_requirement, spec) in qualified_cases {
            let mut route = base_forbids.clone();
            route.route_id = route_id;
            route.structure.conditioning.pass0_requirement = pass0_requirement;
            route.structure.conditioning.module_specs = vec![spec];

            let from_route = ExportedRouteV2::from_route_record(&route, None, false);
            let from_desc =
                ExportedRouteV2::from_descriptor(&route.compute_descriptor(), None, false);
            let route_lrs = from_route
                .features
                .iter()
                .find(|f| f.feature_id == "low_res_start")
                .unwrap();
            assert!(
                route_lrs.applicable,
                "{route_id} must export low_res_start applicable=true: {:?}",
                route_lrs.reasons
            );
            assert!(
                !from_route
                    .conditioning
                    .low_res_start_forbids_reference_conditioning,
                "{route_id} must not forbid reference conditioning when low_res_start is applicable"
            );
            assert!(
                !from_desc
                    .conditioning
                    .low_res_start_forbids_reference_conditioning,
                "{route_id} from_descriptor must agree and not forbid reference conditioning"
            );
            assert_eq!(
                from_route
                    .conditioning
                    .low_res_start_forbids_reference_conditioning,
                from_desc
                    .conditioning
                    .low_res_start_forbids_reference_conditioning
            );
        }
    }

    #[test]
    fn sw7021_audio_export_helpers_and_merge_only_adapter_per_phase_refusal() {
        use crate::{AudioSurface, GenerationRequest, LoadSpec};

        fn stub_audio_desc() -> ModelDescriptor {
            stub_audio_diffusion_route().compute_descriptor()
        }

        fn stub_audio_load(_: &LoadSpec) -> Result<Box<dyn crate::Generator>> {
            Err(Error::Unsupported("stub".into()))
        }

        fn stub_audio_compile(
            _spec: &LoadSpec,
            _req: &GenerationRequest,
        ) -> Result<Option<crate::RenderPlan>> {
            Ok(None)
        }

        fn stub_audio_diffusion_route() -> RouteRecord {
            let mut r = sample_low_res_route();
            r.route_id = "sample_sa3_music";
            r.family = "stable_audio_3";
            r.backend = "candle";
            r.modality = Modality::Audio;
            r.structure.denoiser = ModelBinding::family_model(
                FamilyModelSpec::new("sa3_small_dit").with_multiphase_denoise(),
            );
            r.structure.latent_codec = LatentCodecDeclaration {
                codec_id: Some("same_s_ae"),
                ..Default::default()
            }
            .with_tiling_law(&crate::latent_codec::AUDIO_BOUNDED_TILING_LAW);
            r.structure.adapters = AdapterSurface::lora_only(AdapterInstallPolicy::FusedMerge);
            r.structure.conditioning = ConditioningSurface::default();
            r.structure.output = OutputSurface::default();
            r.structure.audio = AudioSurface {
                sample_rates: vec![44_100],
                ..Default::default()
            };
            r.limits = ProductLimits::default();
            r.defaults = RouteDefaults {
                steps: Some(8),
                sampler: Some("euler"),
                audio_sample_rate: Some(44_100),
                ..Default::default()
            };
            r.bindings = RouteBindings::generator(stub_audio_desc, stub_audio_load)
                .with_render_plan(stub_audio_compile);
            r
        }

        let diff_record = stub_audio_diffusion_route();
        let diff_export = ExportedRouteV2::from_route_record(&diff_record, None, false);
        assert!(diff_export.adapters.supports_lora);
        assert!(!diff_export.adapters.supports_lokr);
        assert_eq!(diff_export.adapters.install_policy, "fused_merge");
        // FusedMerge without residual switching never exports per-phase adapter switching (`WGT-3`).
        assert!(!diff_export.adapters.supports_per_phase);
        assert!(diff_export.supports_audio_denoise_runner());
        assert!(!diff_export.is_non_diffusion_audio());
        assert!(diff_export.is_retained_for_eng16_audio_chain_acceptance());

        let mut ar_record = stub_audio_diffusion_route();
        ar_record.route_id = "sample_kokoro";
        ar_record.family = "kokoro";
        ar_record.structure.denoiser = ModelBinding::non_diffusion("kokoro_ar");
        ar_record.structure.adapters = AdapterSurface::unsupported();
        ar_record.structure.sampling = SamplingSurface::default();
        ar_record.bindings.render_plan = None;
        let ar_export = ExportedRouteV2::from_route_record(&ar_record, None, false);
        assert!(!ar_export.supports_audio_denoise_runner());
        assert!(ar_export.is_non_diffusion_audio());
        assert!(!ar_export.is_retained_for_eng16_audio_chain_acceptance());

        let mut export = sample_export(ExportedRouteV2::from_route_record(
            &sample_low_res_route(),
            None,
            false,
        ));
        export
            .audio_routes
            .insert(diff_export.route_id.clone(), diff_export);
        export
            .audio_routes
            .insert(ar_export.route_id.clone(), ar_export);

        assert_eq!(
            export.audio_chain_candidate_route_ids(),
            vec!["sample_sa3_music"]
        );
        assert_eq!(
            export.non_diffusion_audio_route_ids(),
            vec!["sample_kokoro"]
        );

        // Schema backward-compatibility round-trip check (`XL-4`).
        let bytes = export.to_canonical_json_bytes().unwrap();
        let reparsed = CapabilitiesExportV2::from_json_bytes(&bytes).unwrap();
        assert_eq!(
            reparsed.audio_chain_candidate_route_ids(),
            vec!["sample_sa3_music"]
        );
        assert_eq!(
            reparsed.non_diffusion_audio_route_ids(),
            vec!["sample_kokoro"]
        );
    }

    /// HOOK-4 (`SW-7045`): removing the structural preconditions (`render_plan` or diffusion
    /// `ModelBinding`) from a `RouteRecord` flips `chained_denoise_passes` availability in
    /// `CapabilitiesExportV2` with zero table edits.
    #[test]
    fn sw7045_chained_denoise_passes_export_flips_on_structural_preconditions() {
        let supported = sample_low_res_route();
        let exported_ok = ExportedRouteV2::from_route_record(&supported, None, false);
        let feat_ok = exported_ok
            .features
            .iter()
            .find(|f| f.feature_id == "chained_denoise_passes")
            .expect("chained_denoise_passes must appear in CapabilitiesExportV2");
        assert!(
            feat_ok.applicable,
            "diffusion route with render_plan must export chained_denoise_passes applicable=true"
        );
        assert_eq!(feat_ok.class, "recipe");
        assert_eq!(feat_ok.version, 1);
        assert_eq!(feat_ok.parameter_schema["version"], 1);
        assert_eq!(feat_ok.parameter_schema["passes"]["type"], "pass_chain");

        // Remove `render_plan` precondition -> flips to false with `missing_render_plan`, no table edit.
        let mut no_plan = sample_low_res_route();
        no_plan.bindings.render_plan = None;
        let exported_no_plan = ExportedRouteV2::from_route_record(&no_plan, None, false);
        let feat_no_plan = exported_no_plan
            .features
            .iter()
            .find(|f| f.feature_id == "chained_denoise_passes")
            .expect("chained_denoise_passes present");
        assert!(!feat_no_plan.applicable);
        assert!(feat_no_plan
            .reasons
            .iter()
            .any(|r| r.code == "missing_render_plan"));

        // Switch denoiser to NonDiffusion -> flips to false with `non_diffusion_route`, no table edit.
        let mut non_diff = sample_low_res_route();
        non_diff.structure.denoiser = ModelBinding::non_diffusion("custom_ar_model");
        let exported_non_diff = ExportedRouteV2::from_route_record(&non_diff, None, false);
        let feat_non_diff = exported_non_diff
            .features
            .iter()
            .find(|f| f.feature_id == "chained_denoise_passes")
            .expect("chained_denoise_passes present");
        assert!(!feat_non_diff.applicable);
        assert!(feat_non_diff
            .reasons
            .iter()
            .any(|r| r.code == "non_diffusion_route"));

        // Round-trip through canonical CapabilitiesExportV2 JSON preserves applicability truth.
        let route_id = exported_ok.route_id.clone();
        let export = sample_export(exported_ok);
        let bytes = export.to_canonical_json_bytes().unwrap();
        let reparsed = CapabilitiesExportV2::from_json_bytes(&bytes).unwrap();
        let reparsed_feat = reparsed.routes[&route_id]
            .features
            .iter()
            .find(|f| f.feature_id == "chained_denoise_passes")
            .expect("chained_denoise_passes preserved after round-trip");
        assert!(reparsed_feat.applicable);
    }

    /// SW-7046 (`§6.15`): `CapabilitiesExportV2` exports `WholeJobWorkLimits::v1()` both at the
    /// top level (`whole_job_work_limits`) and inside `chained_denoise_passes`'s
    /// `parameter_schema["passes"]["whole_job_limits"]`, round-trips cleanly, and refuses drift
    /// in `verify_runtime_against_export`.
    #[test]
    fn sw7046_capabilities_export_carries_whole_job_work_limits_and_detects_drift() {
        let route = ExportedRouteV2::from_route_record(&sample_low_res_route(), None, false);
        let route_id = route.route_id.clone();
        let export = sample_export(route);
        let v1 = crate::WholeJobWorkLimits::v1();

        assert_eq!(export.whole_job_work_limits, v1);

        let bytes = export.to_canonical_json_bytes().unwrap();
        let reparsed = CapabilitiesExportV2::from_json_bytes(&bytes).unwrap();
        assert_eq!(reparsed.whole_job_work_limits, v1);

        let feat = reparsed.routes[&route_id]
            .features
            .iter()
            .find(|f| f.feature_id == "chained_denoise_passes")
            .expect("chained_denoise_passes feature exported");
        let schema_limits: crate::WholeJobWorkLimits =
            serde_json::from_value(feat.parameter_schema["passes"]["whole_job_limits"].clone())
                .expect("parameter_schema.passes.whole_job_limits must deserialize");
        assert_eq!(schema_limits, v1);

        // Runtime-vs-export disagreement catches drifted whole_job_work_limits.
        let mut drifted = reparsed.clone();
        drifted.whole_job_work_limits.max_solver_evaluations = 36;
        let err = verify_runtime_against_export(&reparsed, &drifted).unwrap_err();
        assert!(err
            .disagreements
            .iter()
            .any(|d| d.kind == ExportDisagreementKind::WholeJobWorkLimitsMismatch));
    }
}

#[cfg(test)]
mod refmod_extractor_inputs_tests {
    use super::*;

    /// SW-6062: the published RefMod extractor inventory lists what extraction accepts.
    #[test]
    fn the_refmod_extractor_entry_lists_its_accepted_inputs() {
        let i = ExportedRefModExtractorInputs::shared();
        assert_eq!(i.source_kinds, ["image", "video"]);
        assert!(i.image_extensions.contains(&".gif".to_string()));
        assert!(i.video_extensions.contains(&".mp4".to_string()));
        assert_eq!(i.gif_frames, ["first", "all"]);
        assert_eq!(i.mask_layouts, ["none", "broadcast", "perSource"]);
        assert_eq!(i.max_video_frames, 4800);
        // An export that predates the field still reads.
        let old = serde_json::json!({
            "id": "minimax_h3_refmod", "family": "minimax_h3", "backend": "mlx",
            "modes": ["encode", "training"], "latent_channels": 24, "max_sources": 256,
            "mac_only": true
        });
        let e: ExportedRefModExtractorEntry = serde_json::from_value(old).unwrap();
        assert_eq!(e.inputs, ExportedRefModExtractorInputs::default());
    }
}
