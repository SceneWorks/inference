//! Pure derivation of [`MemoryProviderContract`] and rung capabilities from composed
//! [`RouteRecord`] declarations (`SW-7013` / `ENG-13` / `E1` / `MEM-1` / `MEM-2`).
//!
//! Model families declare component lifetimes ([`crate::ResidencySurface`]), codec tiling laws
//! ([`crate::LatentCodecDeclaration`]), block layouts ([`crate::WeightPlan`]), and route-level
//! memory surfaces ([`RouteMemoryContractSpec`]) once on [`RouteRecord::structure`]. Rungs 0–4
//! (`Resident`, `StagedResidency`, `BoundedDecode`, `BoundedAttention`,
//! `BoundedTransformerResidency`), lifecycle flags, formula envelopes, architecture facts, and
//! calibration identities are derived mechanically from those primary declarations rather than
//! hand-maintained match tables or parallel contract fixtures.

use crate::error::{Error, Result};
use crate::memory_phases::{DecoderTilingRealization, DecoderWorkspaceFacts, MemoryPhaseFacts};
use crate::memory_strategy::{
    MemoryArchitectureFacts, MemoryAssetFacts, MemoryBackendRealization, MemoryCalibrationIdentity,
    MemoryComponentKind, MemoryComponentResidency, MemoryDecodeRouteDomain, MemoryFormulaKind,
    MemoryFormulaVariable, MemoryLifecycleCapabilities, MemoryParameterRanges, MemoryPhase,
    MemoryPidDecodeRoutes, MemoryPrerequisiteScope, MemoryProviderContract,
    MemoryResidentComponent, MemoryStrategy, MemoryStrategyCapability, MemoryStrategyPrerequisite,
    MemoryStrategySupport, MemoryWindowMaterialization, ResidentRequestMemory,
    TransformerComponent,
};
use crate::registry::{
    candle_memory_contract_surface_specs, candle_nvfp4_memory_contract_surface_specs,
    candle_publisher_memory_contract_surface_specs, mlx_memory_contract_surface_specs,
    MemoryContractSurface, MemoryContractSurfaceSelector, MemoryContractSurfaceSpec,
    MemoryContractSurfaceTier,
};
use crate::runtime::{LoadShape, LoadSpec, OffloadPolicy, Precision, Quant, WeightsSource};
use crate::weight_plan::BlockLayout;

use super::types::{ResidencyPhaseKind, RouteRecord};

/// Mode selecting weights-free route derivation vs. production source-aware derivation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteMemoryDerivationMode {
    /// Weights-free derivation for conformance and capability export (no weight files opened).
    WeightsFree {
        /// Explicit selector tier when invoked while materializing a finite surface universe.
        resolved_tier: Option<MemoryContractSurfaceTier>,
    },
    /// Production load derivation invoking attached `RouteBindings::memory` hooks when present.
    Production,
}

/// Finite registry-load witness universe derived for `memory_contract_surfaces()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RouteMemorySurfaceUniverse {
    /// Complete MLX surface (`bf16`/`q4`/`q8` x `resident`/`sequential` x `eager`/`deferred`).
    #[default]
    StandardMlx,
    /// Common Candle surface (`bf16`/`q4`/`q8` x `resident`/`sequential` x `eager`/`deferred`).
    StandardCandle,
    /// Candle surface including explicit `nvfp4` load tier.
    CandleNvfp4,
    /// Candle publisher surface including `nvfp4` and `fp8r`.
    CandlePublisher,
    /// Dense `bf16` tier across both offload policies and both materialization shapes.
    Bf16Only,
    /// Explicit custom selector set for narrowed catalogs (e.g. eager-only or resident-only).
    Custom(&'static [MemoryContractSurfaceSelector]),
}

impl RouteMemorySurfaceUniverse {
    /// Enumerate all weights-free surface specs covered by this universe.
    pub fn surface_specs(self) -> Vec<MemoryContractSurfaceSpec> {
        match self {
            Self::StandardMlx => mlx_memory_contract_surface_specs(),
            Self::StandardCandle => candle_memory_contract_surface_specs(),
            Self::CandleNvfp4 => candle_nvfp4_memory_contract_surface_specs(),
            Self::CandlePublisher => candle_publisher_memory_contract_surface_specs(),
            Self::Bf16Only => [OffloadPolicy::Resident, OffloadPolicy::Sequential]
                .into_iter()
                .flat_map(|offload_policy| {
                    [
                        LoadShape::EagerMaterialization,
                        LoadShape::DeferredMaterialization,
                    ]
                    .into_iter()
                    .map(move |load_shape| {
                        MemoryContractSurfaceSelector {
                            tier: MemoryContractSurfaceTier::Bf16,
                            offload_policy,
                            load_shape,
                        }
                        .to_surface_spec()
                    })
                })
                .collect(),
            Self::Custom(selectors) => selectors
                .iter()
                .copied()
                .map(|s| s.to_surface_spec())
                .collect(),
        }
    }
}

/// How a boolean capability on [`MemoryBackendRealization::CandleCuda`] depends on Rung 4 streamability.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RouteCudaCapabilityMode {
    Disabled,
    #[default]
    Always,
    /// True iff Rung 4 (`BoundedTransformerResidency`) is structurally streamable/implemented.
    WhenStreamable,
}

impl RouteCudaCapabilityMode {
    const fn resolve(self, streamable: bool) -> bool {
        match self {
            Self::Disabled => false,
            Self::Always => true,
            Self::WhenStreamable => streamable,
        }
    }
}

/// Pure backend memory-realization declaration attached to [`RouteMemoryContractSpec`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteMemoryBackendSpec {
    MlxMetal {
        bounded_wired_residency: bool,
        lazy_or_mmap_materialization: bool,
        explicit_evaluation_and_synchronization: bool,
        cache_eviction: bool,
    },
    CandleCuda {
        device_residency: bool,
        host_backed_weights: RouteCudaCapabilityMode,
        host_to_device_block_materialization: RouteCudaCapabilityMode,
        window_conformance: RouteCudaWindowMaterialization,
    },
}

/// Copy-safe window materialization declaration mapped into [`MemoryWindowMaterialization`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RouteCudaWindowMaterialization {
    #[default]
    DeviceFormatTransfer,
    HostFormatConversion {
        converts: &'static str,
        owner_story: &'static str,
    },
}

impl RouteCudaWindowMaterialization {
    fn to_realization(self) -> MemoryWindowMaterialization {
        match self {
            Self::DeviceFormatTransfer => MemoryWindowMaterialization::DeviceFormatTransfer,
            Self::HostFormatConversion {
                converts,
                owner_story,
            } => MemoryWindowMaterialization::HostFormatConversion {
                converts: converts.to_owned(),
                owner_story: owner_story.to_owned(),
            },
        }
    }
}

impl RouteMemoryBackendSpec {
    /// Standard Apple Silicon MLX/Metal unified-memory realization.
    pub const MLX_STANDARD: Self = Self::MlxMetal {
        bounded_wired_residency: true,
        lazy_or_mmap_materialization: true,
        explicit_evaluation_and_synchronization: true,
        cache_eviction: true,
    };

    /// Candle/CUDA realization with host-backed staging and unconditional host->device transfer.
    pub const CANDLE_STAGED: Self = Self::CandleCuda {
        device_residency: true,
        host_backed_weights: RouteCudaCapabilityMode::Always,
        host_to_device_block_materialization: RouteCudaCapabilityMode::Always,
        window_conformance: RouteCudaWindowMaterialization::DeviceFormatTransfer,
    };

    /// Candle/CUDA realization whose host-to-device block materialization engages when streamable.
    pub const CANDLE_STREAMABLE: Self = Self::CandleCuda {
        device_residency: true,
        host_backed_weights: RouteCudaCapabilityMode::Always,
        host_to_device_block_materialization: RouteCudaCapabilityMode::WhenStreamable,
        window_conformance: RouteCudaWindowMaterialization::DeviceFormatTransfer,
    };

    fn to_realization(self, streamable: bool) -> MemoryBackendRealization {
        match self {
            Self::MlxMetal {
                bounded_wired_residency,
                lazy_or_mmap_materialization,
                explicit_evaluation_and_synchronization,
                cache_eviction,
            } => MemoryBackendRealization::MlxMetal {
                bounded_wired_residency,
                lazy_or_mmap_materialization,
                explicit_evaluation_and_synchronization,
                cache_eviction,
            },
            Self::CandleCuda {
                device_residency,
                host_backed_weights,
                host_to_device_block_materialization,
                window_conformance,
            } => MemoryBackendRealization::CandleCuda {
                device_residency,
                host_backed_weights: host_backed_weights.resolve(streamable),
                host_to_device_block_materialization: host_to_device_block_materialization
                    .resolve(streamable),
                block_materialization: window_conformance.to_realization(),
            },
        }
    }
}

/// How Rung 1 (`StagedResidency`) is derived from [`crate::ResidencySurface`] and `LoadSpec`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RouteStagedResidencyMode {
    /// Rung 1 is not implemented (e.g. resident-only routes).
    Unsupported,
    /// Derive from `residency.unconditionally_engages_staged_residency` or
    /// `(residency.supports_sequential_offload && spec.offload_policy == OffloadPolicy::Sequential)`.
    #[default]
    FromResidencySurface,
    /// Pipeline stages components unconditionally across both `Resident` and `Sequential` policies.
    Unconditional,
    /// Rung 1 is structurally not applicable on this architecture.
    StructurallyNotApplicable(&'static str),
}

/// How `MemoryLifecycleCapabilities::synchronized_phase_release` is derived.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RouteSynchronizedPhaseRelease {
    Never,
    Always,
    WhenSequentialOffload,
    #[default]
    WhenStagedImplemented,
}

/// Optional PiD/native decode route split for Rung 2 (`MemoryPidDecodeRoutes`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutePidDecodeSpec {
    pub native_tile_edges: &'static [u32],
    pub native_overlap: u32,
    pub pid_tile_edges: &'static [u32],
    pub pid_overlap: u32,
}

/// Codec / Rung 2 (`BoundedDecode`) memory surface paired with `LatentCodecDeclaration::tiling_law`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteCodecMemorySpec {
    /// Derived from `structure.latent_codec.tiling_law`: `Implemented` iff `tiling_law` supports
    /// spatial or temporal tiling (and clean-base/staged constraints pass).
    TilingSupported {
        tile_edges: &'static [u32],
        overlaps: &'static [u32],
        /// Disable Rung 2 when `requires_control_overlay` or any runtime overlay is present.
        clean_base_only: bool,
        requires_staged_residency: bool,
        decode_geometry_policy_authoritative: bool,
    },
    StructurallyNotApplicable(&'static str),
    Missing,
}

/// Attention / Rung 3 (`BoundedAttention`) memory surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteAttentionMemorySpec {
    Chunked {
        chunk_sizes: &'static [u32],
        /// Disable Rung 3 when `requires_control_overlay` or any runtime overlay is present.
        clean_base_only: bool,
        requires_staged_residency: bool,
    },
    StructurallyNotApplicable(&'static str),
    Missing,
}

/// Which overlays are permitted while Rung 4 block windowing remains active.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RouteWindowOverlayPolicy {
    AllowAny,
    DisallowRuntimeAdapters,
    AllowSingleControlOrIpNoAdapters,
    #[default]
    DisallowAllOverlays,
}

/// Transformer block stack / Rung 4 (`BoundedTransformerResidency`) memory surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteBlockStackMemorySpec {
    Streamable {
        window_sizes: &'static [u32],
        components: &'static [TransformerComponent],
        requires_deferred_materialization: bool,
        requires_sequential_offload: bool,
        /// Require a `BlockLayout::IndexedBlocks { streamable: true, .. }` entry on `weight_plan.plan`.
        require_streamable_weight_plan: bool,
        overlay_policy: RouteWindowOverlayPolicy,
        /// Explicit policy/measurement hold (e.g. `TRANSFORMER_WINDOW_WITHHELD` on SANA).
        withheld_reason: Option<&'static str>,
    },
    StructurallyNotApplicable(&'static str),
    Unsupported,
}

/// When an entry in `additional_prerequisites` is emitted onto the contract.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RoutePrerequisiteEmission {
    #[default]
    Always,
    WhenStrategyImplemented,
}

/// Declarative prerequisite edge between rungs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutePrerequisiteEdge {
    pub strategy: MemoryStrategy,
    pub prerequisite: MemoryStrategy,
    pub scope: MemoryPrerequisiteScope,
    pub emission: RoutePrerequisiteEmission,
}

/// Copy-safe static equivalent of [`MemoryComponentResidency`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteStaticComponentResidency {
    WholeRender,
    PrecomputedThenEvicted {
        precomputed_in: MemoryPhase,
        retained_bytes: u64,
        evidence: &'static str,
    },
}

/// Static typed resident component declaration carried in `RouteMemoryContractSpec`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteStaticResidentComponent {
    pub id: &'static str,
    pub kind: MemoryComponentKind,
    pub resident_bytes: u64,
    pub bounded_by: Option<MemoryStrategy>,
    pub residency: RouteStaticComponentResidency,
}

impl RouteStaticResidentComponent {
    fn to_resident_component(self) -> MemoryResidentComponent {
        MemoryResidentComponent {
            id: self.id.to_owned(),
            kind: self.kind,
            resident_bytes: self.resident_bytes,
            bounded_by: self.bounded_by,
            residency: match self.residency {
                RouteStaticComponentResidency::WholeRender => MemoryComponentResidency::WholeRender,
                RouteStaticComponentResidency::PrecomputedThenEvicted {
                    precomputed_in,
                    retained_bytes,
                    evidence,
                } => MemoryComponentResidency::PrecomputedThenEvicted {
                    precomputed_in,
                    retained_bytes,
                    evidence: evidence.to_owned(),
                },
            },
        }
    }
}

/// Formula envelope variant rule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RouteFormulaEnvelopeMode {
    AssetBytesPlusHeadroom,
    #[default]
    PhaseWhenEmptyComponentWhenNonEmpty,
    AlwaysComponentPhaseEnvelope,
}

/// Pure declaration of [`MemoryProviderContract::formula`] and static sub-stack/component entries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RouteMemoryFormulaSpec {
    pub mode: RouteFormulaEnvelopeMode,
    pub base_variables: &'static [MemoryFormulaVariable],
    pub include_attention_chunk_when_implemented: bool,
    pub include_transformer_window_when_implemented: bool,
    pub include_overlay_when_resident_overlay_present: bool,
    pub static_resident_components: &'static [RouteStaticResidentComponent],
}

/// Calibration fingerprint rule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RouteCalibrationSource {
    #[default]
    None,
    Fixed(&'static str),
    /// Renders `{route}`, `{tier}`, `{policy}` placeholders using `route_label`, the resolved
    /// `bf16`/`q4`/`q8` tier label (checked against `weight_plan.supported_quants` when `{tier}` is
    /// referenced), and `resident`/`sequential`, honoring optional exact `(tier, override)` pins.
    Template {
        template: &'static str,
        route_label: &'static str,
        pins: &'static [(&'static str, &'static str)],
    },
}

/// Calibration identity sources for weights-free and production contracts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RouteCalibrationSpec {
    pub weights_free: RouteCalibrationSource,
    pub production_default: RouteCalibrationSource,
}

/// Copy-safe architecture facts for MLX/preset routes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RouteStaticArchitectureFacts {
    pub attention_heads: Option<u32>,
    pub head_dim: Option<u32>,
    pub transformer_blocks: Option<u32>,
    pub patch_size: Option<u32>,
    pub latent_channels: Option<u32>,
    pub vae_spatial_scale: Option<u32>,
    pub vae_temporal_scale: Option<u32>,
    pub activation_dtype_width: Option<u32>,
}

impl RouteStaticArchitectureFacts {
    pub const fn to_facts(self) -> MemoryArchitectureFacts {
        MemoryArchitectureFacts {
            attention_heads: self.attention_heads,
            head_dim: self.head_dim,
            transformer_blocks: self.transformer_blocks,
            patch_size: self.patch_size,
            latent_channels: self.latent_channels,
            vae_spatial_scale: self.vae_spatial_scale,
            vae_temporal_scale: self.vae_temporal_scale,
            activation_dtype_width: self.activation_dtype_width,
        }
    }
}

/// How [`MemoryProviderContract::architecture_facts`] is produced.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RouteMemoryArchitectureSpec {
    /// Snapshot-gated (Candle convention): weights-free stays `MemoryArchitectureFacts::default()`;
    /// production calls `RouteMemoryBindings::snapshot_architecture` when present.
    #[default]
    SnapshotGated,
    /// Compile-time preset constants declared directly on the route.
    Static(RouteStaticArchitectureFacts),
}

/// Copy-safe decoder workspace declaration for [`MemoryPhaseFacts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RouteDecoderWorkspaceSpec {
    pub tiling: DecoderTilingRealization,
    pub activation_dtype_width: u32,
    pub channels: &'static [u32],
    pub input_channels: &'static [u32],
    pub spatial_divisors: &'static [u32],
}

impl RouteDecoderWorkspaceSpec {
    fn to_facts(self) -> DecoderWorkspaceFacts {
        DecoderWorkspaceFacts {
            tiling: self.tiling,
            activation_dtype_width: self.activation_dtype_width,
            channels: self.channels.to_vec(),
            input_channels: self.input_channels.to_vec(),
            spatial_divisors: self.spatial_divisors.to_vec(),
        }
    }
}

/// Static phase-facts declaration for [`MemoryProviderContract::phase_facts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutePhaseFactsSpec {
    pub staged_weights: crate::memory_phases::StagedWeightSchedule,
    pub architecture: Option<crate::memory_phases::ImagePipelineArchitecture>,
    pub decoder_workspace: Option<RouteDecoderWorkspaceSpec>,
}

impl RoutePhaseFactsSpec {
    fn to_facts(self) -> MemoryPhaseFacts {
        MemoryPhaseFacts {
            architecture: self.architecture,
            staged_weights: self.staged_weights,
            transformer_stream: None,
            decoder_workspace: self.decoder_workspace.map(|w| w.to_facts()),
            native_quant: None,
        }
    }
}

/// Control overlay validation rule derived from `LoadSpec::control` + `WeightPlanDeclaration`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RouteControlOverlayRule {
    #[default]
    FromWeightPlan,
    AllowOptional,
    Forbidden,
}

/// Rule for `LoadSpec::ip_adapter`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RouteOverlayDirRule {
    #[default]
    Forbidden,
    DirOnly,
    /// `DirOnly` when `!weight_plan.requires_control_overlay`, else `Forbidden`.
    DirOnlyWhenCleanBase,
    AllowAny,
}

/// Declarative pre-derivation validation rules checked against `LoadSpec`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RouteMemoryLoadRules {
    pub require_dir_in_weights_free: bool,
    pub require_dir_in_production: bool,
    pub required_precision: Option<Precision>,
    pub validate_supported_quants_from_weight_plan: bool,
    pub allow_adapters: bool,
    pub allow_control: RouteControlOverlayRule,
    pub allow_extra_controls: bool,
    pub allow_ip_adapter: RouteOverlayDirRule,
    pub allow_pid_when_clean_base: bool,
    pub allow_identity: bool,
    pub allow_external_text_encoder: bool,
    pub allow_named_components: bool,
}

/// Optional source-dependent / runtime overrides returned by [`crate::RouteMemoryBindings::runtime_facts`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RouteMemoryRuntimeFacts {
    pub asset_facts: MemoryAssetFacts,
    pub resident_components: Vec<MemoryResidentComponent>,
    pub replace_resident_components: bool,
    pub include_overlay_variable: Option<bool>,
    pub calibration_override: Option<Option<MemoryCalibrationIdentity>>,
    pub streamable_override: Option<bool>,
    pub phase_facts_override: Option<Option<MemoryPhaseFacts>>,
    pub architecture_facts_override: Option<MemoryArchitectureFacts>,
}

/// Complete declarative memory contract specification on [`crate::RouteStructure`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RouteMemoryContractSpec {
    pub resident_only: bool,
    pub surface_universe: RouteMemorySurfaceUniverse,
    pub backend: RouteMemoryBackendSpec,
    pub staged_residency: RouteStagedResidencyMode,
    pub synchronized_phase_release: RouteSynchronizedPhaseRelease,
    pub codec: RouteCodecMemorySpec,
    pub pid_decode: Option<RoutePidDecodeSpec>,
    pub attention: RouteAttentionMemorySpec,
    pub block_stack: RouteBlockStackMemorySpec,
    pub additional_prerequisites: &'static [RoutePrerequisiteEdge],
    pub resident_request_memory: ResidentRequestMemory,
    pub formula: RouteMemoryFormulaSpec,
    pub calibration: RouteCalibrationSpec,
    pub architecture: RouteMemoryArchitectureSpec,
    pub phase_facts: Option<RoutePhaseFactsSpec>,
    pub load_rules: RouteMemoryLoadRules,
    pub lifecycle_phases_override: Option<&'static [MemoryPhase]>,
}

impl RouteMemoryContractSpec {
    fn resolved_lifecycle_phases(&self, record: &RouteRecord) -> Vec<MemoryPhase> {
        if let Some(phases) = self.lifecycle_phases_override {
            return phases.to_vec();
        }
        let mut phases = Vec::new();
        for node in &record.structure.residency.lifetime_graph {
            let phase = match node.phase {
                ResidencyPhaseKind::PromptEncode | ResidencyPhaseKind::ConditioningEncode => {
                    MemoryPhase::Conditioning
                }
                ResidencyPhaseKind::Denoise | ResidencyPhaseKind::Upsample => MemoryPhase::Denoise,
                ResidencyPhaseKind::Decode | ResidencyPhaseKind::AudioSynthesize => {
                    MemoryPhase::Decode
                }
            };
            if !phases.contains(&phase) {
                phases.push(phase);
            }
        }
        phases
    }
}

fn has_any_overlay(record: &RouteRecord, spec: &LoadSpec) -> bool {
    let wp = &record.structure.weight_plan;
    wp.requires_control_overlay
        || wp.requires_ip_adapter_overlay
        || wp.requires_identity_overlay
        || spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || !spec.adapters.is_empty()
        || spec.ip_adapter.is_some()
        || spec.pid.is_some()
        || spec.identity.is_some()
        || spec.text_encoder.is_some()
}

fn has_streamable_weight_plan(record: &RouteRecord) -> bool {
    record
        .structure
        .weight_plan
        .plan
        .as_ref()
        .is_some_and(|plan| {
            plan.components.iter().any(|component| {
                matches!(
                    component.block_layout,
                    BlockLayout::IndexedBlocks {
                        count,
                        streamable: true,
                        ..
                    } if count > 0
                )
            })
        })
}

fn validate_load_rules(
    record: &RouteRecord,
    rules: &RouteMemoryLoadRules,
    spec: &LoadSpec,
    mode: RouteMemoryDerivationMode,
) -> Result<()> {
    let is_production = matches!(mode, RouteMemoryDerivationMode::Production);
    let require_dir = if is_production {
        rules.require_dir_in_production
    } else {
        rules.require_dir_in_weights_free
    };
    if require_dir && !matches!(spec.weights, WeightsSource::Dir(_)) {
        return Err(Error::Unsupported(format!(
            "{}: memory contract requires a snapshot directory",
            record.route_id
        )));
    }
    if let Some(required_precision) = rules.required_precision {
        if spec.precision != required_precision {
            return Err(Error::Unsupported(format!(
                "{}: memory contract requires {required_precision:?} execution precision, got {:?}",
                record.route_id, spec.precision
            )));
        }
    }
    if rules.validate_supported_quants_from_weight_plan {
        if let Some(quant) = spec.quantize {
            if !record
                .structure
                .weight_plan
                .supported_quants
                .contains(&quant)
            {
                return Err(Error::Unsupported(format!(
                    "{}: quant tier {quant:?} is not in route weight_plan.supported_quants",
                    record.route_id
                )));
            }
        }
    }
    if !rules.allow_adapters && !spec.adapters.is_empty() {
        return Err(Error::Unsupported(format!(
            "{}: LoRA/LoKr adapters are not supported on this memory route",
            record.route_id
        )));
    }
    match rules.allow_ip_adapter {
        RouteOverlayDirRule::Forbidden => {
            if spec.ip_adapter.is_some() {
                return Err(Error::Unsupported(format!(
                    "{}: IP-adapter overlay is not supported on this memory route",
                    record.route_id
                )));
            }
        }
        RouteOverlayDirRule::DirOnly => {
            if matches!(spec.ip_adapter, Some(WeightsSource::File(_))) {
                return Err(Error::Unsupported(format!(
                    "{}: ip_adapter expects a directory, not a single file",
                    record.route_id
                )));
            }
        }
        RouteOverlayDirRule::DirOnlyWhenCleanBase => {
            if record.structure.weight_plan.requires_control_overlay {
                if spec.ip_adapter.is_some() {
                    return Err(Error::Unsupported(format!(
                        "{}: control route does not accept an IP-adapter overlay",
                        record.route_id
                    )));
                }
            } else if matches!(spec.ip_adapter, Some(WeightsSource::File(_))) {
                return Err(Error::Unsupported(format!(
                    "{}: ip_adapter expects a directory, not a single file",
                    record.route_id
                )));
            }
        }
        RouteOverlayDirRule::AllowAny => {}
    }
    match rules.allow_control {
        RouteControlOverlayRule::FromWeightPlan => {
            if record.structure.weight_plan.requires_control_overlay {
                if is_production && spec.control.is_none() {
                    return Err(Error::Unsupported(format!(
                        "{}: route requires a control checkpoint",
                        record.route_id
                    )));
                }
            } else if spec.control.is_some() {
                return Err(Error::Unsupported(format!(
                    "{}: route does not accept a control checkpoint",
                    record.route_id
                )));
            }
        }
        RouteControlOverlayRule::AllowOptional => {}
        RouteControlOverlayRule::Forbidden => {
            if spec.control.is_some() {
                return Err(Error::Unsupported(format!(
                    "{}: control overlay is not supported on this memory route",
                    record.route_id
                )));
            }
        }
    }
    let pid_allowed =
        rules.allow_pid_when_clean_base && !record.structure.weight_plan.requires_control_overlay;
    if !pid_allowed && spec.pid.is_some() {
        return Err(Error::Unsupported(format!(
            "{}: PiD overlay is not supported on this memory route",
            record.route_id
        )));
    }
    if (!rules.allow_extra_controls && !spec.extra_controls.is_empty())
        || (!rules.allow_identity && spec.identity.is_some())
        || (!rules.allow_external_text_encoder && spec.text_encoder.is_some())
        || (!rules.allow_named_components && !spec.components.is_empty())
    {
        return Err(Error::Unsupported(format!(
            "{}: unsupported overlay or named-component slot in LoadSpec",
            record.route_id
        )));
    }
    Ok(())
}

fn calibration_tier_label(
    record: &RouteRecord,
    spec: &LoadSpec,
    resolved_tier: Option<MemoryContractSurfaceTier>,
) -> Option<&'static str> {
    if let Some(tier) = resolved_tier {
        let quant = match tier {
            MemoryContractSurfaceTier::Bf16 => None,
            MemoryContractSurfaceTier::Q4 => Some(Quant::Q4),
            MemoryContractSurfaceTier::Q8 => Some(Quant::Q8),
            MemoryContractSurfaceTier::Nvfp4 => Some(Quant::Nvfp4),
            MemoryContractSurfaceTier::Fp8Rowwise => Some(Quant::Fp8Rowwise),
        };
        if let Some(q) = quant {
            if !record.structure.weight_plan.supported_quants.contains(&q) {
                return None;
            }
        }
        return Some(match tier {
            MemoryContractSurfaceTier::Bf16 => "bf16",
            MemoryContractSurfaceTier::Q4 => "q4",
            MemoryContractSurfaceTier::Q8 => "q8",
            MemoryContractSurfaceTier::Nvfp4 => "nvfp4",
            MemoryContractSurfaceTier::Fp8Rowwise => "fp8r",
        });
    }
    if spec.precision != Precision::Bf16 {
        return None;
    }
    match spec.quantize {
        None => Some("bf16"),
        Some(q) if record.structure.weight_plan.supported_quants.contains(&q) => match q {
            Quant::Q4 => Some("q4"),
            Quant::Q8 => Some("q8"),
            Quant::Nvfp4 => Some("nvfp4"),
            Quant::Fp8Rowwise => Some("fp8r"),
        },
        Some(_) => None,
    }
}

fn resolve_calibration_source(
    source: RouteCalibrationSource,
    record: &RouteRecord,
    spec: &LoadSpec,
    resolved_tier: Option<MemoryContractSurfaceTier>,
) -> Option<MemoryCalibrationIdentity> {
    let fingerprint = match source {
        RouteCalibrationSource::None => return None,
        RouteCalibrationSource::Fixed(fp) => fp.to_owned(),
        RouteCalibrationSource::Template {
            template,
            route_label,
            pins,
        } => {
            let needs_tier = template.contains("{tier}");
            let tier = if needs_tier {
                calibration_tier_label(record, spec, resolved_tier)?
            } else {
                ""
            };
            if let Some((_, pinned)) = pins.iter().find(|(t, _)| *t == tier) {
                (*pinned).to_owned()
            } else {
                let policy = match spec.offload_policy {
                    OffloadPolicy::Resident => "resident",
                    OffloadPolicy::Sequential => "sequential",
                };
                template
                    .replace("{route}", route_label)
                    .replace("{tier}", tier)
                    .replace("{policy}", policy)
            }
        }
    };
    Some(MemoryCalibrationIdentity::new(fingerprint, spec.load_shape))
}

impl RouteRecord {
    /// Validate `spec` against the declarative `load_rules` (and production `load_validation` hook
    /// when `mode` is `Production`) on `structure.memory_contract`.
    pub fn validate_memory_load(
        &self,
        spec: &LoadSpec,
        mode: RouteMemoryDerivationMode,
    ) -> Result<()> {
        let mem = self.structure.memory_contract.as_ref().ok_or_else(|| {
            Error::Unsupported(format!(
                "route '{}' does not declare structure.memory_contract",
                self.route_id
            ))
        })?;
        validate_load_rules(self, &mem.load_rules, spec, mode)?;
        if matches!(mode, RouteMemoryDerivationMode::Production) {
            if let Some(validate) = self.bindings.memory.load_validation {
                validate(self.route_id, spec)?;
            }
        }
        Ok(())
    }

    /// Derive the full [`MemoryProviderContract`] purely from this [`RouteRecord`]'s structural
    /// declarations and `spec` (`SW-7013`, `E1`, `MEM-1`, `MEM-2`).
    pub fn derive_memory_contract(
        &self,
        spec: &LoadSpec,
        mode: RouteMemoryDerivationMode,
    ) -> Result<MemoryProviderContract> {
        self.validate_memory_load(spec, mode)?;
        let runtime = match mode {
            RouteMemoryDerivationMode::WeightsFree { .. } => RouteMemoryRuntimeFacts::default(),
            RouteMemoryDerivationMode::Production => {
                if let Some(resolve_runtime) = self.bindings.memory.runtime_facts {
                    resolve_runtime(self.route_id, spec)?
                } else {
                    RouteMemoryRuntimeFacts::default()
                }
            }
        };
        self.derive_memory_contract_with_overrides(spec, mode, runtime)
    }

    /// Derive the contract using caller-provided runtime facts/overrides cleanly on top of this
    /// route's structural declarations (for shared-backbone routes or production inventory callers).
    pub fn derive_memory_contract_with_overrides(
        &self,
        spec: &LoadSpec,
        mode: RouteMemoryDerivationMode,
        runtime: RouteMemoryRuntimeFacts,
    ) -> Result<MemoryProviderContract> {
        let mem = self.structure.memory_contract.as_ref().ok_or_else(|| {
            Error::Unsupported(format!(
                "route '{}' does not declare structure.memory_contract",
                self.route_id
            ))
        })?;

        let (staged_support, staged_reason) = if mem.resident_only {
            (MemoryStrategySupport::Missing, None)
        } else {
            match mem.staged_residency {
                RouteStagedResidencyMode::Unsupported => (MemoryStrategySupport::Missing, None),
                RouteStagedResidencyMode::StructurallyNotApplicable(reason) => (
                    MemoryStrategySupport::StructurallyNotApplicable {
                        reason: reason.to_owned(),
                    },
                    Some(reason),
                ),
                RouteStagedResidencyMode::Unconditional => {
                    (MemoryStrategySupport::Implemented, None)
                }
                RouteStagedResidencyMode::FromResidencySurface => {
                    let active = self
                        .structure
                        .residency
                        .unconditionally_engages_staged_residency
                        || (self.structure.residency.supports_sequential_offload
                            && spec.offload_policy == OffloadPolicy::Sequential);
                    (
                        if active {
                            MemoryStrategySupport::Implemented
                        } else {
                            MemoryStrategySupport::Missing
                        },
                        None,
                    )
                }
            }
        };
        let staged_implemented = matches!(staged_support, MemoryStrategySupport::Implemented);
        let _ = staged_reason;

        let overlay_present = has_any_overlay(self, spec);
        let codec_law_supported = self
            .structure
            .latent_codec
            .tiling_law
            .is_some_and(|law| law.spatial.supported || law.temporal.supported);
        let (decode_support, decode_params, decode_authoritative) = if mem.resident_only {
            (
                MemoryStrategySupport::Missing,
                MemoryParameterRanges::default(),
                false,
            )
        } else {
            match mem.codec {
                RouteCodecMemorySpec::Missing => (
                    MemoryStrategySupport::Missing,
                    MemoryParameterRanges::default(),
                    false,
                ),
                RouteCodecMemorySpec::StructurallyNotApplicable(reason) => (
                    MemoryStrategySupport::StructurallyNotApplicable {
                        reason: reason.to_owned(),
                    },
                    MemoryParameterRanges::default(),
                    false,
                ),
                RouteCodecMemorySpec::TilingSupported {
                    tile_edges,
                    overlaps,
                    clean_base_only,
                    requires_staged_residency,
                    decode_geometry_policy_authoritative,
                } => {
                    let enabled = codec_law_supported
                        && (!clean_base_only || !overlay_present)
                        && (!requires_staged_residency || staged_implemented);
                    if enabled {
                        let mut combined_edges = tile_edges.to_vec();
                        let mut combined_overlaps = overlaps.to_vec();
                        if let Some(pid) = mem.pid_decode {
                            for &edge in pid.pid_tile_edges {
                                if !combined_edges.contains(&edge) {
                                    combined_edges.push(edge);
                                }
                            }
                            if !combined_overlaps.contains(&pid.pid_overlap) {
                                combined_overlaps.push(pid.pid_overlap);
                            }
                        }
                        (
                            MemoryStrategySupport::Implemented,
                            MemoryParameterRanges {
                                decode_tile_edges: combined_edges,
                                decode_overlaps: combined_overlaps,
                                ..Default::default()
                            },
                            decode_geometry_policy_authoritative,
                        )
                    } else {
                        (
                            MemoryStrategySupport::Missing,
                            MemoryParameterRanges::default(),
                            false,
                        )
                    }
                }
            }
        };
        let decode_implemented = matches!(decode_support, MemoryStrategySupport::Implemented);

        let pid_decode_routes = if decode_implemented {
            mem.pid_decode.map(|pid| MemoryPidDecodeRoutes {
                native: MemoryDecodeRouteDomain {
                    tile_edges: pid.native_tile_edges.to_vec(),
                    tile_overlap: pid.native_overlap,
                },
                pid: MemoryDecodeRouteDomain {
                    tile_edges: pid.pid_tile_edges.to_vec(),
                    tile_overlap: pid.pid_overlap,
                },
            })
        } else {
            None
        };

        let (attention_support, attention_params) = if mem.resident_only {
            (
                MemoryStrategySupport::Missing,
                MemoryParameterRanges::default(),
            )
        } else {
            match mem.attention {
                RouteAttentionMemorySpec::Missing => (
                    MemoryStrategySupport::Missing,
                    MemoryParameterRanges::default(),
                ),
                RouteAttentionMemorySpec::StructurallyNotApplicable(reason) => (
                    MemoryStrategySupport::StructurallyNotApplicable {
                        reason: reason.to_owned(),
                    },
                    MemoryParameterRanges::default(),
                ),
                RouteAttentionMemorySpec::Chunked {
                    chunk_sizes,
                    clean_base_only,
                    requires_staged_residency,
                } => {
                    let enabled = (!clean_base_only || !overlay_present)
                        && (!requires_staged_residency || staged_implemented);
                    if enabled {
                        (
                            MemoryStrategySupport::Implemented,
                            MemoryParameterRanges {
                                attention_chunk_sizes: chunk_sizes.to_vec(),
                                ..Default::default()
                            },
                        )
                    } else {
                        (
                            MemoryStrategySupport::Missing,
                            MemoryParameterRanges::default(),
                        )
                    }
                }
            }
        };
        let attention_implemented = matches!(attention_support, MemoryStrategySupport::Implemented);

        let (block_support, block_params, streamable) = if mem.resident_only {
            (
                MemoryStrategySupport::Missing,
                MemoryParameterRanges::default(),
                false,
            )
        } else {
            match mem.block_stack {
                RouteBlockStackMemorySpec::Unsupported => (
                    MemoryStrategySupport::Missing,
                    MemoryParameterRanges::default(),
                    false,
                ),
                RouteBlockStackMemorySpec::StructurallyNotApplicable(reason) => (
                    MemoryStrategySupport::StructurallyNotApplicable {
                        reason: reason.to_owned(),
                    },
                    MemoryParameterRanges::default(),
                    false,
                ),
                RouteBlockStackMemorySpec::Streamable {
                    window_sizes,
                    components,
                    requires_deferred_materialization,
                    requires_sequential_offload,
                    require_streamable_weight_plan,
                    overlay_policy,
                    withheld_reason,
                } => {
                    let overlays_ok = match overlay_policy {
                        RouteWindowOverlayPolicy::AllowAny => true,
                        RouteWindowOverlayPolicy::DisallowRuntimeAdapters => {
                            spec.adapters.is_empty()
                        }
                        RouteWindowOverlayPolicy::AllowSingleControlOrIpNoAdapters => {
                            let wp = &self.structure.weight_plan;
                            !wp.requires_control_overlay
                                && !wp.requires_ip_adapter_overlay
                                && !wp.requires_identity_overlay
                                && spec.adapters.is_empty()
                                && spec.extra_controls.is_empty()
                                && spec.pid.is_none()
                                && spec.identity.is_none()
                                && !(spec.control.is_some() && spec.ip_adapter.is_some())
                        }
                        RouteWindowOverlayPolicy::DisallowAllOverlays => !overlay_present,
                    };
                    let weight_plan_ok =
                        !require_streamable_weight_plan || has_streamable_weight_plan(self);
                    let load_shape_ok = !requires_deferred_materialization
                        || spec.load_shape == LoadShape::DeferredMaterialization;
                    let offload_ok = !requires_sequential_offload
                        || (staged_implemented && spec.offload_policy == OffloadPolicy::Sequential);
                    let re_openable_dir = matches!(spec.weights, WeightsSource::Dir(_));
                    let structural_streamable = withheld_reason.is_none()
                        && weight_plan_ok
                        && re_openable_dir
                        && load_shape_ok
                        && offload_ok
                        && overlays_ok;
                    let active =
                        structural_streamable && runtime.streamable_override.unwrap_or(true);
                    if active {
                        (
                            MemoryStrategySupport::Implemented,
                            MemoryParameterRanges {
                                transformer_window_sizes: window_sizes.to_vec(),
                                transformer_window_components: components.to_vec(),
                                ..Default::default()
                            },
                            true,
                        )
                    } else {
                        (
                            MemoryStrategySupport::Missing,
                            MemoryParameterRanges::default(),
                            false,
                        )
                    }
                }
            }
        };

        let strategies = vec![
            MemoryStrategyCapability {
                strategy: MemoryStrategy::Resident,
                support: MemoryStrategySupport::Implemented,
                parameters: MemoryParameterRanges::default(),
            },
            MemoryStrategyCapability {
                strategy: MemoryStrategy::StagedResidency,
                support: staged_support,
                parameters: MemoryParameterRanges::default(),
            },
            MemoryStrategyCapability {
                strategy: MemoryStrategy::BoundedDecode,
                support: decode_support,
                parameters: decode_params,
            },
            MemoryStrategyCapability {
                strategy: MemoryStrategy::BoundedAttention,
                support: attention_support,
                parameters: attention_params,
            },
            MemoryStrategyCapability {
                strategy: MemoryStrategy::BoundedTransformerResidency,
                support: block_support,
                parameters: block_params,
            },
        ];

        let active_strategy = |strategy: MemoryStrategy| -> bool {
            match strategy {
                MemoryStrategy::Resident => true,
                MemoryStrategy::StagedResidency => staged_implemented,
                MemoryStrategy::BoundedDecode => decode_implemented,
                MemoryStrategy::BoundedAttention => attention_implemented,
                MemoryStrategy::BoundedTransformerResidency => streamable,
            }
        };

        let additional_prerequisites = mem
            .additional_prerequisites
            .iter()
            .filter(|edge| match edge.emission {
                RoutePrerequisiteEmission::Always => true,
                RoutePrerequisiteEmission::WhenStrategyImplemented => {
                    active_strategy(edge.strategy)
                }
            })
            .map(|edge| {
                (
                    edge.strategy,
                    MemoryStrategyPrerequisite::Rung {
                        rung: edge.prerequisite,
                        scope: edge.scope,
                    },
                )
            })
            .collect();

        let phases = mem.resolved_lifecycle_phases(self);
        let synchronized_phase_release = match mem.synchronized_phase_release {
            RouteSynchronizedPhaseRelease::Never => false,
            RouteSynchronizedPhaseRelease::Always => true,
            RouteSynchronizedPhaseRelease::WhenSequentialOffload => {
                spec.offload_policy == OffloadPolicy::Sequential
            }
            RouteSynchronizedPhaseRelease::WhenStagedImplemented => staged_implemented,
        };
        let lifecycle = MemoryLifecycleCapabilities {
            phases: phases.clone(),
            synchronized_phase_release,
            decode_tiling: decode_implemented,
            attention_chunking: attention_implemented,
            transformer_window_materialization: streamable,
        };

        let mut resident_components = if runtime.replace_resident_components {
            Vec::new()
        } else {
            mem.formula
                .static_resident_components
                .iter()
                .copied()
                .map(RouteStaticResidentComponent::to_resident_component)
                .collect()
        };
        resident_components.extend(runtime.resident_components);

        let mut variables = mem.formula.base_variables.to_vec();
        let push_var = |vars: &mut Vec<MemoryFormulaVariable>, v: MemoryFormulaVariable| {
            if !vars.contains(&v) {
                vars.push(v);
            }
        };
        if mem.formula.include_attention_chunk_when_implemented && attention_implemented {
            push_var(&mut variables, MemoryFormulaVariable::AttentionChunkSize);
        }
        if mem.formula.include_transformer_window_when_implemented && streamable {
            push_var(&mut variables, MemoryFormulaVariable::TransformerWindowSize);
        }
        let has_auxiliary_overlay = runtime.asset_facts.overlay_bytes > 0
            || resident_components.iter().any(|c| c.kind.is_auxiliary());
        let include_overlay = runtime.include_overlay_variable.unwrap_or(
            mem.formula.include_overlay_when_resident_overlay_present && has_auxiliary_overlay,
        );
        if include_overlay {
            push_var(&mut variables, MemoryFormulaVariable::OverlayBytes);
        }

        let formula = match mem.formula.mode {
            RouteFormulaEnvelopeMode::AssetBytesPlusHeadroom => {
                MemoryFormulaKind::AssetBytesPlusHeadroom
            }
            RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty => {
                if resident_components.is_empty() {
                    MemoryFormulaKind::PhaseEnvelope { phases, variables }
                } else {
                    MemoryFormulaKind::ComponentPhaseEnvelope {
                        phases,
                        variables,
                        resident_components,
                    }
                }
            }
            RouteFormulaEnvelopeMode::AlwaysComponentPhaseEnvelope => {
                MemoryFormulaKind::ComponentPhaseEnvelope {
                    phases,
                    variables,
                    resident_components,
                }
            }
        };

        let resolved_tier = match mode {
            RouteMemoryDerivationMode::WeightsFree { resolved_tier } => resolved_tier,
            RouteMemoryDerivationMode::Production => None,
        };
        let calibration = match (mode, runtime.calibration_override) {
            (RouteMemoryDerivationMode::WeightsFree { .. }, _) => {
                resolve_calibration_source(mem.calibration.weights_free, self, spec, resolved_tier)
            }
            (RouteMemoryDerivationMode::Production, Some(override_cal)) => override_cal,
            (RouteMemoryDerivationMode::Production, None) => {
                resolve_calibration_source(mem.calibration.production_default, self, spec, None)
            }
        };

        let architecture_facts = match (mem.architecture, mode) {
            (RouteMemoryArchitectureSpec::Static(static_facts), _) => static_facts.to_facts(),
            (
                RouteMemoryArchitectureSpec::SnapshotGated,
                RouteMemoryDerivationMode::WeightsFree { .. },
            ) => MemoryArchitectureFacts::default(),
            (RouteMemoryArchitectureSpec::SnapshotGated, RouteMemoryDerivationMode::Production) => {
                if let Some(facts) = runtime.architecture_facts_override {
                    facts
                } else if let Some(read_snapshot) = self.bindings.memory.snapshot_architecture {
                    read_snapshot(self.route_id, spec)
                } else {
                    MemoryArchitectureFacts::default()
                }
            }
        };

        let phase_facts = match (mode, runtime.phase_facts_override) {
            (RouteMemoryDerivationMode::Production, Some(override_facts)) => override_facts,
            _ => mem.phase_facts.map(|spec| spec.to_facts()),
        };

        let mut contract = MemoryProviderContract::compatibility_default(
            self.route_id,
            mem.backend.to_realization(streamable),
        );
        contract.strategies = strategies;
        contract.decode_geometry_policy_authoritative = decode_authoritative;
        contract.pid_decode_routes = pid_decode_routes;
        contract.load_shape = spec.load_shape;
        contract.additional_prerequisites = additional_prerequisites;
        contract.resident_request_memory = mem.resident_request_memory;
        contract.lifecycle = lifecycle;
        contract.formula = formula;
        contract.calibration = calibration;
        contract.asset_facts = runtime.asset_facts;
        contract.architecture_facts = architecture_facts;
        contract.phase_facts = phase_facts;
        Ok(contract)
    }

    /// Derive the weights-free contract for this route against `spec`.
    pub fn weights_free_memory_contract(&self, spec: &LoadSpec) -> Result<MemoryProviderContract> {
        let resolved_tier = MemoryContractSurfaceSelector::from_spec(spec).map(|s| s.tier);
        self.derive_memory_contract(
            spec,
            RouteMemoryDerivationMode::WeightsFree { resolved_tier },
        )
    }

    /// Derive the production memory contract for this route against `spec`.
    pub fn memory_contract_for_route(&self, spec: &LoadSpec) -> Result<MemoryProviderContract> {
        self.derive_memory_contract(spec, RouteMemoryDerivationMode::Production)
    }

    /// Enumerate all finite weights-free selector specs declared on `structure.memory_contract`.
    pub fn memory_contract_surface_specs(&self) -> Option<Vec<MemoryContractSurfaceSpec>> {
        self.structure
            .memory_contract
            .as_ref()
            .map(|spec| spec.surface_universe.surface_specs())
    }

    /// Construct every weights-free [`MemoryContractSurface`] for this route without opening files.
    pub fn derive_memory_contract_surfaces(&self) -> Result<Vec<MemoryContractSurface>> {
        let mem = self.structure.memory_contract.as_ref().ok_or_else(|| {
            Error::Unsupported(format!(
                "route '{}' does not declare structure.memory_contract",
                self.route_id
            ))
        })?;
        let surface_specs = mem.surface_universe.surface_specs();
        if surface_specs.is_empty() {
            return Err(Error::Msg(format!(
                "memory-contract route '{}' publishes no surface selectors",
                self.route_id
            )));
        }
        let mut selectors = std::collections::BTreeSet::new();
        let mut out = Vec::new();
        let composed = self.bindings.memory.composed;
        for surface in surface_specs {
            if !selectors.insert(surface.selector.id()) {
                return Err(Error::Msg(format!(
                    "memory-contract route '{}' repeats surface selector '{}'",
                    self.route_id,
                    surface.selector.id()
                )));
            }
            let contract = self.derive_memory_contract(
                &surface.spec,
                RouteMemoryDerivationMode::WeightsFree {
                    resolved_tier: Some(surface.selector.tier),
                },
            )?;
            if mem.resident_only {
                let optimized = contract.strategies.iter().find(|capability| {
                    capability.strategy != MemoryStrategy::Resident
                        && capability.support != MemoryStrategySupport::Missing
                });
                if let Some(capability) = optimized {
                    return Err(Error::Msg(format!(
                        "resident-only memory-contract route '{}' surface '{}' exposes {:?} as {:?}",
                        self.route_id,
                        surface.selector.id(),
                        capability.strategy,
                        capability.support
                    )));
                }
                let errors = contract.conformance_errors();
                if !errors.is_empty() {
                    return Err(Error::Msg(format!(
                        "resident-only memory-contract route '{}' surface '{}' is malformed: {}",
                        self.route_id,
                        surface.selector.id(),
                        errors.join("; ")
                    )));
                }
                continue;
            }
            out.push(MemoryContractSurface {
                selector: surface.selector,
                spec: surface.spec,
                contract,
                composed,
            });
        }
        Ok(out)
    }
}
