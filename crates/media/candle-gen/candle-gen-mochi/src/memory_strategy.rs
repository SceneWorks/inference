//! Mochi 1 Candle request-memory contract (`SW-7441`, `OPT-14`) — the Candle sibling of
//! `mlx_gen_mochi::memory_strategy`.
//!
//! | rung | strategy | this provider |
//! |---|---|---|
//! | 1 | [`MemoryStrategy::StagedResidency`] | **implemented** — 3-phase staged load/drop/sync (`T5-XXL` → `AsymmDiT` → `AsymmVAE`) |
//! | 2 | [`MemoryStrategy::BoundedDecode`] | **implemented** — causal temporal chunking + blended spatial tiling via [`crate::vae::MochiVaeDecoder::decode_with_tiling`] |
//! | 3 | [`MemoryStrategy::BoundedAttention`] | **implemented** — score-element-bounded joint SDPA via [`crate::nn::sdpa_with_budget`] |
//! | 4 | [`MemoryStrategy::BoundedTransformerResidency`] | **implemented** — windowed AsymmDiT block streaming via [`candle_gen::block_stack::CandleBlockStack`] (`LoadShape::DeferredMaterialization`) |

use std::path::Path;

use candle_gen::candle_core::Device;
use candle_gen::gen_core::{
    self, GenerationRequest, LoadSpec, MemoryArchitectureFacts, MemoryAssetFacts,
    MemoryBehaviorFixture, MemoryFixtureMode, MemoryFixtureRoute, MemoryFormulaVariable,
    MemoryMode, MemoryNumericTier, MemoryProfileFixtures, MemoryProfileGates,
    MemoryProviderContract, MemoryRunContext, MemoryRunHandle, MemorySafetyDecision,
    MemoryStrategy, MemoryStrategySupport, ProviderMemoryProfile, ResidentRequestMemory,
    RouteAttentionMemorySpec, RouteBlockStackMemorySpec, RouteCalibrationSource,
    RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule, RouteCudaCapabilityMode,
    RouteCudaWindowMaterialization, RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec,
    RouteMemoryBackendSpec, RouteMemoryContractSpec, RouteMemoryDerivationMode,
    RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemoryRuntimeFacts,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RouteStagedResidencyMode,
    RouteSynchronizedPhaseRelease, RouteWindowOverlayPolicy, RouteWindowSequentialOffload,
    TransformerComponent, WeightsSource,
};

use crate::config::MochiVaeConfig;
use crate::transformer::MochiDitConfig;
use crate::vae::{DECODE_OVERLAP, DECODE_TILE_EDGES};
use crate::MODEL_ID;

const MEMORY_CALIBRATION_FINGERPRINT: &str = "mochi-1-candle-derived-2026-12-06-v1";

/// Published transformer block window sizes for Mochi 1 rung-4 streaming (`SW-7441`).
pub const TRANSFORMER_WINDOW_SIZES: &[u32] = &[1, 2, 4, 8, 16];
/// Published attention score-element budgets for Mochi 1 rung-3 chunked attention (`SW-7441`).
pub const ATTENTION_CHUNK_SIZES: &[u32] = &[67_108_864, 16_777_216];

const MOCHI_DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
const MOCHI_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];
const MOCHI_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::FrameCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::OverlayBytes,
];

const T5_XXL_BYTES: u64 = 9_525_000_000;
const DIT_BF16_BYTES: u64 = 19_800_000_000;
const VAE_F32_BYTES: u64 = 1_650_000_000;

/// Request-scoped execution knobs resolved from `GenerationRequest::memory` + `LoadSpec`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct MochiExecution {
    pub stage_residency: bool,
    pub decode_cap: Option<(u32, u32)>,
    pub attention_chunk_size: Option<u32>,
    pub transformer_window_size: Option<u32>,
}

impl MochiExecution {
    pub fn is_streamed(self) -> bool {
        self.transformer_window_size.is_some()
    }
}

/// Declarative route-derived memory contract specification for Candle Mochi 1 (`SW-7441`).
pub(crate) fn memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardCandle,
        backend: RouteMemoryBackendSpec::CandleCuda {
            device_residency: true,
            host_backed_weights: RouteCudaCapabilityMode::Disabled,
            host_to_device_block_materialization: RouteCudaCapabilityMode::Disabled,
            window_conformance: RouteCudaWindowMaterialization::DeviceFormatTransfer,
        },
        staged_residency: RouteStagedResidencyMode::FromResidencySurface,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: MOCHI_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: ATTENTION_CHUNK_SIZES,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: TRANSFORMER_WINDOW_SIZES,
            components: MOCHI_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::StagedSequential,
            require_streamable_weight_plan: true,
            overlay_policy: RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: &[],
        default_engagement_exclusions: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: MOCHI_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: true,
            include_decode_tile_when_implemented: true,
            include_overlay_when_resident_overlay_present: false,
            formula_phases_override: None,
            static_resident_components: &[],
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Fixed(MEMORY_CALIBRATION_FINGERPRINT),
            production_default: RouteCalibrationSource::Fixed(MEMORY_CALIBRATION_FINGERPRINT),
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: true,
            require_dir_in_production: true,
            required_precision: None,
            validate_supported_quants_from_weight_plan: false,
            allow_adapters: false,
            allow_control: RouteControlOverlayRule::Forbidden,
            allow_extra_controls: false,
            allow_ip_adapter: RouteOverlayDirRule::Forbidden,
            allow_pid_when_clean_base: false,
            allow_identity: false,
            allow_external_text_encoder: false,
            allow_named_components: false,
        },
        pinned_load_shape: None,
        lifecycle_phases_override: None,
    }
}

fn validate_decode(
    provider_id: &str,
    edge: Option<u32>,
    overlap: Option<u32>,
) -> gen_core::Result<()> {
    match (edge, overlap) {
        (Some(edge), Some(overlap)) => {
            if !DECODE_TILE_EDGES.contains(&edge) {
                return Err(gen_core::Error::Unsupported(format!(
                    "{provider_id}: decode_tile_edge {edge} is outside published {DECODE_TILE_EDGES:?}"
                )));
            }
            if overlap != DECODE_OVERLAP {
                return Err(gen_core::Error::Unsupported(format!(
                    "{provider_id}: decode_overlap {overlap} does not match published {DECODE_OVERLAP}"
                )));
            }
            Ok(())
        }
        (None, None) => Ok(()),
        _ => Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: decode_tile_edge and decode_overlap must be provided together"
        ))),
    }
}

/// Resolve and validate request-scoped memory execution controls for Candle Mochi 1.
pub fn execution_for_request(
    req: &GenerationRequest,
    offload_policy: gen_core::OffloadPolicy,
    contract: Option<&MemoryProviderContract>,
) -> gen_core::Result<MochiExecution> {
    let stage_residency = offload_policy == gen_core::OffloadPolicy::Sequential
        || req.memory.as_ref().is_some_and(|m| m.stage_residency);
    let Some(memory) = req.memory.as_ref() else {
        return Ok(MochiExecution {
            stage_residency,
            decode_cap: None,
            attention_chunk_size: None,
            transformer_window_size: None,
        });
    };
    let require_implemented = |strategy: MemoryStrategy, label: &str| -> gen_core::Result<()> {
        if let Some(contract) = contract {
            let cap = contract.capability(strategy);
            if !cap.is_some_and(|c| c.support == MemoryStrategySupport::Implemented) {
                return Err(gen_core::Error::Unsupported(format!(
                    "{MODEL_ID}: {label} is not executable on this loaded contract"
                )));
            }
        }
        Ok(())
    };
    if memory.stage_residency {
        require_implemented(MemoryStrategy::StagedResidency, "stage_residency")?;
    }
    let decode_cap = if memory.tile_vae_decode {
        require_implemented(MemoryStrategy::BoundedDecode, "tile_vae_decode")?;
        validate_decode(MODEL_ID, memory.decode_tile_edge, memory.decode_overlap)?;
        let edge = memory.decode_tile_edge.unwrap_or(DECODE_TILE_EDGES[0]);
        let overlap = memory.decode_overlap.unwrap_or(DECODE_OVERLAP);
        Some((edge, overlap))
    } else if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: decode_tile_edge/decode_overlap require tile_vae_decode=true"
        )));
    } else {
        None
    };
    let attention_chunk_size = if memory.chunk_attention {
        require_implemented(MemoryStrategy::BoundedAttention, "chunk_attention")?;
        let chunk = memory.attention_chunk_size.ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: chunk_attention requires attention_chunk_size"
            ))
        })?;
        if !ATTENTION_CHUNK_SIZES.contains(&chunk) {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: attention_chunk_size {chunk} is outside published {ATTENTION_CHUNK_SIZES:?}"
            )));
        }
        Some(chunk)
    } else if memory.attention_chunk_size.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: attention_chunk_size requires chunk_attention=true"
        )));
    } else {
        None
    };
    let transformer_window_size = if memory.stream_transformer_blocks {
        require_implemented(
            MemoryStrategy::BoundedTransformerResidency,
            "stream_transformer_blocks",
        )?;
        if !stage_residency {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: stream_transformer_blocks requires staged residency"
            )));
        }
        let window = memory.transformer_window_size.ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: stream_transformer_blocks requires transformer_window_size"
            ))
        })?;
        if !TRANSFORMER_WINDOW_SIZES.contains(&window) {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: transformer_window_size {window} is outside published {TRANSFORMER_WINDOW_SIZES:?}"
            )));
        }
        let component = memory
            .transformer_window_component
            .unwrap_or(TransformerComponent::Dit);
        if component != TransformerComponent::Dit {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: transformer_window_component {component:?} is not the published {:?} scope",
                TransformerComponent::Dit
            )));
        }
        Some(window)
    } else if memory.transformer_window_size.is_some()
        || memory.transformer_window_component.is_some()
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: transformer window parameters require stream_transformer_blocks=true"
        )));
    } else {
        None
    };
    Ok(MochiExecution {
        stage_residency,
        decode_cap,
        attention_chunk_size,
        transformer_window_size,
    })
}

fn dir_safetensors_bytes(dir: &Path) -> u64 {
    if !dir.is_dir() {
        return 0;
    }
    gen_core::safetensors_path_bytes(dir)
}

fn build_asset_facts(
    conditioning_bytes: u64,
    transformer_bytes: u64,
    decoder_bytes: u64,
) -> MemoryAssetFacts {
    let base_bytes = conditioning_bytes
        .saturating_add(transformer_bytes)
        .saturating_add(decoder_bytes);
    MemoryAssetFacts {
        base_bytes,
        conditioning_bytes,
        transformer_bytes,
        decoder_bytes,
        overlay_bytes: 0,
    }
}

pub(crate) fn asset_facts_for_root(root: &Path) -> MemoryAssetFacts {
    let (dit_root, shared_root) = match crate::tier::MochiTierPaths::detect(root) {
        Some(tier) => (tier.tier_dir, tier.shared_root),
        None => (root.to_path_buf(), root.to_path_buf()),
    };
    let te_bytes = dir_safetensors_bytes(&shared_root.join("text_encoder"));
    let dit_bytes = dir_safetensors_bytes(&dit_root.join("transformer"));
    let vae_bytes = dir_safetensors_bytes(&shared_root.join("vae"));
    build_asset_facts(
        if te_bytes > 0 { te_bytes } else { T5_XXL_BYTES },
        if dit_bytes > 0 {
            dit_bytes
        } else {
            DIT_BF16_BYTES
        },
        if vae_bytes > 0 {
            vae_bytes
        } else {
            VAE_F32_BYTES
        },
    )
}

fn architecture_facts_from_snapshot(
    _provider_id: &str,
    root: &Path,
    _spec: &LoadSpec,
) -> MemoryArchitectureFacts {
    let shared_root = crate::tier::MochiTierPaths::detect(root)
        .map(|tier| tier.shared_root)
        .unwrap_or_else(|| root.to_path_buf());
    let dit = MochiDitConfig::default();
    let vae = MochiVaeConfig::from_model_dir(&shared_root).unwrap_or_default();
    let spatial: u32 = vae.spatial_expansions.iter().product::<usize>() as u32;
    let temporal: u32 = vae.temporal_expansions.iter().product::<usize>() as u32;
    MemoryArchitectureFacts {
        transformer_blocks: Some(dit.num_layers as u32),
        attention_heads: Some(dit.num_heads as u32),
        head_dim: Some(dit.head_dim as u32),
        patch_size: Some(dit.patch_size as u32),
        latent_channels: Some(dit.in_channels as u32),
        vae_spatial_scale: Some(spatial.max(1)),
        vae_temporal_scale: Some(temporal.max(1)),
        activation_dtype_width: Some(4),
        attention_score_budget_elements: None,
    }
}

pub(crate) fn snapshot_architecture_facts(
    provider_id: &'static str,
    spec: &LoadSpec,
) -> MemoryArchitectureFacts {
    gen_core::resolved_snapshot_root(spec)
        .map(|root| architecture_facts_from_snapshot(provider_id, root, spec))
        .unwrap_or_default()
}

pub(crate) fn runtime_facts(
    _provider_id: &'static str,
    spec: &LoadSpec,
) -> gen_core::Result<RouteMemoryRuntimeFacts> {
    let WeightsSource::Dir(root) = &spec.weights else {
        return Err(gen_core::Error::Msg(format!(
            "{MODEL_ID}: memory facts require a snapshot directory"
        )));
    };
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: asset_facts_for_root(root),
        ..Default::default()
    })
}

pub(crate) fn validate_load(_provider_id: &'static str, spec: &LoadSpec) -> gen_core::Result<()> {
    let _ = crate::load_root(spec)?;
    Ok(())
}

/// Build the weights-free route-derived memory contract for Candle Mochi 1.
pub fn weights_free_memory_strategy_contract(
    spec: &LoadSpec,
) -> gen_core::Result<MemoryProviderContract> {
    crate::route().derive_memory_contract_with_overrides(
        spec,
        RouteMemoryDerivationMode::WeightsFree {
            resolved_tier: None,
        },
        RouteMemoryRuntimeFacts {
            asset_facts: build_asset_facts(T5_XXL_BYTES, DIT_BF16_BYTES, VAE_F32_BYTES),
            ..Default::default()
        },
    )
}

/// Build the production memory contract for a loaded Candle Mochi 1 route.
pub fn contract_for_loaded(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    validate_load(MODEL_ID, spec)?;
    let facts = runtime_facts(MODEL_ID, spec)?;
    crate::route().derive_memory_contract_with_overrides(
        spec,
        RouteMemoryDerivationMode::Production,
        facts,
    )
}

const MEMORY_PROFILE: ProviderMemoryProfile = ProviderMemoryProfile {
    gates: MemoryProfileGates::within(route_gate),
    fixtures: MemoryProfileFixtures::routes(&[MemoryFixtureRoute::new(
        MemoryFixtureMode::Other("text_to_video"),
        0,
    )])
    .implemented_only(),
    architecture: Some(gen_core::MemoryArchitectureSource::Snapshot(
        architecture_facts_from_snapshot,
    )),
    ..ProviderMemoryProfile::STANDARD
};

fn route_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> gen_core::Result<()> {
    let provider_id = contract.provider_id.as_str();
    if !matches!(&context.mode, MemoryMode::Other(m) if m == "text_to_video") {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: Mochi 1 is text-to-video only; got {:?}",
            context.mode
        )));
    }
    if context.use_pid {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: there is no PiD decoder on Mochi 1"
        )));
    }
    if context.has_phases {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: Mochi 1 does not support multi-phase video schedules"
        )));
    }
    if contract.engages(context.selection.strategy, MemoryStrategy::BoundedDecode) {
        validate_decode(
            provider_id,
            context.selection.parameters.decode_tile_edge,
            context.selection.parameters.decode_overlap,
        )?;
    }
    Ok(())
}

/// Provider safety check delegated to the shared [`ProviderMemoryProfile`] pipeline.
pub fn safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core::standard_registered_safety_check(&MEMORY_PROFILE, spec, contract, context)
}

pub(crate) fn registered_valid_fixture(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> gen_core::Result<Vec<MemoryBehaviorFixture>> {
    gen_core::standard_registered_valid_fixture(&MEMORY_PROFILE, spec, contract, strategy)
}

pub(crate) fn prepare_admitted_execution(
    device: Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    let lifetimes = candle_gen::residency::ComponentLifetimes::for_staged_schedule(
        gen_core::StagedWeightSchedule::ThreeStage,
    );
    let transformer_blocks = MochiDitConfig::default().num_layers;
    candle_gen::request_scope::prepare_candle_execution(
        MemorySafetyDecision::Accept,
        MODEL_ID,
        device,
        contract,
        context,
        move |plan| {
            plan.with_component_lifetimes(Some(lifetimes))
                .with_transformer_blocks(transformer_blocks)
        },
    )
}

pub(crate) fn registered_prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    gen_core::standard_prepare_execution(
        &MEMORY_PROFILE,
        MODEL_ID,
        spec,
        contract,
        context,
        |_provider_id, _spec, contract, context, _loaded_tier| {
            prepare_admitted_execution(candle_gen::default_device()?, contract, context)
        },
    )
}

/// Shared memory registration for Candle Mochi 1 (`SW-7441`).
pub const MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: MODEL_ID,
    contract: contract_for_loaded,
    safety_check,
};

/// Shared memory execution registration for Candle Mochi 1 (`SW-7441`).
pub(crate) fn memory_execution() -> gen_core::MemoryExecutionRegistration {
    gen_core::MemoryExecutionRegistration {
        provider_id: MODEL_ID,
        valid_fixtures: registered_valid_fixture,
        prepare_execution: registered_prepare_execution,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{LoadShape, OffloadPolicy};

    fn deferred_sequential_spec() -> LoadSpec {
        let mut spec = LoadSpec::new(WeightsSource::Dir("/mochi-1".into()));
        spec.offload_policy = OffloadPolicy::Sequential;
        spec.load_shape = LoadShape::DeferredMaterialization;
        spec
    }

    #[test]
    fn route_derives_full_s_d_a_t_ladder_on_deferred_sequential_load() {
        let contract = weights_free_memory_strategy_contract(&deferred_sequential_spec()).unwrap();
        for strategy in [
            MemoryStrategy::StagedResidency,
            MemoryStrategy::BoundedDecode,
            MemoryStrategy::BoundedAttention,
            MemoryStrategy::BoundedTransformerResidency,
        ] {
            assert_eq!(
                contract.capability(strategy).unwrap().support,
                MemoryStrategySupport::Implemented,
                "expected {strategy:?} implemented on deferred sequential Mochi load"
            );
        }
        assert_eq!(
            contract
                .capability(MemoryStrategy::BoundedTransformerResidency)
                .unwrap()
                .parameters
                .transformer_window_sizes,
            TRANSFORMER_WINDOW_SIZES
        );
        assert_eq!(
            contract
                .capability(MemoryStrategy::BoundedAttention)
                .unwrap()
                .parameters
                .attention_chunk_sizes,
            ATTENTION_CHUNK_SIZES
        );
        assert_eq!(
            contract
                .capability(MemoryStrategy::BoundedDecode)
                .unwrap()
                .parameters
                .decode_tile_edges,
            DECODE_TILE_EDGES
        );
        assert_eq!(
            contract
                .capability(MemoryStrategy::BoundedDecode)
                .unwrap()
                .parameters
                .decode_overlaps,
            vec![DECODE_OVERLAP]
        );
    }

    #[test]
    fn route_surfaces_and_conformance_pass() {
        let registry = crate::provider_registry().unwrap();
        let surfaces = registry.memory_contract_surfaces().unwrap();
        assert!(!surfaces.is_empty());
        assert!(surfaces.iter().all(|s| s.contract.provider_id == MODEL_ID));
        assert!(registry.route_conformance_errors().is_empty());
        assert!(registry.descriptor_conformance_errors().is_empty());
        // Verify registered safety_check and valid_fixtures across all implemented strategies.
        let spec = deferred_sequential_spec();
        let contract = weights_free_memory_strategy_contract(&spec).unwrap();
        for strategy in [
            MemoryStrategy::StagedResidency,
            MemoryStrategy::BoundedDecode,
            MemoryStrategy::BoundedAttention,
            MemoryStrategy::BoundedTransformerResidency,
        ] {
            let fixtures = registered_valid_fixture(&spec, &contract, strategy).unwrap();
            assert!(!fixtures.is_empty(), "missing fixture for {strategy:?}");
            for fixture in fixtures {
                assert_eq!(
                    safety_check(&spec, &contract, &fixture.context),
                    MemorySafetyDecision::Accept,
                    "safety_check rejected valid fixture for {strategy:?}"
                );
            }
        }
    }

    #[test]
    fn execution_for_request_validates_all_published_domains() {
        let contract = weights_free_memory_strategy_contract(&deferred_sequential_spec()).unwrap();
        let req = GenerationRequest {
            memory: Some(gen_core::GenerationMemory {
                stage_residency: true,
                tile_vae_decode: true,
                decode_tile_edge: Some(DECODE_TILE_EDGES[0]),
                decode_overlap: Some(DECODE_OVERLAP),
                chunk_attention: true,
                attention_chunk_size: Some(ATTENTION_CHUNK_SIZES[0]),
                stream_transformer_blocks: true,
                transformer_window_size: Some(TRANSFORMER_WINDOW_SIZES[0]),
                transformer_window_component: Some(TransformerComponent::Dit),
                ..Default::default()
            }),
            ..Default::default()
        };
        let exec = execution_for_request(&req, OffloadPolicy::Sequential, Some(&contract)).unwrap();
        assert!(exec.stage_residency);
        assert_eq!(
            exec.decode_cap,
            Some((DECODE_TILE_EDGES[0], DECODE_OVERLAP))
        );
        assert_eq!(exec.attention_chunk_size, Some(ATTENTION_CHUNK_SIZES[0]));
        assert_eq!(
            exec.transformer_window_size,
            Some(TRANSFORMER_WINDOW_SIZES[0])
        );

        // Out-of-domain window fails closed.
        let mut bad = req.clone();
        bad.memory.as_mut().unwrap().transformer_window_size = Some(999);
        assert!(execution_for_request(&bad, OffloadPolicy::Sequential, Some(&contract)).is_err());

        // Out-of-domain attention chunk fails closed.
        let mut bad = req.clone();
        bad.memory.as_mut().unwrap().attention_chunk_size = Some(123);
        assert!(execution_for_request(&bad, OffloadPolicy::Sequential, Some(&contract)).is_err());

        // Out-of-domain decode tile edge fails closed.
        let mut bad = req.clone();
        bad.memory.as_mut().unwrap().decode_tile_edge = Some(777);
        assert!(execution_for_request(&bad, OffloadPolicy::Sequential, Some(&contract)).is_err());

        // Boolean-only R3/R4 flags without required parameters fail closed.
        let mut bad = req.clone();
        bad.memory.as_mut().unwrap().attention_chunk_size = None;
        assert!(execution_for_request(&bad, OffloadPolicy::Sequential, Some(&contract)).is_err());

        let mut bad = req.clone();
        bad.memory.as_mut().unwrap().transformer_window_size = None;
        assert!(execution_for_request(&bad, OffloadPolicy::Sequential, Some(&contract)).is_err());

        // Stray R3/R4 parameters when the enabling boolean is false fail closed.
        let mut bad = req.clone();
        bad.memory.as_mut().unwrap().chunk_attention = false;
        assert!(execution_for_request(&bad, OffloadPolicy::Sequential, Some(&contract)).is_err());

        let mut bad = req.clone();
        bad.memory.as_mut().unwrap().stream_transformer_blocks = false;
        assert!(execution_for_request(&bad, OffloadPolicy::Sequential, Some(&contract)).is_err());

        let mut bad = req.clone();
        bad.memory.as_mut().unwrap().stream_transformer_blocks = false;
        bad.memory.as_mut().unwrap().transformer_window_size = None;
        assert!(execution_for_request(&bad, OffloadPolicy::Sequential, Some(&contract)).is_err());

        // Non-DiT transformer_window_component fails closed.
        for bad_component in [
            TransformerComponent::TextEncoder,
            TransformerComponent::Both,
        ] {
            let mut bad = req.clone();
            bad.memory.as_mut().unwrap().transformer_window_component = Some(bad_component);
            assert!(
                execution_for_request(&bad, OffloadPolicy::Sequential, Some(&contract)).is_err()
            );
        }

        // Boolean-only R4 flag on eager load fails contract check.
        let eager_spec = LoadSpec::new(WeightsSource::Dir("/mochi-1".into()));
        let eager_contract = weights_free_memory_strategy_contract(&eager_spec).unwrap();
        let mut bad = req;
        bad.memory.as_mut().unwrap().transformer_window_size = None;
        assert!(
            execution_for_request(&bad, OffloadPolicy::Resident, Some(&eager_contract)).is_err()
        );
    }

    #[test]
    fn weights_free_contract_publishes_default_architecture_facts_and_rejects_phases() {
        let spec = deferred_sequential_spec();
        let contract = weights_free_memory_strategy_contract(&spec).unwrap();
        assert_eq!(
            contract.architecture_facts,
            MemoryArchitectureFacts::default()
        );
        let fixtures =
            registered_valid_fixture(&spec, &contract, MemoryStrategy::StagedResidency).unwrap();
        assert!(!fixtures.is_empty());
        let mut phased = fixtures[0].context.clone();
        phased.has_phases = true;
        assert!(matches!(
            safety_check(&spec, &contract, &phased),
            MemorySafetyDecision::Reject { .. }
        ));
    }
}
