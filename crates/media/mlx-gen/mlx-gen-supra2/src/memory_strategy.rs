//! Structural resident memory contract: byte facts from the safetensors headers of exactly the
//! tensors the provider materializes. No calibration is claimed (the terminal campaign measures).

use gen_core_checkpoint::supra2::{
    memory_architecture_facts, memory_asset_facts, BundleCheck, Supra2Config, PROVIDER_ID,
};
use mlx_gen::gen_core::*;

use crate::model::Supra2Sources;

const SUPRA2_SURFACES: &[MemoryContractSurfaceSelector] = &[MemoryContractSurfaceSelector {
    tier: MemoryContractSurfaceTier::Bf16,
    offload_policy: OffloadPolicy::Resident,
    load_shape: LoadShape::EagerMaterialization,
}];

fn static_architecture_facts() -> RouteStaticArchitectureFacts {
    let arch = memory_architecture_facts(&Supra2Config::published());
    RouteStaticArchitectureFacts {
        attention_heads: arch.attention_heads,
        head_dim: arch.head_dim,
        transformer_blocks: arch.transformer_blocks,
        patch_size: arch.patch_size,
        latent_channels: arch.latent_channels,
        vae_spatial_scale: arch.vae_spatial_scale,
        vae_temporal_scale: arch.vae_temporal_scale,
        activation_dtype_width: arch.activation_dtype_width,
    }
}

pub(crate) fn supra2_memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::Custom(SUPRA2_SURFACES),
        backend: RouteMemoryBackendSpec::MlxMetal {
            bounded_wired_residency: false,
            lazy_or_mmap_materialization: false,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
        staged_residency: RouteStagedResidencyMode::Unsupported,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Never,
        codec: RouteCodecMemorySpec::Missing,
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Missing,
        block_stack: RouteBlockStackMemorySpec::Unsupported,
        additional_prerequisites: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::AssetBytesPlusHeadroom,
            base_variables: &[],
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: false,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::None,
            production_default: RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::Static(static_architecture_facts()),
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: true,
            require_dir_in_production: true,
            required_precision: Some(Precision::Bf16),
            validate_supported_quants_from_weight_plan: true,
            allow_adapters: false,
            allow_control: RouteControlOverlayRule::Forbidden,
            allow_extra_controls: false,
            allow_ip_adapter: RouteOverlayDirRule::Forbidden,
            allow_pid_when_clean_base: false,
            allow_identity: false,
            allow_external_text_encoder: false,
            allow_named_components: true,
        },
        lifecycle_phases_override: Some(&[]),
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

/// Resident bytes (shared with the Candle port): see [`memory_asset_facts`].
pub(crate) fn facts(s: &Supra2Sources) -> Result<MemoryAssetFacts> {
    memory_asset_facts(s)
}

pub(crate) fn runtime_facts(provider_id: &str, spec: &LoadSpec) -> Result<RouteMemoryRuntimeFacts> {
    if provider_id != PROVIDER_ID {
        return Err(Error::Unsupported(format!(
            "unknown Supra2 provider {provider_id}"
        )));
    }
    let sources = Supra2Sources::resolve_checked(spec, BundleCheck::SizesOnly)?;
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: facts(&sources)?,
        architecture_facts_override: Some(memory_architecture_facts(
            &sources.bundle.manifest.config,
        )),
        ..RouteMemoryRuntimeFacts::default()
    })
}

pub(crate) fn contract_with_facts(
    cfg: &Supra2Config,
    f: MemoryAssetFacts,
) -> MemoryProviderContract {
    let spec = LoadSpec::new(WeightsSource::Dir(std::path::PathBuf::new()));
    let runtime = RouteMemoryRuntimeFacts {
        asset_facts: f,
        architecture_facts_override: Some(memory_architecture_facts(cfg)),
        ..RouteMemoryRuntimeFacts::default()
    };
    crate::model::route_supra2()
        .derive_memory_contract_with_overrides(
            &spec,
            RouteMemoryDerivationMode::Production,
            runtime,
        )
        .expect("Supra2 route contract derivation")
}

pub(crate) fn contract_for(s: &Supra2Sources) -> Result<MemoryProviderContract> {
    Ok(contract_with_facts(&s.bundle.manifest.config, facts(s)?))
}

pub(crate) fn contract(spec: &LoadSpec) -> Result<MemoryProviderContract> {
    contract_for(&Supra2Sources::resolve_checked(
        spec,
        BundleCheck::SizesOnly,
    )?)
}

/// Weights-free surface: derived from [`crate::model::route_supra2()`].
#[cfg(test)]
pub(crate) fn fixture(spec: &LoadSpec) -> Result<MemoryProviderContract> {
    crate::model::route_supra2().weights_free_memory_contract(spec)
}

pub(crate) fn safety(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core_checkpoint::supra2::memory_safety(spec, contract, context)
}

#[cfg(test)]
mod cpu_tests {
    use super::*;

    #[test]
    fn weights_free_surface_carries_the_published_geometry() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-supra2".into()));
        let c = fixture(&spec).unwrap();
        assert_eq!(c.asset_facts, MemoryAssetFacts::default());
        let a = c.architecture_facts;
        assert_eq!(a.attention_heads, Some(9));
        assert_eq!(a.head_dim, Some(64));
        assert_eq!(a.transformer_blocks, Some(14));
        assert_eq!(a.patch_size, Some(2));
        assert_eq!(a.latent_channels, Some(4));
        assert_eq!(a.vae_spatial_scale, Some(8));
        assert!(!crate::model::route_supra2()
            .memory_contract_surface_specs()
            .unwrap()
            .is_empty());
    }
}
