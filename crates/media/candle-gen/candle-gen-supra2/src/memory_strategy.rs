//! Structural resident memory contract: byte facts from the safetensors headers of exactly the
//! tensors the provider materializes (shared with the MLX twin through
//! [`gen_core_checkpoint::supra2::memory_asset_facts`]). No calibration is claimed (the terminal campaign
//! measures).
//!
//! [`gen_core_checkpoint::supra2::memory_asset_facts`]: gen_core_checkpoint::supra2::memory_asset_facts

use candle_gen::gen_core::*;
use gen_core_checkpoint::supra2::{
    memory_architecture_facts, memory_asset_facts, BundleCheck, Supra2Config, Supra2Sources,
};

pub(crate) fn memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: true,
        surface_universe: RouteMemorySurfaceUniverse::Bf16Only,
        backend: RouteMemoryBackendSpec::CandleCuda {
            device_residency: true,
            host_backed_weights: RouteCudaCapabilityMode::Disabled,
            host_to_device_block_materialization: RouteCudaCapabilityMode::Disabled,
            window_conformance: RouteCudaWindowMaterialization::DeviceFormatTransfer,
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
        architecture: RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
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

pub(crate) fn snapshot_architecture_facts(
    _provider_id: &str,
    spec: &LoadSpec,
) -> MemoryArchitectureFacts {
    Supra2Sources::resolve_checked(spec, BundleCheck::SizesOnly)
        .map(|sources| architecture_facts(&sources.bundle.manifest.config))
        .unwrap_or_default()
}

pub(crate) fn runtime_facts(
    _provider_id: &str,
    spec: &LoadSpec,
) -> Result<RouteMemoryRuntimeFacts> {
    let sources = Supra2Sources::resolve_checked(spec, BundleCheck::SizesOnly)?;
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: memory_asset_facts(&sources)?,
        architecture_facts_override: Some(architecture_facts(&sources.bundle.manifest.config)),
        ..Default::default()
    })
}

pub(crate) fn contract_with_facts(
    cfg: &Supra2Config,
    f: MemoryAssetFacts,
) -> MemoryProviderContract {
    crate::model::route()
        .derive_memory_contract_with_overrides(
            &LoadSpec::new(WeightsSource::Dir(std::path::PathBuf::new())),
            RouteMemoryDerivationMode::Production,
            RouteMemoryRuntimeFacts {
                asset_facts: f,
                architecture_facts_override: Some(architecture_facts(cfg)),
                ..Default::default()
            },
        )
        .expect("supra2 resident-only memory contract derivation should not fail")
}

pub(crate) fn contract_for(s: &Supra2Sources) -> Result<MemoryProviderContract> {
    Ok(contract_with_facts(
        &s.bundle.manifest.config,
        memory_asset_facts(s)?,
    ))
}

/// Admission queries read sizes only; the load re-verifies every digest.
pub(crate) fn contract(spec: &LoadSpec) -> Result<MemoryProviderContract> {
    crate::model::route().memory_contract_for_route(spec)
}

/// The DiT + SD VAE architecture axes of a resolved bundle (shared derivation:
/// [`memory_architecture_facts`]). Candle publishes them only from a materialized bundle; the
/// weights-free witness carries `MemoryArchitectureFacts::default()`.
pub(crate) fn architecture_facts(cfg: &Supra2Config) -> MemoryArchitectureFacts {
    memory_architecture_facts(cfg)
}

/// Text-to-image only (shared with MLX: [`supra2::memory_safety`]).
///
/// [`supra2::memory_safety`]: gen_core_checkpoint::supra2::memory_safety
pub(crate) fn safety(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core_checkpoint::supra2::memory_safety(spec, contract, context)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn architecture_facts_follow_the_published_geometry() {
        let a = architecture_facts(&Supra2Config::published());
        assert_eq!(a.attention_heads, Some(9));
        assert_eq!(a.head_dim, Some(64));
        assert_eq!(a.transformer_blocks, Some(14));
        assert_eq!(a.patch_size, Some(2));
        assert_eq!(a.latent_channels, Some(4));
        assert_eq!(a.vae_spatial_scale, Some(8));
        assert_eq!(a.activation_dtype_width, Some(4));
    }

    #[test]
    fn weights_free_witness_is_dense_resident_only_and_fact_free() {
        let route = crate::model::route();
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-supra2".into()));
        let c = route.weights_free_memory_contract(&spec).unwrap();
        assert_eq!(c.asset_facts, MemoryAssetFacts::default());
        assert_eq!(c.architecture_facts, MemoryArchitectureFacts::default());
        assert!(matches!(
            c.backend,
            MemoryBackendRealization::CandleCuda {
                device_residency: true,
                ..
            }
        ));
        let mut q = spec.clone();
        q.quantize = Some(Quant::Q4);
        assert!(route.weights_free_memory_contract(&q).is_err());
        let with_components = spec
            .clone()
            .with_component(
                gen_core_checkpoint::supra2::TEXT_ENCODER_COMPONENT,
                WeightsSource::Dir("/nonexistent-flan-t5".into()),
            )
            .with_component(
                gen_core_checkpoint::supra2::VAE_COMPONENT,
                WeightsSource::Dir("/nonexistent-sd-vae".into()),
            );
        assert!(route.weights_free_memory_contract(&with_components).is_ok());
        let specs = route.memory_contract_surface_specs().unwrap();
        assert!(!specs.is_empty());
        assert!(specs
            .iter()
            .all(|s| s.selector.tier == MemoryContractSurfaceTier::Bf16));
    }
}
