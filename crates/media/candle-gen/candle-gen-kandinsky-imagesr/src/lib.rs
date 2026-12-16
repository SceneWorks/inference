//! # candle-gen-kandinsky-imagesr
//!
//! Native Candle (CUDA / Metal / CPU) implementation of **Kandinsky ImageSR 2.0**
//! (`kandinsky_imagesr_2`), a prompt-free one-step flow-matching image super-resolution
//! [`Transform`](candle_gen::gen_core::Transform) backed by:
//! - [`KandinskyImageSRBakedTransformer3DModel`] (50-block baked 3D DiT with zero-text
//!   conditioning tables and FP32 AdaLN / QK-RMSNorm / 3D RoPE / residual / xattn-bias paths),
//! - the single-owner FLUX.1 16-channel [`AutoencoderKl2d`](candle_gen::codecs::kl2d::AutoencoderKl2d)
//!   with `scaling_factor = 0.3611` and `shift_factor = 0.0`,
//! - the backend-neutral tiled execution and planning contract in
//!   [`gen_core_kandinsky_imagesr`].

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_gen::candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_gen::candle_core::Tensor, ()>::Err(()));
};

pub mod memory_strategy;
pub mod transform;
pub mod transformer;
pub mod weight_plan;

/// Registry provider id (`"kandinsky_imagesr_2"`).
pub const MODEL_ID: &str = gen_core_kandinsky_imagesr::MODEL_ID;
/// Family identifier (`"kandinsky_imagesr"`).
pub const FAMILY: &str = gen_core_kandinsky_imagesr::FAMILY;
/// Default upscale factor (`2.0`).
pub const DEFAULT_SCALE: f32 = gen_core_kandinsky_imagesr::DEFAULT_SCALE;
/// Maximum supported upscale factor (`4.0`).
pub const MAX_SCALE: f32 = gen_core_kandinsky_imagesr::MAX_SCALE;
/// Default output tile side (`1024`).
pub const DEFAULT_TILE_SIZE: u32 = gen_core_kandinsky_imagesr::DEFAULT_TILE_SIZE;
/// Default low-quality tile overlap (`0.25`).
pub const DEFAULT_OVERLAP: f32 = gen_core_kandinsky_imagesr::DEFAULT_OVERLAP;
/// Default creativity preset (`4`).
pub const DEFAULT_CREATIVITY: u8 = gen_core_kandinsky_imagesr::DEFAULT_CREATIVITY;
/// Maximum creativity preset (`8`).
pub const MAX_CREATIVITY: u8 = gen_core_kandinsky_imagesr::MAX_CREATIVITY;
/// Maximum admitted output edge in pixels (`8192`).
pub const MAX_OUTPUT_DIMENSION: u32 = gen_core_kandinsky_imagesr::MAX_OUTPUT_DIMENSION;
/// Maximum admitted output pixel count (`33_554_432`).
pub const MAX_OUTPUT_PIXELS: u64 = gen_core_kandinsky_imagesr::MAX_OUTPUT_PIXELS;
/// FLUX VAE scaling factor (`0.3611`).
pub const VAE_SCALING_FACTOR: f32 = gen_core_kandinsky_imagesr::VAE_SCALING_FACTOR;
/// Effective Kandinsky ImageSR VAE shift factor (`0.0`).
pub const VAE_SHIFT_FACTOR: f32 = gen_core_kandinsky_imagesr::VAE_SHIFT_FACTOR;
/// FLUX VAE spatial downsample factor (`8`).
pub const VAE_SPATIAL_DOWNSAMPLE: u32 = gen_core_kandinsky_imagesr::VAE_SPATIAL_DOWNSAMPLE;

pub use gen_core_kandinsky_imagesr::{
    ImageSrPlan, ImageSrResources, ModelIndexConfig, TransformerConfig, VaeConfig,
    UPSTREAM_CODE_REPO, UPSTREAM_CODE_REVISION, UPSTREAM_WEIGHTS_REPO, UPSTREAM_WEIGHTS_REVISION,
};
pub use transform::{compute_dtype, compute_dtype_on, descriptor, load, KandinskyImageSr};
pub use transformer::KandinskyImageSRBakedTransformer3DModel;

/// Composed [`RouteRecord`](candle_gen::gen_core::RouteRecord) for Candle `kandinsky_imagesr_2`.
pub(crate) fn route_composed() -> candle_gen::gen_core::RouteRecord {
    candle_gen::gen_core::RouteRecord {
        route_id: MODEL_ID,
        family: FAMILY,
        backend: "candle",
        modality: candle_gen::gen_core::Modality::Image,
        mac_only: false,
        structure: candle_gen::gen_core::RouteStructure {
            denoiser: candle_gen::gen_core::ModelBinding::non_diffusion(MODEL_ID),
            residency: candle_gen::gen_core::ResidencySurface {
                lifetime_graph: vec![candle_gen::gen_core::ResidencyPhaseNode::new(
                    candle_gen::gen_core::ResidencyPhaseKind::Upsample,
                    ["transformer", "vae"],
                    false,
                )],
                supports_sequential_offload: false,
                ..Default::default()
            },
            weight_plan: candle_gen::gen_core::WeightPlanDeclaration {
                source_kind: candle_gen::gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(weight_plan::kandinsky_imagesr_weight_plan()),
                ..Default::default()
            },
            memory_contract: Some(memory_strategy::memory_contract_spec()),
            ..Default::default()
        },
        limits: candle_gen::gen_core::ProductLimits {
            min_size: 1,
            max_size: MAX_OUTPUT_DIMENSION,
            size_floor: candle_gen::gen_core::SizeFloor::RangeCheckedOnGrid { multiple: 1 },
            supported_steps: candle_gen::gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: candle_gen::gen_core::SeedAndBatchSemantics::default(),
        defaults: candle_gen::gen_core::RouteDefaults::default(),
        bindings: candle_gen::gen_core::RouteBindings::default()
            .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
            .with_memory_load_validation(|_, spec| Ok(transform::refuse_unsupported_spec(spec)?))
            .with_memory_runtime_facts(memory_strategy::runtime_facts)
            .with_composed_memory_registration(memory_strategy::MEMORY_REGISTRATION)
            .with_memory_execution_registration(memory_strategy::memory_execution_registration()),
    }
}

/// Register the Candle Kandinsky ImageSR 2.0 route and transform on `registry`.
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_route(route_composed())
        .register_transform(transform::REGISTRATION)
}

/// Register the shared-ladder memory strategy and execution surfaces on `registry`.
pub fn register_memory_contract_surfaces(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_composed_memory_strategy(memory_strategy::MEMORY_REGISTRATION)
        .register_memory_execution(memory_strategy::memory_execution_registration())
}

/// Build an explicit provider registry containing Kandinsky ImageSR 2.0.
pub fn provider_registry() -> candle_gen::gen_core::Result<candle_gen::gen_core::ProviderRegistry> {
    register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new()).build()
}

#[cfg(test)]
mod route_conformance_tests {
    #[test]
    fn route_record_passes_tier0_conformance_and_catalog_surface_is_stable() {
        let registry = super::provider_registry().unwrap();
        assert_eq!(registry.route_records().len(), 1);
        assert!(
            registry.route_conformance_errors().is_empty(),
            "route conformance errors: {:?}",
            registry.route_conformance_errors()
        );
        assert!(
            registry.descriptor_conformance_errors().is_empty(),
            "descriptor conformance errors: {:?}",
            registry.descriptor_conformance_errors()
        );
        let transforms: Vec<_> = registry.transforms().map(|r| (r.descriptor)().id).collect();
        assert_eq!(transforms, [super::MODEL_ID]);
    }
}
