//! # mlx-gen-kandinsky-imagesr
//!
//! Native Apple MLX provider crate for **Kandinsky ImageSR 2.0** (`kandinsky_imagesr_2`, SW-7278):
//! a prompt-free, one-step rectified-flow tiled super-resolution [`Transform`](mlx_gen::Transform)
//! implementing the frozen upstream `kandinskylab/kandinsky-image-sr` baked transformer
//! (`KandinskyImageSRBakedTransformer3DModel`) paired with the single-owner 16-channel FLUX
//! `AutoencoderKl2d` (`scaling_factor = 0.3611`, `shift_factor = 0.0`).
//!
//! All backend-neutral contracts, strict local config/resource resolution, request planning,
//! upstream host tiling/bicubic/Hanning-blending, and 3D RoPE math live in
//! [`gen_core_kandinsky_imagesr`].

pub mod memory_strategy;
#[cfg(test)]
pub(crate) mod model_inference_device;
pub mod transform;
pub mod transformer;
pub mod weight_plan;

pub use gen_core_kandinsky_imagesr::{
    AXES_DIMS, BAKED_LATENT_SIZE, BAKED_TIMESTEPS, CREATIVITY_TIMESTEPS_X1,
    CREATIVITY_TIMESTEPS_X2, CREATIVITY_TIMESTEPS_X4, DEFAULT_CREATIVITY, DEFAULT_OVERLAP,
    DEFAULT_SCALE, DEFAULT_TILE_BATCH_SIZE, DEFAULT_TILE_SIZE, FAMILY, FF_DIM, HEAD_DIM,
    IN_VISUAL_DIM, LAYER_NORM_EPS, MAX_CREATIVITY, MAX_OUTPUT_DIMENSION, MAX_OUTPUT_PIXELS,
    MAX_SCALE, MODEL_DIM, MODEL_ID, NUM_HEADS, NUM_VISUAL_BLOCKS, OUT_VISUAL_DIM, PATCH_SIZE,
    RMS_NORM_EPS, ROPE_MAX_PERIOD, TIMESTEP_MATCH_TOLERANCE, TIME_DIM, UPSTREAM_CODE_REPO,
    UPSTREAM_CODE_REVISION, UPSTREAM_WEIGHTS_REPO, UPSTREAM_WEIGHTS_REVISION, VAE_SCALING_FACTOR,
    VAE_SHIFT_FACTOR, VAE_SPATIAL_DOWNSAMPLE,
};
pub use transform::{descriptor, load, route, KandinskyImageSR};
pub use transformer::KandinskyImageSRBakedTransformer3DModel;

/// Register the MLX Kandinsky ImageSR 2.0 route and transform on an explicit provider registry
/// builder.
pub fn register_providers(
    registry: mlx_gen::gen_core::ProviderRegistryBuilder,
) -> mlx_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_route(transform::route())
        .register_transform(transform::REGISTRATION)
}

/// Build an explicit standalone MLX provider registry containing Kandinsky ImageSR 2.0.
pub fn provider_registry() -> mlx_gen::gen_core::Result<mlx_gen::gen_core::ProviderRegistry> {
    register_providers(mlx_gen::gen_core::ProviderRegistryBuilder::new()).build()
}

#[cfg(test)]
mod tests {
    #[test]
    fn explicit_catalog_has_stable_surface() {
        let registry = super::provider_registry().unwrap();
        let transforms: Vec<_> = registry
            .transforms()
            .map(|registration| (registration.descriptor)().id)
            .collect();
        assert_eq!(transforms, [super::MODEL_ID]);
        assert!(registry.descriptor_conformance_errors().is_empty());
        assert_eq!(registry.route_conformance_errors(), Vec::<String>::new());
    }
}
