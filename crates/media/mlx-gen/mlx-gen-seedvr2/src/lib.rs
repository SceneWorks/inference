//! # mlx-gen-seedvr2
//!
//! The **SeedVR2** provider crate for [`mlx-gen`](mlx_gen) — a native-MLX port of the ByteDance
//! one-step diffusion-transformer super-resolution upscaler (epic 4811), reference = the working
//! MLX implementation in the `mflux-sc2257` frozen fork.
//!
//! SeedVR2 is three pieces, none requiring a runtime text encoder:
//!
//! 1. **DiT** — a dual-stream MMDiT with adaptive **spatiotemporal window attention**
//!    (`window=(T,H,W)=(4,3,3)`, shifted on odd layers), 3D axial RoPE, QK-norm, SwiGLU, and AdaLN
//!    modulation from a sinusoidal timestep embedding. 3B (32 layers, dim 2560) primary; 7B optional.
//! 2. **3D causal video VAE** — `CausalConv3d` (causal temporal padding) encoder/decoder with
//!    `temporal_down/up_blocks=2` (4:1 temporal compression), GroupNorm, per-frame spatial attention.
//! 3. **One-step Euler** schedule + a precomputed negative-prompt embedding (`pos_emb.safetensors`).
//!
//! The model is natively video-capable (5-D `(B,C,T,H,W)` tensors): image mode is the `T=1`
//! special case. **Image mode** (sc-4813) and **video mode** (sc-4814 — multi-frame 5-D pass +
//! temporal chunking with overlap cross-fade + a memory-budgeted chunk sizer; see [`video`]) both
//! ship through one [`registry::Seedvr2Generator`] (`Modality::Both`), dispatched on the request's
//! conditioning: a `Reference` image → [`GenerationOutput::Images`](mlx_gen::GenerationOutput); a
//! `VideoClip` frame sequence → [`GenerationOutput::Video`](mlx_gen::GenerationOutput).
//!
//! ## Status
//! Image + video engine complete (sc-4813 + sc-4814), with HD spatial tiling parity
//! (`LatentCodec::decode_tiled` / `mlx_gen::vae_tiling::tiled_decode` and spatial-tile grids
//! composed with temporal chunking), staged VAE/DiT residency, and 1-block [`mlx_gen::block_stack::MlxBlockStack`]
//! DiT streaming (`SW-7450` / `OPT-23`).

pub mod color;
pub mod config;
pub mod convert;
pub mod dit;
pub mod pipeline;
pub mod registry;
pub mod vae;
pub mod video;
pub mod weight_plan;

pub use pipeline::{
    Seedvr2Driver, Seedvr2Forward, Seedvr2Pipeline, Seedvr2ResidencyConfig,
    Seedvr2StageStatsSnapshot, Seedvr2StagedPipeline, TIMESTEP,
};
pub use video::{Seedvr2OutputLifecycle, Seedvr2RenderPlan, Seedvr2Route};

/// Add all MLX SeedVR2 generators to an explicit media registry builder.
pub fn register_providers(
    registry: mlx_gen::gen_core::ProviderRegistryBuilder,
) -> mlx_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_route(registry::route_base())
        .register_route(registry::route_3b())
        .register_route(registry::route_7b())
}

/// Build the complete explicit MLX SeedVR2 provider catalog.
pub fn provider_registry() -> mlx_gen::gen_core::Result<mlx_gen::gen_core::ProviderRegistry> {
    register_providers(mlx_gen::gen_core::ProviderRegistryBuilder::new()).build()
}

#[cfg(test)]
mod explicit_registry_tests {
    #[test]
    fn explicit_catalog_has_stable_surface() {
        let registry = super::provider_registry().unwrap();
        let explicit: Vec<String> = registry
            .generators()
            .map(|registration| (registration.descriptor)().id.to_string())
            .collect();

        assert_eq!(explicit, ["seedvr2", "seedvr2_3b", "seedvr2_7b"]);
    }
}

#[cfg(test)]
pub(crate) mod model_inference_device;

/// SW-7522: SeedVR2 has no runtime text encoder: its text stream is a fixed precomputed
/// embedding shipped with the weights, so there is no request caption or negative prompt for NAG
/// to attend. No route declares a NAG capability, and the shared request floor every request passes refuses an active NAG
/// request with a typed `Unsupported` before any weight access, never ignores it. `phi` 0 or
/// `alpha` 0 is the unchanged ordinary path.
#[cfg(test)]
mod nag_refusal_tests {
    use mlx_gen::gen_core::{self, FeatureParams, GenerationRequest, NagConfig};

    fn with_nag(phi: f32, alpha: f32) -> GenerationRequest {
        GenerationRequest {
            prompt: "".into(),
            width: 512,
            height: 512,
            frames: None,
            features: FeatureParams {
                nag: Some(NagConfig {
                    negative_prompt: "blurry, distorted, watermark".into(),
                    phi,
                    tau: 2.5,
                    alpha,
                }),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[test]
    fn routes_declare_no_nag_and_the_floor_refuses_active_nag() {
        let registry = super::provider_registry().unwrap();
        let mut routes = 0;
        for route in registry.route_records() {
            let id = route.route_id;
            let capabilities = route.compute_descriptor().capabilities;
            assert!(capabilities.nag.is_none(), "{id}");
            for guidance in [None, Some(1.0)] {
                let active = GenerationRequest {
                    guidance,
                    ..with_nag(4.0, 0.25)
                };
                let error = capabilities
                    .resolve_nag(&active)
                    .expect_err("an active NAG request must be refused");
                assert!(
                    matches!(error, gen_core::Error::Unsupported(_)),
                    "{id}/{guidance:?}: typed Unsupported, got {error:?}"
                );
                assert!(error.to_string().contains("NAG"), "{id}: {error}");
            }
            for (phi, alpha) in [(0.0, 0.25), (4.0, 0.0)] {
                let bypass = with_nag(phi, alpha);
                let bypass = capabilities.resolve_nag(&bypass);
                assert!(
                    matches!(bypass, Ok(None)),
                    "{id}: phi {phi} alpha {alpha} is the ordinary path"
                );
            }
            routes += 1;
        }
        assert!(routes > 0);
    }
}
