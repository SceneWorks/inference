//! # candle-gen-instantid
//!
//! InstantID (epic 5480, sc-5491) — identity-preserving SDXL, the candle (Windows/CUDA) sibling of
//! [`mlx-gen-instantid`](https://github.com/michaeltrefry/mlx-gen). macOS keeps the MLX crate.
//!
//! **Unlike the MLX crate, this is not pure glue.** In mlx-gen the InstantID provider merely composes
//! mlx-gen-sdxl's IP-Adapter `Resampler` + decoupled cross-attention + `ControlNet` + the
//! `denoise_ip_control` loops. candle has none of that machinery yet (candle-gen-sdxl inference is
//! txt2img-only on the stock candle-transformers UNet), so the InstantID port builds those reusable
//! SDXL building blocks into [`candle-gen-sdxl`](candle_gen_sdxl) — front-loading the SDXL slices of
//! sc-5488 (IP-Adapter) / sc-5489 (ControlNet) — and this crate stays the InstantID-specific glue.
//!
//! What lives here:
//! - [`kps`] — the 5-point facial-landmark control-image renderer (a bit-exact OpenCV-4.13 port of the
//!   vendored `draw_kps`) + `letterbox` (the sc-2009 aspect rule) + the canonical
//!   multi-view `VIEW_ANGLE_KPS` landmark sets.
//! - [`openpose`] — the COCO-18 body-skeleton control-image renderer for pose mode (a bit-exact port of
//!   the worker's `draw_bodypose`), sharing the OpenCV primitives in [`kps`].
//! - [`restore`] — the face-restoration compositing primitives (feathered elliptical mask + alpha
//!   paste-back) for the ADetailer-style identity-recovery pass.
//!
//! The InstantID model itself — [`InstantId::load`] + the `generate*` / [`InstantId::restore_face`]
//! entry points the worker drives — lives in [`model`], composing the candle-gen-sdxl IP-Adapter /
//! ControlNet / sampler / denoise stack and the candle-gen-face embedder.

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_gen::candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_gen::candle_core::Tensor, ()>::Err(()));
};

pub mod kps;
pub mod memory_strategy;
pub mod model;
pub mod openpose;
mod registry;
pub mod restore;
pub mod weight_plan;

/// Phase 5 real-weight GPU validation (sc-5491) — env-driven, `#[ignore]`d integration test.
#[cfg(test)]
mod validate;

pub use kps::{draw_kps, letterbox, view_angle_kps, ANGLE_SET_ORDER, VIEW_ANGLE_KPS};
pub use model::{
    InstantId, InstantIdPaths, InstantIdRequest, SdxlComponents, COMPONENT_TOKENIZER_CLIP_BIGG,
    COMPONENT_TOKENIZER_CLIP_L, COMPONENT_VAE_FP16_FIX, DEFAULT_CONTROLNET_SCALE, DEFAULT_IP_SCALE,
    DEFAULT_OPENPOSE_SCALE, FACE_RESTORE_PROMPT, MODEL_ID, REQUIRED_COMPONENTS,
};
pub use openpose::{
    draw_bodypose, face_box_from_keypoints, normalize_keypoints, square_fit, BodyPoint,
    NUM_BODY_KEYPOINTS, STICKWIDTH,
};
pub use registry::{descriptor, load_instantid, load_instantid_with_memory_context};
pub use restore::{feather_mask, paste_alpha};

/// Add the Candle InstantID generator to an explicit media registry builder (`SW-6982`, `REG-6`).
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry.register_route(registry::route_instantid())
}

/// Build the complete explicit Candle InstantID provider catalog.
pub fn provider_registry() -> candle_gen::gen_core::Result<candle_gen::gen_core::ProviderRegistry> {
    register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new()).build()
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
        assert_eq!(explicit, ["instantid"]);
        assert!(registry.route_conformance_errors().is_empty());
        assert!(registry.descriptor_conformance_errors().is_empty());
    }
}
