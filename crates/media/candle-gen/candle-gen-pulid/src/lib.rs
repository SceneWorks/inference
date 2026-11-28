//! # candle-gen-pulid
//!
//! PuLID-FLUX face-identity provider for [`candle-gen`](candle_gen) — the candle (Windows/CUDA) sibling
//! of `mlx-gen-pulid` (epic 5480, sc-5492). It ports the PuLID-FLUX stack on top of the candle FLUX.1
//! backbone, retiring the torch PuLID adapter off-Mac:
//!
//!   * [`eva_clip`] — the EVA02-CLIP-L-14-336 visual tower producing `id_cond_vit` (768-d) + 5 hidden
//!     states from the background-whitened aligned face crop ([`candle_gen_face`]'s `face_features_image`).
//!   * [`idformer`] — the perceiver-resampler fusing the ArcFace embedding + the EVA features into the
//!     32-token `id_embedding`.
//!   * [`ca`] — the 20 `PerceiverAttentionCA` modules injected into the FLUX DiT image stream via
//!     `candle-gen-flux`'s post-block [`DitImageInjector`](candle_gen_flux::DitImageInjector) seam.
//!   * [`pulid_flux`] — the end-to-end `PulidFlux` provider composing the
//!     above with the candle FLUX.1-dev backbone + the `gen-core` `FaceEmbedder`.
//!
//! Like the other candle identity providers (InstantID, the IP-Adapters), [`PulidFlux`] is a plain
//! struct driven **directly** by the worker (a bespoke reference stream), NOT a gen-core-registered
//! [`Generator`](candle_gen::gen_core::Generator) — the registered `flux1_*` descriptors stay
//! txt2img-only so the worker keeps the rest on the appropriate path.

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_core::Tensor, ()>::Err(()));
};

pub mod ca;
pub mod eva_clip;
pub mod idformer;
// Per-step latent previews (epic 16948, sc-16956). A re-export of `candle_gen_flux::preview`: PuLID
// composes that crate's own FLUX.1-dev backbone, so the latent, the unpack and the VAE are literally
// the registered route's. See the module docs for why there is no id to advertise.
pub mod memory_strategy;
pub mod preview;
pub mod pulid_flux;
mod registry;
pub mod weight_plan;

pub use pulid_flux::{
    compile_pulid_plan, pulid_load_spec, PulidFlux, PulidFluxPaths, PulidFluxRequest,
    DEFAULT_ID_WEIGHT, SIZE_MULTIPLE,
};
pub use registry::{compile_pulid_render_plan, descriptor, load_pulid_flux};

/// Add the Candle PuLID-FLUX generator to an explicit media registry builder (`SW-6982`, `REG-6`).
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry.register_route(registry::route_pulid_flux())
}

/// Register the weights-free memory-contract surface on every build platform.
pub fn register_memory_contract_surfaces(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_memory_strategy(memory_strategy::PULID_MEMORY_REGISTRATION)
        .register_memory_contract_fixture(candle_gen::gen_core::MemoryContractFixtureRegistration {
            surface_specs: memory_strategy::memory_contract_surface_specs,
            provider_id: memory_strategy::PROVIDER_ID,
            contract: memory_strategy::registered_provider_contract,
        })
        .register_memory_behavior(memory_strategy::PULID_MEMORY_BEHAVIOR)
}

/// Build the complete explicit Candle PuLID provider catalog.
pub fn provider_registry() -> candle_gen::gen_core::Result<candle_gen::gen_core::ProviderRegistry> {
    register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new()).build()
}

/// PuLID-FLUX real-weight GPU validation (sc-5492) — env-driven, `#[ignore]`d integration test (the
/// analog of the InstantID / IP-Adapter Phase-5 harnesses).
#[cfg(test)]
mod validate;

#[cfg(test)]
mod explicit_registry_tests {
    #[test]
    fn explicit_catalog_has_stable_surface() {
        let registry = super::provider_registry().unwrap();
        let explicit: Vec<String> = registry
            .generators()
            .map(|registration| (registration.descriptor)().id.to_string())
            .collect();
        assert_eq!(explicit, ["pulid_flux"]);
        assert!(super::descriptor().capabilities.supported_quants.is_empty());
        assert!(registry.route_conformance_errors().is_empty());
        assert!(registry.descriptor_conformance_errors().is_empty());

        let builder =
            super::register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new());
        #[cfg(not(feature = "cuda"))]
        let builder = super::register_memory_contract_surfaces(builder);
        let surface_registry = builder.build().unwrap();
        assert!(surface_registry
            .memory_strategy_registrations()
            .any(|r| r.provider_id == "pulid_flux"));
        assert!(surface_registry
            .memory_behavior_registrations()
            .any(|r| r.provider_id == "pulid_flux"));
        assert!(!surface_registry
            .memory_contract_surfaces()
            .unwrap()
            .is_empty());
    }
}
