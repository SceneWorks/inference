//! # candle-gen-iris
//!
//! The **Iris-3B** provider crate for [`candle-gen`](candle_gen) (epic sc-25678, story sc-25680) —
//! the Candle (Windows/Linux CUDA) sibling of `mlx-gen-iris` (sc-25679) and a native port of the
//! frozen upstream `speridlabs/iris-3b` text-to-image pipeline: Qwen3-VL-4B conditioning over 12
//! intermediate layers, the layerwise text adapter, the hybrid dual-/single-stream pixel-space DiT
//! with its PiT pixel head, and the FlowDPM-Solver++ on the shifted rectified-flow schedule —
//! registered as [`MODEL_ID`] (`iris_3b`). No Python runtime path.
//!
//! ## Tasks and resources (E4)
//!
//! The backend-neutral task identity, resource layout, `config.yaml` reader, conditioning window,
//! solver plan and control surface live in [`gen_core_iris`] (shared with the MLX twin and the
//! SceneWorks worker). The generation task is **backbone + text encoder**: `LoadSpec::weights` is
//! the backbone directory and `LoadSpec::components["text_encoder"]` the Qwen3-VL snapshot.
//! [`IrisDiT`] and [`load_backbone`] never touch the text encoder, so the depth and restoration
//! tasks reuse them with their own (encoder-free) conditioning.
//!
//! ## Frozen upstream and parity
//!
//! The coverage table, revisions, fixtures and tolerances live in the MLX twin's `UPSTREAM.md`
//! (`crates/media/mlx-gen/mlx-gen-iris/UPSTREAM.md`), which carries a Candle column. This crate's
//! parity tests read the **same** committed fixtures the MLX twin reads
//! (`crates/media/mlx-gen/mlx-gen-iris/tests/fixtures/`, produced by `tools/dump_iris_*.py` from the
//! pinned revisions), so both backends are held to one numeric reference.
//!
//! ## Training (sc-25686)
//!
//! [`train`] registers the `iris_3b` [`Trainer`](candle_gen::gen_core::train::Trainer): full
//! training (random or weights init) and LoRA / LoKr adapters over the one backend-neutral contract
//! `gen_core_iris::train` the MLX trainer reads, with its checkpoint layout, resume semantics,
//! artifact schemas and metadata stamps. Adapters are forward-time residuals in training **and** in
//! [`load_backbone_with_adapters`], so a training preview renders exactly what the exported file
//! renders here; artifacts load across backends (`tests/train_cross_backend.rs`).
//!
//! ## Memory strategy (sc-25690)
//!
//! [`memory_strategy`] publishes one request-memory contract per inference task through the shared
//! ladder seams. Generation stages its text encoder per request (rung 1) and bounds its attention
//! scores (rung 3); depth and restoration are one resident backbone forward, and restoration's
//! 50 %-overlap tiling is an unconditional part of that forward rather than a selectable rung.
//!
//! ## Quantized tiers (sc-26266)
//!
//! `iris_3b` loads at bf16 (the release's autocast policy) and at the `q8` / `q4` tiers, quantized
//! **at load** from the same dense release — there is no converted artifact. A tier is a
//! whole-pipeline contract with the MLX twin's packing rule: every backbone projection at least one
//! 64-wide group wide ([`load_backbone_quantized`], [`nn::ProjectionLayout`]; the 6826-wide SwiGLU
//! down projections zero-padded to 6848, adapted or not) and every attention/MLP
//! projection of the Qwen3-VL tower ([`IrisTextEncoder::load_quantized`]) are held as GGML
//! `Q8_0` / `Q4_0` (`Q4_K` on the tower where its 256-wide super-block divides) and dequantized per
//! forward, so no activation is ever quantized. Embeddings, norms, the text position table and the
//! sub-group-wide pixel heads stay dense. The depth and restoration tasks and every trainer ship the
//! dense tier only.
//!
//! ## Deliberate differences from the MLX twin
//!
//! * `backend = "candle"`, `mac_only = false`.
//! * Noise is drawn from the shared launch-portable CPU `StdRng` (`candle_gen::seed`), not MLX's
//!   RNG, so a seed reproduces within a backend but not across the two (upstream's `torch.randn`
//!   matches neither; parity is measured with injected noise on both).
//!
//! [`gen_core_iris`]: gen_core_iris

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_gen::candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_gen::candle_core::Tensor, ()>::Err(()));
};

pub mod adapters;
pub mod depth;
pub mod dit;
pub mod memory_strategy;
pub mod model;
pub mod nn;
pub mod pipeline;
pub mod restoration;
pub mod solver;
pub mod tape;
pub mod text_encoder;
pub mod train;
pub mod weight_plan;

pub use dit::{IrisDiT, TextBatch};
pub use gen_core_iris::{
    IrisTask, TEXT_ENCODER_COMPONENT, TEXT_ENCODER_REPO, TEXT_ENCODER_REVISION,
    UPSTREAM_CODE_REVISION, UPSTREAM_WEIGHTS_REPO, UPSTREAM_WEIGHTS_REVISION,
};
pub use model::{
    compute_dtype, descriptor, load, load_backbone, load_backbone_quantized,
    load_backbone_with_adapters, Iris3b, MODEL_ID,
};
pub use nn::{BackboneQuant, ProjectionLayout, QUANT_GROUP_SIZE};
pub use pipeline::{
    denoise, encode, noise, noise_batch, preview_image, to_image, to_images, Conditioning,
};
pub use restoration::IrisRestorer;
pub use text_encoder::{
    text_encoder_quant_spec, IrisTextEncoder, TextConditioning, TEXT_ENCODER_QUANT_BLOCK,
};

fn route_depth_composed() -> candle_gen::gen_core::RouteRecord {
    candle_gen::gen_core::RouteRecord {
        route_id: memory_strategy::DEPTH_MEMORY_REGISTRATION.provider_id,
        family: gen_core_iris::FAMILY,
        backend: "candle",
        modality: candle_gen::gen_core::Modality::Image,
        mac_only: false,
        structure: candle_gen::gen_core::RouteStructure {
            denoiser: candle_gen::gen_core::ModelBinding::non_diffusion("iris_depth_estimator"),
            weight_plan: candle_gen::gen_core::WeightPlanDeclaration {
                source_kind: candle_gen::gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[
                    candle_gen::gen_core::Quant::Q8,
                    candle_gen::gen_core::Quant::Q4,
                ],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::iris_backbone_only_weight_plan(
                    "iris_3b_depth_candle",
                )),
                ..Default::default()
            },
            memory_contract: Some(memory_strategy::downstream_memory_contract_spec(
                gen_core_iris::IrisTask::Depth,
            )),
            ..Default::default()
        },
        limits: candle_gen::gen_core::ProductLimits {
            min_size: model::MIN_SIZE,
            max_size: model::MAX_SIZE,
            size_floor: candle_gen::gen_core::SizeFloor::RangeCheckedOnGrid {
                multiple: model::SIZE_MULTIPLE,
            },
            supported_steps: candle_gen::gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: candle_gen::gen_core::SeedAndBatchSemantics::default(),
        defaults: candle_gen::gen_core::RouteDefaults::default(),
        bindings: candle_gen::gen_core::RouteBindings::default()
            .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
            .with_memory_load_validation(|_, spec| Ok(depth::refuse_unsupported_spec(spec)?))
            .with_memory_runtime_facts(memory_strategy::depth_runtime_facts)
            .with_composed_memory_registration(memory_strategy::DEPTH_MEMORY_REGISTRATION)
            .with_memory_behavior_registration(memory_strategy::DEPTH_MEMORY_BEHAVIOR_REGISTRATION)
            .with_memory_execution_registration(
                memory_strategy::depth_memory_execution_registration(),
            ),
    }
}

pub(crate) fn route_restore_composed() -> candle_gen::gen_core::RouteRecord {
    candle_gen::gen_core::RouteRecord {
        route_id: memory_strategy::RESTORE_MEMORY_REGISTRATION.provider_id,
        family: gen_core_iris::FAMILY,
        backend: "candle",
        modality: candle_gen::gen_core::Modality::Image,
        mac_only: false,
        structure: candle_gen::gen_core::RouteStructure {
            denoiser: candle_gen::gen_core::ModelBinding::non_diffusion("iris_restoration"),
            weight_plan: candle_gen::gen_core::WeightPlanDeclaration {
                source_kind: candle_gen::gen_core::WeightSourceKind::SnapshotDirectory,
                supported_quants: &[
                    candle_gen::gen_core::Quant::Q8,
                    candle_gen::gen_core::Quant::Q4,
                ],
                component_precision_floors: &[],
                required_components: &[],
                requires_control_overlay: false,
                requires_ip_adapter_overlay: false,
                requires_identity_overlay: false,
                plan: Some(crate::weight_plan::iris_backbone_only_weight_plan(
                    "iris_3b_restore_candle",
                )),
                ..Default::default()
            },
            memory_contract: Some(memory_strategy::downstream_memory_contract_spec(
                gen_core_iris::IrisTask::Restoration,
            )),
            ..Default::default()
        },
        limits: candle_gen::gen_core::ProductLimits {
            min_size: model::MIN_SIZE,
            max_size: model::MAX_SIZE,
            size_floor: candle_gen::gen_core::SizeFloor::RangeCheckedOnGrid {
                multiple: model::SIZE_MULTIPLE,
            },
            supported_steps: candle_gen::gen_core::StepSupport::Unconstrained,
            max_audio_duration_secs: None,
        },
        seed_and_batch: candle_gen::gen_core::SeedAndBatchSemantics::default(),
        defaults: candle_gen::gen_core::RouteDefaults::default(),
        bindings: candle_gen::gen_core::RouteBindings::default()
            .with_snapshot_architecture(memory_strategy::snapshot_architecture_facts)
            .with_memory_load_validation(|_, spec| Ok(restoration::refuse_unsupported_spec(spec)?))
            .with_memory_runtime_facts(memory_strategy::restore_runtime_facts)
            .with_composed_memory_registration(memory_strategy::RESTORE_MEMORY_REGISTRATION)
            .with_memory_behavior_registration(
                memory_strategy::RESTORE_MEMORY_BEHAVIOR_REGISTRATION,
            )
            .with_memory_execution_registration(
                memory_strategy::restore_memory_execution_registration(),
            ),
    }
}

/// Add the Candle Iris-3B generator, its generation (sc-25686) and depth (sc-25687) trainers and the
/// restoration transform to an explicit media registry builder via one-call
/// [`ProviderRegistryBuilder::register_route`](candle_gen::gen_core::ProviderRegistryBuilder::register_route)
/// (`SW-6979`, `REG-1`).
pub fn register_providers(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_route(model::route_generation())
        .register_route(route_depth_composed())
        .register_route(route_restore_composed())
        .register_trainer(train::REGISTRATION)
        .register_trainer(train::depth::REGISTRATION)
        .register_trainer(train::restore::REGISTRATION)
        .register_transform(restoration::REGISTRATION)
}

/// The shared-ladder registrations of the three inference tasks (sc-25690): strategy, weights-free
/// contract fixture and behavior for each. Generation pairs with its registered generator; depth
/// (an `IrisDepthEstimator`) and restoration (a `Transform`) are not gen-core generators, so they
/// use the composed-route seam. Split out the way the sibling Candle providers do, so a catalog can
/// append the contract surface to a registry that already carries the generator.
pub fn register_memory_contract_surfaces(
    registry: candle_gen::gen_core::ProviderRegistryBuilder,
) -> candle_gen::gen_core::ProviderRegistryBuilder {
    registry
        .register_memory_strategy(memory_strategy::MEMORY_REGISTRATION)
        .register_memory_behavior(memory_strategy::MEMORY_BEHAVIOR_REGISTRATION)
        .register_memory_execution(memory_strategy::memory_execution_registration())
        .register_composed_memory_strategy(memory_strategy::DEPTH_MEMORY_REGISTRATION)
        .register_memory_behavior(memory_strategy::DEPTH_MEMORY_BEHAVIOR_REGISTRATION)
        .register_memory_execution(memory_strategy::depth_memory_execution_registration())
        .register_composed_memory_strategy(memory_strategy::RESTORE_MEMORY_REGISTRATION)
        .register_memory_behavior(memory_strategy::RESTORE_MEMORY_BEHAVIOR_REGISTRATION)
        .register_memory_execution(memory_strategy::restore_memory_execution_registration())
}

/// Build the complete explicit Candle Iris provider catalog.
pub fn provider_registry() -> candle_gen::gen_core::Result<candle_gen::gen_core::ProviderRegistry> {
    register_providers(candle_gen::gen_core::ProviderRegistryBuilder::new()).build()
}

#[cfg(test)]
mod sw6979_route_conformance_tests {
    #[test]
    fn sw6979_route_records_pass_tier0_conformance() {
        let registry = super::provider_registry().unwrap();
        assert_eq!(registry.route_records().len(), 3);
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
    }
}

#[cfg(test)]
mod tests {
    /// The shared coverage table (in the MLX twin's crate) records the pinned revisions and carries
    /// the Candle column this crate is accountable to.
    #[test]
    fn upstream_md_records_the_pinned_revisions_and_the_candle_column() {
        let doc = include_str!("../../../mlx-gen/mlx-gen-iris/UPSTREAM.md");
        for sha in [
            super::UPSTREAM_CODE_REVISION,
            super::UPSTREAM_WEIGHTS_REVISION,
            super::TEXT_ENCODER_REVISION,
        ] {
            assert!(doc.contains(sha), "UPSTREAM.md must record {sha}");
        }
        assert!(
            doc.contains("candle-gen-iris"),
            "UPSTREAM.md must carry the Candle column"
        );
    }

    #[test]
    fn explicit_catalog_has_stable_surface() {
        let registry = super::provider_registry().unwrap();
        let ids: Vec<_> = registry
            .generators()
            .map(|registration| (registration.descriptor)().id)
            .collect();
        assert_eq!(ids, ["iris_3b"]);
        let transforms: Vec<_> = registry
            .transforms()
            .map(|registration| (registration.descriptor)().id)
            .collect();
        assert_eq!(transforms, ["iris_3b_restore"]);
        let trainers: Vec<_> = registry
            .trainers()
            .map(|registration| (registration.descriptor)().id)
            .collect();
        assert_eq!(trainers, ["iris_3b", "iris_3b_depth", "iris_3b_restore"]);
        assert!(registry.descriptor_conformance_errors().is_empty());
    }
}
