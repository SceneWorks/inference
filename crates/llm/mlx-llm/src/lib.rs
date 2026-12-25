//! `mlx-llm` — on-device text + vision LLM serving engine for Apple MLX.
//!
//! The crate is built bottom-up, mirroring the dependency order of epic 7153:
//!
//! 1. [`primitives`] — the backend-owned tensor leaves the engine needs: a batch-capable
//!    [`KvCache`](primitives::KvCache), a pluggable [`Sampler`](primitives::sampler), the
//!    [`Rope`](primitives::Rope) family, GQA attention helpers, quantization, the `nn` leaves,
//!    and a safetensors [`Weights`](primitives::Weights) loader. These own MLX `Array`s directly
//!    and deliberately depend on nothing from the gen-ai side.
//! 2. [`config`] + [`models`] — model configuration ([`ModelConfig`]) and the
//!    generic Llama decoder ([`CausalLm`]), `&self` forward + `from_weights`.
//! 3. [`decode`] — the streaming, cancellable decode loop ([`generate`]) that
//!    drives any [`Decode`](decode::Decode) model, emitting a [`StreamEvent`]
//!    per token. This internal streaming API is what the backend-neutral `core-llm` contract
//!    (story 7154) is extracted from. [`generate_batch`] packs many requests
//!    into one forward step (story 7167), driven by `core_llm`'s backend-neutral scheduler policy;
//!    [`generate_cached`] reuses a shared prompt prefix's KV across requests
//!    (story 7168), driven by `core_llm`'s backend-neutral prefix-index policy;
//!    [`decode::engine`] is the model-agnostic speculative engine (epic sc-24432, story sc-24434):
//!    one verify / accept / rollback loop over pluggable targets, proposers (prompt lookup
//!    [`generate_prompt_lookup`], the Qwen3.8 MTP head), cache-rollback strategies and samplers,
//!    which the provider runs for every text request and which reports a
//!    [`core_llm::DecodeReport`]; [`generate_draft_speculative`] is draft-model speculative
//!    decoding (story 7172), on the same engine with a draft model as its proposer since
//!    sc-24436. All are driven by `core_llm`'s backend-neutral proposer +
//!    distribution-preserving acceptance sampler.
//! 4. [`provider`] — implements the backend-neutral [`core_llm::TextLlm`] contract over the engine
//!    and exposes it (`mlx-llama`) for explicit runtime composition.
//!
//! [`gguf`] is a side door into step 2: it converts a llama.cpp `*.gguf` (incl. k-quants) into the
//! `{config.json, model.safetensors}` snapshot the loader consumes (story 7165), optionally
//! re-quantizing to MLX Q4/Q8.
//!
//! [`snapshot`] is the shared persisted-snapshot writer both ingest paths funnel through
//! ([`snapshot::write_snapshot`], story 7660): it (optionally) re-quantizes the attention/MLP
//! projections and writes the loadable snapshot directory. [`snapshot::write_hf_snapshot`] is the
//! Hugging Face leaf — load a dense HF safetensors directory and persist it as a snapshot, dense or
//! Q4/Q8 (the backend half of `core_llm::SnapshotPreparer`'s HF case).
//!
//! [`joycaption`] is the **text + vision** path (story 7157): a SigLIP vision tower
//! ([`models::SiglipVisionTower`]) + LLaVA projector + image splice in front of the reused
//! [`CausalLm`] decode, served as a multimodal [`core_llm::TextLlm`] provider (`mlx-joycaption`).
//!
//! MLX's default Metal device is single-threaded; engine instances hold MLX `Array`s and are
//! therefore neither `Send` nor `Sync`. Drive one engine from one thread (or behind a mutex).

#[path = "../../../contracts/gen-core/src/model_input_macros.rs"]
mod model_input_macros;

#[cfg(feature = "model-inference-proof")]
#[path = "../../../contracts/gen-core/src/model_input_proof.rs"]
pub mod model_input_proof;

// Measurement-campaign harness (sc-20671/20676/20677): ticket-named evidence tooling used only by
// the `sc2067x` bins and their tests. It ships behind the non-default `campaign` feature so no
// runtime consumer compiles or links it (sc-27303, sc-27312).
#[cfg(feature = "campaign")]
pub mod campaign;
#[cfg(feature = "campaign")]
pub mod campaign_supervisor;
pub mod config;
pub mod decode;
pub mod error;
pub mod gguf;
/// Backend-neutral native Glimmer training job entry points. Qualification
/// is enforced independently for ordinary callers, including proof builds.
pub mod glimmer_training {
    pub use crate::models::qwen35::training::glimmer::{grpo_update, supervised_job};
}

pub mod image;
pub mod joycaption;
#[cfg(feature = "campaign")]
pub mod kv_capture;
mod kv_policy;
pub mod layer_gate;
mod load_memory;
pub mod load_progress;
pub mod models;
pub mod prepare;
pub mod primitives;
pub mod prism;
pub mod prism_gguf;
mod prism_vision_gguf;
pub mod provider;
pub mod residency;
#[cfg(feature = "campaign")]
pub mod sc20676_evidence;
mod sensenova_snapshot;
pub mod snapshot;
pub mod starvector_1b;
pub mod starvector_8b;
pub mod switches;

// Self-removing temp fixtures for the crate's unit suites (sc-17768). This is the SAME file the
// integration suites pull in as `mod common;` — included by path rather than copied, so the two
// contexts cannot drift. `#[cfg(test)]` keeps it out of the shipped surface and `tempfile` in
// `[dev-dependencies]`.
#[cfg(test)]
#[path = "../tests/common/mod.rs"]
mod test_fixture;

// Seeded synthetic checkpoints and a word tokenizer, so unit suites drive providers end to end.
#[cfg(test)]
mod synthetic;

// Shared test support names this crate as its examples do.
#[cfg(all(test, target_os = "macos"))]
extern crate self as mlx_llm;

// Re-export the contract and shared MLX layer spine crates so consumers can reach them as
// `mlx_llm::core_llm::…` and `mlx_llm::mlx_layers::…`.
pub use core_llm;
pub use mlx_layers;

pub use config::ModelConfig;
pub use core_llm::{
    EncoderLoadOptions, FinalNormPolicy, ResolvedTapPlan, TapCombine, TapLayers, TapMaskMode,
    TapPolicy, TapPolicyError, TapSlot,
};
pub use decode::{
    generate, generate_batch, generate_cached, generate_cached_with, generate_continuous,
    generate_draft_speculative, generate_prompt_lookup, generate_with_cache, BatchExactness,
    BatchRequest, CancelFlag, ContinuousConfig, FinishReason, GenerationConfig, GenerationOutput,
    PrefixCache, PrefixStats, SpeculativeConfig, SpeculativeStats, StreamEvent,
};
pub use error::{Error, Result};
pub use joycaption::{JoyCaptionModel, JoyCaptionProvider};
pub use models::qwen35::training as qwen_training;
pub use models::{
    CausalLm, DecoderLayer, DeepStackFeatures, Qwen25VisionConfig, Qwen25VisionModel,
    Qwen35VisionConfig, Qwen35VisionModel, Qwen35VisionOutput, TapOutput, TapPositions,
};
pub use provider::{LlamaProvider, LoadMemoryEstimate, SequenceInputs};
pub use residency::{EncoderResidency, StreamObservation};

/// Header-only conservative load bound for a caller-provisioned LLM snapshot. Includes source,
/// conversion/derived arrays and loader staging/host allocations under the same policy used by
/// the LLM provider's load admission. It is not an activation/KV-cache peak or a measurement.
/// Media consumers can conservatively reserve this separately for a resident companion VLM.
pub fn load_memory_required_bytes(spec: &core_llm::LoadSpec) -> core_llm::Result<u64> {
    load_memory::required_bytes(spec)
}
pub use snapshot::{
    write_hf_snapshot, write_hf_snapshot_tier, write_hf_snapshot_without_native_mtp,
    write_snapshot, write_snapshot_tier, SnapshotReport, SnapshotTokenizer,
};
pub use starvector_1b::StarVector1bProvider;
pub use starvector_8b::StarVector8bProvider;

/// Add every MLX LLM provider to an explicit registry builder.
pub fn register_text_providers(
    registry: core_llm::TextLlmRegistryBuilder,
) -> core_llm::TextLlmRegistryBuilder {
    registry
        .register(provider::REGISTRATION)
        .register(joycaption::REGISTRATION)
        .register(starvector_1b::REGISTRATION)
        .register(starvector_8b::REGISTRATION)
}

/// Build the complete, explicit MLX LLM provider catalog.
pub fn text_registry() -> core_llm::Result<core_llm::TextLlmRegistry> {
    register_text_providers(core_llm::TextLlmRegistryBuilder::new()).build()
}

/// Add only providers admitted to a shipped runtime catalog.
pub fn register_catalog_text_providers(
    registry: core_llm::TextLlmRegistryBuilder,
) -> core_llm::TextLlmRegistryBuilder {
    registry
        .register(provider::REGISTRATION)
        .register(joycaption::REGISTRATION)
        .register(starvector_1b::REGISTRATION)
        .register(starvector_8b::REGISTRATION)
}

/// Build the explicit MLX LLM catalog whose providers have admission evidence.
pub fn catalog_text_registry() -> core_llm::Result<core_llm::TextLlmRegistry> {
    register_catalog_text_providers(core_llm::TextLlmRegistryBuilder::new()).build()
}

/// Add the MLX snapshot preparer to an explicit registry builder.
pub fn register_snapshot_preparers(
    registry: core_llm::SnapshotPreparerRegistryBuilder,
) -> core_llm::SnapshotPreparerRegistryBuilder {
    registry.register(prepare::REGISTRATION)
}

/// Build the complete, explicit MLX snapshot-preparer catalog.
pub fn snapshot_preparer_registry() -> core_llm::Result<core_llm::SnapshotPreparerRegistry> {
    register_snapshot_preparers(core_llm::SnapshotPreparerRegistryBuilder::new()).build()
}

/// Load a bundled MLX provider by descriptor id.
pub fn load_textllm(
    id: &str,
    spec: &core_llm::LoadSpec,
) -> core_llm::Result<Box<dyn core_llm::TextLlm>> {
    text_registry()?.load_textllm(id, spec)
}

/// Select and load the bundled MLX provider that accepts `spec`.
pub fn load_for_model(spec: &core_llm::LoadSpec) -> core_llm::Result<Box<dyn core_llm::TextLlm>> {
    text_registry()?.load_for_model(spec)
}

/// Select and load a bundled MLX provider with explicit capability requirements.
pub fn load_for_model_with(
    spec: &core_llm::LoadSpec,
    requirements: &core_llm::ModelRequirements,
) -> core_llm::Result<Box<dyn core_llm::TextLlm>> {
    text_registry()?.load_for_model_with(spec, requirements)
}

/// Prepare a snapshot through the bundled MLX preparer.
pub fn prepare_snapshot(spec: &core_llm::PrepareSpec) -> core_llm::Result<core_llm::PrepareReport> {
    snapshot_preparer_registry()?.prepare_snapshot(spec)
}

#[cfg(test)]
mod explicit_registry_tests {
    #[test]
    fn explicit_registry_and_catalog_include_admitted_starvector_8b() {
        let explicit: Vec<String> = super::text_registry()
            .unwrap()
            .registrations()
            .map(|registration| (registration.descriptor)().id)
            .collect();
        assert_eq!(
            explicit,
            [
                "mlx-llama",
                "mlx-joycaption",
                "mlx-starvector-1b",
                "mlx-starvector-8b",
            ]
        );

        let admitted: Vec<String> = super::catalog_text_registry()
            .unwrap()
            .registrations()
            .map(|registration| (registration.descriptor)().id)
            .collect();
        assert_eq!(
            admitted,
            [
                "mlx-llama",
                "mlx-joycaption",
                "mlx-starvector-1b",
                "mlx-starvector-8b",
            ]
        );

        let preparers = super::snapshot_preparer_registry().unwrap();
        assert_eq!(
            preparers
                .registrations()
                .map(|registration| (registration.backend)())
                .collect::<Vec<_>>(),
            ["mlx"]
        );
    }
}

#[cfg(test)]
#[path = "../../test-support/glimmer_app_build.rs"]
mod glimmer_app_build;
#[cfg(test)]
pub(crate) mod model_inference_device;
#[cfg(test)]
#[path = "../../../layers/mlx-layers/src/test_device.rs"]
mod test_device;

mod ios_build_identity;
#[doc(hidden)]
pub use ios_build_identity::IOS_ENGINEERING_FEATURES_SUPPORTED;
