//! `candle-llm` — on-device text LLM serving engine (Candle backend).
//!
//! The crate is built bottom-up, mirroring `mlx-llm`'s structure on Candle tensors (epic 7153):
//!
//! 1. [`primitives`] — the backend-owned tensor leaves the engine needs: a batch-capable
//!    [`KvCache`](primitives::KvCache), a pluggable [`sample`](primitives::sample)r, the
//!    [`Rope`](primitives::Rope) family, GQA attention helpers, group-wise quantization (via
//!    Candle's `QTensor`/`QMatMul`), the `nn` leaves, and a safetensors
//!    [`Weights`](primitives::Weights) loader. These own Candle `Tensor`s directly.
//! 2. [`config`] + [`models`] — model configuration ([`ModelConfig`]) and the generic Llama-family
//!    decoder ([`CausalLm`]), `&self` forward + `from_weights`, with architecture dispatch
//!    (Llama / Mistral / Qwen3).
//! 3. [`decode`] — the streaming, cancellable decode loop ([`generate`]) that drives any
//!    [`Decode`](decode::Decode) model, emitting a [`StreamEvent`] per token.
//! 4. [`provider`] — implements the backend-neutral [`core_llm::TextLlm`] contract over the engine
//!    and exposes it (`candle-llama`) for explicit runtime composition. Passing the
//!    `core-llm-testkit` conformance suite as a second backend is what
//!    de-provisionalizes the contract (story 7237).
//! 5. [`prepare`] — exposes a [`core_llm::SnapshotPreparerRegistration`]: convert an HF snapshot
//!    or a `*.gguf` into a persisted, loadable snapshot, optionally baking in Q4/Q8 (story 7662).
//! 6. [`backend`] — what this build can serve on this host before any load
//!    ([`backend_capabilities`]): the load device, its CUDA compute capability, and whether NVFP4
//!    and CUDA graphs are available, with the load gate's reason when not (sc-24139).
//!
//! Compute runs in `bf16` on the GPU backends (CUDA / Metal) and `f32` on CPU. Candle `Tensor`s are
//! `Send`/`Sync`, so a loaded model is freely shareable across threads.

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_core::Tensor, ()>::Err(()));
};

#[path = "../../../contracts/gen-core/src/model_input_macros.rs"]
mod model_input_macros;

#[cfg(feature = "model-inference-proof")]
#[path = "../../../contracts/gen-core/src/model_input_proof.rs"]
pub mod model_input_proof;

pub mod backend;
pub mod config;
pub mod decode;
pub mod device;
pub mod error;
pub mod gguf;
#[cfg(all(test, feature = "model-inference-proof"))]
mod glimmer_parity;
#[cfg(all(test, feature = "model-inference-proof"))]
mod glimmer_phases;
#[cfg(test)]
mod glimmer_witness;
pub mod image;
pub mod llava;
pub mod modelopt;
pub mod models;
pub mod prepare;
pub mod primitives;
mod prism_checkpoint;
mod prism_gguf;
mod prism_vision_gguf;
pub mod provider;
pub mod residency;
mod sensenova_loop;
pub mod starvector;
pub mod starvector_8b;
mod starvector_common;
pub mod tp;

// Re-export the contract and shared Candle layer spine crates so consumers can reach them as
// `candle_llm::core_llm::…` and `candle_llm::candle_layers::…`.
pub use candle_layers;
pub use core_llm;

/// Whether this build runs decode attention on FlashAttention-2 (the `flash-attn` feature). Such a
/// build keeps every model on the legacy CUDA stream and never captures CUDA graphs.
pub const FLASH_ATTN_COMPILED: bool = cfg!(feature = "flash-attn");

pub use backend::{backend_capabilities, nvfp4_support};
pub use config::{Architecture, ModelConfig, RopeScaling};
pub use core_llm::{
    EncoderLoadOptions, FinalNormPolicy, ResolvedTapPlan, TapCombine, TapLayers, TapMaskMode,
    TapPolicy, TapPolicyError, TapSlot,
};
pub use decode::{
    generate, generate_batch, generate_cached, generate_speculative, generate_with,
    generate_with_cache, BatchRequest, CancelFlag, DraftModelProposer, FinishReason,
    GenerationConfig, GenerationOutput, NgramProposer, PrefixCache, PrefixStats, Proposer,
    SpeculativePrompt, SpeculativeRun, SpeculativeStats, StreamEvent,
};
pub use device::{compute_dtype, decode_backend, decode_defaults, select_device};
pub use error::{Error, Result};
pub use llava::{LlavaConfig, LlavaModel, LlavaProvider};
pub use models::llama::glimmer_training;
pub use models::{
    qwen_training, CausalLm, DeepStackFeatures, Qwen25VisionConfig, Qwen25VisionModel,
    Qwen35VisionConfig, Qwen35VisionModel, Qwen35VisionOutput, Qwen35VisionWeights, TapOutput,
    TapPositions,
};
pub use provider::{LlamaProvider, LoadMemoryEstimate, LoadRecord, SequenceInputs};
pub use residency::{EncoderResidency, StreamObservation};

#[cfg(test)]
mod learning_and_resume_tests;

/// Add only providers admitted to shipped Candle runtime catalogs.
pub fn register_text_providers(
    registry: core_llm::TextLlmRegistryBuilder,
) -> core_llm::TextLlmRegistryBuilder {
    registry
        .register(provider::REGISTRATION)
        .register(llava::REGISTRATION)
        .register(starvector::REGISTRATION)
}

/// Add providers admitted to the shipped CUDA runtime catalog.
pub fn register_cuda_text_providers(
    registry: core_llm::TextLlmRegistryBuilder,
) -> core_llm::TextLlmRegistryBuilder {
    register_text_providers(registry).register(starvector_8b::REGISTRATION)
}

/// Add every locally loadable Candle LLM provider to an explicit registry builder.
pub fn register_local_text_providers(
    registry: core_llm::TextLlmRegistryBuilder,
) -> core_llm::TextLlmRegistryBuilder {
    register_cuda_text_providers(registry)
}

/// Build the complete, explicit Candle LLM provider catalog.
pub fn text_registry() -> core_llm::Result<core_llm::TextLlmRegistry> {
    register_text_providers(core_llm::TextLlmRegistryBuilder::new()).build()
}

/// Build the explicit Candle registry admitted for the CUDA runtime.
pub fn cuda_text_registry() -> core_llm::Result<core_llm::TextLlmRegistry> {
    register_cuda_text_providers(core_llm::TextLlmRegistryBuilder::new()).build()
}

/// Build the hardware-free descriptor-only CUDA text-LLM registry (`SW-6980`, `REG-3`).
///
/// Produces the exact descriptor surface of [`cuda_text_registry`] under `--features cuda`
/// (including `candle-starvector-8b` and `CandleCuda` speculative defaults on `candle-llama`)
/// without requiring the NVIDIA CUDA toolkit.
pub fn cuda_descriptor_text_registry() -> core_llm::Result<core_llm::TextLlmRegistry> {
    core_llm::TextLlmRegistryBuilder::new()
        .register(provider::CUDA_DESCRIPTOR_REGISTRATION)
        .register(llava::REGISTRATION)
        .register(starvector::REGISTRATION)
        .register(starvector_8b::REGISTRATION)
        .build()
}

/// Build the explicit local registry, including capabilities still fail-closed from shipping.
pub fn local_text_registry() -> core_llm::Result<core_llm::TextLlmRegistry> {
    register_local_text_providers(core_llm::TextLlmRegistryBuilder::new()).build()
}

/// Add the Candle snapshot preparer to an explicit registry builder.
pub fn register_snapshot_preparers(
    registry: core_llm::SnapshotPreparerRegistryBuilder,
) -> core_llm::SnapshotPreparerRegistryBuilder {
    registry.register(prepare::REGISTRATION)
}

/// Build the complete, explicit Candle snapshot-preparer catalog.
pub fn snapshot_preparer_registry() -> core_llm::Result<core_llm::SnapshotPreparerRegistry> {
    register_snapshot_preparers(core_llm::SnapshotPreparerRegistryBuilder::new()).build()
}

/// Load a bundled Candle provider by descriptor id.
pub fn load_textllm(
    id: &str,
    spec: &core_llm::LoadSpec,
) -> core_llm::Result<Box<dyn core_llm::TextLlm>> {
    text_registry()?.load_textllm(id, spec)
}

/// Select and load the bundled Candle provider that accepts `spec`.
pub fn load_for_model(spec: &core_llm::LoadSpec) -> core_llm::Result<Box<dyn core_llm::TextLlm>> {
    text_registry()?.load_for_model(spec)
}

/// Select and load a bundled Candle provider with explicit capability requirements.
pub fn load_for_model_with(
    spec: &core_llm::LoadSpec,
    requirements: &core_llm::ModelRequirements,
) -> core_llm::Result<Box<dyn core_llm::TextLlm>> {
    text_registry()?.load_for_model_with(spec, requirements)
}

/// Prepare a snapshot through the bundled Candle preparer.
pub fn prepare_snapshot(spec: &core_llm::PrepareSpec) -> core_llm::Result<core_llm::PrepareReport> {
    snapshot_preparer_registry()?.prepare_snapshot(spec)
}

#[cfg(test)]
mod explicit_registry_tests {
    #[test]
    fn explicit_catalog_is_complete_and_stable() {
        let explicit: Vec<String> = super::text_registry()
            .unwrap()
            .registrations()
            .map(|registration| (registration.descriptor)().id)
            .collect();
        assert_eq!(
            explicit,
            ["candle-llama", "candle-llava", "candle-starvector-1b"]
        );

        let cuda: Vec<String> = super::cuda_text_registry()
            .unwrap()
            .registrations()
            .map(|registration| (registration.descriptor)().id)
            .collect();
        assert_eq!(
            cuda,
            [
                "candle-llama",
                "candle-llava",
                "candle-starvector-1b",
                "candle-starvector-8b",
            ]
        );

        let local: Vec<String> = super::local_text_registry()
            .unwrap()
            .registrations()
            .map(|registration| (registration.descriptor)().id)
            .collect();
        assert_eq!(
            local,
            [
                "candle-llama",
                "candle-llava",
                "candle-starvector-1b",
                "candle-starvector-8b",
            ]
        );

        let preparers = super::snapshot_preparer_registry().unwrap();
        assert_eq!(
            preparers
                .registrations()
                .map(|registration| (registration.backend)())
                .collect::<Vec<_>>(),
            ["candle"]
        );
    }
}

#[cfg(test)]
mod checkpoint_registry {
    #[test]
    fn every_registered_text_provider_has_a_checkpoint_constructor() {
        let actual = super::local_text_registry()
            .unwrap()
            .registrations()
            .map(|r| (r.descriptor)().id)
            .collect::<std::collections::BTreeSet<_>>();
        // CausalLm and Qwen35, LLaVA/SigLIP, GPTBigCode/CLIP and StarCoder2 each build their
        // decoder and multimodal matrices through source-aware Weights.
        let covered = [
            super::provider::PROVIDER_ID,
            super::llava::PROVIDER_ID,
            super::starvector::PROVIDER_ID,
            super::starvector_8b::PROVIDER_ID,
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        assert_eq!(actual, covered);
    }
}
