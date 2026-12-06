//! YuE2 — the **noncommercial, experimental** music-generation provider for the SceneWorks Candle
//! audio lane (epic sc-22988).
//!
//! YuE2 coexists with YuE1 (`candle-audio-yue`, epic sc-19373) and never replaces it: every
//! component key here is `yue2_`-prefixed, every upstream repository and revision is distinct from
//! YuE1's, and the two crates share no cache namespace (epic E1). YuE1 is the commercially licensed
//! option (Apache-2.0 weights); YuE2's weights are CC BY-NC 4.0 (epic E2).
//!
//! This walking-skeleton slice (sc-22989) is the pinned asset closure every later slice loads from:
//!
//! * [`inventory`] — the exact upstream repositories and revisions, every closure file with its
//!   size and SHA-256, the two closures ([`Closure::Generation`] needs YuE2-3B, `qwen.tiktoken` and
//!   one VAE; [`Closure::Cover`] is the separate SheetSage2 + MERT-v2-FullSong transcription
//!   closure), what is deliberately excluded, and the committed conversion manifests.
//! * [`snapshot`] — offline resolution of a component to a local snapshot directory and full
//!   integrity verification of the bytes that will be loaded; a cache miss, a missing, truncated,
//!   corrupt or unexpected shard, or a tensor table that disagrees with the conversion manifest is
//!   an explicit [`AssetError`]. [`snapshot::native_tensor_digests`] re-reads every tensor through
//!   Candle's safetensors loader so the native values can be compared with the pinned originals.
//! * [`license`] — the licence policy: Apache-2.0 GitHub source vs CC BY-NC 4.0 weights vs the
//!   Tongyi Qianwen terms of the bundled `qwen.tiktoken` vs bundled archive / third-party terms;
//!   the per-artifact [`gen_core::ComponentLicense`] rows with attribution; and
//!   [`license::authorize`], which refuses any intended use (commercial use, redistribution) that
//!   has no recorded compatible basis. [`license::CODE_TERMS`] records which upstream code each
//!   component's native port may derive from: the Apache-2.0 GitHub source for the LM, VAE and
//!   tokenizer; the cover closure's code has no upstream licence (only its weights are licensed),
//!   and its native port is distributed under CC BY-NC 4.0 on the owner basis recorded 2026-09-27
//!   ([`license::COVER_PORT_OWNER_DECISION`]; noncommercial only).
//!
//! The request slice (sc-22990) is the native text side of generation:
//!
//! * [`tokenizer`] — the frozen `qwen.tiktoken` text/ABC BPE ([`Yue2TextTokenizer`]), loaded only
//!   through verification.
//! * [`protocol`] — the `yue2-native-v1` request protocol: [`SongRequest`], per-phase
//!   [`Sampling`], [`GenerationConfig`], the exact positive / CFG-negative token prefixes, and the
//!   explicit context-budget refusals.
//! * [`plan`] — exact symbolic plans ([`SymbolicPlan`]): planned, saved and restored as token IDs
//!   with integrity checks; an edited ABC is a new request.
//!
//! The autoregressive stages (sc-22991) run on that closure:
//!
//! * [`model`] — the YuE2-3B Mixture-of-Transformers backbone (AR path, and the NAR twins on
//!   request), loaded from the verified snapshot, with a bounded, preallocated KV cache;
//! * [`sampling`] — the released token-range masks, stop ids, windowed repetition penalty,
//!   temperature / top-k / top-p, classifier-free guidance and the categorical draw;
//! * [`generate`] — score planning and semantic-token generation over token ids, with guidance
//!   that keeps the exact planned score in its negative branch, truthful truncation, and
//!   cancellation at bounded boundaries.
//!
//! Decoding (sc-22993):
//!
//! * [`latent`] — [`latent::AcousticLatents`], the cached `[frames, 64]` FP32 latent artifact with
//!   its identity (content SHA-256, shape, dtype, source), verified at the decode boundary and
//!   persisted as an upstream-compatible `latent.npy` + identity sidecar.
//! * [`vae`] — the native FP32 Oobleck VAE for both published decoders (standard and legacy):
//!   [`vae::Yue2Vae::load`] from a verified component, the full reference decode, the exact
//!   halo/crop tiled decode, and the encoder posterior.
//! * [`decode`] — [`decode::decode_latents`], the production path: verified latents → clamped
//!   48 kHz stereo with decoder and latent identity in the output metadata.
//!
//! Acoustic synthesis (sc-22992):
//!
//! * [`nar`] — flow matching over the MoT's NAR twins: the song's noise drawn once, the original
//!   context chunks each prefilled once and reused by every velocity evaluation, the released
//!   midpoint solver, bounded (query-tiled) attention that never drops a key, optional AR offload
//!   and cancellation — producing [`latent::AcousticLatents`] for the decoder.
//!
//! The engine (sc-22994):
//!
//! * [`engine`] — [`Yue2Engine`]: one loaded closure running plan → semantic → acoustic → decode,
//!   every stage also invocable on its own, with cancellation, progress, effective configuration
//!   and the stage / run identities.
//! * [`run`] — transactional run directories with every artifact and integrity record,
//!   identity-checked stage-by-stage resume, plan-only runs and cached-latent decoding.
//! * [`durable`] — the one implementation of the crate's digests and durable (synced, atomic)
//!   writes, shared by every artifact writer here and by the gated transcription crate.
//! * [`closure`] — save the verified generation closure to one directory (licence and notice
//!   files included) and load an engine back from it, offline.
//! * [`provider`] — the registered `yue2` generator (distinct from YuE1's `yue_*`): the
//!   `LoadSpec` gate and the `GenerationRequest` mapping onto the engine.
//!
//! Precision (sc-22995):
//!
//! * [`precision`] — the native `bf16` / `q8` / `q4` tiers, the V2 per-tensor precision map (every
//!   matmul weight follows the tier; VAE FP32 at every tier), weights-free residency pricing and
//!   the owner-visible precision decisions.
//! * [`tier`] — deterministic local derivation of a `q8` / `q4` tier snapshot from the verified
//!   original, with its conversion manifest, and its verification at the load boundary;
//!   [`prepare`] exposes it through the audio-lane snapshot preparer.
//! * [`weights`] — the loaded matmul weight (dense, GGML, or FP8) and the tier-aware loader.
//! * [`fp8`] — upstream's experimental FP8 AR mode on CUDA sm_89+, with exact BF16 restoration
//!   before the acoustic stage and counted host-held originals.
//!
//! Terminal evidence (sc-23002):
//!
//! * [`evidence`] — the one-line machine-readable summary (`YUE2_EVIDENCE_SUMMARY {json}`) the
//!   real-weight harnesses print: device, dtype, random streams, stage wall times, peak memory,
//!   output duration / rms / SHA-256 and truncation flags.
//!
//! Covers (sc-22996):
//!
//! * [`cover`] — a reviewed two-voice score (the native dialect of the `yue2-music` skill,
//!   [`cover::abc`]), a target style and aligned source or translated lyrics → a `cot = melody` (chord
//!   symbols removed) or `cot = full` [`SongRequest`] that plans from the score. Symbolic only: no
//!   audio or in-context-learning prompt reaches the generator. Recording transcription is the
//!   separate `candle-audio-sheetsage2` crate (CC BY-NC 4.0 on the owner basis
//!   [`license::COVER_PORT_OWNER_DECISION`]; no upstream code licence), which depends on this one
//!   and ships in the runtime bundles beside it.
//!
//! Nothing here downloads anything: acquiring a snapshot is the application's job, and this crate
//! only ever reads a snapshot that is already on disk.
//!
//! # Rule for loader slices: verify at the load boundary
//!
//! Every loader in this crate must call [`snapshot::resolve_closure`] /
//! [`snapshot::resolve_component`] **immediately before loading**, and load only the paths the
//! returned [`VerifiedComponent`] names. The integrity guarantee holds only for the moment of the
//! call; a verification done earlier (at start-up, or cached from a previous request) does not
//! cover the bytes a later load reads.

#![deny(rustdoc::private_intra_doc_links)]

// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_audio::candle_core::Tensor, ()> = __model_proof_output!(
        std::result::Result::<candle_audio::candle_core::Tensor, ()>::Err(())
    );
};

pub use candle_audio::cuda_graph::CudaGraphPolicy;
pub use candle_audio::gen_core;

pub mod closure;
pub mod cover;
pub mod decode;
pub mod durable;
pub mod engine;
pub mod evidence;
pub mod fp8;
pub mod generate;
pub mod inventory;
pub mod latent;
pub mod license;
pub mod manifest;
pub mod model;
pub mod nar;
#[cfg(test)]
mod parity;
pub mod plan;
pub mod precision;
pub mod prepare;
pub mod protocol;
pub mod provider;
#[cfg(test)]
mod quality;
pub mod run;
pub mod sampling;
pub mod snapshot;
pub mod tier;
pub mod tokenizer;
pub mod vae;
pub mod weight_plan;
pub mod weights;

#[cfg(test)]
mod test_fixtures;

pub use engine::{
    EngineHooks, EngineObserver, EngineOptions, ModelPrecision, SemanticResult, SongResult,
    SongSettings, Stage, StageEvent, Yue2Engine,
};
pub use fp8::ArPrecision;
pub use inventory::{Closure, Component, ComponentId, VaeVariant};
pub use license::COMPONENT_LICENSES;
pub use model::{LayerResidency, Yue2WeightResidency};
pub use nar::{synthesize, NarOptions, QueryTile, SongNoise, SynthesisRequest, Yue2Nar};
pub use plan::{PlanError, PlanIdentity, PlanStep, SemanticConditioning, SymbolicPlan};
pub use precision::Tier;
pub use protocol::{CotMode, GenerationConfig, ProtocolError, Sampling, SongRequest};
pub use provider::{
    descriptor, load, PROVIDER_COMPONENTS, PROVIDER_COMPONENT_LICENSES, PROVIDER_ID, REGISTRATION,
    REGISTRATIONS,
};
pub use run::{verify_run, RunError, RunOutcome, RunOutput, SongInput};
pub use snapshot::{AssetError, SnapshotDirs, VerifiedClosure, VerifiedComponent};
pub use tokenizer::{TokenizerError, Yue2TextTokenizer};

/// Add the YuE2 generator to an explicit audio registry builder via one-call
/// [`ProviderRegistryBuilder::register_route`](gen_core::ProviderRegistryBuilder::register_route)
/// (`SW-6979`, `REG-1`).
pub fn register_providers(
    registry: gen_core::ProviderRegistryBuilder,
) -> gen_core::ProviderRegistryBuilder {
    registry.register_route(provider::route())
}

/// Build this crate's own explicit provider catalog.
pub fn provider_registry() -> gen_core::Result<gen_core::ProviderRegistry> {
    register_providers(gen_core::ProviderRegistryBuilder::new()).build()
}
