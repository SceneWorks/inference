//! # candle-audio
//!
//! Shared **candle** commons for the SceneWorks audio-generation provider family
//! (epic sc-12833, scaffolded by sc-12835). Audio generation is Candle-native on
//! **every** platform (`docs/architecture/audio-backend-strategy.md`): one Candle
//! implementation of each audio model serves `runtime-cpu`, `runtime-cuda`, and
//! `runtime-macos`, where it rides the runtime catalog's dedicated audio section
//! alongside the mlx media graph.
//!
//! Audio providers implement the **existing** generator contract — [`gen_core::Generator`]
//! with [`gen_core::Modality::Audio`] descriptors emitting
//! [`gen_core::GenerationOutput::Audio`] — registered through
//! `candle-audio-catalog`, the audio composition root. No new trait, no linker
//! discovery. This crate is the single audited home for the machinery every candle
//! audio provider needs (the sibling of `candle-gen` for the media families):
//!
//! - [`dsp`] — whole-buffer interleaved PCM sample-rate conversion, Hann windowing,
//!   forward STFT, and the inverse-STFT overlap-add reconstruction an iSTFT-Net-style
//!   vocoder head needs (Kokoro / StyleTTS2, sc-12836; resampling, sc-14561).
//! - [`ops`] — tensor ops the providers share but candle's GPU backends leave
//!   unimplemented, expressed in backend-portable primitives (nearest ×k upsample,
//!   sc-13886 / sc-13691), plus the GQA `repeat_kv` head expansion (sc-27260).
//! - [`qwen3`] — the Qwen3 decoder block (GQA + q/k RMSNorm + NeoX RoPE + SwiGLU, with the
//!   KV-cache form) the MOSS-TTS backbones share (sc-27270).
//! - [`sampling`] — the seeded repetition-penalty / temperature / top-k / top-p token sampler the
//!   MOSS-TTS AR loops share (sc-27272).
//! - [`mel`] — HTK mel filterbank construction and application for mel-spectrogram
//!   front-ends (reference-audio conditioning, model preprocessing parity).
//! - [`neural_codec`] — neural-codec building blocks several providers' decoders share
//!   (weight-norm folding, RVQ dequantization, Snake, the DAC convolutional decoder).
//! - [`wav`] — 16-bit PCM WAV encoding of a [`gen_core::AudioTrack`], the audio
//!   sibling of the media families' image/video encode step.
//! - [`harness`] — the audio validation & quality harness (sc-12854): per-run
//!   latency/warmup/peak-memory/duration/clipping/LUFS/true-peak measurement (loudness
//!   meters reused from `gen_core::audio_dsp`, never reimplemented), the PCM
//!   repeatability hash, and the [`harness::MetricEnvelope`] the per-model regression
//!   fixtures assert against.
//! - [`weights`] — the lane's one audited `unsafe` safetensors mmap surface and its
//!   caller-provisioned-file contract, the F32 tensor loaders, and the bounded raw-header reader
//!   (sc-27259 / sc-27358 / sc-27343).
//! - [`prepare`] — the snapshot preparers' shared probe, passthrough-report and header-only
//!   tensor-counting skeleton (sc-27264 / sc-27265).
//!
//! Scope discipline (sc-12835): these modules are exactly what the first shipped
//! provider (Kokoro, sc-12836) needs — no speculative surface. Grow this crate
//! per-model, the way `candle-gen` grew with its provider families.

// Re-export the backend-neutral contract so downstream audio provider crates resolve
// `gen_core::…` through `candle_audio::gen_core` (single gen-core resolution — the same
// pattern candle-gen / mlx-gen use for the media families).
// Private opt-in model-proof plumbing; feature-OFF observers expand to the original expression.
#[macro_use]
#[path = "../../../llm/test-support/model_proof.rs"]
mod model_proof;
const _: fn() = || {
    let _: std::result::Result<candle_core::Tensor, ()> =
        __model_proof_output!(std::result::Result::<candle_core::Tensor, ()>::Err(()));
};

pub use gen_core;
pub use serde_json;
// Re-export the generator registration macro. The audio lane is **generators-only**
// (audio-backend-strategy.md; enforced by `runtime-catalog::validate_audio`), so only the
// generator macro is re-exported — a provider needing another kind belongs in a media family.
pub use gen_core::register_generators;
// Re-export the candle backend and shared layer spine so provider crates share one candle build
// and the shared `candle_layers::adapt::Linear` (`AdaptLinear`) spine (`SW-7018`, `E1`, `BACK-1`).
pub use candle_checkpoint;
pub use candle_core;
pub use candle_layers;
pub use candle_layers::adapt::{self, AdaptLinear, Linear};

/// Biased dense linear projection on the shared `candle-layers` spine (`SW-7018`).
pub fn linear(
    in_dim: usize,
    out_dim: usize,
    vb: candle_nn::VarBuilder,
) -> candle_core::Result<Linear> {
    AdaptLinear::linear(in_dim, out_dim, vb)
}

/// Bias-less dense linear projection on the shared `candle-layers` spine (`SW-7018`).
pub fn linear_no_bias(
    in_dim: usize,
    out_dim: usize,
    vb: candle_nn::VarBuilder,
) -> candle_core::Result<Linear> {
    AdaptLinear::linear_no_bias(in_dim, out_dim, vb)
}

/// Optionally biased dense linear projection on the shared `candle-layers` spine (`SW-7018`).
pub fn linear_b(
    in_dim: usize,
    out_dim: usize,
    bias: bool,
    vb: candle_nn::VarBuilder,
) -> candle_core::Result<Linear> {
    AdaptLinear::linear_b(in_dim, out_dim, bias, vb)
}

use thiserror::Error;

pub mod codec;
pub mod cuda_graph;
pub mod dsp;
pub mod harness;
pub mod mel;
pub mod neural_codec;
pub mod oobleck;
pub mod ops;
pub mod prepare;
pub mod qwen3;
pub mod residency;
pub mod runner;
pub mod sampling;
pub mod vocos;
pub mod wav;
pub mod weight_plan;
pub mod weights;

// Test-support helpers shared across the candle audio provider crates. Feature-gated so it never
// compiles into a production build — provider crates enable `candle-audio/testkit` under
// `[dev-dependencies]`, mirroring `candle-gen`'s testkit seam. CI compiles it explicitly with
// `--features candle-audio/testkit` (ci.yml) so the module never sits behind an unexercised cfg
// (the sc-11990 cfg-hole guard). The HF-cache snapshot scanners this module once held were removed
// under epic 13657 — inference never self-fetches or derives an HF-cache location; tests take a
// passed-in snapshot dir via env instead. Also compiled for this crate's own unit tests.
#[cfg(any(test, feature = "testkit"))]
pub mod testkit;

/// Lock a mutex, recovering the guard if a previous holder panicked (a poisoned lock).
///
/// The candle audio providers keep lazily-built model state behind `Mutex<Option<…>>`; a panic
/// mid-build leaves `None` or stale state, which their lazy builders tolerate, so poisoning is not
/// worth propagating. The audio twin of `candle_gen::lock_recover` — one shared copy instead of the
/// per-provider ones (sc-27357).
pub fn lock_recover<T>(m: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// The candle-backed audio-crate error. gen-core cannot name candle types, so device/tensor
/// failures arrive boxed in [`gen_core::Error::Backend`] via the [`From`] bridge below —
/// the same seam `candle-gen`'s `CandleError` provides for the media families (legal under
/// the orphan rule because the source type is local to this crate).
#[derive(Debug, Error)]
pub enum AudioError {
    /// A candle op (matmul, conv, device alloc, …) failed.
    #[error("candle op failed: {0}")]
    Candle(#[from] candle_core::Error),

    /// A contextual message (config/validation/shape errors).
    #[error("{0}")]
    Msg(String),

    /// A typed capability refusal (`SW-7051`). Preserved as [`gen_core::Error::Unsupported`]
    /// across both directions of the [`gen_core::Error`] bridge, mirroring
    /// [`candle_layers::CandleError::Unsupported`].
    #[error("unsupported: {0}")]
    Unsupported(String),

    /// Cooperative cancellation tripped mid-synthesis (the request's `CancelFlag`). A typed
    /// variant — NOT a `Msg` — so a provider's rich-`Result` body can bail between synthesis
    /// steps and the [`From`] bridge lifts it to the contract-load-bearing
    /// [`gen_core::Error::Canceled`] (the worker + gen-core-testkit conformance suite key off
    /// the typed variant, sc-4481). Mirrors `candle-gen`'s `CandleError::Canceled`.
    #[error("cancelled")]
    Canceled,
}

impl From<AudioError> for gen_core::Error {
    fn from(e: AudioError) -> Self {
        match e {
            // candle's Error is `Send + Sync + 'static`, so it boxes straight into Backend.
            AudioError::Candle(c) => gen_core::Error::backend(c),
            AudioError::Msg(s) => gen_core::Error::Msg(s),
            AudioError::Unsupported(s) => gen_core::Error::Unsupported(s),
            // Preserve the typed cancellation signal across the bridge (do NOT stringify to Msg).
            AudioError::Canceled => gen_core::Error::Canceled,
        }
    }
}

/// Reverse bridge: lift a backend-neutral [`gen_core::Error`] back into [`AudioError`] so a
/// provider's rich-`Result` body can `?` gen-core helper results. Preserves typed
/// `Canceled -> Canceled` (sc-4481) and `Unsupported -> Unsupported` (`SW-7051`).
impl From<gen_core::Error> for AudioError {
    fn from(e: gen_core::Error) -> Self {
        match e {
            gen_core::Error::Canceled => AudioError::Canceled,
            gen_core::Error::Unsupported(s) => AudioError::Unsupported(s),
            other => AudioError::Msg(other.to_string()),
        }
    }
}

impl From<candle_layers::CandleError> for AudioError {
    fn from(e: candle_layers::CandleError) -> Self {
        match e {
            candle_layers::CandleError::Canceled => AudioError::Canceled,
            candle_layers::CandleError::Unsupported(s) => AudioError::Unsupported(s),
            candle_layers::CandleError::Candle(c) => AudioError::Candle(c),
            other => AudioError::Msg(other.to_string()),
        }
    }
}

impl From<String> for AudioError {
    fn from(s: String) -> Self {
        AudioError::Msg(s)
    }
}

impl From<&str> for AudioError {
    fn from(s: &str) -> Self {
        AudioError::Msg(s.to_string())
    }
}

/// Crate-wide result over [`AudioError`] (the rich candle-side `Result`; provider `Generator`
/// bodies bridge the tail into `gen_core::Result` via `?` + the [`From`] above).
pub type Result<T> = std::result::Result<T, AudioError>;

/// The process-default compute device for the audio lane, selected at compile time by feature:
/// CUDA (`cuda`) → Metal (`metal`) → CPU (default) — the same seam as `candle-gen`'s
/// `default_device`. The audio lane ships CPU-first everywhere (the walking-skeleton models
/// synthesize in real time on CPU — audio-backend-strategy.md); GPU device selection is a
/// per-model implementation option behind the platform bundle's feature choice.
///
/// **Every call returns the same device instance.** On both GPU backends this is load-bearing:
/// `candle_core::Device::new_metal(0)` / `new_cuda(0)` each build a *fresh, non-equal* device
/// (their `DeviceId` comes from a global counter, and candle's `same_device` compares by that
/// per-instance id — see candle-core `metal_backend`/`cuda_backend`). So a provider that resolves
/// the device more than once (e.g. one that loads its sub-models from separate files) would land
/// tensors on non-equal devices, and cross-device ops like `conv1d` would `bail!` with a spurious
/// "device mismatch" (sc-13922 on Metal; the identical CUDA twin behind sc-13886). `Device::Cpu`
/// never hits this (all `Cpu` compare equal). Both GPU devices are therefore process-cached so the
/// instance is shared regardless of how many times callers ask.
pub fn default_device() -> Result<candle_core::Device> {
    #[cfg(feature = "cuda")]
    let dev = cuda_device()?;
    #[cfg(all(feature = "metal", not(feature = "cuda")))]
    let dev = metal_device()?;
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let dev = candle_core::Device::Cpu;
    Ok(dev)
}

/// The one process-wide Metal device (see [`default_device`] for why instance identity matters).
#[cfg(all(feature = "metal", not(feature = "cuda")))]
fn metal_device() -> Result<candle_core::Device> {
    use std::sync::OnceLock;
    static METAL: OnceLock<candle_core::Device> = OnceLock::new();
    if let Some(dev) = METAL.get() {
        return Ok(dev.clone());
    }
    let dev = candle_core::Device::new_metal(0)?;
    // If another thread raced us to construct one, keep whichever landed first — either is a valid
    // single shared instance; the point is that all callers converge on the same one.
    let _ = METAL.set(dev);
    Ok(METAL.get().expect("metal device just set").clone())
}

/// The one process-wide CUDA device (see [`default_device`] for why instance identity matters).
/// Mirror of [`metal_device`]: candle's CUDA `DeviceId` is a per-construction global counter and
/// `same_device` compares by it, so repeat `new_cuda(0)` calls are non-equal exactly like Metal.
#[cfg(feature = "cuda")]
fn cuda_device() -> Result<candle_core::Device> {
    use std::sync::OnceLock;
    static CUDA: OnceLock<candle_core::Device> = OnceLock::new();
    if let Some(dev) = CUDA.get() {
        return Ok(dev.clone());
    }
    let dev = candle_core::Device::new_cuda(0)?;
    // If another thread raced us to construct one, keep whichever landed first — either is a valid
    // single shared instance; the point is that all callers converge on the same one.
    let _ = CUDA.set(dev);
    Ok(CUDA.get().expect("cuda device just set").clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_device_constructs() {
        // CPU on the default build; Metal/CUDA when those features are on. Proves candle is
        // linked and a Device is constructible on whatever backend the build selected.
        let dev = default_device().expect("default device constructs");
        let t = candle_core::Tensor::zeros((2, 2), candle_core::DType::F32, &dev).expect("alloc");
        assert_eq!(t.dims(), &[2, 2]);
    }

    #[test]
    fn default_device_is_a_single_shared_instance() {
        // Two resolutions of the default device must be the SAME instance. candle compares Metal
        // devices by identity, so tensors built from two separate `new_metal(0)` calls fail
        // cross-device ops like the add below — exactly what broke the chatterbox full clone
        // (`device mismatch in conv1d`, sc-13922). Trivially true on CPU; the load-bearing gate is
        // a `--features metal` run, where the old per-call construction returned non-equal devices.
        let a = default_device().expect("device a");
        let b = default_device().expect("device b");
        assert!(
            a.same_device(&b),
            "default_device() must hand out one shared instance"
        );
        let ta = candle_core::Tensor::zeros((2, 2), candle_core::DType::F32, &a).expect("alloc a");
        let tb = candle_core::Tensor::ones((2, 2), candle_core::DType::F32, &b).expect("alloc b");
        // The op-level device check (the one `conv1d` enforced) must accept both operands.
        let sum = ta
            .add(&tb)
            .expect("cross-resolution add must stay on one device");
        assert_eq!(sum.dims(), &[2, 2]);
    }

    #[test]
    fn the_whole_audio_lane_uses_the_selected_backend() {
        // Every provider resolves through `default_device()` — there is deliberately no
        // per-provider force-CPU seam (sc-15074 retired the sc-13698 one). Its premise, candle-core's
        // unimplemented Metal `upsample_nearest1d`, was already gone: Kokoro's iSTFTNet decoder and
        // Chatterbox's flow encoder route through the backend-agnostic [`ops::nearest_upsample1d`]
        // (sc-13691 / sc-13886) and were validated generating on Metal. A new override here would
        // silently strand Speech + Voice Clone on CPU under the bundle's `audio-metal` feature, so
        // assert the selected backend actually wins.
        let dev = default_device().expect("default device resolves");
        #[cfg(feature = "cuda")]
        assert!(dev.is_cuda(), "a cuda build must resolve to the GPU");
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        assert!(dev.is_metal(), "a metal build must resolve to the GPU");
        #[cfg(not(any(feature = "cuda", feature = "metal")))]
        assert!(dev.is_cpu(), "a default build must resolve to CPU");
    }

    #[test]
    fn audio_error_bridges_to_backend() {
        // A candle error must box into gen_core::Error::Backend (the parity-critical seam).
        let bad =
            candle_core::Tensor::zeros((2, 3), candle_core::DType::F32, &candle_core::Device::Cpu)
                .unwrap()
                .matmul(
                    &candle_core::Tensor::zeros(
                        (4, 5),
                        candle_core::DType::F32,
                        &candle_core::Device::Cpu,
                    )
                    .unwrap(),
                );
        let audio_err = AudioError::from(bad.unwrap_err());
        let neutral: gen_core::Error = audio_err.into();
        assert!(matches!(neutral, gen_core::Error::Backend(_)));
    }

    #[test]
    fn cancellation_stays_typed_across_both_bridges() {
        let neutral: gen_core::Error = AudioError::Canceled.into();
        assert!(matches!(neutral, gen_core::Error::Canceled));
        let back: AudioError = gen_core::Error::Canceled.into();
        assert!(matches!(back, AudioError::Canceled));
    }
}

/// Provider-resolved audio execution identity observers and attempt scopes.
pub mod execution;
