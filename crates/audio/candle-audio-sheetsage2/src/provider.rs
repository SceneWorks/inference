//! The reusable transcription provider: load the verified cover closure offline, transcribe a
//! source recording into a [`Transcription`], and unload observably.
//!
//! * **Offline, pinned.** [`Transcriber::load`] takes a [`VerifiedClosure`] — only obtainable from
//!   `candle_audio_yue2::snapshot::resolve_closure(Closure::Cover, …)`, which hashes every pinned
//!   file of both snapshots — and reads only the paths it names. Nothing is downloaded. The
//!   SheetSage2 config's pinned parent (`base_model_revision`, `base_model_sha256`) must equal the
//!   inventory's MERT pin, and the licence gate must permit noncommercial experimentation.
//! * **Unload before generation.** [`Transcriber::unload`] consumes the transcriber and reports
//!   whether the model was actually released; [`live_models`] counts every SheetSage2 model alive in
//!   the process, which the cover path checks before a YuE2 engine is created.

use std::sync::{Arc, Weak};

use candle_audio::candle_core::{DType, Device};
use candle_audio_yue2::inventory::ComponentId;
use candle_audio_yue2::license::{authorize_closure, IntendedUse};
use candle_audio_yue2::{Closure, VerifiedClosure};
use candle_llm::primitives::StaticKvCache;
use sha2::{Digest, Sha256};

use crate::model::config::SheetSage2Config;
use crate::model::weights::Weights;
use crate::model::SheetSage2Model;
use crate::pipeline::Stitcher;
use crate::review::{ClosureIdentity, SourceIdentity, Transcription, TranscriptionSettings};
use crate::Error;

/// The model's sample rate.
pub const SAMPLE_RATE: u32 = 24_000;

/// MERT-v2 query chunk width (`model::mert::ATTENTION_QUERY_CHUNK`).
pub use crate::model::mert::ATTENTION_QUERY_CHUNK;

/// Fixed window duration of the pinned SheetSage2 + MERT-v2-FullSong checkpoint, in seconds.
pub const PINNED_WINDOW_SECONDS: u64 = 300;
/// MERT-v2 encoder output frame rate (24 kHz / (240 × 4) = 25 Hz).
pub const PINNED_MERT_FRAMES_PER_SEC: u64 = 25;
/// MERT-v2 Conformer hidden width.
pub const PINNED_MERT_HIDDEN: u64 = 1024;
/// MERT-v2 Conformer attention heads.
pub const PINNED_MERT_HEADS: u64 = 16;
/// MERT-v2 Conformer feed-forward inner width.
pub const PINNED_MERT_FFN: u64 = 4096;
/// SheetSage2 BART decoder layer count.
pub const PINNED_DECODER_LAYERS: usize = 6;
/// SheetSage2 BART decoder hidden width.
pub const PINNED_DECODER_HIDDEN: usize = 512;
/// SheetSage2 BART decoder attention head count.
pub const PINNED_DECODER_HEADS: usize = 8;
/// SheetSage2 BART decoder positional capacity (`max_output_seq_len`).
pub const PINNED_MAX_OUTPUT_SEQ_LEN: usize = 5120;

/// Simultaneous attention score/probability tiles live during MERT query-chunked self-attention.
const ENCODER_SCORE_TILES_LIVE: u64 = 2;

/// The longest source a transcription accepts, in seconds (sc-27345), applied after
/// [`TranscriptionSettings::max_seconds`](crate::review::TranscriptionSettings::max_seconds) crops
/// it. The model input and the transcription's retained copy both scale with the source length, so
/// an unbounded source could exhaust memory before the model runs; one hour is far past any song.
/// A longer source is a typed request error naming `max_seconds`, never a silent crop.
pub const MAX_SOURCE_LENGTH_S: f64 = 3600.0;

/// The transcriber's provider id (the key of its component mapping).
pub const TRANSCRIBER_ID: &str = "sheetsage2";

/// The licence rows of the components this transcriber loads — the cover closure, CC BY-NC 4.0
/// weights with their attributions (recorded by sc-22989 in `candle_audio_yue2::license`). A catalog
/// that composes this transcriber publishes these rows with it.
pub const COMPONENT_LICENSES: &[candle_audio::gen_core::ComponentLicense] = &[
    candle_audio_yue2::license::LICENSE_SHEETSAGE2,
    candle_audio_yue2::license::LICENSE_MERT_V2_FULLSONG,
];

/// Provider → component mapping: the transcriber loads exactly the cover closure.
pub const PROVIDER_COMPONENTS: &[candle_audio::gen_core::ProviderComponents] =
    &[candle_audio::gen_core::ProviderComponents {
        provider_id: TRANSCRIBER_ID,
        components: &["yue2_sheetsage2", "yue2_mert_v2_fullsong"],
    }];

pub use crate::model::live_models;

/// The mono 24 kHz input the model consumes, with how it was derived.
#[derive(Clone, Debug)]
pub struct SourceAudio {
    samples: Vec<f32>,
    name: Option<String>,
    original_sha256: Option<String>,
    conversion: String,
    /// The rate the samples were resampled to, when they were (`None`: supplied at the model rate).
    resampled_to: Option<u32>,
}

impl SourceAudio {
    /// Mono samples already at the model's rate (24 kHz for the pinned model) — upstream's array
    /// path with `sampling_rate=24000`: used unchanged.
    pub fn mono(samples: Vec<f32>) -> Self {
        Self {
            samples,
            name: None,
            original_sha256: None,
            conversion: "none (mono float32 supplied at the model rate)".into(),
            resampled_to: None,
        }
    }

    /// Interleaved samples at any rate: channel mean, then torchaudio's default sinc resampler to
    /// 24 kHz (upstream's array path, `load_audio` with `sampling_rate`).
    pub fn interleaved(samples: &[f32], rate: u32, channels: u16) -> Result<Self, Error> {
        if channels == 0 || rate == 0 {
            return Err(Error::Request(
                "rate and channel count must be positive".into(),
            ));
        }
        let c = usize::from(channels);
        if !samples.len().is_multiple_of(c) {
            return Err(Error::Request(
                "interleaved samples are not a whole number of frames".into(),
            ));
        }
        let mono: Vec<f32> = samples
            .chunks(c)
            .map(|frame| frame.iter().sum::<f32>() / c as f32)
            .collect();
        let resampled = candle_audio::dsp::resample_sinc_hann(&mono, rate, SAMPLE_RATE)
            .map_err(|e| Error::Request(format!("resample: {e}")))?;
        Ok(Self {
            samples: resampled,
            name: None,
            original_sha256: None,
            conversion: format!(
                "{channels}-channel mean, {rate} Hz → 24000 Hz (torchaudio sinc_interp_hann defaults)"
            ),
            resampled_to: Some(SAMPLE_RATE),
        })
    }

    /// Name the source (display only).
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Record the SHA-256 of the original encoded file the host decoded.
    pub fn with_original_sha256(mut self, sha256: impl Into<String>) -> Self {
        self.original_sha256 = Some(sha256.into());
        self
    }

    /// The samples.
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// Apply `max_seconds`, the [`MAX_SOURCE_LENGTH_S`] ceiling and upstream's validity checks;
    /// returns the model input and its identity.
    fn prepare(
        &self,
        max_seconds: Option<f64>,
        rate: u32,
        minimum: usize,
    ) -> Result<(Vec<f32>, SourceIdentity), Error> {
        if self.resampled_to.is_some_and(|r| r != rate) {
            return Err(Error::Request(format!(
                "the source was resampled to {} Hz but the model runs at {rate} Hz",
                self.resampled_to.unwrap_or(0)
            )));
        }
        let mut conversion = self.conversion.clone();
        // Crop before copying (sc-27345): only the kept prefix of the source is cloned.
        let mut keep = self.samples.len();
        if let Some(max) = max_seconds {
            if !(max.is_finite() && max > 0.0) {
                return Err(Error::Request(
                    "max_seconds must be finite and positive".into(),
                ));
            }
            let max_samples = (max * f64::from(rate)).round_ties_even() as usize;
            if max_samples < keep {
                keep = max_samples;
                conversion.push_str(&format!("; cropped to {max} s"));
            }
        }
        let ceiling = (MAX_SOURCE_LENGTH_S * f64::from(rate)) as usize;
        if keep > ceiling {
            return Err(Error::Request(format!(
                "source is {:.1} s, past the {MAX_SOURCE_LENGTH_S} s transcription ceiling; set \
                 max_seconds to crop it",
                keep as f64 / f64::from(rate)
            )));
        }
        let samples = self.samples[..keep].to_vec();
        if samples.len() < minimum || samples.iter().any(|s| !s.is_finite()) {
            return Err(Error::Request(format!(
                "audio must contain at least {minimum} finite samples at {rate} Hz"
            )));
        }
        let mut hasher = Sha256::new();
        for s in &samples {
            hasher.update(s.to_le_bytes());
        }
        let identity = SourceIdentity {
            sha256: hasher
                .finalize()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect(),
            samples: samples.len(),
            sample_rate: rate,
            name: self.name.clone(),
            original_sha256: self.original_sha256.clone(),
            conversion,
        };
        Ok((samples, identity))
    }
}

/// Transcription progress, for job reporting and cancellation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Progress {
    /// Encoding window `window` of `windows` (1-based).
    Encoding {
        /// Current window.
        window: usize,
        /// Total windows.
        windows: usize,
    },
    /// Decoding: `tokens` so far in window `window`.
    Decoding {
        /// Current window.
        window: usize,
        /// Total windows.
        windows: usize,
        /// Tokens generated so far in this window.
        tokens: usize,
    },
    /// Building the exports and the review.
    Notation,
}

/// What [`Transcriber::unload`] observed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnloadReceipt {
    /// Whether the model was dropped (no reference survived the unload).
    pub released: bool,
    /// Parameter bytes the model held on its device.
    pub parameter_bytes: usize,
    /// SheetSage2 models still alive in the process afterwards.
    pub live_models_after: usize,
}

/// The loaded SheetSage2 + MERT-v2-FullSong transcriber.
pub struct Transcriber {
    loaded: Arc<SheetSage2Model>,
    closure: ClosureIdentity,
}

/// The files of a cover closure, for loading outside a [`VerifiedClosure`] (fixtures).
pub(crate) struct ClosureFiles {
    /// SheetSage2 `config.json`.
    pub sheetsage2_config: serde_json::Value,
    /// MERT `config.json`.
    pub mert_config: serde_json::Value,
    /// SheetSage2 head + adapter weights.
    pub head: Weights,
    /// MERT parent weights.
    pub parent: Weights,
}

/// Stable string label for a Candle [`Device`] (`"cpu"`, `"cuda"`, or `"metal"`).
pub fn device_label(device: &Device) -> &'static str {
    match device {
        Device::Cpu => "cpu",
        Device::Cuda(_) => "cuda",
        Device::Metal(_) => "metal",
    }
}

/// Droppable GPU-acceleration rung policy for SheetSage2 transcription (`OPT-21` / `SW-7448`,
/// E11 `equiv-speed-droppable`).
///
/// * [`Self::Cpu`] is the minimum-memory / optimized-composition baseline (zero discrete VRAM;
///   runs F32 weights and F64 GRN on the host CPU).
/// * [`Self::Accelerator`] requires a compiled and available GPU backend (CUDA native F64 GRN, or
///   Metal with the CPU F64 GRN L2 reduction bridge).
/// * [`Self::AcceleratorOrCpu`] engages CUDA or Metal when compiled and available and falls back
///   cleanly to [`Device::Cpu`] otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionMode {
    /// Minimum-memory CPU execution (excluded from GPU residency; used in optimized composition or
    /// when GPU memory is tight).
    Cpu,
    /// Require a GPU accelerator (CUDA or Metal).
    Accelerator,
    /// Prefer a GPU accelerator (CUDA or Metal) and fall back cleanly to [`Device::Cpu`].
    AcceleratorOrCpu,
}

/// Resolve a [`Device`] for `mode` using GPU ordinal `0`.
pub fn select_device(mode: ExecutionMode) -> Result<Device, Error> {
    select_device_for_ordinal(mode, 0)
}

/// Resolve a [`Device`] for `mode` and GPU ordinal `gpu_ordinal`.
///
/// [`ExecutionMode::Cpu`] always returns [`Device::Cpu`] without touching CUDA or Metal.
pub fn select_device_for_ordinal(mode: ExecutionMode, gpu_ordinal: usize) -> Result<Device, Error> {
    if mode == ExecutionMode::Cpu {
        return Ok(Device::Cpu);
    }
    #[cfg(not(any(feature = "cuda", feature = "metal")))]
    let _ = gpu_ordinal;

    #[cfg(feature = "cuda")]
    let cuda_err = match Device::new_cuda(gpu_ordinal) {
        Ok(device) => return Ok(device),
        Err(err) => {
            #[cfg(not(feature = "metal"))]
            if mode == ExecutionMode::Accelerator {
                return Err(Error::Config(format!(
                    "failed to initialize CUDA device {gpu_ordinal}: {err}"
                )));
            }
            err
        }
    };
    #[cfg(all(feature = "cuda", not(feature = "metal")))]
    let _ = cuda_err;

    #[cfg(feature = "metal")]
    match Device::new_metal(gpu_ordinal) {
        Ok(device) => return Ok(device),
        Err(err) => {
            if mode == ExecutionMode::Accelerator {
                #[cfg(feature = "cuda")]
                return Err(Error::Config(format!(
                    "failed to initialize CUDA device {gpu_ordinal} ({cuda_err}) or Metal device \
                     {gpu_ordinal} ({err})"
                )));
                #[cfg(not(feature = "cuda"))]
                return Err(Error::Config(format!(
                    "failed to initialize Metal device {gpu_ordinal}: {err}"
                )));
            }
        }
    }

    match mode {
        ExecutionMode::Cpu | ExecutionMode::AcceleratorOrCpu => Ok(Device::Cpu),
        ExecutionMode::Accelerator => Err(Error::Config(
            "no GPU accelerator backend is compiled into candle-audio-sheetsage2; build with \
             `cuda` or `metal` or use ExecutionMode::Cpu"
                .into(),
        )),
    }
}

/// Per-window memory footprint breakdown for SheetSage2 + MERT-v2-FullSong (`OPT-21` / `SW-7448`).
///
/// Exposes every device/working-set component explicitly so admission can price the droppable GPU
/// acceleration rung against live device budgets without duplicating internal model formulas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TranscriptionMemoryEstimate {
    /// Dense F32 parameter bytes for SheetSage2 + MERT-v2-FullSong.
    pub weight_bytes: u64,
    /// Peak MERT-v2 encoder working set for one window (query-chunked attention score tiles plus
    /// Conformer FFN/residual activations).
    pub encoder_working_bytes: u64,
    /// Preallocated BART decoder self-attention [`StaticKvCache`] bytes (F32).
    pub decoder_static_kv_bytes: u64,
    /// Single-pass projected BART decoder cross-attention K/V bytes for one window (F32).
    pub decoder_cross_kv_bytes: u64,
    /// Encoded decoder memory tensor `[1, frames, decoder_hidden]` (F32).
    pub encoder_memory_bytes: u64,
}

impl TranscriptionMemoryEstimate {
    /// Peak working set during the BART autoregressive decode phase (after encoder intermediates
    /// are dropped): preallocated self-attention [`StaticKvCache`] + cached cross-attention K/V +
    /// encoder memory.
    pub const fn decoder_working_bytes(&self) -> u64 {
        self.decoder_static_kv_bytes
            .saturating_add(self.decoder_cross_kv_bytes)
            .saturating_add(self.encoder_memory_bytes)
    }

    /// Peak working set across the sequential encode -> decode window phases.
    pub const fn peak_working_bytes(&self) -> u64 {
        let decode = self.decoder_working_bytes();
        if self.encoder_working_bytes >= decode {
            self.encoder_working_bytes
        } else {
            decode
        }
    }

    /// Total memory footprint on the execution device (weights + peak window working set).
    pub const fn total_device_bytes(&self) -> u64 {
        self.weight_bytes.saturating_add(self.peak_working_bytes())
    }

    /// Device-pool bytes charged when executing on `device` (`0` discrete VRAM on [`Device::Cpu`]).
    pub fn device_bytes_for(&self, device: &Device) -> u64 {
        if device.is_cpu() {
            0
        } else {
            self.total_device_bytes()
        }
    }

    /// Host-RAM bytes charged when executing on `device`:
    ///
    /// * [`Device::Cpu`]: full footprint lives in host RAM.
    /// * [`Device::Cuda`]: CPU safetensors/LoRA-merge weight staging while loading.
    /// * [`Device::Metal`]: `0` separate host charge (unified memory shares one pool with
    ///   [`Self::device_bytes_for`]).
    pub fn host_bytes_for(&self, device: &Device) -> u64 {
        match device {
            Device::Cpu => self.total_device_bytes(),
            Device::Cuda(_) => self.weight_bytes,
            Device::Metal(_) => 0,
        }
    }
}

/// Estimate the one-window memory footprint for the pinned SheetSage2 + MERT-v2-FullSong
/// architecture, given its F32 `weight_bytes` and source duration `seconds`.
///
/// Because [`SheetSage2Model::prepare_window`] and [`Transcriber::transcribe_with_cancel`]
/// unconditionally zero-pad every non-empty window to the full fixed window length
/// (`PINNED_WINDOW_SECONDS` = 300 s, 7,500 MERT frames), any active transcription (`seconds > 0`)
/// prices the full fixed padded window; only `seconds == 0` yields `0` frames.
pub fn estimate_pinned_window_memory(
    weight_bytes: u64,
    seconds: u64,
) -> TranscriptionMemoryEstimate {
    let frames = if seconds == 0 {
        0
    } else {
        PINNED_WINDOW_SECONDS.saturating_mul(PINNED_MERT_FRAMES_PER_SEC)
    };
    estimate_memory_terms(
        weight_bytes,
        frames,
        PINNED_MERT_HIDDEN,
        PINNED_MERT_HEADS,
        PINNED_MERT_FFN,
        PINNED_DECODER_LAYERS,
        PINNED_DECODER_HIDDEN,
        PINNED_DECODER_HEADS,
        PINNED_MAX_OUTPUT_SEQ_LEN,
    )
}

/// Estimate the one-window memory footprint for an explicit [`SheetSage2Config`], F32
/// `weight_bytes`, source duration `window_seconds`, and decode bound `max_output_tokens`.
///
/// Because [`SheetSage2Model::prepare_window`] and [`Transcriber::transcribe_with_cancel`]
/// unconditionally zero-pad every active window to `config.window_samples()` rounded up to the
/// encoder stride, any active transcription (`window_seconds.is_finite() && window_seconds > 0.0`)
/// prices the full fixed padded window (`config.window_samples().div_ceil(stride)` frames);
/// non-positive or non-finite durations yield `0` frames.
pub fn estimate_window_memory(
    config: &SheetSage2Config,
    weight_bytes: u64,
    window_seconds: f64,
    max_output_tokens: usize,
) -> TranscriptionMemoryEstimate {
    let frames = if window_seconds.is_finite() && window_seconds > 0.0 {
        let stride = config.backbone.inputs_to_logits_ratio().max(1);
        config.window_samples().div_ceil(stride) as u64
    } else {
        0
    };
    let tokens = max_output_tokens.min(config.max_output_seq_len);
    estimate_memory_terms(
        weight_bytes,
        frames,
        config.backbone.hidden_size as u64,
        config.backbone.num_attention_heads as u64,
        config.backbone.intermediate_size as u64,
        config.decoder_layers,
        config.hidden_size,
        config.num_attention_heads,
        tokens,
    )
}

#[allow(clippy::too_many_arguments)]
fn estimate_memory_terms(
    weight_bytes: u64,
    frames: u64,
    mert_hidden: u64,
    mert_heads: u64,
    mert_ffn: u64,
    decoder_layers: usize,
    decoder_hidden: usize,
    decoder_heads: usize,
    max_output_tokens: usize,
) -> TranscriptionMemoryEstimate {
    let query_chunk = (ATTENTION_QUERY_CHUNK as u64).min(frames);
    let score_tiles = ENCODER_SCORE_TILES_LIVE
        .saturating_mul(mert_heads)
        .saturating_mul(query_chunk)
        .saturating_mul(frames)
        .saturating_mul(4);
    let conformer_activations = 4u64
        .saturating_mul(mert_hidden)
        .saturating_add(4u64.saturating_mul(mert_ffn))
        .saturating_mul(frames)
        .saturating_mul(4);
    let encoder_working_bytes = score_tiles.saturating_add(conformer_activations);
    let head_dim = decoder_hidden / decoder_heads.max(1);
    let decoder_static_kv_bytes = if max_output_tokens == 0 {
        0
    } else {
        StaticKvCache::buffer_bytes(
            decoder_layers,
            1,
            decoder_heads,
            head_dim,
            max_output_tokens,
            DType::F32,
        ) as u64
    };
    let decoder_cross_kv_bytes = if frames == 0 {
        0
    } else {
        StaticKvCache::buffer_bytes(
            decoder_layers,
            1,
            decoder_heads,
            head_dim,
            usize::try_from(frames).unwrap_or(usize::MAX),
            DType::F32,
        ) as u64
    };
    let encoder_memory_bytes = frames
        .saturating_mul(decoder_hidden as u64)
        .saturating_mul(4);
    TranscriptionMemoryEstimate {
        weight_bytes,
        encoder_working_bytes,
        decoder_static_kv_bytes,
        decoder_cross_kv_bytes,
        encoder_memory_bytes,
    }
}

/// Decide whether SheetSage2's droppable GPU acceleration rung (`OPT-21` / `SW-7448`, E11
/// `equiv-speed-droppable`) may engage or must drop cleanly to [`ExecutionMode::Cpu`].
///
/// * When `optimized_composition` is `true`, always returns [`ExecutionMode::Cpu`] — droppable
///   speed rungs are excluded from optimized minimum-memory compositions.
/// * Otherwise, engages [`ExecutionMode::AcceleratorOrCpu`] iff `available_device_bytes` covers
///   `estimate.total_device_bytes()`, falling back to [`ExecutionMode::Cpu`] under tight GPU
///   memory.
pub fn plan_execution_mode(
    estimate: &TranscriptionMemoryEstimate,
    available_device_bytes: u64,
    optimized_composition: bool,
) -> ExecutionMode {
    if optimized_composition || available_device_bytes < estimate.total_device_bytes() {
        ExecutionMode::Cpu
    } else {
        ExecutionMode::AcceleratorOrCpu
    }
}

fn read_json(path: &std::path::Path) -> Result<(serde_json::Value, String), Error> {
    let bytes = candle_audio::gen_core::__model_input_reader!(
        std::fs::read(path),
        "crates/audio/candle-audio-sheetsage2/src/provider.rs::read_json::std::fs::read@8752",
        ArtifactInput,
        path,
        |__model_input_path| std::fs::read(__model_input_path)
    )
    .map_err(|e| Error::io(path, e))?;
    let value = serde_json::from_slice(&bytes)
        .map_err(|e| Error::Config(format!("{}: {e}", path.display())))?;
    let digest = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    Ok((value, digest))
}

/// Validate `device` before any weight is read (`OPT-21` / `SW-7448`).
///
/// All three Candle backends are supported:
/// * [`Device::Cpu`] — minimum-memory / optimized-composition fallback (native F64 GRN).
/// * [`Device::Cuda`] — GPU-accelerated execution (all ops including F64 GRN run natively on CUDA).
/// * [`Device::Metal`] — GPU-accelerated execution (all 24 Conformer blocks and the BART decoder
///   run on Metal; only ConvNeXt GRN's `[B, 1, C]` L2 time-reduction bridges through CPU float64
///   because Metal lacks `DType::F64`).
pub fn check_device(_device: &Device) -> Result<(), Error> {
    Ok(())
}

/// Refuse a SheetSage2 config whose pinned parent is not the inventory's MERT pin.
pub fn check_parent_pin(sheetsage2_config: &serde_json::Value) -> Result<(), Error> {
    let mert = ComponentId::MertV2FullSong.component();
    let weights = mert.weights().expect("MERT has a weights file");
    let revision = sheetsage2_config["base_model_revision"].as_str();
    let sha = sheetsage2_config["base_model_sha256"].as_str();
    if revision != Some(mert.repo.revision) || sha != Some(weights.sha256) {
        return Err(Error::Closure(format!(
            "SheetSage2 pins MERT parent {revision:?} / {sha:?}, the inventory pins {} / {}",
            mert.repo.revision, weights.sha256
        )));
    }
    Ok(())
}

impl Transcriber {
    /// Load from the verified cover closure (offline; reads only the verified paths) onto `device`
    /// ([`Device::Cpu`], [`Device::Cuda`], or [`Device::Metal`]; see [`check_device`] and
    /// [`plan_execution_mode`]).
    pub fn load(closure: &VerifiedClosure, device: &Device) -> Result<Self, Error> {
        if candle_audio::gen_core::core_llm::check_load_canceled().is_err() {
            return Err(Error::Canceled);
        }
        check_device(device)?;
        if closure.closure() != Closure::Cover {
            return Err(Error::Closure(
                "the transcriber loads the cover closure".into(),
            ));
        }
        authorize_closure(Closure::Cover, IntendedUse::NoncommercialExperimentation)
            .map_err(|e| Error::Closure(e.to_string()))?;
        let component = |id: ComponentId| {
            closure
                .get(id)
                .ok_or_else(|| Error::Closure(format!("{id:?} missing from the closure")))
        };
        let ss2 = component(ComponentId::SheetSage2)?;
        let mert = component(ComponentId::MertV2FullSong)?;
        let path = |c: &candle_audio_yue2::VerifiedComponent, file: &str| {
            c.path(file)
                .map(std::path::Path::to_path_buf)
                .ok_or_else(|| Error::Closure(format!("{file} was not verified")))
        };
        if candle_audio::gen_core::core_llm::check_load_canceled().is_err() {
            return Err(Error::Canceled);
        }
        let (ss2_config, ss2_config_sha) = read_json(&path(ss2, "config.json")?)?;
        let (mert_config, mert_config_sha) = read_json(&path(mert, "config.json")?)?;
        check_parent_pin(&ss2_config)?;
        let head = Weights::load("SheetSage2", &path(ss2, "model.safetensors")?)?;
        let parent = Weights::load("MERT-v2-FullSong", &path(mert, "model.safetensors")?)?;
        let repo = |c: &candle_audio_yue2::VerifiedComponent, config_sha: String| {
            let component = c.component();
            [
                component.repo.id.to_string(),
                component.repo.revision.to_string(),
                component.weights().expect("weights").sha256.to_string(),
                config_sha,
            ]
        };
        let identity = ClosureIdentity {
            sheetsage2: repo(ss2, ss2_config_sha),
            mert: repo(mert, mert_config_sha),
            ported_code_revision: crate::PORTED_CODE_REVISION.into(),
            tokenizer_fingerprint: String::new(),
            device: device_label(device).into(),
        };
        Self::from_files(
            ClosureFiles {
                sheetsage2_config: ss2_config,
                mert_config,
                head,
                parent,
            },
            identity,
            device,
        )
    }

    /// Cooperative-cancel counterpart to [`Self::load`], polling `cancel` before and between
    /// closure checkpoint reads.
    pub fn load_with_cancel(
        closure: &VerifiedClosure,
        device: &Device,
        cancel: &candle_audio::gen_core::CancelFlag,
    ) -> Result<Self, Error> {
        let _guard = candle_audio::gen_core::core_llm::install_load_cancel(Some(cancel.clone()));
        Self::load(closure, device)
    }

    /// Load from explicit closure files (tiny fixtures and tests). `identity` records what they
    /// are; its tokenizer fingerprint is filled from the model.
    pub(crate) fn from_files(
        files: ClosureFiles,
        mut identity: ClosureIdentity,
        device: &Device,
    ) -> Result<Self, Error> {
        check_device(device)?;
        let model = SheetSage2Model::load(
            &files.sheetsage2_config,
            &files.mert_config,
            files.head,
            files.parent,
            device,
        )?;
        identity.tokenizer_fingerprint = model.tokenizer().fingerprint().to_string();
        Ok(Self {
            loaded: Arc::new(model),
            closure: identity,
        })
    }

    /// The loaded model.
    pub fn model(&self) -> &SheetSage2Model {
        &self.loaded
    }

    /// The device this transcriber is resident on.
    pub fn device(&self) -> &Device {
        self.loaded.device()
    }

    /// Whether ConvNeXt GRN L2 time-reductions bridge through CPU float64 (`true` on Metal).
    pub fn uses_grn_cpu_bridge(&self) -> bool {
        self.loaded.device().is_metal()
    }

    /// Preallocated BART self-attention [`StaticKvCache`] bytes for `max_output_tokens` positions.
    pub fn decoder_static_kv_bytes(&self, max_output_tokens: usize) -> usize {
        self.loaded.decoder_static_kv_bytes(max_output_tokens)
    }

    /// The closure identity every transcription records.
    pub fn closure(&self) -> &ClosureIdentity {
        &self.closure
    }

    /// Transcribe `source` (upstream `transcribe`, default preset, float32): window plan, encode,
    /// grammar-constrained greedy decode, stitching, exports, both scores, octave evidence and the
    /// review. `progress` may cancel by returning an error.
    pub fn transcribe(
        &self,
        source: &SourceAudio,
        settings: &TranscriptionSettings,
        progress: impl FnMut(Progress) -> Result<(), Error>,
    ) -> Result<Transcription, Error> {
        let cancel = candle_audio::gen_core::CancelFlag::new();
        self.transcribe_with_cancel(source, settings, &cancel, progress)
    }

    /// Cooperative-cancel counterpart to [`Self::transcribe`], checking `cancel` before encoding,
    /// per window, and on every autoregressive decode step.
    pub fn transcribe_with_cancel(
        &self,
        source: &SourceAudio,
        settings: &TranscriptionSettings,
        cancel: &candle_audio::gen_core::CancelFlag,
        mut progress: impl FnMut(Progress) -> Result<(), Error>,
    ) -> Result<Transcription, Error> {
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let model = &self.loaded;
        let rate = model.config().sampling_rate as u32;
        let minimum = model.config().backbone.minimum_input_samples();
        let (audio, identity) = source.prepare(settings.max_seconds, rate, minimum)?;
        let duration = audio.len() as f64 / f64::from(rate);
        let tokenizer = model.tokenizer();
        let prompts: Vec<&str> = settings.prompts.iter().map(String::as_str).collect();
        let max_len = model.config().max_output_seq_len;
        let mut stitcher = Stitcher::new(
            tokenizer,
            &prompts,
            duration,
            settings.overlap_seconds,
            settings.lookahead_seconds,
            max_len,
        )?;
        let plan = stitcher.plan().to_vec();
        let window_samples = model.config().window_samples();
        for (index, window) in plan.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
            progress(Progress::Encoding {
                window: index + 1,
                windows: plan.len(),
            })?;
            // slice_audio: round(start * rate) offset, zero-padded to the window.
            let offset = (window.start * f64::from(rate)).round_ties_even() as usize;
            let mut segment: Vec<f32> = audio
                .get(offset..(offset + window_samples).min(audio.len()))
                .unwrap_or(&[])
                .to_vec();
            segment.resize(window_samples, 0.0);
            let (prefix, prefix_len) = stitcher.prefix(index)?;
            let memory = model.encode(&segment)?;
            let stop = stitcher.stop_time(index);
            let tokens = model.generate(&memory, &prefix, max_len, Some(stop), |step| {
                if cancel.is_cancelled() {
                    return Err(Error::Canceled);
                }
                if (step.position + 1) % 64 == 0 {
                    progress(Progress::Decoding {
                        window: index + 1,
                        windows: plan.len(),
                        tokens: step.position + 1,
                    })?;
                }
                Ok(())
            })?;
            stitcher.accept(index, tokens, prefix_len)?;
        }
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        progress(Progress::Notation)?;
        Transcription::build(
            identity,
            settings.clone(),
            self.closure.clone(),
            stitcher.finish(),
            audio,
        )
    }

    /// Drop the model and report whether it was released. Consumes the transcriber: nothing can
    /// transcribe with it afterwards.
    pub fn unload(self) -> UnloadReceipt {
        let parameter_bytes = self.loaded.parameter_bytes();
        let weak: Weak<SheetSage2Model> = Arc::downgrade(&self.loaded);
        drop(self);
        UnloadReceipt {
            released: weak.upgrade().is_none(),
            parameter_bytes,
            live_models_after: live_models(),
        }
    }
}

#[cfg(test)]
pub(crate) mod tests;
