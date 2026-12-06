//! The portable LTX-2.5 prepared-clip contract shared by both training providers.
//! Container decoding and audio resampling belong to the receiving application. The providers
//! consume canonical RGB24 and PCM, run their ordinary encoders, and write the existing trainer
//! bundle. Caption embedding stays in the trainer so its trigger and tokenizer rules still apply.

use std::{collections::HashMap, path::Path};

use gen_core::{
    audio_dsp::spectral::{hann_window_torch_f32, stft},
    snapshot_inventory::{hex_lower, update_framed},
    AudioTrack, CancelFlag, Error, Result,
};
use safetensors::{tensor::TensorView, Dtype};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    compute_audio_frames, LTX_AUDIO_LATENT_CHANNELS, LTX_AUDIO_MEL_BINS, LTX_LATENT_CHANNELS,
    LTX_MAX_FRAMES, LTX_SPATIAL_SCALE, LTX_TEMPORAL_SCALE,
};

pub const LTX25_PREPARED_SCHEMA: &str = "ltx-prepared-v1";
pub const LTX25_CLIP_AUDIO_RATE: u32 = 16_000;
pub const LTX25_CLIP_AUDIO_CHANNELS: u16 = 2;
const ENCODER_MEL_BINS: usize = 64;
const FFT: usize = 1024;
const HOP: usize = 160;
const AUDIO_MEL_FRAMES_PER_LATENT: usize = 4;

// This tag versions effective preprocessing, independently of the storage header inherited by
// externally supplied bundles. A change to pixel/PCM interpretation or numeric policy invalidates
// cached clip bundles, even if the existing trainer header continues to load them.
const RECIPE: &[u8] =
    b"ltx25-clip-v1/rgb24-srgb-to-minus1-plus1/f32/16k-stereo-centered-hann-slaney";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Ltx25ClipWorkflow {
    TextToVideo,
    ImageToVideo,
}

impl Ltx25ClipWorkflow {
    pub const fn trainer_id(self) -> &'static str {
        match self {
            Self::TextToVideo => "t2v_lora",
            Self::ImageToVideo => "i2v_lora",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Ltx25ClipGeometry {
    pub width: u32,
    pub height: u32,
    pub frames: u32,
    /// Exact constant-rate media clock, e.g. 24/1 or 24000/1001.
    pub fps_numerator: u32,
    pub fps_denominator: u32,
}

impl Ltx25ClipGeometry {
    pub fn validate(self) -> Result<()> {
        if self.width == 0
            || self.height == 0
            || !self.width.is_multiple_of(LTX_SPATIAL_SCALE)
            || !self.height.is_multiple_of(LTX_SPATIAL_SCALE)
        {
            return Err(invalid(format!(
                "clip size {}x{} must be positive multiples of {LTX_SPATIAL_SCALE}",
                self.width, self.height
            )));
        }
        if self.frames <= LTX_TEMPORAL_SCALE
            || self.frames > LTX_MAX_FRAMES
            || !(self.frames - 1).is_multiple_of(LTX_TEMPORAL_SCALE)
        {
            return Err(invalid(format!(
                "clip needs 1 + {LTX_TEMPORAL_SCALE} * n frames (n >= 1, at most {LTX_MAX_FRAMES}), got {}",
                self.frames
            )));
        }
        if self.fps_numerator == 0 || self.fps_denominator == 0 {
            return Err(invalid("clip must declare a positive rational frame rate"));
        }
        self.raw_video_bytes()?;
        self.audio_samples_per_channel()?;
        Ok(())
    }

    pub fn fps(self) -> Result<f64> {
        if self.fps_numerator == 0 || self.fps_denominator == 0 {
            return Err(invalid("clip must declare a positive rational frame rate"));
        }
        Ok(f64::from(self.fps_numerator) / f64::from(self.fps_denominator))
    }

    /// Use before decoding to bound the exact packed RGB24 payload.
    pub fn raw_video_bytes(self) -> Result<usize> {
        [self.width, self.height, self.frames, 3]
            .into_iter()
            .try_fold(1_usize, |size, axis| size.checked_mul(axis as usize))
            .ok_or_else(|| invalid("clip RGB24 size overflows the address space"))
    }

    /// Nearest sample clock position to the end of the selected video frame window.
    /// A caller must explicitly align the decoded audio to this many samples per channel.
    pub fn audio_samples_per_channel(self) -> Result<usize> {
        self.fps()?;
        let samples = u128::from(self.frames)
            * u128::from(self.fps_denominator)
            * u128::from(LTX25_CLIP_AUDIO_RATE);
        let numerator = u128::from(self.fps_numerator);
        let samples = (samples + numerator / 2) / numerator;
        let samples = usize::try_from(samples)
            .map_err(|_| invalid("clip PCM size overflows the address space"))?;
        if samples <= FFT / 2 {
            return Err(invalid(
                "clip duration is too short for audio encoder reflection padding",
            ));
        }
        samples
            .checked_mul(usize::from(LTX25_CLIP_AUDIO_CHANNELS))
            .ok_or_else(|| invalid("clip PCM size overflows the address space"))?;
        Ok(samples)
    }

    pub fn audio_latent_frames(self) -> Result<usize> {
        Ok(compute_audio_frames(self.frames as usize, self.fps()?))
    }

    pub fn video_shape(self) -> [usize; 5] {
        [
            1,
            usize::from(LTX_LATENT_CHANNELS),
            self.frames.saturating_sub(1) as usize / LTX_TEMPORAL_SCALE as usize + 1,
            self.height as usize / LTX_SPATIAL_SCALE as usize,
            self.width as usize / LTX_SPATIAL_SCALE as usize,
        ]
    }
}

pub struct Ltx25ClipInput<'a> {
    pub geometry: Ltx25ClipGeometry,
    /// Frame-major RGB24, each row tightly packed in normal row order.
    pub rgb24: &'a [u8],
    /// A real source stream at the canonical PCM format. A valid silent stream may contain zeros.
    pub audio: Option<&'a AudioTrack>,
    /// Effective trainer caption, including the same trigger-word policy as the submitted item.
    /// An explicit empty caption is valid for unconditional training.
    pub caption: &'a str,
    pub workflow: Ltx25ClipWorkflow,
    /// Digest of the original finalized clip, for provenance. Cache identity also hashes the
    /// actual decoded video and audio, so declared provenance cannot substitute for input bytes.
    pub source_sha256: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Ltx25PreparedReceipt {
    pub fingerprint: String,
    pub source_sha256: String,
    pub video_encoder_sha256: String,
    pub video_config_sha256: String,
    pub audio_encoder_sha256: String,
    pub workflow: Ltx25ClipWorkflow,
    pub geometry: Ltx25ClipGeometry,
    pub video_shape: [usize; 5],
    pub audio_shape: [usize; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct Ltx25ClipEncoderIdentity {
    pub video_sha256: [u8; 32],
    pub video_config_sha256: [u8; 32],
    pub audio_sha256: [u8; 32],
    /// Include the backend arithmetic route since GPU kernels may round differently.
    pub backend: &'static str,
}

#[derive(Clone, Debug)]
pub struct Ltx25AudioMel {
    /// Channel-first [1, stereo, time, mel] data.
    pub values: Vec<f32>,
    pub frames: usize,
    pub bins: usize,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Unsupported(format!("LTX-2.5 clip preparation: {}", message.into()))
}

pub fn check_clip_cancel(cancel: &CancelFlag) -> Result<()> {
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }
    Ok(())
}

fn validated_audio<'a>(input: &Ltx25ClipInput<'a>) -> Result<&'a AudioTrack> {
    let audio = input.audio.ok_or_else(|| {
        invalid(format!(
            "{} requires a source audio track; this clip has no audio stream",
            input.workflow.trainer_id()
        ))
    })?;
    if audio.sample_rate != LTX25_CLIP_AUDIO_RATE || audio.channels != LTX25_CLIP_AUDIO_CHANNELS {
        return Err(invalid(format!(
            "audio must be 16000 Hz interleaved stereo, got {} Hz and {} channels",
            audio.sample_rate, audio.channels
        )));
    }
    let expected =
        input.geometry.audio_samples_per_channel()? * usize::from(LTX25_CLIP_AUDIO_CHANNELS);
    if audio.samples.len() != expected {
        return Err(invalid(format!(
            "audio has {} interleaved samples, expected {expected} for the selected frame clock",
            audio.samples.len()
        )));
    }
    if audio.samples.iter().any(|value| !value.is_finite()) {
        return Err(invalid("audio contains non-finite PCM"));
    }
    Ok(audio)
}

pub fn clip_fingerprint(
    input: &Ltx25ClipInput<'_>,
    identity: Ltx25ClipEncoderIdentity,
) -> Result<Ltx25PreparedReceipt> {
    let geometry = input.geometry;
    geometry.validate()?;
    let video_bytes = geometry.raw_video_bytes()?;
    if input.rgb24.len() != video_bytes {
        return Err(invalid(format!(
            "decoded RGB24 has {} bytes, expected {video_bytes}",
            input.rgb24.len()
        )));
    }
    let audio = validated_audio(input)?;
    let mut hash = Sha256::new();
    let mut a = geometry.fps_numerator;
    let mut b = geometry.fps_denominator;
    while b != 0 {
        (a, b) = (b, a % b);
    }
    for part in [
        RECIPE,
        identity.backend.as_bytes(),
        &identity.video_sha256,
        &identity.video_config_sha256,
        &identity.audio_sha256,
        &input.source_sha256,
        input.workflow.trainer_id().as_bytes(),
        input.caption.as_bytes(),
        &geometry.width.to_le_bytes(),
        &geometry.height.to_le_bytes(),
        &geometry.frames.to_le_bytes(),
        &(geometry.fps_numerator / a).to_le_bytes(),
        &(geometry.fps_denominator / a).to_le_bytes(),
        input.rgb24,
    ] {
        update_framed(&mut hash, part);
    }
    hash.update((audio.samples.len() as u64).to_le_bytes());
    // Avoid allocating a second waveform just for hashing. SHA-256 receives bytes in a bounded
    // reusable buffer, preserving the exact f32 PCM bit pattern and channel order.
    let mut pcm_bytes = [0u8; 4096];
    for block in audio.samples.chunks(pcm_bytes.len() / size_of::<f32>()) {
        let bytes = &mut pcm_bytes[..size_of_val(block)];
        for (slot, sample) in bytes.chunks_exact_mut(size_of::<f32>()).zip(block) {
            slot.copy_from_slice(&sample.to_le_bytes());
        }
        hash.update(bytes);
    }
    Ok(Ltx25PreparedReceipt {
        fingerprint: hex_lower(&hash.finalize()),
        source_sha256: hex_lower(&input.source_sha256),
        video_encoder_sha256: hex_lower(&identity.video_sha256),
        video_config_sha256: hex_lower(&identity.video_config_sha256),
        audio_encoder_sha256: hex_lower(&identity.audio_sha256),
        workflow: input.workflow,
        geometry,
        video_shape: geometry.video_shape(),
        audio_shape: [
            1,
            usize::from(LTX_AUDIO_LATENT_CHANNELS),
            geometry.audio_latent_frames()?,
            usize::from(LTX_AUDIO_MEL_BINS),
        ],
    })
}

fn hz_to_slaney(hz: f32) -> f32 {
    const LINEAR_RATE: f32 = 200.0 / 3.0;
    if hz < 1000.0 {
        hz / LINEAR_RATE
    } else {
        15.0 + (hz / 1000.0).ln() / (6.4f32.ln() / 27.0)
    }
}

fn slaney_to_hz(mel: f32) -> f32 {
    if mel < 15.0 {
        mel * (200.0 / 3.0)
    } else {
        1000.0 * ((mel - 15.0) * (6.4f32.ln() / 27.0)).exp()
    }
}

// The Lightricks AudioProcessor uses torch Hann, reflect padding, a magnitude STFT (power=1),
// Slaney triangles with area normalization, then clamp(1e-5).ln(). Keep this policy separate
// from the unrelated vocoder BWE mel transform and Candle audio's HTK frontend.
fn mel_filters() -> Vec<Vec<(usize, f32)>> {
    let nyquist = LTX25_CLIP_AUDIO_RATE as f32 / 2.0;
    let max_mel = hz_to_slaney(nyquist);
    let edges: Vec<f32> = (0..ENCODER_MEL_BINS + 2)
        .map(|i| slaney_to_hz(i as f32 * max_mel / (ENCODER_MEL_BINS + 1) as f32))
        .collect();
    edges
        .windows(3)
        .map(|edge| {
            let (lo, center, hi) = (edge[0], edge[1], edge[2]);
            let step = nyquist / (FFT / 2) as f32;
            let range = (lo / step).floor() as usize..=(hi / step).ceil() as usize;
            range
                .filter_map(|bin| {
                    let hz = bin as f32 * step;
                    let weight = ((hz - lo) / (center - lo)).min((hi - hz) / (hi - center));
                    (weight > 0.0).then_some((bin, weight * (2.0 / (hi - lo))))
                })
                .collect()
        })
        .collect()
}

pub fn audio_encoder_mel(input: &Ltx25ClipInput<'_>, cancel: &CancelFlag) -> Result<Ltx25AudioMel> {
    input.geometry.validate()?;
    let audio = validated_audio(input)?;
    let latent_frames = input.geometry.audio_latent_frames()?;
    let max_mel_frames = latent_frames
        .checked_mul(AUDIO_MEL_FRAMES_PER_LATENT)
        .ok_or_else(|| invalid("audio latent clock overflows the address space"))?;
    let mel_frames = (audio.samples.len() / usize::from(LTX25_CLIP_AUDIO_CHANNELS) / HOP + 1)
        .min(max_mel_frames);
    if mel_frames.div_ceil(AUDIO_MEL_FRAMES_PER_LATENT) != latent_frames {
        return Err(invalid(
            "PCM duration cannot produce the required 25 Hz audio latent clock",
        ));
    }
    let filters = mel_filters();
    let window = hann_window_torch_f32(FFT);
    let mut values =
        Vec::with_capacity(usize::from(LTX25_CLIP_AUDIO_CHANNELS) * mel_frames * ENCODER_MEL_BINS);
    for channel in 0..usize::from(LTX25_CLIP_AUDIO_CHANNELS) {
        check_clip_cancel(cancel)?;
        let pcm: Vec<f32> = audio
            .samples
            .chunks_exact(usize::from(LTX25_CLIP_AUDIO_CHANNELS))
            .map(|frame| frame[channel])
            .collect();
        let spectrum = stft(&pcm, FFT, HOP, &window)?;
        let magnitude = spectrum.magnitude();
        for t in 0..mel_frames {
            for filter in &filters {
                let mel = filter.iter().fold(0.0, |sum, &(bin, weight)| {
                    sum + magnitude[bin * spectrum.n_frames + t] * weight
                });
                values.push(mel.max(1e-5).ln());
            }
        }
    }
    Ok(Ltx25AudioMel {
        values,
        frames: mel_frames,
        bins: ENCODER_MEL_BINS,
    })
}

fn tensor_bytes(name: &str, shape: &[usize], values: &[f32]) -> Result<Vec<u8>> {
    let count = shape
        .iter()
        .try_fold(1usize, |total, &axis| total.checked_mul(axis));
    if count != Some(values.len()) || values.iter().any(|value| !value.is_finite()) {
        return Err(invalid(format!(
            "encoder returned malformed or non-finite {name} data for shape {shape:?}"
        )));
    }
    Ok(values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect())
}

/// Write a complete trainer-readable bundle to a temporary sibling, then atomically publish it.
pub fn write_prepared_clip(
    path: &Path,
    receipt: &Ltx25PreparedReceipt,
    video: &[f32],
    audio: &[f32],
    cancel: &CancelFlag,
) -> Result<()> {
    check_clip_cancel(cancel)?;
    let video_bytes = tensor_bytes("video_latents", &receipt.video_shape, video)?;
    let audio_bytes = tensor_bytes("audio_latents", &receipt.audio_shape, audio)?;
    let tensors = [
        (
            "video_latents",
            TensorView::new(Dtype::F32, receipt.video_shape.to_vec(), &video_bytes),
        ),
        (
            "audio_latents",
            TensorView::new(Dtype::F32, receipt.audio_shape.to_vec(), &audio_bytes),
        ),
    ]
    .into_iter()
    .map(|(name, view)| {
        view.map(|view| (name, view))
            .map_err(|error| invalid(error.to_string()))
    })
    .collect::<Result<Vec<_>>>()?;
    let metadata = HashMap::from([
        ("schemaVersion".into(), LTX25_PREPARED_SCHEMA.into()),
        (
            "videoShape".into(),
            serde_json::to_string(&receipt.video_shape).expect("integer array"),
        ),
        (
            "audioShape".into(),
            serde_json::to_string(&receipt.audio_shape).expect("integer array"),
        ),
        ("fps".into(), receipt.geometry.fps()?.to_string()),
        (
            "fpsNumerator".into(),
            receipt.geometry.fps_numerator.to_string(),
        ),
        (
            "fpsDenominator".into(),
            receipt.geometry.fps_denominator.to_string(),
        ),
        ("ltxClipFingerprint".into(), receipt.fingerprint.clone()),
        ("sourceSha256".into(), receipt.source_sha256.clone()),
        (
            "videoEncoderSha256".into(),
            receipt.video_encoder_sha256.clone(),
        ),
        (
            "videoConfigSha256".into(),
            receipt.video_config_sha256.clone(),
        ),
        (
            "audioEncoderSha256".into(),
            receipt.audio_encoder_sha256.clone(),
        ),
        ("ltxWorkflow".into(), receipt.workflow.trainer_id().into()),
    ]);
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let temporary = tempfile::NamedTempFile::new_in(parent)?;
    safetensors::serialize_to_file(tensors, &Some(metadata), temporary.path())
        .map_err(|error| invalid(format!("write {}: {error}", path.display())))?;
    temporary.as_file().sync_all()?;
    check_clip_cancel(cancel)?;
    temporary.persist(path).map_err(|error| error.error)?;
    Ok(())
}

/// One set of sealed checkpoint files, hashed once for reuse across a catalog preparation batch.
pub struct Ltx25ClipAssets {
    video: gen_core::ArtifactSeal,
    audio: gen_core::ArtifactSeal,
    audio_ddconfig: serde_json::Value,
    video_config_sha256: [u8; 32],
}

impl Ltx25ClipAssets {
    pub fn load(
        video: &Path,
        video_config: &serde_json::Value,
        audio: &Path,
        cancel: &CancelFlag,
    ) -> Result<Self> {
        use crate::ltx_checkpoint::LtxCheckpointMetadata;

        let audio = gen_core::ArtifactSeal::pin_with_check(audio, || check_clip_cancel(cancel))?;
        let audio_path = audio.canonical_target_path();
        let audio_metadata = LtxCheckpointMetadata::from_file(audio_path)?;
        if !audio_metadata.version().starts_with(&[2, 5]) {
            return Err(invalid(format!(
                "{} is not a declared LTX-2.5 audio encoder checkpoint",
                audio_path.display()
            )));
        }
        let block = audio_metadata
            .section("audio_vae")
            .ok_or_else(|| invalid("audio encoder is missing its audio VAE configuration"))?;
        let ddconfig = block
            .pointer("/model/params/ddconfig")
            .ok_or_else(|| invalid("audio encoder is missing its ddconfig"))?;
        for (key, expected) in [
            (
                "/preprocessing/audio/sampling_rate",
                u64::from(LTX25_CLIP_AUDIO_RATE),
            ),
            ("/preprocessing/stft/filter_length", FFT as u64),
            ("/preprocessing/stft/win_length", FFT as u64),
            ("/preprocessing/stft/hop_length", HOP as u64),
            ("/preprocessing/mel/n_mel_channels", ENCODER_MEL_BINS as u64),
            ("/preprocessing/mel/mel_fmin", 0),
            (
                "/preprocessing/mel/mel_fmax",
                u64::from(LTX25_CLIP_AUDIO_RATE / 2),
            ),
            ("/model/params/ddconfig/mel_bins", ENCODER_MEL_BINS as u64),
        ] {
            if block.pointer(key).and_then(serde_json::Value::as_u64) != Some(expected) {
                return Err(invalid(format!(
                    "audio encoder metadata {key} must be {expected} for the canonical frontend"
                )));
            }
        }
        if block
            .pointer("/preprocessing/audio/stereo")
            .and_then(serde_json::Value::as_bool)
            != Some(true)
        {
            return Err(invalid("audio encoder metadata must declare stereo"));
        }
        for (key, expected) in [
            ("causality_axis", serde_json::json!("height")),
            ("norm_type", serde_json::json!("pixel")),
            ("attn_resolutions", serde_json::json!([])),
            ("mid_block_add_attention", serde_json::json!(false)),
            ("double_z", serde_json::json!(true)),
        ] {
            if ddconfig.get(key) != Some(&expected) {
                return Err(invalid(format!(
                    "audio encoder ddconfig {key} must be {expected} for the supported LTX-2.5 encoder"
                )));
            }
        }
        check_clip_cancel(cancel)?;
        let video = gen_core::ArtifactSeal::pin_with_check(video, || check_clip_cancel(cancel))?;
        audio.ensure_unchanged()?;
        Ok(Self {
            video,
            audio,
            audio_ddconfig: ddconfig.clone(),
            video_config_sha256: Sha256::digest(serde_json::to_vec(video_config).map_err(
                |error| invalid(format!("serialize video encoder configuration: {error}")),
            )?)
            .into(),
        })
    }

    /// Load the video encoder under its retained content seal.
    pub fn read_video<T, E: From<Error>>(
        &self,
        read: impl FnOnce(&Path) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        read_encoder(
            &self.video,
            "gen-core-ltx::Ltx25ClipAssets::read_video",
            read,
        )
    }

    /// Load the audio encoder under its retained content seal.
    pub fn read_audio<T, E: From<Error>>(
        &self,
        read: impl FnOnce(&Path) -> std::result::Result<T, E>,
    ) -> std::result::Result<T, E> {
        read_encoder(
            &self.audio,
            "gen-core-ltx::Ltx25ClipAssets::read_audio",
            read,
        )
    }

    pub fn audio_ddconfig(&self) -> &serde_json::Value {
        &self.audio_ddconfig
    }

    pub fn verify_unchanged(&self) -> Result<()> {
        self.video.ensure_unchanged()?;
        self.audio.ensure_unchanged()
    }

    pub fn identity(&self, backend: &'static str) -> Result<Ltx25ClipEncoderIdentity> {
        Ok(Ltx25ClipEncoderIdentity {
            video_sha256: *self.video.require_content_sha256()?,
            video_config_sha256: self.video_config_sha256,
            audio_sha256: *self.audio.require_content_sha256()?,
            backend,
        })
    }
}

fn read_encoder<T, E: From<Error>>(
    seal: &gen_core::ArtifactSeal,
    _reader: &str,
    read: impl FnOnce(&Path) -> std::result::Result<T, E>,
) -> std::result::Result<T, E> {
    let encoder = seal.read_unchanged(read)?;
    #[cfg(feature = "model-inference-proof")]
    gen_core::model_input_proof::record_inputs(
        _reader,
        gen_core::model_input_proof::InputRole::ModelWeights,
        &[gen_core::model_input_proof::InputIdentity::validated(
            seal.loader_path(),
            *seal.require_content_sha256()?,
            "gen-core::ArtifactSeal",
            "successful encoder load with the retained content seal and pre/post path checks",
        )],
    );
    Ok(encoder)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GEOMETRY: Ltx25ClipGeometry = Ltx25ClipGeometry {
        width: 96,
        height: 64,
        frames: 9,
        fps_numerator: 24_000,
        fps_denominator: 1000,
    };
    const IDENTITY: Ltx25ClipEncoderIdentity = Ltx25ClipEncoderIdentity {
        video_sha256: [1; 32],
        video_config_sha256: [5; 32],
        audio_sha256: [2; 32],
        backend: "test",
    };

    fn clip<'a>(rgb24: &'a [u8], audio: Option<&'a AudioTrack>) -> Ltx25ClipInput<'a> {
        Ltx25ClipInput {
            geometry: GEOMETRY,
            rgb24,
            audio,
            caption: "A small test clip.",
            workflow: Ltx25ClipWorkflow::ImageToVideo,
            source_sha256: [3; 32],
        }
    }

    fn samples() -> AudioTrack {
        AudioTrack {
            samples: vec![0.0; GEOMETRY.audio_samples_per_channel().unwrap() * 2],
            sample_rate: 16_000,
            channels: 2,
            stems: Vec::new(),
        }
    }

    #[test]
    fn audio_asset_rejects_changes_to_the_encoder_topology() {
        let reference: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../docs/reference/sc-18756-headers/vae/ltx-2.5-audio-vae-bf16.safetensors.json"
        )))
        .unwrap();
        let config: serde_json::Value =
            serde_json::from_str(reference["metadata"]["config"].as_str().unwrap()).unwrap();
        let directory = tempfile::tempdir().unwrap();
        let video = directory.path().join("video.safetensors");
        std::fs::write(&video, b"unused video encoder placeholder").unwrap();
        let audio = directory.path().join("audio.safetensors");
        let write_audio_header = |value: &serde_json::Value| {
            let metadata = HashMap::from([
                (
                    "model_version".into(),
                    reference["metadata"]["model_version"]
                        .as_str()
                        .unwrap()
                        .into(),
                ),
                ("config".into(), value.to_string()),
            ]);
            safetensors::serialize_to_file(
                std::iter::empty::<(&str, TensorView<'_>)>(),
                &Some(metadata),
                &audio,
            )
            .unwrap();
        };
        let cancel = CancelFlag::new();
        let video_config = serde_json::json!({});
        write_audio_header(&config);
        assert!(Ltx25ClipAssets::load(&video, &video_config, &audio, &cancel).is_ok());
        for (key, bad) in [
            ("causality_axis", serde_json::json!("width")),
            ("norm_type", serde_json::json!("group")),
            ("attn_resolutions", serde_json::json!([32])),
            ("mid_block_add_attention", serde_json::json!(true)),
            ("double_z", serde_json::json!(false)),
        ] {
            let mut modified = config.clone();
            modified["audio_vae"]["model"]["params"]["ddconfig"][key] = bad;
            write_audio_header(&modified);
            assert!(matches!(
                Ltx25ClipAssets::load(&video, &video_config, &audio, &cancel),
                Err(Error::Unsupported(message)) if message.contains(key)
            ));
        }
    }

    #[test]
    fn clip_fingerprint_binds_actual_rgb_pcm_caption_model_and_workflow() {
        let mut rgb = vec![8; GEOMETRY.raw_video_bytes().unwrap()];
        let mut audio = samples();
        let original = clip_fingerprint(&clip(&rgb, Some(&audio)), IDENTITY).unwrap();
        let mut changed = clip(&rgb, Some(&audio));
        changed.geometry.fps_numerator = 24;
        changed.geometry.fps_denominator = 1;
        assert_eq!(
            clip_fingerprint(&changed, IDENTITY).unwrap().fingerprint,
            original.fingerprint
        );
        changed.caption = "A different effective caption.";
        assert_ne!(
            clip_fingerprint(&changed, IDENTITY).unwrap().fingerprint,
            original.fingerprint
        );
        changed.caption = clip(&rgb, Some(&audio)).caption;
        changed.workflow = Ltx25ClipWorkflow::TextToVideo;
        assert_ne!(
            clip_fingerprint(&changed, IDENTITY).unwrap().fingerprint,
            original.fingerprint
        );
        assert_ne!(
            clip_fingerprint(
                &clip(&rgb, Some(&audio)),
                Ltx25ClipEncoderIdentity {
                    audio_sha256: [4; 32],
                    ..IDENTITY
                }
            )
            .unwrap()
            .fingerprint,
            original.fingerprint
        );
        rgb[12] = 7;
        let altered_video = clip_fingerprint(&clip(&rgb, Some(&audio)), IDENTITY).unwrap();
        assert_ne!(altered_video.fingerprint, original.fingerprint);
        audio.samples[5] = 0.25;
        let altered_audio = clip_fingerprint(&clip(&rgb, Some(&audio)), IDENTITY).unwrap();
        assert_ne!(altered_audio.fingerprint, altered_video.fingerprint);
        assert_eq!(altered_audio.source_sha256, original.source_sha256);
    }

    #[test]
    fn clip_rejects_missing_audio_wrong_size_wrong_clock_and_wrong_pcm() {
        let rgb = vec![8; GEOMETRY.raw_video_bytes().unwrap()];
        let mut audio = samples();
        assert!(clip_fingerprint(&clip(&rgb, None), IDENTITY)
            .unwrap_err()
            .to_string()
            .contains("no audio stream"));
        assert!(clip_fingerprint(&clip(&rgb[..100], Some(&audio)), IDENTITY)
            .unwrap_err()
            .to_string()
            .contains("RGB24"));
        let mut bad = clip(&rgb, Some(&audio));
        bad.geometry.fps_numerator = 25;
        assert!(clip_fingerprint(&bad, IDENTITY)
            .unwrap_err()
            .to_string()
            .contains("selected frame clock"));
        bad.geometry.frames = 8;
        assert!(clip_fingerprint(&bad, IDENTITY)
            .unwrap_err()
            .to_string()
            .contains("needs 1 + 8"));
        audio.samples[0] = f32::NAN;
        assert!(clip_fingerprint(&clip(&rgb, Some(&audio)), IDENTITY)
            .unwrap_err()
            .to_string()
            .contains("non-finite PCM"));
    }

    #[test]
    fn mel_preserves_stereo_and_matches_the_trainer_clock() {
        let mut audio = samples();
        for (frame, stereo) in audio.samples.chunks_exact_mut(2).enumerate() {
            stereo[0] = 0.2 * (std::f32::consts::TAU * 440.0 * frame as f32 / 16000.0).sin();
        }
        let mel = audio_encoder_mel(&clip(&[], Some(&audio)), &CancelFlag::new()).unwrap();
        assert_eq!(
            mel.frames.div_ceil(4),
            GEOMETRY.audio_latent_frames().unwrap()
        );
        assert_eq!(mel.frames, 36);
        let (left, right) = mel.values.split_at(mel.frames * mel.bins);
        assert!(left.iter().any(|value| *value > -5.0));
        assert!(right.iter().all(|&value| value == 1e-5f32.ln()));
        let mid = &left[15 * mel.bins..16 * mel.bins];
        let strongest = mid
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0;
        assert_eq!(strongest, 8);
    }

    #[test]
    fn prepared_bundle_is_compatible_atomic_and_cancellable() {
        let rgb = vec![8; GEOMETRY.raw_video_bytes().unwrap()];
        let audio = samples();
        let receipt = clip_fingerprint(&clip(&rgb, Some(&audio)), IDENTITY).unwrap();
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("training.safetensors");
        let video = vec![0.25; receipt.video_shape.iter().product()];
        let audio = vec![-0.125; receipt.audio_shape.iter().product()];
        write_prepared_clip(&output, &receipt, &video, &audio, &CancelFlag::new()).unwrap();
        let original = std::fs::read(&output).unwrap();
        let (length, envelope) = safetensors::SafeTensors::read_metadata(&original).unwrap();
        assert!(length > 0);
        let metadata = envelope.metadata().as_ref().unwrap();
        assert_eq!(metadata["schemaVersion"], "ltx-prepared-v1");
        assert_eq!(metadata["videoShape"], "[1,128,2,2,3]");
        assert_eq!(metadata["audioShape"], "[1,8,9,16]");
        assert_eq!(metadata["ltxClipFingerprint"], receipt.fingerprint);
        let tensors = safetensors::SafeTensors::deserialize(&original).unwrap();
        assert_eq!(
            tensors.tensor("video_latents").unwrap().shape(),
            &receipt.video_shape
        );
        assert_eq!(
            tensors.tensor("audio_latents").unwrap().shape(),
            &receipt.audio_shape
        );
        let cancel = CancelFlag::new();
        cancel.cancel();
        assert!(matches!(
            write_prepared_clip(&output, &receipt, &video, &audio, &cancel),
            Err(Error::Canceled)
        ));
        assert!(
            write_prepared_clip(&output, &receipt, &[1.0], &audio, &CancelFlag::new()).is_err()
        );
        assert_eq!(std::fs::read(&output).unwrap(), original);
        assert_eq!(std::fs::read_dir(directory.path()).unwrap().count(), 1);
    }
}
