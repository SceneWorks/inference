//! `MossSfxGenerator` — the [`gen_core::Generator`] implementation for **MOSS-SoundEffect v2.0**
//! on the candle audio lane (sc-12841), plus its [`descriptor`]/[`load`] entry points and the
//! explicit registration constant wired into `candle-audio-catalog` under the id
//! **`moss_sfx_v2`** — the audio lane's first diffusion (SFX / ambience) provider.
//!
//! ## Snapshot layout
//!
//! [`load`] expects an `OpenMOSS-Team/MOSS-SoundEffect-v2.0`-shaped diffusers snapshot dir:
//!
//! ```text
//!   model_index.json                                  → pipeline identity + output surface
//!   scheduler/scheduler_config.json                   → flow-match schedule
//!   transformer/config.json + diffusion_pytorch_model.safetensors   → the 1.3B audio DiT
//!   text_encoder/config.json + model-*.safetensors + index          → Qwen3-1.7B
//!   tokenizer/tokenizer.json                          → the Qwen tokenizer
//!   vae/vae_128d_48k.pth                              → the continuous DAC VAE
//! ```
//!
//! A `LoadSpec` points at exactly that layout: the snapshot is staged locally and passed in, never
//! self-fetched (epic 13657). The `HUB_REPO`@`HUB_REVISION` pin records its provenance.
//!
//! ## Request mapping
//!
//! `prompt` is the sound description (English or Chinese; text only — no G2P front-end).
//! [`gen_core::AudioParams::target_duration`] selects the output duration (default 10 s,
//! 0.1 s granularity, ≤ 30 s); `seed` / `steps` (default 100) / `guidance` (CFG scale,
//! default 4.0) / `scheduler_shift` (flow shift, default 5.0) / `negative_prompt` map onto the
//! reference sampler knobs. Progress is one `Step` per solver step plus `Decoding` before the
//! VAE decode; cancellation is checked before generate, at every solver step, between DiT
//! blocks, AND inside the DAC decode stages, returning the typed [`gen_core::Error::Canceled`].
//! Determinism: same request + seed ⇒ byte-identical samples.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use candle_audio::gen_core::{
    self, AudioTrack, GenerationOutput, GenerationRequest, Generator, LoadSpec, Modality,
    ModelDescriptor, Progress, StepSupport, WeightsSource,
};

use crate::pipeline::{
    MossSfxPipeline, SynthesisParams, DEFAULT_CFG_SCALE, DEFAULT_SECONDS, DEFAULT_STEPS,
};
use candle_audio::lock_recover;

/// Registry id (the SceneWorks worker routes `payload.model` to this exact id).
pub const MODEL_ID: &str = "moss_sfx_v2";

/// Hub pin: `OpenMOSS-Team/MOSS-SoundEffect-v2.0` at an immutable commit SHA (F-029;
/// Apache-2.0 weights + code, no commercial restriction).
pub const HUB_REPO: &str = "OpenMOSS-Team/MOSS-SoundEffect-v2.0";
pub const HUB_REVISION: &str = "e35df4d82fbe87fcd5d14e5d100e349c0c3c076d";

/// Stable component key for the pinned MOSS-SoundEffect-v2.0 checkpoint — what `PROVIDER_COMPONENTS`
/// resolves through, and the licence manifest's unique row key.
pub const COMPONENT_KEY: &str = "moss_sound_effect_v2";

/// The schema-3 licence row for the pinned MOSS-SoundEffect-v2.0 checkpoint (sc-16663).
///
/// **Disclosure only.** The row records what the upstream declares so a consumer can show it to a
/// user; nothing here decides whether any use is permitted. `declared` and `gated` were read from
/// the `OpenMOSS-Team/MOSS-SoundEffect-v2.0` model card on `retrieved`, and `family` normalizes that declaration onto
/// [`candle_audio::gen_core::license::families::APACHE_2_0`].
pub const COMPONENT_LICENSE: candle_audio::gen_core::ComponentLicense =
    candle_audio::gen_core::ComponentLicense {
        component: COMPONENT_KEY,
        source_url: "https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0",
        gated: false,
        declared: "apache-2.0",
        family: "apache-2-0",
        attribution: Some("MOSS-SoundEffect-v2.0 © OpenMOSS Team — licensed under Apache-2.0"),
        retrieved: "2026-08-02",
    };

/// Native output sample rate (Hz).
pub const SAMPLE_RATE: u32 = 48_000;

/// Longest clip the model synthesizes (the trained 30 s latent window).
pub const MAX_DURATION_SECS: f32 = 30.0;

/// Largest solver step count accepted — one step per training timestep; a finer ladder than
/// the 1000-timestep training grid adds cost without resolution.
pub const MAX_STEPS: u32 = 1000;

/// Recommended CFG range. Advanced callers may use any finite scale; 1.0 disables CFG.
pub const GUIDANCE_RANGE: (f32, f32) = (1.0, 20.0);

/// Prompt languages the model was trained on (bilingual English / Chinese; free-text prompts —
/// the language code is advisory, not a model switch).
pub const LANGUAGES: &[&str] = &["en", "zh"];

/// Primary typed route declaration for MOSS-SoundEffect v2.0 (`REG-1`, `AP5`).
pub fn route() -> gen_core::RouteRecord {
    gen_core::RouteRecord {
        route_id: MODEL_ID,
        family: "moss_soundeffect",
        backend: "candle",
        modality: Modality::Audio,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new("qwen3_1_7b", None)],
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                supports_negative_prompt: true,
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                supports_guidance: true,
                ..Default::default()
            },
            denoiser: gen_core::ModelBinding::family_model(gen_core::FamilyModelSpec::new(
                "moss_sfx_wan_1d_dit",
            )),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("dac_continuous_vae"),
                ..Default::default()
            }
            .with_tiling_law(&candle_audio::codec::AUDIO_CODEC_TILING_LAW),
            adapters: gen_core::AdapterSurface::unsupported(),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::PromptEncode,
                        ["qwen3_1_7b"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["moss_sfx_wan_1d_dit"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["dac_continuous_vae"],
                        false,
                    ),
                ],
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                plan: Some(crate::weight_plan::moss_sfx_weight_plan()),
                ..Default::default()
            },
            memory_contract: Some(crate::weight_plan::moss_sfx_memory_contract_spec()),
            audio: gen_core::AudioSurface {
                sample_rates: vec![SAMPLE_RATE],
                voices: vec![],
                languages: LANGUAGES.to_vec(),
                ..Default::default()
            },
            ..Default::default()
        },
        limits: gen_core::ProductLimits {
            min_size: 0,
            max_size: 0,
            supported_steps: StepSupport::Range {
                min: 1,
                max: MAX_STEPS,
            },
            max_audio_duration_secs: Some(MAX_DURATION_SECS),
            ..Default::default()
        },
        seed_and_batch: gen_core::SeedAndBatchSemantics {
            seed_scheme: gen_core::SeedScheme::DeterministicOffset,
            max_count: 1,
            supports_prompt_batch: false,
        },
        defaults: gen_core::RouteDefaults {
            steps: Some(DEFAULT_STEPS as u32),
            guidance: Some(DEFAULT_CFG_SCALE),
            shift: Some(5.0),
            audio_sample_rate: Some(SAMPLE_RATE),
            audio_language: Some("en"),
            ..Default::default()
        },
        bindings: gen_core::RouteBindings::generator(descriptor, load)
            .with_memory_registration(crate::weight_plan::MEMORY_REGISTRATION),
    }
}

/// MOSS-SoundEffect's identity + capabilities — computed from `route` without loading weights.
pub fn descriptor() -> ModelDescriptor {
    route().compute_descriptor()
}

/// Capability-driven request validation, factored out for weightless unit tests. Shared floor
/// checks ([`gen_core::Capabilities::validate_request_audio`]) plus this model's own bounds.
pub(crate) fn validate_request(
    desc: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<()> {
    let id = desc.id;
    if req.prompt.trim().is_empty() {
        return Err(gen_core::Error::Msg(format!(
            "{id}: prompt (the sound description) must not be empty"
        )));
    }
    // Pure audio: width/height are unused, so the descriptor advertises no size bounds (sc-13314)
    // and the audio floor skips the size range entirely.
    let caps = &desc.capabilities;
    if let Some(steps) = req.steps {
        if steps > MAX_STEPS {
            return Err(gen_core::Error::Msg(format!(
                "{id}: steps {steps} above the {MAX_STEPS}-step ceiling (the 1000-timestep \
                 flow-matching training grid)"
            )));
        }
    }
    if let Some(s) = req.scheduler_shift {
        if s <= 0.0 {
            return Err(gen_core::Error::Msg(format!(
                "{id}: scheduler_shift (flow-match sigma shift) must be > 0, got {s}"
            )));
        }
    }
    if let Some(audio) = &req.audio {
        if let Some(d) = audio.target_duration {
            // The floor already enforces (0, 30]; the model additionally needs ≥ 0.1 s so the
            // 0.1 s duration rounding cannot collapse the request to zero output.
            if d < 0.1 {
                return Err(gen_core::Error::Msg(format!(
                    "{id}: audio.target_duration {d}s below the 0.1 s floor (duration is \
                     conditioned at 0.1 s granularity)"
                )));
            }
        }
    }
    caps.validate_request_audio(id, req)
}

/// A loaded (lazy) MOSS-SoundEffect generator. The heavy pipeline (Qwen3 + DiT + VAE, ~13 GB
/// resident in f32) is built on first use and cached; `load` does no file I/O beyond argument
/// checks (the sibling providers' lazy-load discipline).
pub struct MossSfxGenerator {
    descriptor: ModelDescriptor,
    root: PathBuf,
    pipeline: Mutex<Option<Arc<MossSfxPipeline>>>,
}

impl MossSfxGenerator {
    fn pipeline(&self) -> gen_core::Result<Arc<MossSfxPipeline>> {
        let mut guard = lock_recover(&self.pipeline);
        if let Some(p) = guard.as_ref() {
            return Ok(p.clone());
        }
        let device = candle_audio::default_device()?;
        let built = Arc::new(MossSfxPipeline::from_snapshot(&self.root, &device)?);
        *guard = Some(built.clone());
        Ok(built)
    }
}

/// Construct the (lazy) generator from a [`LoadSpec`]. `spec.weights` must be a snapshot
/// directory (see module docs); adapters/quantization/control overlays are rejected — refusing
/// is more honest than silently dropping.
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    let root = match &spec.weights {
        WeightsSource::Dir(p) => p.clone(),
        WeightsSource::File(_) => {
            return Err(gen_core::Error::Msg(format!(
                "{MODEL_ID} expects a diffusers snapshot directory (model_index.json + \
                 transformer/ + text_encoder/ + tokenizer/ + vae/), not a single file"
            )));
        }
    };
    if spec.quantize.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID} does not support on-the-fly quantization"
        )));
    }
    if !spec.adapters.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID} does not support LoRA/LoKr adapters"
        )));
    }
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID} does not support control/IP-adapter overlays"
        )));
    }
    Ok(Box::new(MossSfxGenerator {
        descriptor: descriptor(),
        root,
        pipeline: Mutex::new(None),
    }))
}

impl Generator for MossSfxGenerator {
    fn generate_streaming_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_chunk: &mut dyn FnMut(gen_core::AudioChunk),
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        candle_audio::execution::capture_terminal_streaming(self, req, on_chunk, on_progress)
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        candle_audio::execution::capture(self, req, on_progress)
    }

    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        validate_request(&self.descriptor, req)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.validate(req)?;
        // Pre-generate cancellation seam (sc-11128 class): consult the flag before ANY heavy
        // work — pipeline build, text encode, and denoise all come after this.
        if req.cancel.is_cancelled() {
            return Err(gen_core::Error::Canceled);
        }
        let audio = req.audio.clone().unwrap_or_default();
        let params = SynthesisParams {
            seconds: audio.target_duration.unwrap_or(DEFAULT_SECONDS),
            steps: req.steps.unwrap_or(DEFAULT_STEPS as u32) as usize,
            cfg_scale: req.guidance.unwrap_or(DEFAULT_CFG_SCALE),
            sigma_shift: req.scheduler_shift.map(|s| s as f64),
            negative_prompt: req.negative_prompt.clone().unwrap_or_default(),
            seed: req.seed.unwrap_or_else(gen_core::default_seed),
        };

        let pipeline = self.pipeline()?;
        let total = params.steps as u32;
        let cancel = req.cancel.clone();
        let probe = move || cancel.is_cancelled();
        let mut progress = |p: crate::pipeline::PipelineProgress| match p {
            crate::pipeline::PipelineProgress::EncodingPrompt => {
                on_progress(Progress::Loading(gen_core::LoadPhase::EncodingPrompt))
            }
            crate::pipeline::PipelineProgress::PromptEncodingComplete => {
                on_progress(Progress::PromptEncodingComplete)
            }
            crate::pipeline::PipelineProgress::Step(k) => on_progress(Progress::Step {
                current: k as u32,
                total,
            }),
            crate::pipeline::PipelineProgress::Decoding => on_progress(Progress::Decoding),
        };
        let samples = pipeline
            .synthesize(&req.prompt, &params, &mut progress, &probe)
            .map_err(gen_core::Error::from)?;

        Ok(GenerationOutput::Audio(AudioTrack {
            samples,
            sample_rate: SAMPLE_RATE,
            channels: 1,
            ..Default::default()
        }))
    }
}

// Explicit catalog registration for `moss_sfx_v2` (composed by `candle-audio-catalog`).
candle_audio::register_generators! {
    pub const REGISTRATION = descriptor => load
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_audio::gen_core::{AudioParams, CancelFlag};

    fn audio_req(audio: AudioParams) -> GenerationRequest {
        GenerationRequest {
            prompt: "glass shattering on a stone floor".into(),
            audio: Some(audio),
            ..Default::default()
        }
    }

    #[test]
    fn descriptor_advertises_the_sfx_surface() {
        let d = descriptor();
        assert_eq!(d.id, "moss_sfx_v2");
        assert_eq!(d.family, "moss_soundeffect");
        assert_eq!(d.backend, "candle");
        assert!(matches!(d.modality, Modality::Audio));
        assert_eq!(d.capabilities.audio_sample_rates, [48_000]);
        assert_eq!(d.capabilities.max_audio_duration_secs, Some(30.0));
        assert!(d.capabilities.audio_voices.is_empty(), "SFX has no voices");
        assert_eq!(d.capabilities.audio_languages, ["en", "zh"]);
        assert!(d.capabilities.supports_negative_prompt);
        assert!(d.capabilities.supports_guidance);
        assert_eq!(d.capabilities.max_count, 1);
    }

    #[test]
    fn validate_gates_the_sampling_surface() {
        let d = descriptor();
        // In-surface request passes (duration + rate + language + CFG knobs).
        let mut ok = audio_req(AudioParams {
            target_duration: Some(4.0),
            sample_rate: Some(48_000),
            language: Some("en".into()),
            ..Default::default()
        });
        ok.steps = Some(50);
        ok.guidance = Some(4.0);
        ok.negative_prompt = Some("muffled, low quality".into());
        ok.scheduler_shift = Some(5.0);
        assert!(validate_request(&d, &ok).is_ok());

        // Out-of-surface values are rejected.
        for bad_audio in [
            AudioParams {
                target_duration: Some(MAX_DURATION_SECS + 1.0),
                ..Default::default()
            },
            AudioParams {
                target_duration: Some(0.01), // below the 0.1 s conditioning granularity
                ..Default::default()
            },
            AudioParams {
                sample_rate: Some(44_100),
                ..Default::default()
            },
            AudioParams {
                voice: Some("af_heart".into()), // no voice surface on an SFX model
                ..Default::default()
            },
            AudioParams {
                language: Some("ja".into()),
                ..Default::default()
            },
        ] {
            assert!(
                validate_request(&d, &audio_req(bad_audio.clone())).is_err(),
                "{bad_audio:?} must be rejected"
            );
        }
        // Sampling knobs outside the advertised ranges are rejected.
        let mut r = audio_req(AudioParams::default());
        r.steps = Some(MAX_STEPS + 1);
        assert!(validate_request(&d, &r).is_err());
        let mut r = audio_req(AudioParams::default());
        r.guidance = Some(0.5);
        assert!(validate_request(&d, &r).is_ok());
        let mut r = audio_req(AudioParams::default());
        r.guidance = Some(21.0);
        assert!(validate_request(&d, &r).is_ok());
        let mut r = audio_req(AudioParams::default());
        r.scheduler_shift = Some(0.0);
        assert!(validate_request(&d, &r).is_err());
        // An explicit sampler name: no sampler surface is advertised → typed Unsupported.
        let mut r = audio_req(AudioParams::default());
        r.sampler = Some("euler".into());
        assert!(matches!(
            validate_request(&d, &r),
            Err(gen_core::Error::Unsupported(_))
        ));
        // Empty prompt is rejected.
        let mut r = audio_req(AudioParams::default());
        r.prompt = "  ".into();
        assert!(validate_request(&d, &r).is_err());
    }

    #[test]
    fn load_rejects_unsupported_spec_shapes() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        let spec = LoadSpec::new(WeightsSource::File(dir.join("x.safetensors")));
        assert!(load(&spec).is_err());
        let mut spec = LoadSpec::new(WeightsSource::Dir(dir.clone()));
        spec.quantize = Some(gen_core::Quant::Q4);
        assert!(matches!(load(&spec), Err(gen_core::Error::Unsupported(_))));
    }

    #[test]
    fn pre_tripped_cancel_returns_typed_canceled_before_any_heavy_work() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        let g = load(&LoadSpec::new(WeightsSource::Dir(dir))).unwrap();
        let flag = CancelFlag::new();
        flag.cancel();
        let req = GenerationRequest {
            prompt: "rain".into(),
            cancel: flag,
            ..Default::default()
        };
        // The pre-generate seam fires before the pipeline build — typed Canceled, even though
        // this snapshot dir has no weights at all.
        let err = g.generate(&req, &mut |_| {}).unwrap_err();
        assert!(matches!(err, gen_core::Error::Canceled));
    }

    #[test]
    fn generate_on_a_missing_snapshot_fails_cleanly() {
        // A generator over an empty dir: generate must error (no weights), never panic.
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        let g = load(&LoadSpec::new(WeightsSource::Dir(dir))).unwrap();
        let req = GenerationRequest {
            prompt: "rain".into(),
            ..Default::default()
        };
        let err = g.generate(&req, &mut |_| {}).unwrap_err();
        assert!(!matches!(err, gen_core::Error::Canceled));
    }
}
