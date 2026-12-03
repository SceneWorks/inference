//! The **shipping MMAudio 44.1 kHz quality-ceiling video→audio (Foley) generator** (sc-13441, epic
//! sc-12833) — the [`gen_core::Generator`] that assembles the large_44k_v2 MM-DiT + the 44k mel-VAE +
//! the NVIDIA BigVGAN v2 vocoder (alongside the shared CLIP + Synchformer conditioners) into one
//! synchronized-soundtrack pipeline and registers into `candle-audio-catalog` under the sibling id
//! **`mmaudio_large_44k`** (a distinct id beside `mmaudio_small_16k`, not a runtime quality selector —
//! cleaner for the ordered-surface ship-gate, and it lets each quality tier carry its own descriptor
//! sample-rate / composite license).
//!
//! ## The pipeline (reference `MMAudio/demo.py` with `--variant large_44k_v2`)
//!
//! Identical conditioning to the 16k provider — the CLIP visual/text encoder and the Synchformer sync
//! encoder are the **same weights** — feeding the larger 1.03B `large_44k_v2` MM-DiT (14 heads, hidden
//! 896, depth 21, `v2=True`; see [`mmdit::Config::large_44k_v2`]) which denoises `(1, latent_seq_len,
//! 40)` audio latents at the 44.1 kHz latent frame rate, then the 44k [`crate::output::AudioDecoder44k`]
//! decodes latent → 128-band mel (44k VAE) → 44.1 kHz waveform (NVIDIA BigVGAN v2, 512× upsample).
//!
//! ## Weights + license
//!
//! Five checkpoints across **three** HF repos: the CLIP DFN5B encoder (`apple/…`, Apple ML Research —
//! research-only), the Synchformer + large_44k_v2 MM-DiT + 44k mel-VAE (`hkchengrex/MMAudio` — MIT /
//! CC-BY-NC-4.0), and the NVIDIA BigVGAN v2 vocoder (`nvidia/bigvgan_v2_44khz_128band_512x` — MIT). The
//! composite the provider ships under is the **intersection** (strictest): research / non-commercial,
//! set by the Apple DFN5B conditioner exactly as the 16k provider (the NVIDIA BigVGAN v2 MIT term is
//! more permissive). The provider's terms are derived from its component rows — see
//! [`crate::PROVIDER_COMPONENTS`].

use std::sync::{Arc, Mutex};

use candle_audio::candle_core::{Device, Tensor};
use candle_audio::gen_core::{
    self, reject_unknown_components, require_component, AudioTrack, CancelFlag, ConditioningKind,
    GenerationOutput, GenerationReport, GenerationRequest, Generator, Image, LoadSpec, Modality,
    ModelDescriptor, PhaseObserver, PreparedMemoryExecution, Progress, RenderPlan, StepSupport,
    WeightsSource,
};
use candle_audio::{AudioError, Result as AudioResult};

use crate::clip::{self, DfnClipEncoder};
use crate::generator::{
    compile_mmaudio_render_plan, denoise_mmdit_ode, effective_duration, encode_mmaudio_features,
    lock_recover, seeded_prior, validate_request, video_sync_frames, EncodedMmAudioFeatures,
    CLIP_FPS, REQUIRED_COMPONENTS, SYNC_FPS,
};
use crate::output::{AudioDecoder44k, SAMPLE_RATE_44K};
use crate::sync::SynchformerVisualEncoder;
use crate::{mmdit, model};

/// Registry id (the SceneWorks worker routes `payload.model` to this exact id) — the 44.1 kHz sibling
/// of `mmaudio_small_16k`.
pub const MODEL_ID: &str = "mmaudio_large_44k";

/// Provider family (shared with the 16k provider).
pub const FAMILY: &str = "mmaudio";

/// Native output sample rate (Hz) — the 44.1 kHz output path.
pub const SAMPLE_RATE: u32 = SAMPLE_RATE_44K as u32;

/// The trained latent window (`CONFIG_44K.duration`), and the longest clip this model synthesizes.
pub const MAX_DURATION_SECS: f32 = 8.0;

/// The default duration cap when a request supplies none — the reference `demo.py --duration` default.
pub const DEFAULT_DURATION_SECS: f32 = 8.0;

/// Shortest renderable duration (one Synchformer segment = `16 / 25 fps = 0.64 s`) — same conditioning
/// floor as the 16k provider.
pub const MIN_DURATION_SECS: f32 = 0.68;

/// Default Euler flow-matching steps and CFG strength (reference defaults, shared with 16k).
pub const DEFAULT_STEPS: u32 = mmdit::NUM_STEPS as u32;
pub const DEFAULT_CFG: f32 = mmdit::CFG_STRENGTH as f32;

/// Largest solver step count accepted.
pub const MAX_STEPS: u32 = 500;

/// Prompt language the CLIP text tower was trained on.
pub const LANGUAGES: &[&str] = &["en"];

/// Primary typed route declaration for MMAudio 44.1 kHz video→audio Foley (`REG-1`, `AP5`).
pub fn route() -> gen_core::RouteRecord {
    gen_core::RouteRecord {
        route_id: MODEL_ID,
        family: FAMILY,
        backend: "candle",
        modality: Modality::Audio,
        mac_only: false,
        structure: gen_core::RouteStructure {
            text_encoders: gen_core::TextEncoderSurface {
                encoders: vec![gen_core::TextEncoderDeclaration::new(
                    "dfn5b_clip",
                    Some(77),
                )],
                ..Default::default()
            },
            conditioning: gen_core::ConditioningSurface {
                kinds: vec![ConditioningKind::VideoSync],
                supports_negative_prompt: true,
                modules: vec!["synchformer", "dfn5b_clip"],
                ..Default::default()
            },
            sampling: gen_core::SamplingSurface {
                samplers: vec!["mmaudio-euler"],
                supports_guidance: true,
                ..Default::default()
            },
            denoiser: gen_core::ModelBinding::family_model(gen_core::FamilyModelSpec::new(
                "mmaudio_large_44k_v2_mmdit",
            )),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("mmaudio_mel_vae_bigvgan_v2_44k"),
                ..Default::default()
            }
            .with_tiling_law(&candle_audio::codec::AUDIO_CODEC_TILING_LAW),
            adapters: gen_core::AdapterSurface::unsupported(),
            residency: gen_core::ResidencySurface {
                lifetime_graph: vec![
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::ConditioningEncode,
                        ["dfn5b_clip", "synchformer"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Denoise,
                        ["mmaudio_large_44k_v2_mmdit"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["mmaudio_mel_vae_44k", "bigvgan_v2_44k"],
                        false,
                    ),
                ],
                ..Default::default()
            },
            weight_plan: gen_core::WeightPlanDeclaration {
                source_kind: gen_core::WeightSourceKind::SnapshotDirectory,
                required_components: REQUIRED_COMPONENTS,
                plan: Some(crate::weight_plan::mmaudio_weight_plan()),
                ..Default::default()
            },
            memory_contract: Some(crate::weight_plan::mmaudio_memory_contract_spec()),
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
            steps: Some(DEFAULT_STEPS),
            guidance: Some(DEFAULT_CFG),
            sampler: Some("mmaudio-euler"),
            audio_sample_rate: Some(SAMPLE_RATE),
            audio_language: Some("en"),
            ..Default::default()
        },
        bindings: gen_core::RouteBindings::generator(descriptor, load)
            .with_render_plan(compile_render_plan)
            .with_memory_registration(crate::weight_plan::MEMORY_REGISTRATION_44K),
    }
}

/// Pre-load [`RenderPlan`] compiler for `mmaudio_large_44k` (`SW-7019`).
pub fn compile_render_plan(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<RenderPlan>> {
    Ok(compile_mmaudio_render_plan(
        &descriptor(),
        req,
        SAMPLE_RATE,
        mmdit::Config::large_44k_v2().latent_dim as u32,
        seq_lengths,
    )?
    .map(|plan| plan.bind_load(spec)))
}

/// The 44k provider's identity + capabilities — computed from `route` without loading weights.
pub fn descriptor() -> ModelDescriptor {
    route().compute_descriptor()
}

/// The `(latent_seq_len, clip_seq_len, sync_seq_len)` for a duration — the port of `SequenceConfig`
/// for `CONFIG_44K` (`sampling_rate=44100`, `spectrogram_frame_rate=512`, `latent_downsample_rate=2`,
/// `clip_frame_rate=8`, `sync_frame_rate=25`, 16-frame / step-8 segments, `sync_downsample_rate=2`).
/// Only the latent length differs from the 16k config (44.1 kHz / 512-hop mel → ~43.07 latents/s).
pub(crate) fn seq_lengths(duration: f32) -> (usize, usize, usize) {
    let duration = duration as f64;
    // ceil(duration * 44100 / 512 / 2).
    let latent = (duration * 44100.0 / 512.0 / 2.0).ceil() as usize;
    let clip = (duration * CLIP_FPS as f64) as usize; // int(duration * 8)
    let sync_frames = (duration * SYNC_FPS as f64) as usize; // int(duration * 25)
    let num_segments = if sync_frames >= 16 {
        (sync_frames - 16) / 8 + 1
    } else {
        0
    };
    let sync = num_segments * 8; // num_segments * 16 / 2
    (latent, clip, sync)
}

/// The assembled MMAudio 44.1 kHz synthesis pipeline: the two shared conditioners + the large_44k_v2
/// MM-DiT + the 44k decoder, all resident on one device. The DiT is behind a `Mutex` because each
/// request reconfigures its sequence lengths for the clip's duration.
pub struct MmAudio44kPipeline {
    clip: DfnClipEncoder,
    sync: SynchformerVisualEncoder,
    dit: Mutex<mmdit::MmAudioDit>,
    decoder: AudioDecoder44k,
    device: Device,
}

impl MmAudio44kPipeline {
    /// Load all five components from their individually-provisioned [`WeightsSource`]s (epic 13657) —
    /// `clip` / `synchformer` / `dit` / `vae` / `vocoder`, staged by the caller in
    /// [`LoadSpec::components`] and validated at [`load`]. The 44k twin of
    /// [`MmAudioPipeline::from_components`](crate::generator::MmAudioPipeline::from_components): the
    /// `dit` is the `large_44k_v2` preset and the decoder pairs the 44k mel-VAE with the external
    /// NVIDIA BigVGAN v2 vocoder. No assembled snapshot directory (sc-13666).
    pub fn from_components(
        clip_src: &WeightsSource,
        sync_src: &WeightsSource,
        dit_src: &WeightsSource,
        vae_src: &WeightsSource,
        vocoder_src: &WeightsSource,
        device: &Device,
    ) -> AudioResult<Self> {
        let clip = clip::load(clip_src, device)?;
        let sync = model::load(sync_src, device)?;
        let dit = mmdit::load_large_44k_v2(dit_src, device)?;
        let decoder = AudioDecoder44k::load(vae_src, vocoder_src, device)?;
        Ok(Self {
            clip,
            sync,
            dit: Mutex::new(dit),
            decoder,
            device: device.clone(),
        })
    }

    /// The compute device the weights live on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn encode_features(
        &self,
        frames: &[Image],
        src_fps: f32,
        duration: f32,
        prompt: &str,
        negative_prompt: &str,
        on_progress: &mut dyn FnMut(Progress),
        cancel: &CancelFlag,
    ) -> AudioResult<EncodedMmAudioFeatures> {
        encode_mmaudio_features(
            &self.clip,
            &self.sync,
            &self.device,
            frames,
            src_fps,
            duration,
            prompt,
            negative_prompt,
            seq_lengths,
            on_progress,
            cancel,
        )
    }

    pub(crate) fn decode_latent(
        &self,
        latent: &Tensor,
        cancel: &CancelFlag,
    ) -> AudioResult<Vec<f32>> {
        if cancel.is_cancelled() {
            return Err(AudioError::Canceled);
        }
        // The VAE consumes (B, latent_dim, N); the DiT emits (B, N, latent_dim).
        let latent = latent.transpose(1, 2)?.contiguous()?;
        let wav = self
            .decoder
            .latent_to_waveform(&latent)
            .map_err(AudioError::from)?; // (1, 1, S)
        Ok(wav.flatten_all()?.to_vec1()?)
    }

    /// Encode the frames + prompt, reconfigure the DiT for the clip's duration, run the shared
    /// Euler / CFG flow-matching runner from a `seed`-seeded Gaussian prior, and decode to a
    /// 44.1 kHz waveform.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize(
        &self,
        frames: &[Image],
        src_fps: f32,
        duration: f32,
        prompt: &str,
        negative_prompt: &str,
        steps: usize,
        cfg: f64,
        seed: u64,
        progress: &mut dyn FnMut(Progress),
        cancel: &CancelFlag,
    ) -> AudioResult<Vec<f32>> {
        let encoded = self.encode_features(
            frames,
            src_fps,
            duration,
            prompt,
            negative_prompt,
            progress,
            cancel,
        )?;
        let x0 = seeded_prior(
            seed,
            encoded.latent_seq_len,
            mmdit::Config::large_44k_v2().latent_dim,
            &self.device,
        )?;
        self.synthesize_from_features(
            &encoded.clip_feat,
            &encoded.sync_feat,
            &encoded.text_feat,
            &encoded.neg_text_feat,
            &x0,
            cfg,
            steps,
            progress,
            cancel,
        )
    }

    /// Complete this native call with same-attempt execution metadata, retaining its original output.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_with_execution_report(
        &self,
        frames: &[Image],
        src_fps: f32,
        duration: f32,
        prompt: &str,
        negative_prompt: &str,
        steps: usize,
        cfg: f64,
        seed: u64,
        progress: &mut dyn FnMut(Progress),
        cancel: &CancelFlag,
    ) -> AudioResult<candle_audio::execution::CompletedNative<Vec<f32>>> {
        let is_canceled = || cancel.is_cancelled();
        candle_audio::execution::capture_native(
            &descriptor(),
            &is_canceled,
            || {
                self.synthesize(
                    frames,
                    src_fps,
                    duration,
                    prompt,
                    negative_prompt,
                    steps,
                    cfg,
                    seed,
                    &mut |value| candle_audio::execution::callback(|| progress(value)),
                    cancel,
                )
            },
            |value| {
                Some(candle_audio::execution::NativeOutput::pcm(
                    value,
                    SAMPLE_RATE,
                    1,
                ))
            },
        )
    }

    /// The **injectable assembly core** — from already-encoded conditioning features + a prior `x0`,
    /// reconfigure the DiT, run the shared Euler / CFG flow-matching runner, and decode latent →
    /// mel → 44.1 kHz waveform.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_from_features(
        &self,
        clip_feat: &Tensor,     // (1, clip_seq_len, 1024)
        sync_feat: &Tensor,     // (1, sync_seq_len, 768)
        text_feat: &Tensor,     // (1, 77, 1024)
        neg_text_feat: &Tensor, // (1, 77, 1024)
        x0: &Tensor,            // (1, latent_seq_len, 40)
        cfg: f64,
        steps: usize,
        progress: &mut dyn FnMut(Progress),
        cancel: &CancelFlag,
    ) -> AudioResult<Vec<f32>> {
        let latent = denoise_mmdit_ode(
            &self.dit,
            clip_feat,
            sync_feat,
            text_feat,
            neg_text_feat,
            x0,
            cfg,
            steps,
            0,
            progress,
            cancel,
        )?;
        if cancel.is_cancelled() {
            return Err(AudioError::Canceled);
        }
        progress(Progress::Decoding);
        self.decode_latent(&latent, cancel)
    }

    /// Complete this native call with same-attempt execution metadata, retaining its original output.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_from_features_with_execution_report(
        &self,
        clip_feat: &Tensor,     // (1, clip_seq_len, 1024)
        sync_feat: &Tensor,     // (1, sync_seq_len, 768)
        text_feat: &Tensor,     // (1, 77, 1024)
        neg_text_feat: &Tensor, // (1, 77, 1024)
        x0: &Tensor,            // (1, latent_seq_len, 40)
        cfg: f64,
        steps: usize,
        progress: &mut dyn FnMut(Progress),
        cancel: &CancelFlag,
    ) -> AudioResult<candle_audio::execution::CompletedNative<Vec<f32>>> {
        let is_canceled = || cancel.is_cancelled();
        candle_audio::execution::capture_native(
            &descriptor(),
            &is_canceled,
            || {
                candle_audio::execution::unavailable("native MMAudio feature route consumes caller-supplied initial noise without a frozen noise identity");
                self.synthesize_from_features(
                    clip_feat,
                    sync_feat,
                    text_feat,
                    neg_text_feat,
                    x0,
                    cfg,
                    steps,
                    &mut |value| candle_audio::execution::callback(|| progress(value)),
                    cancel,
                )
            },
            |value| {
                Some(candle_audio::execution::NativeOutput::pcm(
                    value,
                    SAMPLE_RATE,
                    1,
                ))
            },
        )
    }
}

/// The five caller-provisioned component sources resolved at [`load`] (epic 13657), held so the heavy
/// 44k pipeline can be built lazily on first `generate`.
struct ComponentSources {
    clip: WeightsSource,
    sync: WeightsSource,
    dit: WeightsSource,
    vae: WeightsSource,
    vocoder: WeightsSource,
}

/// A loaded (lazy) MMAudio 44k generator. The heavy pipeline (CLIP ViT-H + Synchformer +
/// large_44k_v2 MM-DiT + 44k VAE + NVIDIA BigVGAN v2, several GB resident in f32) is built on first
/// use and cached; `load` does no file I/O beyond argument checks.
pub struct MmAudioLarge44kGenerator {
    descriptor: ModelDescriptor,
    loaded_spec: LoadSpec,
    components: ComponentSources,
    pipeline: Mutex<Option<Arc<MmAudio44kPipeline>>>,
}

impl MmAudioLarge44kGenerator {
    fn pipeline(&self) -> gen_core::Result<Arc<MmAudio44kPipeline>> {
        let mut guard = lock_recover(&self.pipeline);
        if let Some(p) = guard.as_ref() {
            return Ok(p.clone());
        }
        let device = candle_audio::default_device()?;
        let c = &self.components;
        let built = Arc::new(MmAudio44kPipeline::from_components(
            &c.clip, &c.sync, &c.dit, &c.vae, &c.vocoder, &device,
        )?);
        *guard = Some(built.clone());
        Ok(built)
    }
}

/// Construct the (lazy) 44k generator from a [`LoadSpec`]. The five checkpoints are provisioned as
/// named [`LoadSpec::components`] — `clip` / `synchformer` / `dit` / `vae` / `vocoder`
/// ([`REQUIRED_COMPONENTS`]) — each required at load via [`require_component`], so a missing component
/// is a **load-time** contract error (epic 13657, sc-13666). `spec.weights` is unused (mmaudio is a
/// pure assembly of the five named components). Unknown component keys, quantization, adapters, and
/// control / IP-adapter overlays are rejected.
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    reject_unknown_components(spec, REQUIRED_COMPONENTS, MODEL_ID)?;
    let clip =
        require_component(spec, "clip", MODEL_ID, "DFN5B-CLIP ViT-H/14 conditioner")?.clone();
    let sync =
        require_component(spec, "synchformer", MODEL_ID, "Synchformer visual encoder")?.clone();
    let dit = require_component(spec, "dit", MODEL_ID, "large_44k_v2 MM-DiT network")?.clone();
    let vae = require_component(spec, "vae", MODEL_ID, "44k mel-VAE decoder")?.clone();
    let vocoder =
        require_component(spec, "vocoder", MODEL_ID, "NVIDIA BigVGAN v2 vocoder")?.clone();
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
    Ok(Box::new(MmAudioLarge44kGenerator {
        descriptor: descriptor(),
        loaded_spec: spec.clone(),
        components: ComponentSources {
            clip,
            sync,
            dit,
            vae,
            vocoder,
        },
        pipeline: Mutex::new(None),
    }))
}

impl Generator for MmAudioLarge44kGenerator {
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
        // Same conditioning/sampling floor as the 16k provider (identical 8 s window + sync segment
        // floor); the 44.1 kHz sample rate is enforced via this descriptor's audio_sample_rates.
        validate_request(&self.descriptor, req)
    }

    fn generate_planned_with_memory_execution(
        &self,
        req: &GenerationRequest,
        plan: &RenderPlan,
        execution: Option<&PreparedMemoryExecution>,
        observer: Option<&mut dyn PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationReport> {
        self.validate(req)?;
        candle_audio::runner::validate_audio_plan_pre_load(
            plan,
            &self.descriptor,
            req,
            &self.loaded_spec,
        )?;
        if req.cancel.is_cancelled() {
            return Err(gen_core::Error::Canceled);
        }
        let frames = video_sync_frames(req)?.ok_or_else(|| {
            gen_core::Error::Msg(format!(
                "{MODEL_ID}: a VideoSync clip is required (video→audio Foley conditions on frames)"
            ))
        })?;
        let fps = req.fps.expect("validate ensured req.fps is present") as f32;
        let clip_secs = frames.len() as f32 / fps;
        let duration = effective_duration(req, clip_secs);
        let steps = req.steps.unwrap_or(DEFAULT_STEPS) as usize;
        let cfg = req.guidance.unwrap_or(DEFAULT_CFG) as f64;
        let negative = req.negative_prompt.clone().unwrap_or_default();

        let pipeline = self.pipeline()?;
        let route_record = route();
        candle_audio::runner::run_audio_render_plan(
            &route_record,
            &self.loaded_spec,
            &self.descriptor,
            req,
            plan,
            execution,
            observer,
            on_progress,
            |progress| {
                pipeline.encode_features(
                    frames,
                    fps,
                    duration,
                    &req.prompt,
                    &negative,
                    progress,
                    &req.cancel,
                )
            },
            |seed, encoded| {
                seeded_prior(
                    seed,
                    encoded.latent_seq_len,
                    mmdit::Config::large_44k_v2().latent_dim,
                    pipeline.device(),
                )
                .map_err(AudioError::from)
            },
            |seed, encoded, x0, progress| {
                denoise_mmdit_ode(
                    &pipeline.dit,
                    &encoded.clip_feat,
                    &encoded.sync_feat,
                    &encoded.text_feat,
                    &encoded.neg_text_feat,
                    &x0,
                    cfg,
                    steps,
                    seed,
                    progress,
                    &req.cancel,
                )
            },
            |_seed, _encoded, latent, _progress| {
                let samples = pipeline.decode_latent(&latent, &req.cancel)?;
                Ok(AudioTrack {
                    samples,
                    sample_rate: SAMPLE_RATE,
                    channels: 1,
                    ..Default::default()
                })
            },
        )
    }

    fn generate_planned_with_execution(
        &self,
        req: &GenerationRequest,
        plan: &RenderPlan,
        execution: Option<&PreparedMemoryExecution>,
        observer: Option<&mut dyn PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<gen_core::generator::CompletedGeneration> {
        candle_audio::execution::capture_planned(self, req, plan, execution, observer, on_progress)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        let plan = compile_render_plan(&self.loaded_spec, req)?
            .ok_or_else(|| gen_core::Error::Unsupported(format!("{MODEL_ID}: no render plan")))?
            .bind_load(&self.loaded_spec);
        let report =
            self.generate_planned_with_memory_execution(req, &plan, None, None, on_progress)?;
        report.output.ok_or_else(|| {
            gen_core::Error::Msg(format!("{MODEL_ID}: render plan produced no audio output"))
        })
    }
}

// Explicit catalog registration for `mmaudio_large_44k` (composed by `candle-audio-catalog`).
candle_audio::register_generators! {
    pub const REGISTRATION = descriptor => load
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_audio::gen_core::{CancelFlag, Conditioning};

    fn foley_frames(n: usize, w: u32, h: u32, seed: u8) -> Vec<Image> {
        (0..n)
            .map(|f| {
                let mut pixels = vec![0u8; (w * h * 3) as usize];
                for (i, p) in pixels.iter_mut().enumerate() {
                    *p = ((i as u32 + f as u32 * 37 + seed as u32 * 101) % 251) as u8;
                }
                Image {
                    width: w,
                    height: h,
                    pixels,
                }
            })
            .collect()
    }

    fn foley_req(frames: Vec<Image>, fps: u32) -> GenerationRequest {
        GenerationRequest {
            prompt: "footsteps on gravel".into(),
            fps: Some(fps),
            seed: Some(7),
            conditioning: vec![Conditioning::VideoSync { frames }],
            ..Default::default()
        }
    }

    #[test]
    fn descriptor_advertises_the_44k_surface() {
        let d = descriptor();
        assert_eq!(d.id, "mmaudio_large_44k");
        assert_eq!(d.family, "mmaudio");
        assert_eq!(d.backend, "candle");
        assert!(matches!(d.modality, Modality::Audio));
        assert_eq!(d.capabilities.audio_sample_rates, [44_100]);
        assert_eq!(d.capabilities.max_audio_duration_secs, Some(8.0));
        assert_eq!(
            d.capabilities.conditioning,
            vec![ConditioningKind::VideoSync]
        );
        assert!(d.capabilities.supports_guidance);
        assert!(d.capabilities.supports_negative_prompt);
        assert_eq!(d.capabilities.max_count, 1);
        assert!(d.capabilities.audio_voices.is_empty());
        // The five named components (epic 13657, sc-13666) — same ids as the 16k provider; pins the
        // input contract so a change is deliberate (CONTRIBUTING.md).
        assert_eq!(
            d.required_components,
            ["clip", "synchformer", "dit", "vae", "vocoder"]
        );
    }

    #[test]
    fn seq_lengths_match_the_44k_reference_config() {
        // 8 s → CONFIG_44K (latent 345, clip 64, sync 192).
        assert_eq!(seq_lengths(8.0), (345, 64, 192));
        // 1 s → latent ceil(43.066) = 44, clip 8, sync 16 (2 segments × 8).
        assert_eq!(seq_lengths(1.0), (44, 8, 16));
        // A short-but-valid clip just above the 0.64 s floor → exactly one sync segment.
        let (_l, _c, sync) = seq_lengths(0.72);
        assert_eq!(sync, 8, "~0.7s is exactly one 16-frame segment");
    }

    /// This provider no longer hand-authors an "effective" licence: its terms are derived from the
    /// five component rows it loads (sc-16663). All this level can assert is that the mapping names
    /// them; `candle-audio-catalog` asserts the derived union itself.
    #[test]
    fn provider_maps_to_its_five_component_rows() {
        let mapping = crate::PROVIDER_COMPONENTS
            .iter()
            .find(|p| p.provider_id == MODEL_ID)
            .expect("the 44k provider maps to components");
        assert_eq!(mapping.components.len(), 5);
        for key in mapping.components {
            assert!(
                crate::COMPONENT_LICENSES
                    .iter()
                    .any(|row| row.component == *key),
                "component {key:?} has no licence row"
            );
        }
    }

    #[test]
    fn validate_gates_the_conditioning_surface() {
        let d = descriptor();
        let ok = foley_req(foley_frames(8, 16, 16, 0), 8);
        assert!(validate_request(&d, &ok).is_ok());
        let short = foley_req(foley_frames(8, 16, 16, 0), 25);
        assert!(validate_request(&d, &short).is_err());
    }

    /// A weights-free [`LoadSpec`] that stages every required component (placeholder paths — `load`
    /// is lazy and reads no file). `weights` is an ignored placeholder.
    fn staged_spec(tmp: &tempfile::TempDir) -> LoadSpec {
        let dir = tmp.path().join("mmaudio-44k-staged");
        LoadSpec::new(WeightsSource::Dir(dir))
            .with_component("clip", WeightsSource::File("/nonexistent/clip.bin".into()))
            .with_component(
                "synchformer",
                WeightsSource::File("/nonexistent/sync.pth".into()),
            )
            .with_component("dit", WeightsSource::File("/nonexistent/dit.pth".into()))
            .with_component("vae", WeightsSource::File("/nonexistent/vae.pth".into()))
            .with_component(
                "vocoder",
                WeightsSource::File("/nonexistent/vocoder.pt".into()),
            )
    }

    #[test]
    fn load_requires_every_component_and_rejects_unsupported_spec_shapes() {
        let tmp = tempfile::tempdir().unwrap();
        // Bare spec (no components) → load fails at the first missing component gate.
        let bare = LoadSpec::new(WeightsSource::Dir(std::env::temp_dir()));
        let err = match load(&bare) {
            Err(e) => e,
            Ok(_) => panic!("bare spec (no components) must fail at load"),
        };
        assert!(err.to_string().contains("clip"), "got: {err}");

        // Every required component staged → load succeeds (lazy; no weight read).
        assert!(load(&staged_spec(&tmp)).is_ok());

        // Quantization is still rejected as Unsupported even with components staged.
        let mut spec = staged_spec(&tmp);
        spec.quantize = Some(gen_core::Quant::Q4);
        assert!(matches!(load(&spec), Err(gen_core::Error::Unsupported(_))));
    }

    #[test]
    fn pre_tripped_cancel_returns_typed_canceled_before_any_heavy_work() {
        let tmp = tempfile::tempdir().unwrap();
        let g = load(&staged_spec(&tmp)).unwrap();
        let flag = CancelFlag::new();
        flag.cancel();
        let mut req = foley_req(foley_frames(8, 16, 16, 0), 8);
        req.cancel = flag;
        let err = g.generate(&req, &mut |_| {}).unwrap_err();
        assert!(matches!(err, gen_core::Error::Canceled));
    }

    #[test]
    fn planned_generate_rejects_mismatched_plan_or_load_spec_before_pipeline_load() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = staged_spec(&tmp);
        let other_spec = staged_spec(&tmp).with_component(
            "dit",
            WeightsSource::File("/nonexistent/other-dit-44k.pth".into()),
        );
        let g = load(&spec).unwrap();
        let req = foley_req(foley_frames(8, 16, 16, 0), 8);
        let mut other_req = foley_req(foley_frames(8, 16, 16, 0), 8);
        other_req.prompt = "ocean waves".into();

        // Mismatched request plan must fail with Unsupported before touching disk/pipeline.
        let mismatched_req_plan = compile_render_plan(&spec, &other_req).unwrap().unwrap();
        let err = g
            .generate_planned_with_memory_execution(
                &req,
                &mismatched_req_plan,
                None,
                None,
                &mut |_| {},
            )
            .unwrap_err();
        assert!(matches!(err, gen_core::Error::Unsupported(_)));

        // Mismatched LoadSpec binding must fail with Unsupported before touching disk/pipeline.
        let mismatched_load_plan = compile_render_plan(&other_spec, &req).unwrap().unwrap();
        let err = g
            .generate_planned_with_memory_execution(
                &req,
                &mismatched_load_plan,
                None,
                None,
                &mut |_| {},
            )
            .unwrap_err();
        assert!(matches!(err, gen_core::Error::Unsupported(_)));
    }
}
