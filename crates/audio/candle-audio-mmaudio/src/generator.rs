//! The **shipping MMAudio video→audio (Foley) generator** (sc-12843, epic sc-12833) — the
//! [`gen_core::Generator`] that assembles this crate's four parity-verified components into one
//! synchronized-soundtrack pipeline and registers into `candle-audio-catalog` under the id
//! **`mmaudio_small_16k`**.
//!
//! ## The pipeline (reference `MMAudio/demo.py` + `eval_utils.generate`)
//!
//! A [`Conditioning::VideoSync`] clip's RGB frames (rate on [`GenerationRequest::fps`]) plus an
//! **optional** text prompt drive:
//!
//! 1. **CLIP visual** ([`crate::clip`]) — frames resampled to 8 fps, encoded per frame → `(1, clip_seq_len, 1024)`.
//! 2. **CLIP text** — `prompt` (may be empty; video-only Foley is first-class) → `(1, 77, 1024)`.
//! 3. **Synchformer** ([`crate::sync`]) — frames resampled to 25 fps, windowed into 16-frame /
//!    step-8 segments → `(1, sync_seq_len, 768)` frame-aligned sync features.
//! 4. **MM-DiT** ([`crate::mmdit`]) — the Euler-25 / CFG-4.5 flow-matching sampler seeded by
//!    `req.seed`, from a Gaussian prior → `(1, latent_seq_len, 20)` audio latents. The negative/CFG
//!    branch's text is `encode_text(negative_prompt)` (default `""`), faithful to the reference.
//! 5. **16k decoder** ([`crate::output`]) — latent → mel (VAE) → 16 kHz waveform (BigVGAN) → one mono
//!    [`AudioTrack`].
//!
//! ## Duration (variable, ≤ 8 s — the trained window)
//!
//! MMAudio's `SequenceConfig` derives every sequence length from the clip duration, and `demo.py`
//! sets `duration = min(--duration, video_length)` before `net.update_seq_lengths(...)`. This provider
//! mirrors that: the effective duration is `min(req.audio.target_duration ?? 8 s, clip_length, 8 s)`,
//! then [`mmdit::MmAudioDit::update_seq_lengths`] rebuilds the length-dependent RoPE / upsample tensors so a
//! 1 s clip renders ~1 s of audio (not a fixed 8 s block). A `target_duration` above the trained 8 s
//! window is rejected by the shared audio floor; a clip too short for one Synchformer segment
//! (< 0.64 s) is a typed [`gen_core::Error::Msg`].

use std::sync::{Arc, Mutex};

use candle_audio::candle_core::{Device, Result as CResult, Tensor};
use candle_audio::gen_core::{
    self, reject_unknown_components, require_component, AudioPassPricing, AudioPassSpec,
    AudioScheduleDirection, AudioStream, AudioTrack, CancelFlag, Conditioning, ConditioningKind,
    GenerationOutput, GenerationReport, GenerationRequest, Generator, Image, LoadSpec, Modality,
    ModelDescriptor, PhaseObserver, PreparedMemoryExecution, Progress, RenderPlan, StepSupport,
    WeightsSource,
};
use candle_audio::runner::{run_tensor_flow_euler, EulerUpdateOp, FlowMatchSchedule};
use candle_audio::{AudioError, Result as AudioResult};
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

use crate::clip::{self, DfnClipEncoder};
use crate::output::{AudioDecoder16k, SAMPLE_RATE as OUT_SAMPLE_RATE};
use crate::sync::SynchformerVisualEncoder;
use crate::{mmdit, model, preprocess};
pub(crate) use candle_audio::lock_recover;

/// Registry id (the SceneWorks worker routes `payload.model` to this exact id). The 44.1 kHz
/// quality-ceiling sibling is [`crate::generator_44k`]'s `mmaudio_large_44k` (sc-13441).
pub const MODEL_ID: &str = "mmaudio_small_16k";

/// Provider family.
pub const FAMILY: &str = "mmaudio";

/// Native output sample rate (Hz) — the 16k output path.
pub const SAMPLE_RATE: u32 = OUT_SAMPLE_RATE as u32;

/// The trained latent window (`CONFIG_16K.duration`), and the longest clip this model synthesizes.
pub const MAX_DURATION_SECS: f32 = 8.0;

/// The default duration cap when a request supplies none — the reference `demo.py --duration` default.
pub const DEFAULT_DURATION_SECS: f32 = 8.0;

/// Shortest renderable duration: one Synchformer segment is `16 / 25 fps = 0.64 s`, below which the
/// sync stream has no full 16-frame window. Set just above the algebraic 0.64 s so the reference's
/// own `int(duration * 25)` truncation (0.64 × 25 = 15.999… → 15 frames in both Python and Rust) can
/// never collapse the window to zero segments at the boundary.
pub const MIN_DURATION_SECS: f32 = 0.68;

/// CLIP / Synchformer sampling rates (frames per second) — the reference `_CLIP_FPS` / `_SYNC_FPS`.
pub(crate) const CLIP_FPS: f32 = 8.0;
pub(crate) const SYNC_FPS: f32 = 25.0;

/// Default Euler flow-matching steps and CFG strength (reference defaults).
pub const DEFAULT_STEPS: u32 = mmdit::NUM_STEPS as u32;
pub const DEFAULT_CFG: f32 = mmdit::CFG_STRENGTH as f32;

/// Largest solver step count accepted — a finer ladder than a few hundred Euler steps only adds cost.
pub const MAX_STEPS: u32 = 500;

/// Recommended CFG guidance range: 1.0 turns guidance off (single forward per step); the reference default is 4.5.
pub const GUIDANCE_RANGE: (f32, f32) = (1.0, 20.0);

/// Prompt language the CLIP text tower was trained on (English; the prompt is advisory and optional).
pub const LANGUAGES: &[&str] = &["en"];

/// The five named model components (epic 13657) `mmaudio_small_16k` requires, provisioned by the
/// caller in [`LoadSpec::components`] and read at [`load`] via [`require_component`]. The composite
/// assembles five checkpoints across two repos: `clip` (the DFN5B-CLIP ViT-H/14 conditioner, from
/// `apple/DFN5B-CLIP-ViT-H-14-378`) and `synchformer` / `dit` / `vae` / `vocoder` (the Synchformer
/// visual encoder, the small_16k MM-DiT, the 16k mel-VAE, and the 16k BigVGAN vocoder, all from
/// `hkchengrex/MMAudio`). Advertised weights-free on the descriptor so a consumer knows what to stage.
pub const REQUIRED_COMPONENTS: &[&str] = &["clip", "synchformer", "dit", "vae", "vocoder"];

/// Primary typed route declaration for MMAudio 16 kHz video→audio Foley (`REG-1`, `AP5`).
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
                "mmaudio_small_16k_mmdit",
            )),
            latent_codec: gen_core::LatentCodecDeclaration {
                codec_id: Some("mmaudio_mel_vae_bigvgan_16k"),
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
                        ["mmaudio_small_16k_mmdit"],
                        false,
                    ),
                    gen_core::ResidencyPhaseNode::new(
                        gen_core::ResidencyPhaseKind::Decode,
                        ["mmaudio_mel_vae_16k", "bigvgan_16k"],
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
            .with_memory_registration(crate::weight_plan::MEMORY_REGISTRATION_16K),
    }
}

/// Shared pre-load [`RenderPlan`] compiler for both `mmaudio_small_16k` and `mmaudio_large_44k`
/// (`SW-7019`).
pub(crate) fn compile_mmaudio_render_plan(
    desc: &ModelDescriptor,
    req: &GenerationRequest,
    sample_rate: u32,
    latent_channels: u32,
    seq_lengths_fn: fn(f32) -> (usize, usize, usize),
) -> gen_core::Result<Option<RenderPlan>> {
    validate_request(desc, req)?;
    let frames = video_sync_frames(req)?.ok_or_else(|| {
        gen_core::Error::Msg(format!(
            "{}: a VideoSync clip is required (video→audio Foley conditions on frames)",
            desc.id
        ))
    })?;
    let fps = req.fps.ok_or_else(|| {
        gen_core::Error::Msg(format!(
            "{}: a VideoSync clip requires a frame rate on req.fps",
            desc.id
        ))
    })? as f32;
    let clip_secs = frames.len() as f32 / fps;
    let duration = effective_duration(req, clip_secs);
    let (latent_frames, _clip_seq_len, _sync_seq_len) = seq_lengths_fn(duration);
    let steps = req.steps.unwrap_or(DEFAULT_STEPS) as usize;
    let cfg = req.guidance.unwrap_or(DEFAULT_CFG);
    let schedule = FlowMatchSchedule::ascending_unit(steps);
    let stream = AudioStream {
        sample_rate,
        channels: 1,
        latent_frames: latent_frames.max(1),
        latent_channels,
        output_duration_secs: duration,
        denoised_duration_secs: duration,
    };
    let cfg_branches = if (cfg as f64) < 1.0 { 1 } else { 2 };
    let pricing = AudioPassPricing::flow_euler(steps, cfg_branches, &stream)?;
    let plan = RenderPlan::audio(
        desc,
        req,
        AudioPassSpec {
            sampler: "mmaudio-euler",
            scheduler: "uniform-ode",
            direction: AudioScheduleDirection::Ascending,
            sigmas: schedule.sigmas_f32(),
            executed_steps: steps,
            guidance: cfg,
            stream,
            pricing,
        },
    )?;
    Ok(Some(plan))
}

/// Pre-load [`RenderPlan`] compiler for `mmaudio_small_16k` (`SW-7019`).
pub fn compile_render_plan(
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> gen_core::Result<Option<RenderPlan>> {
    Ok(compile_mmaudio_render_plan(
        &descriptor(),
        req,
        SAMPLE_RATE,
        mmdit::Config::small_16k().latent_dim as u32,
        seq_lengths,
    )?
    .map(|plan| plan.bind_load(spec)))
}

/// MMAudio's identity + capabilities — computed from `route` without loading weights.
pub fn descriptor() -> ModelDescriptor {
    route().compute_descriptor()
}

/// The single `VideoSync` clip carried by a request, or `None` — factored out so `validate`/`generate`
/// agree on the extraction. More than one `VideoSync` is rejected (the model conditions on one clip).
pub(crate) fn video_sync_frames(req: &GenerationRequest) -> gen_core::Result<Option<&[Image]>> {
    let mut found: Option<&[Image]> = None;
    for c in &req.conditioning {
        if let Conditioning::VideoSync { frames } = c {
            if found.is_some() {
                return Err(gen_core::Error::Msg(format!(
                    "{MODEL_ID}: more than one VideoSync clip supplied — condition on a single clip"
                )));
            }
            found = Some(frames);
        }
    }
    Ok(found)
}

/// Capability-driven request validation, factored out for weightless unit tests. Shared audio floor
/// (which gates un-advertised/empty `VideoSync`, the duration range, sample rate, language, …) plus
/// this model's own sampling-knob and clip-length bounds.
pub(crate) fn validate_request(
    desc: &ModelDescriptor,
    req: &GenerationRequest,
) -> gen_core::Result<()> {
    let id = desc.id;
    let caps = &desc.capabilities;
    // The shared floor first: un-advertised or empty VideoSync, out-of-range duration/rate/language,
    // and every audio-shaped cross-check. Prompt is OPTIONAL for Foley, so no empty-prompt gate.
    caps.validate_request_audio(id, req)?;

    if let Some(steps) = req.steps {
        if steps == 0 || steps > MAX_STEPS {
            return Err(gen_core::Error::Msg(format!(
                "{id}: steps {steps} outside 1..={MAX_STEPS} (the Euler flow-matching ladder; \
                 default {DEFAULT_STEPS})"
            )));
        }
    }
    // The shared floor checks finite guidance. Recommendations remain defaults rather than
    // hard bounds; the existing sampler retains its CFG-off semantics below unit guidance.

    // The clip must carry a frame rate (the reference derives every length from fps; the variant
    // deliberately does not duplicate it — it rides req.fps) and enough frames for one sync segment.
    let frames = video_sync_frames(req)?;
    if let Some(frames) = frames {
        let fps = req.fps.ok_or_else(|| {
            gen_core::Error::Msg(format!(
                "{id}: a VideoSync clip requires a frame rate on req.fps (the clip's fps)"
            ))
        })?;
        if fps == 0 {
            return Err(gen_core::Error::Msg(format!("{id}: req.fps must be > 0")));
        }
        let clip_secs = frames.len() as f32 / fps as f32;
        let duration = effective_duration(req, clip_secs);
        if duration < MIN_DURATION_SECS {
            return Err(gen_core::Error::Msg(format!(
                "{id}: the clip is {clip_secs:.3}s (effective {duration:.3}s) but MMAudio needs at \
                 least {MIN_DURATION_SECS:.2}s of video for one Synchformer segment (16 frames @ 25 fps)"
            )));
        }
        // Uniform frame geometry (the encoders resize per frame, but a zero-sized frame is malformed).
        // The byte count is computed in `usize` with checked arithmetic (sc-27266): an unchecked
        // `u32` product wraps for e.g. 65536x65536, letting a short buffer pass and panic later.
        if let Some(bad) = frames.iter().find(|f| {
            f.width == 0 || f.height == 0 || rgb_len(f.width, f.height) != Some(f.pixels.len())
        }) {
            return Err(gen_core::Error::Msg(format!(
                "{id}: a VideoSync frame is malformed ({}x{}, {} bytes; expected w*h*3)",
                bad.width,
                bad.height,
                bad.pixels.len()
            )));
        }
    }
    Ok(())
}

/// The RGB8 byte length of a `width x height` frame, or `None` if it does not fit in `usize`.
pub(crate) fn rgb_len(width: u32, height: u32) -> Option<usize> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(3))
}

/// The effective render duration: `min(target ?? default, clip_length, trained 8 s window)` — the
/// port of `demo.py`'s `duration = min(--duration, video_length)` capped by the trained latent window.
pub(crate) fn effective_duration(req: &GenerationRequest, clip_secs: f32) -> f32 {
    let cap = req
        .audio
        .as_ref()
        .and_then(|a| a.target_duration)
        .unwrap_or(DEFAULT_DURATION_SECS);
    cap.min(clip_secs).min(MAX_DURATION_SECS)
}

/// The `(latent_seq_len, clip_seq_len, sync_seq_len)` for a duration — the port of `SequenceConfig`
/// (`sequence_config.py`) for the 16k config (`sampling_rate=16000`, `spectrogram_frame_rate=256`,
/// `latent_downsample_rate=2`, `clip_frame_rate=8`, `sync_frame_rate=25`, 16-frame / step-8 segments,
/// `sync_downsample_rate=2`).
pub(crate) fn seq_lengths(duration: f32) -> (usize, usize, usize) {
    let duration = duration as f64;
    let latent = (duration * 16000.0 / 256.0 / 2.0).ceil() as usize; // ceil(duration * 31.25)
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

/// A borrowed RGB view over one caller frame's pixel buffer (no copy).
pub(crate) type FrameView<'a> = image::ImageBuffer<image::Rgb<u8>, &'a [u8]>;

/// The source frame index nearest output frame `i` at `dst_fps`, clamped to the last of `n` frames.
fn nearest_source_index(i: usize, src_fps: f32, dst_fps: f32, n: usize) -> usize {
    let t = i as f32 / dst_fps;
    let src = (t * src_fps).round() as usize;
    src.min(n - 1)
}

/// Nearest-frame temporal resample of `frames` (captured at `src_fps`) to `count` frames at `dst_fps`,
/// sampling the first `count / dst_fps` seconds — the analogue of the reference's per-fps video decode.
///
/// Returns borrowed views (sc-27364): a source frame picked several times is shared, not copied, so
/// the clip + sync resamples no longer hold one full-resolution RGB copy per output frame. No frames,
/// or a frame whose buffer is not `w*h*3`, is a typed error rather than a panic (sc-27266).
pub(crate) fn resample_frames(
    frames: &[Image],
    src_fps: f32,
    dst_fps: f32,
    count: usize,
) -> AudioResult<Vec<FrameView<'_>>> {
    let n = frames.len();
    if n == 0 {
        return Err(AudioError::Msg(
            "mmaudio: no VideoSync frames to resample".into(),
        ));
    }
    (0..count)
        .map(|i| {
            let src = nearest_source_index(i, src_fps, dst_fps, n);
            let f = &frames[src];
            FrameView::from_raw(f.width, f.height, f.pixels.as_slice()).ok_or_else(|| {
                AudioError::Msg(format!(
                    "mmaudio: VideoSync frame {src} is malformed ({}x{}, {} bytes; expected w*h*3)",
                    f.width,
                    f.height,
                    f.pixels.len()
                ))
            })
        })
        .collect()
}

/// The assembled MMAudio synthesis pipeline: the two conditioners + the MM-DiT + the 16k decoder,
/// all resident on one device. The DiT is behind a `Mutex` because each request reconfigures its
/// sequence lengths ([`mmdit::MmAudioDit::update_seq_lengths`]) for the clip's duration.
pub struct MmAudioPipeline {
    clip: DfnClipEncoder,
    sync: SynchformerVisualEncoder,
    dit: Mutex<mmdit::MmAudioDit>,
    decoder: AudioDecoder16k,
    device: Device,
}

/// Encoded visual + text + sync conditioning bundle shared by both MMAudio 16k and 44k pipelines.
pub(crate) struct EncodedMmAudioFeatures {
    pub(crate) latent_seq_len: usize,
    pub(crate) clip_feat: Tensor,
    pub(crate) sync_feat: Tensor,
    pub(crate) text_feat: Tensor,
    pub(crate) neg_text_feat: Tensor,
}

/// Shared CLIP visual/text + Synchformer feature extraction used by both 16k and 44k pipelines.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_mmaudio_features(
    clip: &DfnClipEncoder,
    sync: &SynchformerVisualEncoder,
    device: &Device,
    frames: &[Image],
    src_fps: f32,
    duration: f32,
    prompt: &str,
    negative_prompt: &str,
    seq_lengths_fn: fn(f32) -> (usize, usize, usize),
    on_progress: &mut dyn FnMut(Progress),
    cancel: &CancelFlag,
) -> AudioResult<EncodedMmAudioFeatures> {
    let (latent_seq_len, clip_seq_len, sync_seq_len) = seq_lengths_fn(duration);

    let clip_rgb = resample_frames(frames, src_fps, CLIP_FPS, clip_seq_len)?;
    let sync_rgb_count = (duration * SYNC_FPS).floor() as usize;
    let sync_rgb = resample_frames(frames, src_fps, SYNC_FPS, sync_rgb_count)?;

    let clip_input = clip::frames_to_clip_input(&clip_rgb, device)?;
    let clip_feat = clip.encode_image(&clip_input)?.unsqueeze(0)?;

    let (text_feat, neg_text_feat) = gen_core::with_prompt_encoding(on_progress, || {
        let encode_text = |text: &str| -> AudioResult<Tensor> {
            let row = clip::tokenize_str(text).to_vec();
            let tokens = clip::tokenize(&[row], device)?;
            Ok(clip.encode_text(&tokens)?)
        };
        let text_feat = encode_text(prompt)?;
        let neg_text_feat = encode_text(negative_prompt)?;
        Ok::<_, AudioError>((text_feat, neg_text_feat))
    })?;
    if cancel.is_cancelled() {
        return Err(AudioError::Canceled);
    }

    let segments = preprocess::frames_to_segments(&sync_rgb, device)?;
    let feat = sync.encode(&segments)?;
    let (s, per_seg, d) = feat.dims3()?;
    let sync_feat = feat.reshape((1, s * per_seg, d))?;

    check_seq(&clip_feat, 1, clip_seq_len, "clip")?;
    check_seq(&sync_feat, 1, sync_seq_len, "sync")?;

    Ok(EncodedMmAudioFeatures {
        latent_seq_len,
        clip_feat,
        sync_feat,
        text_feat,
        neg_text_feat,
    })
}

/// Shared MM-DiT Euler/CFG flow-matching ODE driver for BOTH `mmaudio_small_16k` and
/// `mmaudio_large_44k` (`SW-7019`, `AP9`, `MIG-2`), routed through `candle_audio::runner`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn denoise_mmdit_ode(
    dit_lock: &Mutex<mmdit::MmAudioDit>,
    clip_feat: &Tensor,
    sync_feat: &Tensor,
    text_feat: &Tensor,
    neg_text_feat: &Tensor,
    x0: &Tensor,
    cfg: f64,
    steps: usize,
    seed: u64,
    on_progress: &mut dyn FnMut(Progress),
    cancel: &CancelFlag,
) -> AudioResult<Tensor> {
    let latent_seq_len = x0.dim(1)?;
    let clip_seq_len = clip_feat.dim(1)?;
    let sync_seq_len = sync_feat.dim(1)?;

    let mut dit = lock_recover(dit_lock);
    dit.update_seq_lengths(latent_seq_len, clip_seq_len, sync_seq_len)
        .map_err(AudioError::from)?;

    let cond = dit
        .preprocess_conditions(clip_feat, sync_feat, text_feat)
        .map_err(AudioError::from)?;
    let empty = dit
        .empty_conditions_with_text(1, neg_text_feat)
        .map_err(AudioError::from)?;

    candle_audio::execution::runtime(x0.device(), x0.dtype());
    candle_audio::execution::sampling(
        "mmaudio-euler",
        candle_audio::execution::json!({"cfg_bits": cfg.to_bits(), "steps": steps}),
    );
    candle_audio::execution::policy(
        "conditioning",
        candle_audio::execution::json!({
            "latent_shape": x0.dims(),
            "clip_shape": clip_feat.dims(),
            "sync_shape": sync_feat.dims(),
            "text_shape": text_feat.dims(),
        }),
    );

    let schedule = FlowMatchSchedule::ascending_unit(steps);
    let evals_per_step = if cfg < 1.0 { 1 } else { 2 };
    let (x, _state) = run_tensor_flow_euler(
        "mmaudio_ode_euler",
        "mmaudio-euler",
        &schedule,
        EulerUpdateOp::MulDt,
        evals_per_step,
        x0.clone(),
        seed,
        cancel,
        on_progress,
        |_i, cur, t, _cancel| {
            let step_cfg = candle_audio::runner::active_chained_audio_guidance()
                .map(f64::from)
                .unwrap_or(cfg);
            cfg_flow(&dit, cur, t, &cond, &empty, step_cfg)
        },
    )?;
    dit.unnormalize(&x).map_err(AudioError::from)
}

impl MmAudioPipeline {
    /// Load all five components from their individually-provisioned [`WeightsSource`]s (epic 13657) —
    /// `clip` / `synchformer` / `dit` / `vae` / `vocoder`, staged by the caller in
    /// [`LoadSpec::components`] and validated at [`load`]. Each component struct already loads from a
    /// single checkpoint file (or a per-repo snapshot dir it probes); there is no assembled snapshot
    /// directory anymore (sc-13666).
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
        let dit = mmdit::load(dit_src, device)?;
        let decoder = AudioDecoder16k::load(vae_src, vocoder_src, device)?;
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
        // The VAE consumes (B, latent_dim, N); the DiT emits (B, N, latent_dim) (reference decode()
        // transposes before the VAE).
        let latent = latent.transpose(1, 2)?.contiguous()?;
        let wav = self
            .decoder
            .latent_to_waveform(&latent)
            .map_err(AudioError::from)?; // (1, 1, S)
        Ok(wav.flatten_all()?.to_vec1()?)
    }

    /// Encode the frames + prompt, reconfigure the DiT for the clip's duration, run the Euler /
    /// CFG sampler from a `seed`-seeded Gaussian prior, and decode to a 16 kHz waveform.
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
            mmdit::Config::small_16k().latent_dim,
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

    /// The **injectable assembly core** (the sc-12843 wiring): from already-encoded conditioning
    /// features + a prior `x0`, reconfigure the DiT to the features' sequence lengths, run the
    /// shared Euler / CFG flow-matching runner, and decode latent → mel → 16 kHz waveform.
    #[allow(clippy::too_many_arguments)]
    pub fn synthesize_from_features(
        &self,
        clip_feat: &Tensor,     // (1, clip_seq_len, 1024)
        sync_feat: &Tensor,     // (1, sync_seq_len, 768)
        text_feat: &Tensor,     // (1, 77, 1024)
        neg_text_feat: &Tensor, // (1, 77, 1024)
        x0: &Tensor,            // (1, latent_seq_len, 20)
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
        x0: &Tensor,            // (1, latent_seq_len, 20)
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

/// One CFG-combined flow at scalar timestep `t` (reference `ode_wrapper`): `cfg·v(cond) + (1−cfg)·v(empty)`,
/// or the active chained-pass [`gen_core::guidance::GuidanceOperator`] (e.g. `cfg_zero_star`)
/// dispatched through `candle_audio::runner::combine_active_audio_guidance` (`SW-7051`).
pub(crate) fn cfg_flow(
    dit: &mmdit::MmAudioDit,
    latent: &Tensor,
    t: f64,
    cond: &mmdit::Conditions,
    empty: &mmdit::Conditions,
    cfg: f64,
) -> AudioResult<Tensor> {
    let active_op = candle_audio::runner::active_audio_pass_guidance_operator();
    let non_plain_op = active_op.filter(|&op| op != gen_core::guidance::GuidanceOperator::PlainCfg);
    let bs = latent.dim(0)?;
    let tvec = Tensor::full(t as f32, (bs,), dit.device())?;
    if cfg < 1.0 {
        if let Some(op) = non_plain_op {
            return Err(AudioError::from(gen_core::Error::Unsupported(format!(
                "mmaudio: guidance_operator {:?} requires CFG guidance >= 1.0 (got {cfg})",
                op.name()
            ))));
        }
        return dit
            .predict_flow(latent, &tvec, cond)
            .map_err(AudioError::from);
    }
    let vc = dit.predict_flow(latent, &tvec, cond)?;
    let ve = dit.predict_flow(latent, &tvec, empty)?;
    if non_plain_op.is_some() {
        return candle_audio::runner::combine_active_audio_guidance(
            gen_core::guidance::GuidanceOperator::PlainCfg,
            &vc,
            Some(&ve),
            gen_core::guidance::GuidanceCombineParams::new(cfg as f32, vc.dims()),
        );
    }
    ((vc * cfg)? + (ve * (1.0 - cfg))?).map_err(AudioError::from)
}

/// A `seed`-seeded standard-Gaussian prior `(1, latent_seq_len, latent_dim)` — deterministic
/// run-to-run (the reproducibility law). Not byte-identical to torch's RNG; the parity harness injects
/// torch's dumped prior for the tight comparison.
pub(crate) fn seeded_prior(
    seed: u64,
    latent_seq_len: usize,
    latent_dim: usize,
    dev: &Device,
) -> CResult<Tensor> {
    let mut rng = StdRng::seed_from_u64(candle_audio::execution::seed(
        "mmaudio/generator.rs",
        "rand-0.9-StdRng",
        seed,
    ));
    let n = latent_seq_len * latent_dim;
    let data: Vec<f32> = (0..n).map(|_| StandardNormal.sample(&mut rng)).collect();
    Tensor::from_vec(data, (1, latent_seq_len, latent_dim), dev)
}

pub(crate) fn check_seq(t: &Tensor, batch: usize, seq: usize, name: &str) -> AudioResult<()> {
    let d = t.dims();
    if d.first() != Some(&batch) || d.get(1) != Some(&seq) {
        return Err(AudioError::Msg(format!(
            "{MODEL_ID}: {name} feature shape {d:?} does not match derived ({batch}, {seq}, …)"
        )));
    }
    Ok(())
}

/// The five caller-provisioned component sources resolved at [`load`] (epic 13657), held so the heavy
/// pipeline can be built lazily on first `generate`. Each is a [`LoadSpec::components`] entry validated
/// by [`require_component`] before this struct is constructed.
struct ComponentSources {
    clip: WeightsSource,
    sync: WeightsSource,
    dit: WeightsSource,
    vae: WeightsSource,
    vocoder: WeightsSource,
}

/// A loaded (lazy) MMAudio generator. The heavy pipeline (CLIP ViT-H + Synchformer + MM-DiT + VAE +
/// BigVGAN, several GB resident in f32) is built on first use and cached; `load` does no file I/O
/// beyond argument checks (the sibling providers' lazy-load discipline).
pub struct MmAudioGenerator {
    descriptor: ModelDescriptor,
    loaded_spec: LoadSpec,
    components: ComponentSources,
    pipeline: Mutex<Option<Arc<MmAudioPipeline>>>,
}

impl MmAudioGenerator {
    fn pipeline(&self) -> gen_core::Result<Arc<MmAudioPipeline>> {
        let mut guard = lock_recover(&self.pipeline);
        if let Some(p) = guard.as_ref() {
            return Ok(p.clone());
        }
        let device = candle_audio::default_device()?;
        let c = &self.components;
        let built = Arc::new(MmAudioPipeline::from_components(
            &c.clip, &c.sync, &c.dit, &c.vae, &c.vocoder, &device,
        )?);
        *guard = Some(built.clone());
        Ok(built)
    }
}

/// Construct the (lazy) generator from a [`LoadSpec`]. The five checkpoints are provisioned as named
/// [`LoadSpec::components`] — `clip` / `synchformer` / `dit` / `vae` / `vocoder`
/// ([`REQUIRED_COMPONENTS`]) — each required at load via [`require_component`], so a missing component
/// is a **load-time** contract error rather than a mid-render surprise (epic 13657, sc-13666). There
/// is no assembled snapshot directory: `spec.weights` is unused (mmaudio is a pure assembly of the
/// five named components). Unrecognized component keys, quantization, adapters, and control /
/// IP-adapter overlays are rejected — refusing is more honest than silently dropping.
pub fn load(spec: &LoadSpec) -> gen_core::Result<Box<dyn Generator>> {
    reject_unknown_components(spec, REQUIRED_COMPONENTS, MODEL_ID)?;
    let clip =
        require_component(spec, "clip", MODEL_ID, "DFN5B-CLIP ViT-H/14 conditioner")?.clone();
    let sync =
        require_component(spec, "synchformer", MODEL_ID, "Synchformer visual encoder")?.clone();
    let dit = require_component(spec, "dit", MODEL_ID, "small_16k MM-DiT network")?.clone();
    let vae = require_component(spec, "vae", MODEL_ID, "16k mel-VAE decoder")?.clone();
    let vocoder = require_component(spec, "vocoder", MODEL_ID, "16k BigVGAN vocoder")?.clone();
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
    Ok(Box::new(MmAudioGenerator {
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

impl Generator for MmAudioGenerator {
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
                    mmdit::Config::small_16k().latent_dim,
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

// Explicit catalog registration for `mmaudio_small_16k` (composed by `candle-audio-catalog`).
candle_audio::register_generators! {
    pub const REGISTRATION = descriptor => load
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_audio::gen_core::{AudioParams, CancelFlag};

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

    /// sc-27364: the borrowed resample picks the same nearest source frame as the old owned copy
    /// and aliases its pixel buffer instead of cloning it.
    #[test]
    fn resample_frames_borrows_the_nearest_source_frame() {
        let frames = foley_frames(10, 4, 2, 3);
        let views = resample_frames(&frames, 10.0, 25.0, 25).unwrap();
        assert_eq!(views.len(), 25);
        for (i, view) in views.iter().enumerate() {
            let expected = ((i as f32 / 25.0) * 10.0).round() as usize;
            let src = &frames[expected.min(frames.len() - 1)];
            assert_eq!(view.dimensions(), (src.width, src.height));
            assert!(
                std::ptr::eq(view.as_raw().as_ptr(), src.pixels.as_ptr()),
                "frame {i}"
            );
        }
        // Past the source's end the last frame is reused.
        let views = resample_frames(&frames, 10.0, 8.0, 16).unwrap();
        assert!(std::ptr::eq(
            views[15].as_raw().as_ptr(),
            frames[9].pixels.as_ptr()
        ));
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
    fn descriptor_advertises_the_video_to_audio_surface() {
        let d = descriptor();
        assert_eq!(d.id, "mmaudio_small_16k");
        assert_eq!(d.family, "mmaudio");
        assert_eq!(d.backend, "candle");
        assert!(matches!(d.modality, Modality::Audio));
        assert_eq!(d.capabilities.audio_sample_rates, [16_000]);
        assert_eq!(d.capabilities.max_audio_duration_secs, Some(8.0));
        assert_eq!(
            d.capabilities.conditioning,
            vec![ConditioningKind::VideoSync]
        );
        assert!(d.capabilities.supports_guidance);
        assert!(d.capabilities.supports_negative_prompt);
        assert!(!d.capabilities.supports_streaming);
        assert!(!d.capabilities.supports_multi_speaker);
        assert_eq!(d.capabilities.max_count, 1);
        assert!(d.capabilities.audio_voices.is_empty());
        // The five named components (epic 13657, sc-13666) the caller must provision — pins the input
        // contract so a change to the component surface is deliberate (CONTRIBUTING.md).
        assert_eq!(
            d.required_components,
            ["clip", "synchformer", "dit", "vae", "vocoder"]
        );
    }

    #[test]
    fn seq_lengths_match_the_reference_config() {
        // 8 s → the CONFIG_16K assertions (latent 250, clip 64, sync 192).
        assert_eq!(seq_lengths(8.0), (250, 64, 192));
        // 1 s (the testkit clip) → latent 32, clip 8, sync 16 (2 segments × 8).
        assert_eq!(seq_lengths(1.0), (32, 8, 16));
        // A short-but-valid clip just above the 0.64 s floor → exactly one sync segment (8 tokens).
        let (_l, _c, sync) = seq_lengths(0.72);
        assert_eq!(sync, 8, "~0.7s is exactly one 16-frame segment");
    }

    #[test]
    fn validate_gates_the_conditioning_and_sampling_surface() {
        let d = descriptor();
        // An in-surface clip (8 frames @ 8 fps = 1 s) passes.
        let ok = foley_req(foley_frames(8, 16, 16, 0), 8);
        assert!(
            validate_request(&d, &ok).is_ok(),
            "valid Foley clip must pass"
        );

        // Un-advertised conditioning is the shared floor's job, but a too-short clip is ours: 8 frames
        // @ 25 fps = 0.32 s < 0.64 s (one segment) → typed Msg.
        let short = foley_req(foley_frames(8, 16, 16, 0), 25);
        assert!(
            validate_request(&d, &short).is_err(),
            "sub-segment clip rejected"
        );

        // Missing fps on a VideoSync clip → Msg.
        let mut no_fps = foley_req(foley_frames(8, 16, 16, 0), 8);
        no_fps.fps = None;
        assert!(
            validate_request(&d, &no_fps).is_err(),
            "VideoSync needs req.fps"
        );

        // Out-of-range sampling knobs.
        let mut bad_steps = foley_req(foley_frames(8, 16, 16, 0), 8);
        bad_steps.steps = Some(MAX_STEPS + 1);
        assert!(validate_request(&d, &bad_steps).is_err());
        let mut bad_cfg = foley_req(foley_frames(8, 16, 16, 0), 8);
        bad_cfg.guidance = Some(0.5);
        assert!(validate_request(&d, &bad_cfg).is_ok());
        bad_cfg.guidance = Some(101.5);
        assert!(validate_request(&d, &bad_cfg).is_ok());
        bad_cfg.guidance = Some(f32::NAN);
        assert!(validate_request(&d, &bad_cfg).is_err());

        // Duration above the trained 8 s window → rejected by the shared floor.
        let mut long = foley_req(foley_frames(80, 16, 16, 0), 8);
        long.audio = Some(AudioParams {
            target_duration: Some(9.0),
            ..Default::default()
        });
        assert!(validate_request(&d, &long).is_err(), "target > 8s rejected");

        // Empty prompt is allowed (video-only Foley is first-class).
        let mut empty_prompt = foley_req(foley_frames(8, 16, 16, 0), 8);
        empty_prompt.prompt = String::new();
        assert!(validate_request(&d, &empty_prompt).is_ok());
    }

    #[test]
    fn validate_rejects_frames_whose_byte_count_overflows_u32() {
        // sc-27266: 65536 * 65536 * 3 wraps to 0 in u32, so an empty buffer used to pass validation
        // (release) or panic in the multiply (debug), then panic in `resample_frames`.
        let d = descriptor();
        let huge = Image {
            width: 65536,
            height: 65536,
            pixels: Vec::new(),
        };
        let req = foley_req(vec![huge; 8], 8);
        let err = validate_request(&d, &req).expect_err("overflowing frame geometry rejected");
        assert!(err.to_string().contains("malformed"), "{err}");
        // A frame whose u32 product wraps to a small non-zero value is rejected too.
        let wrapped = Image {
            width: 0x8000_0001,
            height: 2,
            pixels: vec![0; 6],
        };
        assert!(validate_request(&d, &foley_req(vec![wrapped; 8], 8)).is_err());
        assert_eq!(rgb_len(65536, 65536), Some(65536 * 65536 * 3));
    }

    #[test]
    fn resample_frames_returns_a_typed_error_for_a_malformed_frame() {
        let bad = Image {
            width: 4,
            height: 4,
            pixels: vec![0; 5],
        };
        assert!(resample_frames(&[bad], 8.0, 8.0, 2).is_err());
        assert!(resample_frames(&[], 8.0, 8.0, 2).is_err());
        let frames = foley_frames(2, 4, 4, 0);
        let ok = resample_frames(&frames, 8.0, 8.0, 3).unwrap();
        assert_eq!(ok.len(), 3);
    }

    #[test]
    fn effective_duration_caps_by_target_clip_and_window() {
        // No target → capped by clip length (2 s here) then the 8 s window.
        let r = foley_req(foley_frames(16, 16, 16, 0), 8);
        assert!((effective_duration(&r, 2.0) - 2.0).abs() < 1e-6);
        // A shorter target wins.
        let mut r = foley_req(foley_frames(80, 16, 16, 0), 8);
        r.audio = Some(AudioParams {
            target_duration: Some(3.0),
            ..Default::default()
        });
        assert!((effective_duration(&r, 8.0) - 3.0).abs() < 1e-6);
        // The 8 s window caps a longer clip with no target.
        let r = foley_req(foley_frames(800, 16, 16, 0), 8);
        assert!((effective_duration(&r, 100.0) - 8.0).abs() < 1e-6);
    }

    /// A weights-free [`LoadSpec`] that stages every required component (placeholder paths — `load`
    /// is lazy and reads no file, so the pipeline is not built here). `weights` is an ignored
    /// placeholder (mmaudio is a pure assembly of the five named components).
    fn staged_spec(tmp: &tempfile::TempDir) -> LoadSpec {
        let dir = tmp.path().join("mmaudio-16k-staged");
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
        // Components point at nonexistent files, but a pre-tripped cancel must return `Canceled`
        // before the lazy pipeline build ever touches them.
        let g = load(&staged_spec(&tmp)).unwrap();
        let flag = CancelFlag::new();
        flag.cancel();
        let mut req = foley_req(foley_frames(8, 16, 16, 0), 8);
        req.cancel = flag;
        let err = g.generate(&req, &mut |_| {}).unwrap_err();
        assert!(matches!(err, gen_core::Error::Canceled));
    }

    #[test]
    fn generate_on_missing_component_weights_fails_cleanly() {
        let tmp = tempfile::tempdir().unwrap();
        // Components staged but their files do not exist → the lazy pipeline build fails with a
        // non-`Canceled` error (not a mid-render surprise).
        let g = load(&staged_spec(&tmp)).unwrap();
        let req = foley_req(foley_frames(8, 16, 16, 0), 8);
        let err = g.generate(&req, &mut |_| {}).unwrap_err();
        assert!(!matches!(err, gen_core::Error::Canceled));
    }

    #[test]
    fn planned_generate_rejects_mismatched_plan_or_load_spec_before_pipeline_load() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = staged_spec(&tmp);
        let other_spec = staged_spec(&tmp).with_component(
            "dit",
            WeightsSource::File("/nonexistent/other-dit.pth".into()),
        );
        let g = load(&spec).unwrap();
        let req = foley_req(foley_frames(8, 16, 16, 0), 8);
        let mut other_req = foley_req(foley_frames(8, 16, 16, 0), 8);
        other_req.prompt = "thunderstorm over water".into();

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

#[cfg(test)]
mod prompt_progress_tests {
    use super::*;

    #[test]
    fn prompt_stage_yields_before_following_conditioning_on_success_and_cancel() {
        use std::cell::RefCell;
        for canceled in [false, true] {
            let trace = RefCell::new(Vec::new());
            let mut progress = |event| {
                trace.borrow_mut().push(match event {
                    Progress::Loading(candle_audio::gen_core::LoadPhase::EncodingPrompt) => {
                        "encoding"
                    }
                    Progress::PromptEncodingComplete => "yielded",
                    _ => panic!("prompt stage must not emit generation steps"),
                })
            };
            let result = candle_audio::gen_core::with_prompt_encoding(&mut progress, || {
                trace.borrow_mut().push("encoder-call");
                if canceled {
                    Err(candle_audio::AudioError::Canceled)
                } else {
                    Ok(())
                }
            });
            trace.borrow_mut().push("next-conditioner");
            assert_eq!(result.is_err(), canceled);
            assert_eq!(
                *trace.borrow(),
                ["encoding", "encoder-call", "yielded", "next-conditioner"]
            );
        }
    }
}
