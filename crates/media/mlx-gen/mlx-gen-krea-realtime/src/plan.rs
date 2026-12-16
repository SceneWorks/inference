//! Weights-free pre-load Krea Realtime execution, KV residency, and chunk delivery plan
//! (`PIPE-16`, `§6.9`, `DEC-13`).
//!
//! Compiled and validated during [`KreaRealtime::validate`](crate::KreaRealtime) and
//! [`KreaRealtime::run`](crate::KreaRealtime) BEFORE opening or allocating model weights.

use mlx_gen::gen_core::{CausalCodecStatePolicy, ChunkResidencyPolicy, GenerationRequest};
use mlx_gen::{Conditioning, Error, Result};

use crate::config::{KreaRealtimeConfig, KvCacheQuant, MODEL_ID};
use crate::generate::chunk_frame_counts;
use crate::scheduler::FewStepSchedule;
use crate::t2v::{
    bounded_latent_frame_count, causal_codec_policy_for_config, resolve_request_config,
    SPATIAL_STRIDE, TEMPORAL_STRIDE,
};

/// Default output cadence when a request omits `fps` (the reference realtime-video default).
pub(crate) const DEFAULT_FPS: u32 = 16;

/// Default requested **output** frame count when a request omits `frames`/`duration`. The AR path turns
/// this into `(81 − 1)/4 + 1 = 21` latent frames; the non-causal z16 Wan VAE decode then yields
/// `4 · 21 = 84` output frames (`output = 4 · latent`, not `(latent − 1)·4 + 1`), which the pipeline
/// trims back to this requested 81 (see [`crate::t2v::decode_latents_to_video`]). 81 is the reference
/// realtime-video canonical clip length.
pub(crate) const DEFAULT_FRAMES: u32 = 81;

/// Resolved output cadence and z16 latent frame counts shared by pre-load validation and execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedFrames {
    pub(crate) fps: u32,
    pub(crate) output: u32,
    pub(crate) output_latent: usize,
    pub(crate) generation_latent: usize,
}

impl ResolvedFrames {
    /// Output frames of the clip the denoise actually runs over, the figure NAG is priced at.
    ///
    /// T2V and I2V denoise the requested output, but V2V allocates its full-noise latents from the
    /// whole source clip ([`Self::generation_latent`]) and only trims the decode back to `output`,
    /// so a short request over a long source still guides chunks of the source's length. This is
    /// the larger of the requested output and the generation clip's causal frame count
    /// `(generation_latent − 1) · TEMPORAL_STRIDE + 1`, which maps back to exactly
    /// `generation_latent` latent frames.
    pub(crate) fn denoised_frames(&self) -> u32 {
        let generation = self
            .generation_latent
            .saturating_sub(1)
            .saturating_mul(TEMPORAL_STRIDE)
            .saturating_add(1);
        self.output
            .max(u32::try_from(generation).unwrap_or(u32::MAX))
    }
}

/// Request route selected before weight loading.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KreaRealtimeRoute {
    T2v,
    I2v {
        reference_latent_frames: usize,
    },
    V2v {
        source_frames: usize,
        source_latent_frames: usize,
        strength: f32,
    },
}

/// Pre-load [`CausalKvCache`](crate::CausalKvCache) residency and sliding-window plan.
#[derive(Clone, Debug, PartialEq)]
pub struct KreaKvResidencyPlan {
    pub local_attn_frames: i64,
    pub max_attention_size: usize,
    pub sink_frames: usize,
    pub sink_tokens: usize,
    pub kv_cache_quant: Option<KvCacheQuant>,
    pub kv_bytes_per_token: usize,
    pub total_sequence_tokens: usize,
    pub steady_retained_kv_tokens: usize,
    pub peak_retained_kv_tokens: usize,
    pub steady_retained_kv_bytes: u64,
    pub peak_retained_kv_bytes: u64,
    pub do_kv_recomp: bool,
    pub context_noise: f32,
    pub commits_per_generated_chunk: usize,
    pub context_commits: usize,
}

/// Pre-load Normalized Attention Guidance plan (SW-7522), derived from the route's declared
/// [`NagCapability`](mlx_gen::gen_core::NagCapability) and the resolved request.
///
/// Only the text cross-attention of the generated chunks is guided, one chunk per forward, so the
/// guided rows of a forward are one chunk's video tokens. Reference/first-frame warm commits, the
/// self-attention KV cache and v2v source latents are not guided.
#[derive(Clone, Debug, PartialEq)]
pub struct KreaNagPlan {
    /// The resolved, active controls.
    pub config: mlx_gen::gen_core::NagConfig,
    /// Guided rows of one forward: `frames_per_block · frame_seq_length`.
    pub guided_rows_per_forward: usize,
    /// Cached text rows of each prompt (the UMT5 context is padded to `text_len`).
    pub text_rows: usize,
    /// Extra bytes to reserve, from the exported capability's law
    /// ([`NagCapability::incremental_workspace_bytes`](mlx_gen::gen_core::NagCapability::incremental_workspace_bytes)):
    /// the guided rows of one causal chunk, and the negative prompt's text path, whose per-row
    /// width includes its K and V in every block, held for the whole clip.
    pub workspace_bytes: u64,
    /// Denoise steps that run guided: every step of every generated chunk.
    pub active_steps: u32,
}

impl KreaNagPlan {
    /// The NAG receipt of a finished render of this plan.
    pub fn execution_report(&self) -> mlx_gen::gen_core::NagExecutionReport {
        self.config.execution_report(self.active_steps)
    }
}

/// Complete pre-load execution plan for Krea Realtime 14B (`PIPE-16`, `§6.9`).
#[derive(Clone, Debug, PartialEq)]
pub struct KreaRealtimeRenderPlan {
    pub route: KreaRealtimeRoute,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub output_frames: u32,
    pub output_latent_frames: usize,
    pub context_latent_frames: usize,
    pub generation_latent_frames: usize,
    pub latent_height: usize,
    pub latent_width: usize,
    pub frame_seq_length: usize,
    pub seq_length: usize,
    pub frames_per_block: usize,
    pub chunk_frame_counts: Vec<usize>,
    pub context_chunk_frame_counts: Vec<usize>,
    pub num_chunks: usize,
    pub n_steps: usize,
    pub total_outer_steps: usize,
    pub step_timesteps_f64: Vec<f64>,
    pub step_sigmas_f64: Vec<f64>,
    pub execution_sigmas_f64: Vec<f64>,
    pub kv_residency: KreaKvResidencyPlan,
    pub chunk_residency: ChunkResidencyPolicy,
    pub causal_codec_state: CausalCodecStatePolicy,
    pub resolved_config: KreaRealtimeConfig,
    /// Normalized Attention Guidance of this request, or `None` for the ordinary path (no NAG
    /// request, or phi/alpha 0).
    pub nag: Option<KreaNagPlan>,
}

/// Resolve the output cadence/count and its z16 latent count exactly once for provider validation and
/// execution. Keeping explicit-frames, duration-derived, and default precedence here prevents the
/// preflight and run paths from disagreeing about the model-local allocation cap.
pub(crate) fn resolve_frames(req: &GenerationRequest) -> Result<ResolvedFrames> {
    let fps = req.fps.unwrap_or(DEFAULT_FPS);
    if fps == 0 {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID}: fps must be >= 1, got 0"
        )));
    }
    let output = match req.frames {
        Some(frames) => frames,
        None => match req.duration {
            Some(duration) => {
                if !duration.is_finite() || duration <= 0.0 {
                    return Err(Error::Unsupported(format!(
                        "{MODEL_ID}: duration must be finite and > 0.0, got {duration}"
                    )));
                }
                ((duration * fps as f32).round() as u32).max(1)
            }
            None => DEFAULT_FRAMES,
        },
    };
    let output_latent = bounded_latent_frame_count("requested output", output as usize)?;
    // V2V derives its actual full-noise allocation from the source clip, then trims decode to the
    // separately resolved requested output. Cap both dimensions without changing that output/trim
    // contract. Route selection below uses the same first VideoClip.
    let generation_latent = if let Some(source_frames) =
        req.conditioning
            .iter()
            .find_map(|conditioning| match conditioning {
                Conditioning::VideoClip { frames, .. } => Some(frames.as_slice()),
                _ => None,
            }) {
        bounded_latent_frame_count("V2V source", source_frames.len())?
    } else {
        output_latent
    };
    Ok(ResolvedFrames {
        fps,
        output,
        output_latent,
        generation_latent,
    })
}

/// Refuse the [`Conditioning::VideoClip`] knob Krea Realtime does not implement (sc-20265).
///
/// Typed [`Error::Unsupported`], not [`Error::Msg`]: the worker classifies `Unsupported` as a
/// user-facing invalid-payload refusal and `Msg` as an opaque internal engine failure.
pub(crate) fn reject_unimplemented_video_clip_knobs(req: &GenerationRequest) -> Result<()> {
    for clip in req.video_clips() {
        if clip.frame_idx != 0 {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID} does not implement VideoClip frame_idx (got {}); remove it or leave it \
                 at the default 0 — Krea Realtime is autoregressive: the source clip seeds the \
                 rolling causal KV cache from step zero, so there is no output position to splice \
                 it at. (VideoClip strength IS honored and is unaffected.)",
                clip.frame_idx
            )));
        }
    }
    Ok(())
}

/// Krea V2V has exactly one conditioning carrier. Multiple clips, a clip plus a still, malformed
/// strength, or a source shorter than the requested output used to pass validation and let `run`
/// silently choose the first clip. Refuse that ambiguity before any staging or source allocation.
pub(crate) fn validate_v2v_contract(
    req: &GenerationRequest,
    resolved: ResolvedFrames,
) -> Result<()> {
    let clips = req
        .conditioning
        .iter()
        .filter_map(|conditioning| match conditioning {
            Conditioning::VideoClip {
                frames,
                strength,
                frame_idx,
            } => Some((frames, *strength, *frame_idx)),
            _ => None,
        })
        .collect::<Vec<_>>();
    let explicitly_v2v = req.video_mode.as_deref() == Some("video_to_video");
    if clips.is_empty() {
        if explicitly_v2v {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID} video_to_video requires exactly one VideoClip carrier"
            )));
        }
        return Ok(());
    }
    if !explicitly_v2v {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID}: a VideoClip carrier requires video_mode=video_to_video"
        )));
    }
    if clips.len() != 1 || req.conditioning.len() != 1 {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID} video_to_video requires exactly one VideoClip and no other conditioning carriers"
        )));
    }
    let (frames, strength, _) = clips[0];
    if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID} VideoClip strength must be finite in [0, 1], got {strength}"
        )));
    }
    if frames.len() < resolved.output as usize {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID} video_to_video source has {} frames but the requested output requires {}",
            frames.len(),
            resolved.output
        )));
    }
    let Some(first) = frames.first() else {
        unreachable!("the source-length check rejects an empty clip")
    };
    if first.width == 0
        || first.height == 0
        || frames.iter().any(|frame| {
            frame.width != first.width
                || frame.height != first.height
                || frame.pixels.len()
                    != (u64::from(frame.width) * u64::from(frame.height) * 3) as usize
        })
    {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID} VideoClip frames must carry one non-zero, RGB8 effective geometry"
        )));
    }
    Ok(())
}

impl KreaRealtimeRenderPlan {
    /// Validate and compile a pre-load [`KreaRealtimeRenderPlan`] from `base_cfg` and `req`
    /// without opening or loading any model weights.
    pub fn from_generation_request(
        base_cfg: &KreaRealtimeConfig,
        req: &GenerationRequest,
    ) -> Result<Self> {
        reject_unimplemented_video_clip_knobs(req)?;
        if req.width == 0 || req.height == 0 {
            return Err(Error::Msg("krea realtime: width/height must be > 0".into()));
        }
        let grid_h = base_cfg.wan.patch_size.1 * SPATIAL_STRIDE;
        let grid_w = base_cfg.wan.patch_size.2 * SPATIAL_STRIDE;
        if grid_h == 0
            || grid_w == 0
            || !(req.height as usize).is_multiple_of(grid_h)
            || !(req.width as usize).is_multiple_of(grid_w)
        {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: {}×{} must be positive multiples of {}×{}",
                req.width, req.height, grid_w, grid_h
            )));
        }
        if req.steps == Some(0) {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: steps must be >= 1"
            )));
        }

        let frames = resolve_frames(req)?;
        validate_v2v_contract(req, frames)?;

        let (route, context_latent_frames, generation_latent_frames) =
            if let Some((clip, strength)) = req.conditioning.iter().find_map(|c| match c {
                Conditioning::VideoClip {
                    frames, strength, ..
                } => Some((frames.as_slice(), *strength)),
                _ => None,
            }) {
                (
                    KreaRealtimeRoute::V2v {
                        source_frames: clip.len(),
                        source_latent_frames: frames.generation_latent,
                        strength,
                    },
                    0usize,
                    frames.generation_latent,
                )
            } else if req
                .conditioning
                .iter()
                .any(|c| matches!(c, Conditioning::Reference { .. }))
            {
                const F_REF: usize = 1;
                let num_generate = frames
                    .output_latent
                    .checked_sub(F_REF)
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| {
                        Error::Unsupported(format!(
                        "{MODEL_ID} image_to_video requires at least 2 latent frames (5+ output \
                         frames: a reference frame + a generated frame), got {} output frame(s)",
                        frames.output
                    ))
                    })?;
                (
                    KreaRealtimeRoute::I2v {
                        reference_latent_frames: F_REF,
                    },
                    F_REF,
                    num_generate,
                )
            } else {
                (KreaRealtimeRoute::T2v, 0usize, frames.output_latent)
            };

        let latent_height = req.height as usize / SPATIAL_STRIDE;
        let latent_width = req.width as usize / SPATIAL_STRIDE;
        let total_kv_latent_frames = context_latent_frames + generation_latent_frames;
        let resolved_config = resolve_request_config(
            base_cfg,
            latent_height,
            latent_width,
            total_kv_latent_frames,
        )?;

        let frames_per_block = resolved_config.ar.num_frames_per_block;
        if frames_per_block == 0 {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: num_frames_per_block must be >= 1"
            )));
        }

        let n_steps = req
            .steps
            .map(|s| s as usize)
            .unwrap_or(resolved_config.ar.denoising_step_list.len());
        if n_steps == 0 {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: denoising_step_list must not be empty"
            )));
        }

        let schedule = match route {
            KreaRealtimeRoute::V2v { strength, .. } => FewStepSchedule::for_strength(
                resolved_config.ar.timestep_shift as f64,
                strength as f64,
                n_steps,
            )?,
            KreaRealtimeRoute::T2v | KreaRealtimeRoute::I2v { .. } => {
                FewStepSchedule::for_strength(
                    resolved_config.ar.timestep_shift as f64,
                    1.0,
                    n_steps,
                )?
            }
        };
        let step_timesteps_f64 = schedule.step_timesteps().to_vec();
        let step_sigmas_f64: Vec<f64> = step_timesteps_f64
            .iter()
            .map(|&t| schedule.sigma_at_timestep(t))
            .collect();
        let execution_sigmas_f64: Vec<f64> = step_sigmas_f64
            .iter()
            .copied()
            .chain(std::iter::once(0.0))
            .collect();

        let context_chunk_frame_counts =
            chunk_frame_counts(context_latent_frames, frames_per_block);
        let chunk_frame_counts = chunk_frame_counts(generation_latent_frames, frames_per_block);
        let num_chunks = chunk_frame_counts.len();
        let total_outer_steps = num_chunks * n_steps;

        let frame_seq_length = resolved_config.ar.frame_seq_length;
        let seq_length = resolved_config.ar.seq_length;
        let max_attention_size = resolved_config.ar.max_attention_size();
        let sink_tokens = resolved_config.ar.sink_tokens();
        let kv_bytes_per_token = resolved_config.kv_bytes_per_token()?;
        let total_sequence_tokens = total_kv_latent_frames * frame_seq_length;
        let window_cap = max_attention_size.max(sink_tokens);
        let steady_retained_kv_tokens = total_sequence_tokens.min(window_cap);
        let peak_retained_kv_tokens = total_sequence_tokens
            .min(steady_retained_kv_tokens + frames_per_block * frame_seq_length);
        let kv_residency = KreaKvResidencyPlan {
            local_attn_frames: resolved_config.ar.local_attn_size,
            max_attention_size,
            sink_frames: resolved_config.ar.sink_size,
            sink_tokens,
            kv_cache_quant: resolved_config.ar.kv_cache_quant,
            kv_bytes_per_token,
            total_sequence_tokens,
            steady_retained_kv_tokens,
            peak_retained_kv_tokens,
            steady_retained_kv_bytes: (steady_retained_kv_tokens as u64)
                .saturating_mul(kv_bytes_per_token as u64),
            peak_retained_kv_bytes: (peak_retained_kv_tokens as u64)
                .saturating_mul(kv_bytes_per_token as u64),
            do_kv_recomp: resolved_config.ar.do_kv_recomp,
            context_noise: resolved_config.ar.context_noise,
            commits_per_generated_chunk: 1,
            context_commits: context_chunk_frame_counts.len(),
        };

        let causal_codec_state = causal_codec_policy_for_config(&resolved_config);
        let nag = nag_plan(
            req,
            &resolved_config,
            frames.denoised_frames(),
            frames_per_block,
            frame_seq_length,
            total_outer_steps,
        )?;
        Ok(Self {
            route,
            width: req.width,
            height: req.height,
            fps: frames.fps,
            output_frames: frames.output,
            output_latent_frames: frames.output_latent,
            context_latent_frames,
            generation_latent_frames,
            latent_height,
            latent_width,
            frame_seq_length,
            seq_length,
            frames_per_block,
            chunk_frame_counts,
            context_chunk_frame_counts,
            num_chunks,
            n_steps,
            total_outer_steps,
            step_timesteps_f64,
            step_sigmas_f64,
            execution_sigmas_f64,
            kv_residency,
            chunk_residency: ChunkResidencyPolicy::TerminalWholeClip,
            causal_codec_state,
            resolved_config,
            nag,
        })
    }
}

/// Extra live bytes an active NAG request adds to a Krea Realtime render, priced at the clip the
/// provider actually denoises ([`ResolvedFrames::denoised_frames`]): the output frame count
/// [`resolve_frames`] resolves (explicit, duration x fps, or the [`DEFAULT_FRAMES`] default clip),
/// or the longer V2V source clip the full-noise latents are allocated from, never the raw
/// request's `frames`. The provider's [`Generator::request_nag_workspace_bytes`](mlx_gen::Generator::request_nag_workspace_bytes)
/// reports this, and the pre-load [`KreaNagPlan`] reserves the same figure through
/// [`nag_workspace_bytes_at`], so admission and the plan cannot drift.
///
/// `Ok(None)` without an active NAG request, before resolving any geometry. A request whose frame
/// count the provider refuses returns that error.
pub(crate) fn krea_realtime_nag_workspace_bytes(
    capabilities: &mlx_gen::gen_core::Capabilities,
    req: &GenerationRequest,
) -> mlx_gen::gen_core::Result<Option<u64>> {
    // `resolve_nag` is `None` for an absent request and for phi 0 or alpha 0.
    if capabilities.resolve_nag(req)?.is_none() {
        return Ok(None);
    }
    let frames = resolve_frames(req)?;
    nag_workspace_bytes_at(capabilities, req, frames.denoised_frames())
}

/// The declared workspace law at `denoised_frames`. Only the generated chunks' video tokens are
/// guided: the i2v reference warm commit and the v2v source latents are never packed beside a
/// guided chunk, so no reference rows are priced; the capability's row law saturates the target at
/// one causal chunk per forward.
fn nag_workspace_bytes_at(
    capabilities: &mlx_gen::gen_core::Capabilities,
    req: &GenerationRequest,
    denoised_frames: u32,
) -> mlx_gen::gen_core::Result<Option<u64>> {
    mlx_gen::gen_core::nag_request_workspace_bytes(
        capabilities,
        req,
        mlx_gen::gen_core::NagRequestShape::of(req)
            .with_frames(denoised_frames)
            .with_reference_tokens(0),
    )
}

/// The request's NAG plan, resolved against the route's declared capability (never a model-id
/// rule). An absent or inactive config is the ordinary path. The reservation is the exported
/// capability's own workspace law at the resolved clip ([`nag_workspace_bytes_at`], shared with
/// [`krea_realtime_nag_workspace_bytes`]), so the plan and every consumer price the same bytes; a
/// loaded config whose causal chunk or caption is longer than the declared one is refused rather
/// than under-priced.
fn nag_plan(
    req: &GenerationRequest,
    cfg: &KreaRealtimeConfig,
    denoised_frames: u32,
    frames_per_block: usize,
    frame_seq_length: usize,
    total_outer_steps: usize,
) -> Result<Option<KreaNagPlan>> {
    let capabilities = crate::pipeline::descriptor().capabilities;
    let Some(config) = capabilities.resolve_nag(req)? else {
        return Ok(None);
    };
    let capability = capabilities
        .nag
        .ok_or_else(|| Error::Msg(format!("{MODEL_ID}: NAG resolved without a capability")))?;
    let declared_chunk = capability.video.map_or(0, |video| video.max_guided_frames);
    if declared_chunk == 0 || frames_per_block > declared_chunk as usize {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID}: NAG is declared for causal chunks of {declared_chunk} latent frames; this \
             checkpoint generates {frames_per_block} per chunk"
        )));
    }
    let text_rows = cfg.wan.text_len;
    let declared_text = capability
        .workspace
        .map_or(0, |workspace| workspace.max_text_tokens);
    if text_rows > declared_text as usize {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID}: NAG is declared for captions of {declared_text} rows; this checkpoint \
             pads captions to {text_rows}"
        )));
    }
    let workspace_bytes = nag_workspace_bytes_at(&capabilities, req, denoised_frames)?
        .ok_or_else(|| Error::Msg(format!("{MODEL_ID}: NAG capability declares no workspace")))?;
    Ok(Some(KreaNagPlan {
        config: config.clone(),
        guided_rows_per_forward: frames_per_block * frame_seq_length,
        text_rows,
        workspace_bytes,
        active_steps: u32::try_from(total_outer_steps).unwrap_or(u32::MAX),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core::{
        nag_request_workspace_bytes, Capabilities, NagConfig, NagRequestShape,
    };

    fn caps() -> Capabilities {
        crate::pipeline::descriptor().capabilities
    }

    fn with_nag(req: GenerationRequest, phi: f32, alpha: f32) -> GenerationRequest {
        let mut req = req;
        req.features.nag = Some(NagConfig {
            negative_prompt: "blurry, distorted".into(),
            phi,
            tau: 2.5,
            alpha,
        });
        req
    }

    fn active(req: GenerationRequest) -> GenerationRequest {
        with_nag(req, 4.0, 0.25)
    }

    fn t2v(frames: Option<u32>) -> GenerationRequest {
        GenerationRequest {
            width: 832,
            height: 480,
            frames,
            count: 1,
            ..Default::default()
        }
    }

    fn i2v(frames: Option<u32>) -> GenerationRequest {
        GenerationRequest {
            conditioning: vec![Conditioning::Reference {
                image: mlx_gen::Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0; 3],
                },
                strength: None,
            }],
            ..t2v(frames)
        }
    }

    fn v2v(source_frames: usize, frames: u32) -> GenerationRequest {
        let source = mlx_gen::Image {
            width: 1,
            height: 1,
            pixels: vec![0; 3],
        };
        GenerationRequest {
            width: 512,
            height: 512,
            frames: Some(frames),
            count: 1,
            video_mode: Some("video_to_video".into()),
            conditioning: vec![Conditioning::VideoClip {
                frames: vec![source; source_frames],
                frame_idx: 0,
                strength: 0.5,
            }],
            ..Default::default()
        }
    }

    fn price(req: &GenerationRequest) -> Option<u64> {
        krea_realtime_nag_workspace_bytes(&caps(), req).unwrap()
    }

    fn plan_bytes(req: &GenerationRequest) -> u64 {
        KreaRealtimeRenderPlan::from_generation_request(
            &KreaRealtimeConfig::krea_realtime_14b(),
            req,
        )
        .unwrap()
        .nag
        .expect("active NAG plans")
        .workspace_bytes
    }

    /// Codex finding (1): an omitted `frames` is the provider's default 81-frame clip, which the
    /// shared default refuses to price. The provider prices the clip it renders, the same bytes its
    /// pre-load plan reserves.
    #[test]
    fn omitted_frames_price_the_default_clip_like_the_plan() {
        for (label, omitted, explicit) in [
            ("t2v", t2v(None), t2v(Some(DEFAULT_FRAMES))),
            ("i2v", i2v(None), i2v(Some(DEFAULT_FRAMES))),
        ] {
            let omitted = active(omitted);
            let explicit = active(explicit);
            assert!(
                nag_request_workspace_bytes(&caps(), &omitted, NagRequestShape::of(&omitted))
                    .is_err(),
                "{label}: the shared default refuses an unset clip length"
            );
            let bytes = price(&omitted).expect("active NAG is priced");
            assert!(bytes > 0, "{label}");
            assert_eq!(Some(bytes), price(&explicit), "{label}");
            assert_eq!(bytes, plan_bytes(&omitted), "{label}");
            assert_eq!(bytes, plan_bytes(&explicit), "{label}");
        }
    }

    /// A duration-derived clip prices `round(duration x fps)` frames, with the default cadence
    /// when `fps` is unset, exactly as `resolve_frames` renders it.
    #[test]
    fn duration_derived_frames_price_the_resolved_count() {
        let from_duration = |duration: f32, fps: Option<u32>| {
            active(GenerationRequest {
                duration: Some(duration),
                fps,
                ..t2v(None)
            })
        };
        let two_seconds = from_duration(2.0, Some(16));
        assert_eq!(
            price(&two_seconds),
            price(&active(t2v(Some((2.0f32 * 16.0).round() as u32))))
        );
        assert_eq!(price(&two_seconds).unwrap(), plan_bytes(&two_seconds));

        // Below one causal chunk the clip length changes the price: half a second at 16 fps is 8
        // frames (2 latent frames), not the 81-frame default (saturated at 3).
        let half_second = from_duration(0.5, Some(16));
        let eight = price(&active(t2v(Some(8)))).unwrap();
        assert_eq!(price(&half_second), Some(eight));
        assert_eq!(eight, plan_bytes(&half_second));
        assert!(eight < price(&active(t2v(None))).unwrap());
        assert_eq!(
            price(&from_duration(0.5, None)),
            Some(eight),
            "an unset fps resolves to the {DEFAULT_FPS} fps default"
        );
    }

    /// A request `resolve_frames` refuses is refused with its error, never priced.
    #[test]
    fn unresolvable_frames_return_the_resolver_error() {
        let zero_fps = active(GenerationRequest {
            fps: Some(0),
            ..t2v(Some(DEFAULT_FRAMES))
        });
        let expected = resolve_frames(&zero_fps).unwrap_err().to_string();
        let error = krea_realtime_nag_workspace_bytes(&caps(), &zero_fps).unwrap_err();
        assert!(expected.contains("fps must be >= 1"), "{expected}");
        assert!(error.to_string().contains("fps must be >= 1"), "{error}");

        for duration in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            let req = active(GenerationRequest {
                duration: Some(duration),
                ..t2v(None)
            });
            assert!(resolve_frames(&req).is_err(), "{duration}");
            let error = krea_realtime_nag_workspace_bytes(&caps(), &req).unwrap_err();
            assert!(
                error.to_string().contains("duration must be finite"),
                "{duration}: {error}"
            );
        }
    }

    /// One guided forward carries one causal chunk, so a long clip saturates at the
    /// `frames_per_block` = 3 guided latent frames, the same bytes the plan reserves.
    #[test]
    fn a_long_clip_saturates_at_one_guided_chunk_like_the_plan() {
        let long = active(t2v(Some(161)));
        let bytes = price(&long).unwrap();
        assert_eq!(bytes, plan_bytes(&long));
        // 9 output frames are exactly 3 latent frames, one full chunk.
        assert_eq!(Some(bytes), price(&active(t2v(Some(9)))));
        assert_eq!(Some(bytes), price(&active(t2v(Some(DEFAULT_FRAMES)))));
        assert!(bytes > price(&active(t2v(Some(5)))).unwrap());
    }

    /// V2V guides only the generated chunks: the source clip's latents are never packed beside a
    /// guided chunk, so no reference rows are priced, as in the plan.
    #[test]
    fn v2v_prices_no_source_rows_like_the_plan() {
        let req = active(v2v(13, 13));
        let bytes = price(&req).unwrap();
        assert_eq!(bytes, plan_bytes(&req));
        assert_eq!(
            Some(bytes),
            nag_request_workspace_bytes(
                &caps(),
                &req,
                NagRequestShape::of(&req).with_reference_tokens(0)
            )
            .unwrap()
        );
        let with_source_rows =
            nag_request_workspace_bytes(&caps(), &req, NagRequestShape::of(&req))
                .unwrap()
                .unwrap();
        assert!(
            bytes < with_source_rows,
            "the shared default would add the source clip's rows"
        );
    }

    /// V2V denoises the whole source clip and only trims the decode to the requested output, so a
    /// short request over a long source is priced at the source's latent clip, in both the
    /// admission override and the plan. A 13-frame source (4 latent frames) with `frames = 5` (2
    /// latent frames) runs chunks `[3, 1]`, so one forward guides a full 3-frame chunk: it prices
    /// like `frames = 9` (3 latent frames, the chunk cap), never like the 2-latent-frame output.
    #[test]
    fn v2v_prices_the_denoised_source_clip_not_the_trimmed_output() {
        let short = active(v2v(13, 5));
        let resolved = resolve_frames(&short).unwrap();
        assert_eq!(resolved.output_latent, 2);
        assert_eq!(resolved.generation_latent, 4);
        assert_eq!(resolved.denoised_frames(), 13);
        let plan = KreaRealtimeRenderPlan::from_generation_request(
            &KreaRealtimeConfig::krea_realtime_14b(),
            &short,
        )
        .unwrap();
        assert_eq!(plan.chunk_frame_counts, vec![3, 1]);

        let bytes = price(&short).unwrap();
        assert_eq!(bytes, plan_bytes(&short), "admission and the plan agree");
        let nine = active(v2v(9, 9));
        assert_eq!(Some(bytes), price(&nine), "priced like frames = 9");
        assert_eq!(bytes, plan_bytes(&nine));
        assert!(
            bytes > price(&active(v2v(5, 5))).unwrap(),
            "the 2-latent-frame output alone would under-price the guided chunk"
        );

        // T2V/I2V denoise the requested output: nothing changes there.
        for req in [active(t2v(Some(5))), active(i2v(Some(5)))] {
            let resolved = resolve_frames(&req).unwrap();
            assert_eq!(resolved.denoised_frames(), resolved.output);
        }
    }

    /// Without active NAG nothing is priced, and no geometry is resolved: even a request whose
    /// frames the provider would refuse returns `Ok(None)`.
    #[test]
    fn inactive_nag_prices_nothing() {
        for frames in [None, Some(DEFAULT_FRAMES)] {
            for req in [
                t2v(frames),
                with_nag(t2v(frames), 0.0, 0.25),
                with_nag(t2v(frames), 4.0, 0.0),
            ] {
                assert_eq!(
                    krea_realtime_nag_workspace_bytes(&caps(), &req).unwrap(),
                    None
                );
                let unresolvable = GenerationRequest {
                    fps: Some(0),
                    ..req
                };
                assert_eq!(
                    krea_realtime_nag_workspace_bytes(&caps(), &unresolvable).unwrap(),
                    None
                );
            }
        }
    }

    #[test]
    fn plan_tracks_kv_residency_with_sink_and_q8_quantization() {
        let mut cfg = KreaRealtimeConfig::krea_realtime_14b();
        cfg.ar.sink_size = 2;
        let req = GenerationRequest {
            width: 832,
            height: 480,
            frames: Some(81),
            count: 1,
            ..Default::default()
        };

        let bf16_plan = KreaRealtimeRenderPlan::from_generation_request(&cfg, &req).unwrap();
        let mut q8_cfg = cfg;
        q8_cfg.ar.kv_cache_quant = Some(KvCacheQuant::Q8);
        let q8_plan = KreaRealtimeRenderPlan::from_generation_request(&q8_cfg, &req).unwrap();

        assert_eq!(bf16_plan.kv_residency.sink_frames, 2);
        assert_eq!(bf16_plan.kv_residency.sink_tokens, 2 * 1560);
        assert_eq!(
            bf16_plan.causal_codec_state,
            CausalCodecStatePolicy::RollingKvWindow {
                max_attention_tokens: 6 * 1560,
                sink_tokens: 2 * 1560,
            }
        );
        assert!(
            q8_plan.kv_residency.steady_retained_kv_bytes
                < bf16_plan.kv_residency.steady_retained_kv_bytes
        );
        assert!(
            q8_plan.kv_residency.steady_retained_kv_bytes
                <= q8_plan.kv_residency.peak_retained_kv_bytes
        );
    }
}
