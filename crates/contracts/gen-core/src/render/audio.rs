//! Weight-free execution contract and pricing metadata for diffusion/flow audio passes (`SW-7019`).
//!
//! Parallel to [`super::RenderPlan`]'s packed image trajectory: audio diffusion and flow-matching
//! routes compile an [`AudioPass`] before loading weights, binding prompt, lyrics, timing,
//! conditioning digests (reference PCM, edit PCM + regions, VideoSync RGB frames), real schedule
//! nodes, sampler/scheduler identity, and exact step/evaluation/duration pricing.

use super::{image_digest, RenderStage};
use crate::{AudioEditMode, Conditioning, Error, GenerationRequest, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Canonical 10-stage execution order shared by image and audio render plans.
pub(super) const AUDIO_PASS_STAGES: [RenderStage; 10] = [
    RenderStage::Schedule,
    RenderStage::PromptPrep,
    RenderStage::Encode,
    RenderStage::Init,
    RenderStage::Enter,
    RenderStage::Denoise,
    RenderStage::Exit,
    RenderStage::PostLatent,
    RenderStage::Decode,
    RenderStage::Output,
];

/// Monotonic direction of an audio diffusion/flow schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioScheduleDirection {
    /// Noise-to-clean descending schedule (`sigma_0 >= ... >= sigma_N == 0.0`), used by
    /// MOSS-SoundEffect, ACE-Step, and Stable Audio 3 rectified flow.
    Descending,
    /// Noise-to-clean ascending ODE flow schedule (`0.0 == t_0 <= ... <= t_N == 1.0`), used by
    /// MMAudio 16k and 44.1k.
    Ascending,
}

/// Output and latent-space stream geometry for one audio render pass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioStream {
    pub sample_rate: u32,
    pub channels: u16,
    pub latent_frames: usize,
    pub latent_channels: u32,
    pub output_duration_secs: f32,
    pub denoised_duration_secs: f32,
}

impl AudioStream {
    pub fn validate(&self) -> Result<()> {
        if self.sample_rate == 0
            || self.channels == 0
            || self.latent_frames == 0
            || self.latent_channels == 0
            || !self.output_duration_secs.is_finite()
            || self.output_duration_secs <= 0.0
            || !self.denoised_duration_secs.is_finite()
            || self.denoised_duration_secs <= 0.0
        {
            return Err(Error::Unsupported(
                "audio render plan has invalid stream geometry or duration".into(),
            ));
        }
        self.latent_elements()?;
        Ok(())
    }

    pub fn latent_elements(&self) -> Result<usize> {
        let latent_channels = usize::try_from(self.latent_channels).map_err(|_| {
            Error::Unsupported("audio render plan latent channel count overflows usize".into())
        })?;
        self.latent_frames
            .checked_mul(latent_channels)
            .ok_or_else(|| {
                Error::Unsupported("audio render plan latent element count overflows usize".into())
            })
    }
}

/// Pre-load step, evaluation, stochastic-draw, and transfer pricing for an audio render pass.
///
/// Reconciles directly with `candle_audio::execution` attempt reports and Stable Audio 3's
/// `SamplerResourceEstimate`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioPassPricing {
    /// Executed outer denoising steps (0 only for Stable Audio 3 `strength == 0.0` no-DiT bypass).
    pub executed_steps: usize,
    /// Total denoiser forward evaluations per trajectory (accounts for solver order such as RK4
    /// 4x evaluations/step and CFG 2x branch factor).
    pub model_evaluations: usize,
    /// Active CFG branch count per forward (`1` when unguided/distilled, `2` when CFG is active).
    pub cfg_branches: u8,
    /// Full-latent standard-normal noise draws consumed by the trajectory (initial prior plus
    /// per-step stochastic draws such as Stable Audio 3 Pingpong).
    pub stochastic_noise_draws: usize,
    /// Duration actually denoised by the transformer (e.g., 30 s full window on MOSS-SFX).
    pub denoised_duration_secs: f32,
    /// Final output duration in seconds after cropping/stitching.
    pub output_duration_secs: f32,
    /// Latent temporal frames processed by the denoiser.
    pub latent_frames: usize,
    /// Latent channel width processed by the denoiser.
    pub latent_channels: u32,
    /// Total elements in one denoised latent tensor (`latent_frames * latent_channels`).
    pub latent_elements: usize,
    /// Schedule elements materialized on device (`batch * (steps + 1)`, or `0` when skipped).
    pub schedule_device_elements: usize,
    /// Per-step host-to-device noise elements transferred during sampling (e.g., SA3 Pingpong).
    pub seeded_noise_device_elements: usize,
    /// Total host-to-device solver elements (`schedule_device_elements + seeded_noise_device_elements`).
    pub total_host_to_device_elements: usize,
}

impl AudioPassPricing {
    /// Standard single-evaluation-per-step flow-matching / ODE Euler pricing.
    pub fn flow_euler(
        executed_steps: usize,
        cfg_branches: u8,
        stream: &AudioStream,
    ) -> Result<Self> {
        if cfg_branches == 0 {
            return Err(Error::Unsupported(
                "audio render plan pricing requires cfg_branches >= 1".into(),
            ));
        }
        let latent_elements = stream.latent_elements()?;
        let model_evaluations = executed_steps
            .checked_mul(usize::from(cfg_branches))
            .ok_or_else(|| {
                Error::Unsupported(
                    "audio render plan model evaluation count overflows usize".into(),
                )
            })?;
        let schedule_device_elements = executed_steps.checked_add(1).ok_or_else(|| {
            Error::Unsupported("audio render plan schedule element count overflows usize".into())
        })?;
        Ok(Self {
            executed_steps,
            model_evaluations,
            cfg_branches,
            stochastic_noise_draws: 1,
            denoised_duration_secs: stream.denoised_duration_secs,
            output_duration_secs: stream.output_duration_secs,
            latent_frames: stream.latent_frames,
            latent_channels: stream.latent_channels,
            latent_elements,
            schedule_device_elements,
            seeded_noise_device_elements: 0,
            total_host_to_device_elements: schedule_device_elements,
        })
    }

    /// Rectified-flow solver pricing reconciled with Stable Audio 3 `SamplerResourceEstimate`.
    #[allow(clippy::too_many_arguments)]
    pub fn rectified_flow(
        executed_steps: usize,
        solver_model_calls: usize,
        cfg_branches: u8,
        solver_noise_draws: usize,
        schedule_device_elements: usize,
        seeded_noise_device_elements: usize,
        stream: &AudioStream,
    ) -> Result<Self> {
        if cfg_branches == 0 {
            return Err(Error::Unsupported(
                "audio render plan pricing requires cfg_branches >= 1".into(),
            ));
        }
        let latent_elements = stream.latent_elements()?;
        let model_evaluations = solver_model_calls
            .checked_mul(usize::from(cfg_branches))
            .ok_or_else(|| {
                Error::Unsupported(
                    "audio render plan model evaluation count overflows usize".into(),
                )
            })?;
        // One initial prior draw always occurs before source encode / sampling.
        let stochastic_noise_draws = 1usize.checked_add(solver_noise_draws).ok_or_else(|| {
            Error::Unsupported(
                "audio render plan stochastic noise draw count overflows usize".into(),
            )
        })?;
        let total_host_to_device_elements = schedule_device_elements
            .checked_add(seeded_noise_device_elements)
            .ok_or_else(|| {
                Error::Unsupported(
                    "audio render plan host-to-device element count overflows usize".into(),
                )
            })?;
        Ok(Self {
            executed_steps,
            model_evaluations,
            cfg_branches,
            stochastic_noise_draws,
            denoised_duration_secs: stream.denoised_duration_secs,
            output_duration_secs: stream.output_duration_secs,
            latent_frames: stream.latent_frames,
            latent_channels: stream.latent_channels,
            latent_elements,
            schedule_device_elements,
            seeded_noise_device_elements,
            total_host_to_device_elements,
        })
    }

    pub fn validate(&self, stream: &AudioStream, executed_steps: usize) -> Result<()> {
        let expected_latent_elements = stream.latent_elements()?;
        let expected_h2d_elements = self
            .schedule_device_elements
            .checked_add(self.seeded_noise_device_elements)
            .ok_or_else(|| {
                Error::Unsupported(
                    "audio render plan host-to-device element count overflows usize".into(),
                )
            })?;
        if self.executed_steps != executed_steps
            || self.cfg_branches == 0
            || self.latent_frames != stream.latent_frames
            || self.latent_channels != stream.latent_channels
            || self.latent_elements != expected_latent_elements
            || !self.denoised_duration_secs.is_finite()
            || !self.output_duration_secs.is_finite()
            || self.denoised_duration_secs != stream.denoised_duration_secs
            || self.output_duration_secs != stream.output_duration_secs
            || self.total_host_to_device_elements != expected_h2d_elements
        {
            return Err(Error::Unsupported(
                "audio render plan pricing does not match compiled stream or step budget".into(),
            ));
        }
        if executed_steps == 0 && self.model_evaluations != 0 {
            return Err(Error::Unsupported(
                "zero-step audio render plan cannot price non-zero model evaluations".into(),
            ));
        }
        if executed_steps > 0 {
            let min_evaluations = executed_steps
                .checked_mul(usize::from(self.cfg_branches))
                .ok_or_else(|| {
                    Error::Unsupported(
                        "audio render plan model evaluation budget overflows usize".into(),
                    )
                })?;
            if self.model_evaluations < min_evaluations {
                return Err(Error::Unsupported(
                    "audio render plan must price at least cfg_branches model evaluations per executed step"
                        .into(),
                ));
            }
        }
        Ok(())
    }
}

/// Immutable time-region binding for an audio edit pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioEditRegionBinding {
    pub start_secs_bits: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_secs_bits: Option<u32>,
}

/// Cryptographic binding of audio conditioning inputs before load so queued requests cannot swap
/// reference PCM, edit clips/regions, or VideoSync frames after plan compilation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AudioConditioningBinding {
    None,
    ReferenceAudio {
        sample_rate: u32,
        channels: u16,
        sample_count: usize,
        pcm_sha256: [u8; 32],
        #[serde(skip_serializing_if = "Option::is_none")]
        strength_bits: Option<u32>,
    },
    AudioEdit {
        mode: String,
        sample_rate: u32,
        channels: u16,
        sample_count: usize,
        pcm_sha256: [u8; 32],
        #[serde(skip_serializing_if = "Option::is_none")]
        strength_bits: Option<u32>,
        regions: Vec<AudioEditRegionBinding>,
    },
    VideoSync {
        frame_count: usize,
        fps: u32,
        frames_sha256: [u8; 32],
    },
}

fn audio_edit_mode_key(mode: AudioEditMode) -> String {
    match mode {
        AudioEditMode::Inpaint => "inpaint".to_owned(),
        AudioEditMode::Repaint => "repaint".to_owned(),
        AudioEditMode::Extend => "extend".to_owned(),
        AudioEditMode::Cover => "cover".to_owned(),
    }
}

fn pcm_digest(samples: &[f32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    for sample in samples {
        hasher.update(sample.to_le_bytes());
    }
    hasher.finalize().into()
}

/// Output-affecting inputs bound by an audio [`super::RenderPlan`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioInputs {
    pub prompt_sha256: [u8; 32],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub negative_prompt: Option<String>,
    pub count: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_seed: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_duration_bits: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sample_rate: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lyrics_sha256: Option<[u8; 32]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bpm_bits: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub musical_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fps: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scheduler: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scheduler_shift_bits: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guidance_bits: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guidance_method: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guidance_eta_bits: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guidance_norm_threshold_bits: Option<u32>,
    pub conditioning: AudioConditioningBinding,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chained_denoise_passes: Option<crate::ChainedDenoisePassesSpec>,
}

impl TryFrom<&GenerationRequest> for AudioInputs {
    type Error = Error;

    fn try_from(req: &GenerationRequest) -> Result<Self> {
        if req.source_image.is_some()
            || req.features.low_res_start.is_some()
            || req.features.phases.is_some()
            || req.use_pid()
        {
            return Err(Error::Unsupported(
                "audio render plan does not accept image-only pass controls".into(),
            ));
        }
        if let Some(chained) = &req.features.chained_denoise_passes {
            chained.validate_structure("audio_render_plan")?;
            for (index, entry) in chained.passes.iter().enumerate() {
                match entry.resolved_transition(index) {
                    crate::ChainedDenoiseTransitionMode::PixelRoundTrip { width, height } => {
                        return Err(Error::Unsupported(format!(
                            "audio_render_plan: chained_denoise_passes pass {index} cannot use PixelRoundTrip({width}x{height}) on audio route"
                        )));
                    }
                    crate::ChainedDenoiseTransitionMode::LatentResample {
                        spatial_factor,
                        temporal_factor,
                    } => {
                        return Err(Error::Unsupported(format!(
                            "audio_render_plan: chained_denoise_passes pass {index} cannot use LatentResample(spatial={spatial_factor:?}, temporal={temporal_factor}) on audio route"
                        )));
                    }
                    _ => {}
                }
            }
        }

        let conditioning = match req.conditioning.as_slice() {
            [] => AudioConditioningBinding::None,
            [Conditioning::ReferenceAudio { audio, strength }] => {
                AudioConditioningBinding::ReferenceAudio {
                    sample_rate: audio.sample_rate,
                    channels: audio.channels,
                    sample_count: audio.samples.len(),
                    pcm_sha256: pcm_digest(&audio.samples),
                    strength_bits: strength.map(f32::to_bits),
                }
            }
            [Conditioning::AudioEdit {
                audio,
                mode,
                region,
                strength,
            }] => AudioConditioningBinding::AudioEdit {
                mode: audio_edit_mode_key(*mode),
                sample_rate: audio.sample_rate,
                channels: audio.channels,
                sample_count: audio.samples.len(),
                pcm_sha256: pcm_digest(&audio.samples),
                strength_bits: strength.map(f32::to_bits),
                regions: region
                    .map(|r| {
                        vec![AudioEditRegionBinding {
                            start_secs_bits: r.start_secs.to_bits(),
                            end_secs_bits: r.end_secs.map(f32::to_bits),
                        }]
                    })
                    .unwrap_or_default(),
            },
            [Conditioning::AudioEditRegions {
                audio,
                mode,
                regions,
                strength,
            }] => AudioConditioningBinding::AudioEdit {
                mode: audio_edit_mode_key(*mode),
                sample_rate: audio.sample_rate,
                channels: audio.channels,
                sample_count: audio.samples.len(),
                pcm_sha256: pcm_digest(&audio.samples),
                strength_bits: strength.map(f32::to_bits),
                regions: regions
                    .iter()
                    .map(|r| AudioEditRegionBinding {
                        start_secs_bits: r.start_secs.to_bits(),
                        end_secs_bits: r.end_secs.map(f32::to_bits),
                    })
                    .collect(),
            },
            [Conditioning::VideoSync { frames }] => {
                let fps = req.fps.ok_or_else(|| {
                    Error::Unsupported("VideoSync audio render plan requires req.fps".into())
                })?;
                if fps == 0 || frames.is_empty() {
                    return Err(Error::Unsupported(
                        "VideoSync audio render plan requires non-empty frames and fps > 0".into(),
                    ));
                }
                let mut hasher = Sha256::new();
                for frame in frames {
                    hasher.update(frame.width.to_le_bytes());
                    hasher.update(frame.height.to_le_bytes());
                    hasher.update(image_digest(frame)?);
                }
                AudioConditioningBinding::VideoSync {
                    frame_count: frames.len(),
                    fps,
                    frames_sha256: hasher.finalize().into(),
                }
            }
            _ => {
                return Err(Error::Unsupported(
                    "audio render plan accepts at most one supported audio conditioning input"
                        .into(),
                ))
            }
        };

        let audio = req.audio.as_ref();
        Ok(Self {
            prompt_sha256: Sha256::digest(req.prompt.as_bytes()).into(),
            negative_prompt: req.negative_prompt.clone(),
            count: req.count,
            requested_seed: req.seed,
            target_duration_bits: audio.and_then(|a| a.target_duration).map(f32::to_bits),
            sample_rate: audio.and_then(|a| a.sample_rate),
            language: audio.and_then(|a| a.language.clone()),
            lyrics_sha256: audio
                .and_then(|a| a.lyrics.as_deref())
                .map(|lyrics| Sha256::digest(lyrics.as_bytes()).into()),
            bpm_bits: audio.and_then(|a| a.bpm).map(f32::to_bits),
            musical_key: audio.and_then(|a| a.musical_key.clone()),
            fps: req.fps,
            steps: req.steps,
            sampler: req.sampler.as_deref().map(str::to_owned),
            scheduler: req.scheduler.as_deref().map(str::to_owned),
            scheduler_shift_bits: req.scheduler_shift.map(f32::to_bits),
            guidance_bits: req.guidance.map(f32::to_bits),
            guidance_method: req.guidance_method.as_deref().map(str::to_owned),
            guidance_eta_bits: req.guidance_eta.map(f32::to_bits),
            guidance_norm_threshold_bits: req.guidance_norm_threshold.map(f32::to_bits),
            conditioning,
            chained_denoise_passes: req.features.chained_denoise_passes.clone(),
        })
    }
}

/// Family-resolved schedule, solver, stream geometry, and pricing for one audio pass.
pub struct AudioPassSpec<'a> {
    pub sampler: &'a str,
    pub scheduler: &'a str,
    pub direction: AudioScheduleDirection,
    pub sigmas: Vec<f32>,
    pub executed_steps: usize,
    pub guidance: f32,
    pub stream: AudioStream,
    pub pricing: AudioPassPricing,
}

/// Compiled audio diffusion/flow pass stored inside [`super::RenderPlan`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AudioPass {
    pub stages: [RenderStage; 10],
    pub sigmas: Vec<f32>,
    pub direction: AudioScheduleDirection,
    pub sampler: String,
    pub scheduler: String,
    pub guidance: f32,
    pub stream: AudioStream,
    pub pricing: AudioPassPricing,
}

impl AudioPass {
    pub(super) fn compile(provider_id: &str, spec: AudioPassSpec<'_>) -> Result<Self> {
        let AudioPassSpec {
            sampler,
            scheduler,
            direction,
            sigmas,
            executed_steps,
            guidance,
            stream,
            pricing,
        } = spec;

        if sampler.trim().is_empty() || scheduler.trim().is_empty() || !guidance.is_finite() {
            return Err(Error::Unsupported(format!(
                "{provider_id} has an invalid audio pass sampler, scheduler, or guidance"
            )));
        }
        stream.validate()?;
        pricing.validate(&stream, executed_steps)?;

        let schedule_ok = if executed_steps == 0 {
            sigmas.as_slice() == [0.0]
        } else {
            executed_steps
                .checked_add(1)
                .is_some_and(|expected_len| sigmas.len() == expected_len)
                && sigmas.iter().all(|s| s.is_finite() && *s >= 0.0)
                && match direction {
                    AudioScheduleDirection::Descending => {
                        sigmas.windows(2).all(|w| w[0] >= w[1]) && sigmas.last() == Some(&0.0)
                    }
                    AudioScheduleDirection::Ascending => {
                        sigmas.windows(2).all(|w| w[0] <= w[1]) && sigmas.first() == Some(&0.0)
                    }
                }
        };
        if !schedule_ok {
            return Err(Error::Unsupported(format!(
                "{provider_id} has an invalid {:?} audio schedule for executed_steps={executed_steps}",
                direction
            )));
        }

        Ok(Self {
            stages: AUDIO_PASS_STAGES,
            sigmas,
            direction,
            sampler: sampler.to_owned(),
            scheduler: scheduler.to_owned(),
            guidance,
            stream,
            pricing,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_stream() -> AudioStream {
        AudioStream {
            sample_rate: 48_000,
            channels: 2,
            latent_frames: 100,
            latent_channels: 64,
            output_duration_secs: 4.0,
            denoised_duration_secs: 4.0,
        }
    }

    #[test]
    fn audio_stream_rejects_latent_element_overflow() {
        let overflow_stream = AudioStream {
            latent_frames: usize::MAX,
            latent_channels: 2,
            ..valid_stream()
        };
        assert!(matches!(
            overflow_stream.latent_elements(),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            overflow_stream.validate(),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            AudioPassPricing::flow_euler(4, 1, &overflow_stream),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            AudioPassPricing::rectified_flow(4, 4, 1, 0, 5, 0, &overflow_stream),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn audio_pass_compile_rejects_usize_max_steps_without_overflow() {
        let stream = valid_stream();
        // Manually construct a pricing payload with executed_steps == usize::MAX and
        // cfg_branches == 1 so `pricing.validate` passes and `AudioPass::compile` reaches the
        // schedule length check (`executed_steps.checked_add(1)`).
        let pricing = AudioPassPricing {
            executed_steps: usize::MAX,
            model_evaluations: usize::MAX,
            cfg_branches: 1,
            stochastic_noise_draws: 1,
            denoised_duration_secs: stream.denoised_duration_secs,
            output_duration_secs: stream.output_duration_secs,
            latent_frames: stream.latent_frames,
            latent_channels: stream.latent_channels,
            latent_elements: stream.latent_elements().unwrap(),
            schedule_device_elements: usize::MAX,
            seeded_noise_device_elements: 0,
            total_host_to_device_elements: usize::MAX,
        };
        let err = AudioPass::compile(
            "test_audio",
            AudioPassSpec {
                sampler: "flow-match-euler",
                scheduler: "flow-match-shifted",
                direction: AudioScheduleDirection::Descending,
                sigmas: vec![],
                executed_steps: usize::MAX,
                guidance: 1.0,
                stream: stream.clone(),
                pricing,
            },
        )
        .unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)));

        // Constructor also rejects usize::MAX steps rather than saturating.
        assert!(matches!(
            AudioPassPricing::flow_euler(usize::MAX, 1, &stream),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn audio_pass_pricing_enforces_cfg_branches_and_checked_overflow() {
        let stream = valid_stream();

        // cfg_branches == 0 is rejected by constructors and validate.
        assert!(matches!(
            AudioPassPricing::flow_euler(4, 0, &stream),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            AudioPassPricing::rectified_flow(4, 4, 0, 0, 5, 0, &stream),
            Err(Error::Unsupported(_))
        ));

        // cfg_branches > 1 requires model_evaluations >= executed_steps * cfg_branches.
        let mut underpriced = AudioPassPricing::flow_euler(4, 2, &stream).unwrap();
        assert_eq!(underpriced.model_evaluations, 8);
        assert!(underpriced.validate(&stream, 4).is_ok());

        underpriced.model_evaluations = 4;
        assert!(matches!(
            underpriced.validate(&stream, 4),
            Err(Error::Unsupported(_))
        ));
        underpriced.model_evaluations = 7;
        assert!(matches!(
            underpriced.validate(&stream, 4),
            Err(Error::Unsupported(_))
        ));

        // Overflow in executed_steps * cfg_branches is rejected instead of saturating.
        let overflow_evals = AudioPassPricing {
            executed_steps: usize::MAX,
            model_evaluations: usize::MAX,
            cfg_branches: 2,
            stochastic_noise_draws: 1,
            denoised_duration_secs: stream.denoised_duration_secs,
            output_duration_secs: stream.output_duration_secs,
            latent_frames: stream.latent_frames,
            latent_channels: stream.latent_channels,
            latent_elements: stream.latent_elements().unwrap(),
            schedule_device_elements: 0,
            seeded_noise_device_elements: 0,
            total_host_to_device_elements: 0,
        };
        assert!(matches!(
            overflow_evals.validate(&stream, usize::MAX),
            Err(Error::Unsupported(_))
        ));

        // Overflow in host-to-device sum and stochastic draws is rejected instead of saturating.
        assert!(matches!(
            AudioPassPricing::rectified_flow(4, 4, 1, usize::MAX, 5, 0, &stream),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            AudioPassPricing::rectified_flow(4, 4, 1, 0, usize::MAX, 1, &stream),
            Err(Error::Unsupported(_))
        ));
        let mut overflow_h2d = AudioPassPricing::flow_euler(4, 1, &stream).unwrap();
        overflow_h2d.schedule_device_elements = usize::MAX;
        overflow_h2d.seeded_noise_device_elements = 1;
        overflow_h2d.total_host_to_device_elements = usize::MAX;
        assert!(matches!(
            overflow_h2d.validate(&stream, 4),
            Err(Error::Unsupported(_))
        ));
    }
}
