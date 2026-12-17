//! Native target-row holds and capture for H3 video continuity.

use std::ops::Range;

use candle_gen::candle_core::{Device, Tensor};
use candle_gen::{CandleError, Result};
use gen_core_h3::h3_continuity::{H3CarryPlan, H3CarryPublication, H3CarrySpan, H3CarryWeightSeal};

use crate::audio_config::{AUDIO_LATENT_CHANNELS, AUDIO_OUTPUT_CHANNELS};
use crate::denoise::PackedLayout;
use crate::drivers::CandleH3AvState;

pub(crate) struct RenderContinuity {
    pub(crate) plan: H3CarryPlan,
    pub(crate) weights: H3CarryWeightSeal,
    pub(crate) device_bytes: u64,
    captured: Option<CapturedRows>,
}

struct CapturedRows {
    origin: Option<Vec<f32>>,
    scene_tail: Option<Vec<f32>>,
    video_tail: Vec<f32>,
    audio_tail: Option<Vec<f32>>,
    video_head: Option<Vec<f32>>,
    audio_head: Option<Vec<f32>>,
}

impl RenderContinuity {
    pub(crate) fn new(plan: H3CarryPlan, weights: H3CarryWeightSeal, device_bytes: u64) -> Self {
        Self {
            plan,
            weights,
            device_bytes,
            captured: None,
        }
    }

    /// The driver has restored the true rows in its terminal state. Slice just the requested
    /// target latents to host before VAE decode or guide output trimming.
    pub(crate) fn capture(
        &mut self,
        layout: &PackedLayout,
        video: &Tensor,
        audio: &Tensor,
    ) -> Result<()> {
        let Some(capture) = self.plan.capture_layout() else {
            return Ok(());
        };
        let video_latents = |range: Range<usize>| {
            let stride = layout.rows_per_frame();
            video
                .narrow(1, range.start * stride, range.len() * stride)?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        let audio_latents = |range: Range<usize>| -> Result<Option<Vec<f32>>> {
            if range.is_empty() {
                return Ok(None);
            }
            let shaped = audio.reshape((
                AUDIO_OUTPUT_CHANNELS as usize,
                layout.geometry().num_audio_latents,
                AUDIO_LATENT_CHANNELS,
            ))?;
            Ok(Some(
                shaped
                    .narrow(1, range.start, range.len())?
                    .flatten_all()?
                    .to_vec1::<f32>()?,
            ))
        };
        self.captured = Some(CapturedRows {
            origin: capture
                .origin_frame
                .map(|index| video_latents(index..index + 1))
                .transpose()?,
            scene_tail: capture
                .scene_tail_frame
                .map(|index| video_latents(index..index + 1))
                .transpose()?,
            video_tail: video_latents(capture.video_tail.clone())?,
            audio_tail: audio_latents(capture.audio_tail.clone())?,
            video_head: (!capture.video_head.is_empty())
                .then(|| video_latents(capture.video_head.clone()))
                .transpose()?,
            audio_head: audio_latents(capture.audio_head.clone())?,
        });
        Ok(())
    }

    pub(crate) fn into_publication(self) -> Result<Option<H3CarryPublication>> {
        if let Some(rows) = self.captured {
            return Ok(Some(self.plan.build_publication_with_scene_tail(
                rows.origin,
                rows.video_tail,
                rows.audio_tail,
                rows.video_head,
                rows.audio_head,
                rows.scene_tail,
            )?));
        }
        if self.plan.capture_layout().is_some() {
            return Err(CandleError::Msg(
                "minimax-h3: requested continuity capture was not prepared".into(),
            ));
        }
        Ok(None)
    }
}

pub(crate) struct RowReplacement {
    pub(crate) target: Range<usize>,
    pub(crate) values: Tensor,
}

impl RowReplacement {
    #[allow(clippy::too_many_arguments)]
    fn from_span(
        span: &H3CarrySpan,
        source: &[f32],
        rows_per_latent: usize,
        features: usize,
        source_offset: usize,
        target_offset: usize,
        device: &Device,
    ) -> Result<Self> {
        let source_start = source_offset + span.source.start * rows_per_latent;
        let target_start = target_offset + span.target.start * rows_per_latent;
        let rows = span.target.len() * rows_per_latent;
        let source = source
            .get(source_start * features..(source_start + rows) * features)
            .ok_or_else(|| {
                CandleError::Msg("minimax-h3: incompatible continuity source rows".into())
            })?;
        Ok(Self {
            target: target_start..target_start + rows,
            values: Tensor::from_slice(source, (1, rows, features), device)?,
        })
    }
}

/// The device-side form of the validated temporal mask. Only the held values are uploaded.
pub(crate) struct HeldRows {
    video: Vec<RowReplacement>,
    audio: Vec<RowReplacement>,
}

impl HeldRows {
    pub(crate) fn new(
        plan: &H3CarryPlan,
        layout: &mut PackedLayout,
        initial_video: &Tensor,
    ) -> Result<Self> {
        let mut video = Vec::new();
        let mut audio = Vec::new();
        let (_, _, features) = initial_video.dims3()?;
        let device = initial_video.device();
        let video_stride = layout.rows_per_frame();
        let video_offset = layout.num_condition_video_rows();
        if let Some(state) = plan.input() {
            for span in plan.video_holds() {
                video.push(RowReplacement::from_span(
                    span,
                    state.video_tail(),
                    video_stride,
                    features,
                    0,
                    video_offset,
                    device,
                )?);
            }
        }
        if let (Some(state), Some(span)) = (plan.end_input(), plan.end_video_hold()) {
            video.push(RowReplacement::from_span(
                span,
                state.video_head().ok_or_else(|| {
                    CandleError::Msg(
                        "minimax-h3: continuity end hold has no source video rows".into(),
                    )
                })?,
                video_stride,
                features,
                0,
                video_offset,
                device,
            )?);
        }
        // Each audio channel owns a contiguous block of target time rows. Guide/reference audio
        // comes before both blocks, so offset once past it and then stride by the target clock.
        let audio_stride = layout.geometry().num_audio_latents;
        let audio_offset = layout.num_condition_audio_rows();
        let head = plan
            .input()
            .zip(plan.audio_hold())
            .map(|(state, span)| (state.audio_tail(), state.audio_tail_latents(), span));
        let end = plan
            .end_input()
            .zip(plan.end_audio_hold())
            .map(|(state, span)| (state.audio_head(), state.audio_head_latents(), span));
        for channel in 0..AUDIO_OUTPUT_CHANNELS as usize {
            for (values, source_stride, span) in head.iter().chain(end.iter()).copied() {
                let values = values.ok_or_else(|| {
                    CandleError::Msg(
                        "minimax-h3: continuity audio hold has no source samples".into(),
                    )
                })?;
                audio.push(RowReplacement::from_span(
                    span,
                    values,
                    1,
                    AUDIO_LATENT_CHANNELS,
                    channel * source_stride,
                    audio_offset + channel * audio_stride,
                    device,
                )?);
            }
        }
        layout.mark_clean_holds(
            video.iter().map(|rows| rows.target.clone()),
            audio.iter().map(|rows| rows.target.clone()),
        )?;
        Ok(Self { video, audio })
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.video.is_empty() && self.audio.is_empty()
    }

    pub(crate) fn restore(
        &self,
        state: CandleH3AvState,
    ) -> candle_gen::gen_core::Result<CandleH3AvState> {
        Ok(CandleH3AvState {
            video: replace_rows(&state.video, &self.video, None)?,
            audio: replace_rows(&state.audio, &self.audio, None)?,
        })
    }
}

// Copy the held rows without floating-point arithmetic, preserving their exact bits. For each
// modality a single concat allocates the destination and copies the untouched spans as views.
pub(crate) fn replace_rows(
    rows: &Tensor,
    replacements: &[RowReplacement],
    suffix: Option<&Tensor>,
) -> Result<Tensor> {
    if replacements.is_empty() && suffix.is_none() {
        return Ok(rows.clone());
    }
    let total = rows.dim(1)?;
    let mut segments = Vec::with_capacity(replacements.len() * 2 + 1);
    let mut cursor = 0;
    for r in replacements {
        if r.target.start < cursor || r.target.end > total {
            return Err(CandleError::Msg(
                "minimax-h3: continuity target rows are incompatible or overlap".into(),
            ));
        }
        if cursor < r.target.start {
            segments.push(rows.narrow(1, cursor, r.target.start - cursor)?);
        }
        cursor = r.target.end;
        segments.push(r.values.clone());
    }
    if cursor < total {
        segments.push(rows.narrow(1, cursor, total - cursor)?);
    }
    segments.extend(suffix.cloned());
    Ok(Tensor::cat(&segments, 1)?)
}
