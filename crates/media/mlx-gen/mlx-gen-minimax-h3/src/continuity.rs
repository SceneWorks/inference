//! Native packed-row hold and capture for linked H3 renders.

use std::ops::Range;

use gen_core_h3::h3_continuity::{H3CaptureLayout, H3CarryPlan, H3CarrySpan};
use mlx_gen::{CancelFlag, Error, Result};
use mlx_rs::ops::concatenate_axis;
use mlx_rs::Array;

use crate::audio_config::AUDIO_OUTPUT_CHANNELS;
use crate::denoise::{JointGeometry, PackedLayout};
use crate::drivers::MlxH3AvState;

struct HeldRows {
    target: Range<i32>,
    values: Array,
}

pub(crate) struct CarryRows {
    video: Vec<HeldRows>,
    audio: Vec<HeldRows>,
}

impl CarryRows {
    pub(crate) fn prepare(
        plan: Option<&H3CarryPlan>,
        layout: &mut PackedLayout,
        video: &Array,
        audio: &Array,
    ) -> Result<Option<Self>> {
        let Some(plan) = plan else {
            return Ok(None);
        };
        let g = layout.geometry();
        let video_prefix = layout.num_condition_video_rows();
        let audio_prefix = layout.num_condition_audio_rows();
        let target_audio_latents = g.num_audio_latents as usize;
        let video_rows_per_latent = (video.shape()[1] - video_prefix) / g.num_latent_frames;
        let mut rows = Self {
            video: Vec::new(),
            audio: Vec::new(),
        };
        if let Some(input) = plan.input() {
            for span in plan.video_holds() {
                rows.video.push(held_rows(
                    span,
                    input.video_tail(),
                    video_prefix,
                    video_rows_per_latent,
                    video.shape()[2],
                )?);
            }
            if let Some(span) = plan.audio_hold() {
                rows.audio.extend(held_audio(
                    span,
                    input.audio_tail(),
                    input.audio_tail_latents(),
                    target_audio_latents,
                    audio_prefix,
                    audio.shape()[2],
                )?);
            }
        }
        if let Some(end) = plan.end_input() {
            if let Some(span) = plan.end_video_hold() {
                rows.video.push(held_rows(
                    span,
                    end.video_head().ok_or_else(|| {
                        Error::Msg("minimax-h3 continuity: missing end-anchor video rows".into())
                    })?,
                    video_prefix,
                    video_rows_per_latent,
                    video.shape()[2],
                )?);
            }
            if let Some(span) = plan.end_audio_hold() {
                rows.audio.extend(held_audio(
                    span,
                    end.audio_head(),
                    end.audio_head_latents(),
                    target_audio_latents,
                    audio_prefix,
                    audio.shape()[2],
                )?);
            }
        }
        if rows.video.is_empty() && rows.audio.is_empty() {
            return Ok(None);
        }
        // Prefix and end holds are separate per audio channel, in channel-major row order.
        rows.audio.sort_unstable_by_key(|rows| rows.target.start);
        layout.mark_clean_targets(
            rows.video.iter().map(|row| row.target.clone()),
            rows.audio.iter().map(|row| row.target.clone()),
        )?;
        Ok(Some(rows))
    }

    pub(crate) fn apply(&self, state: MlxH3AvState) -> Result<MlxH3AvState> {
        Ok(MlxH3AvState {
            video: splice_rows(state.video, &self.video)?,
            audio: splice_rows(state.audio, &self.audio)?,
        })
    }
}

fn held_rows(
    span: &H3CarrySpan,
    source: &[f32],
    prefix_rows: i32,
    rows_per_latent: i32,
    features: i32,
) -> Result<HeldRows> {
    let to_rows = |t: usize| t as i32 * rows_per_latent;
    let source_range = to_rows(span.source.start) as usize * features as usize
        ..to_rows(span.source.end) as usize * features as usize;
    let values = source
        .get(source_range)
        .ok_or_else(|| Error::Msg("minimax-h3 continuity: held rows exceed source shape".into()))?;
    let target =
        (prefix_rows + to_rows(span.target.start))..(prefix_rows + to_rows(span.target.end));
    Ok(HeldRows {
        values: Array::from_slice(values, &[1, target.end - target.start, features]),
        target,
    })
}

fn held_audio(
    span: &H3CarrySpan,
    source: Option<&[f32]>,
    source_latents: usize,
    target_latents: usize,
    prefix_rows: i32,
    features: i32,
) -> Result<Vec<HeldRows>> {
    let source = source
        .ok_or_else(|| Error::Msg("minimax-h3 continuity: missing held audio rows".into()))?;
    (0..usize::from(AUDIO_OUTPUT_CHANNELS))
        .map(|channel| {
            let source_offset = channel * source_latents;
            let span = H3CarrySpan {
                source: (source_offset + span.source.start)..(source_offset + span.source.end),
                target: span.target.clone(),
            };
            let prefix = prefix_rows + (channel * target_latents) as i32;
            held_rows(&span, source, prefix, 1, features)
        })
        .collect()
}

fn splice_rows(current: Array, held: &[HeldRows]) -> Result<Array> {
    if held.is_empty() {
        return Ok(current);
    }
    let count = current.shape()[1];
    let mut cursor = 0;
    let mut parts = Vec::with_capacity(held.len() * 2 + 1);
    for hold in held {
        if hold.target.start < cursor || hold.target.end > count {
            return Err(Error::Msg(
                "minimax-h3 continuity: held rows do not fit the generated sequence".into(),
            ));
        }
        if cursor < hold.target.start {
            parts.push(mlx_gen::attention::slice_axis(
                &current,
                1,
                cursor,
                hold.target.start - cursor,
            )?);
        }
        parts.push(hold.values.clone());
        cursor = hold.target.end;
    }
    if cursor < count {
        parts.push(mlx_gen::attention::slice_axis(
            &current,
            1,
            cursor,
            count - cursor,
        )?);
    }
    // The same splice runs after the final Euler step, restoring genuine source values before
    // both the decoder and continuation capture consume the output.
    Ok(concatenate_axis(&parts, 1)?)
}

pub(crate) struct CapturedRows {
    origin: Option<Vec<f32>>,
    video_tail: Vec<f32>,
    audio_tail: Option<Vec<f32>>,
    video_head: Option<Vec<f32>>,
    audio_head: Option<Vec<f32>>,
}

/// Retain only aliases of the final packed arrays until the caller releases the DiT.
/// The host state is allocated before either decode or output trimming.
pub(crate) struct PendingCapture<'a> {
    pub(crate) layout: &'a H3CaptureLayout,
    pub(crate) geometry: JointGeometry,
    pub(crate) video: Array,
    pub(crate) audio: Array,
}

impl PendingCapture<'_> {
    pub(crate) fn readback(self) -> Result<CapturedRows> {
        let capture = self.layout;
        let geometry = self.geometry;
        let video = &self.video;
        let audio = &self.audio;
        let video_rows_per_latent = video.shape()[1] / geometry.num_latent_frames;
        let video_span = |span: Range<usize>| {
            read_rows(
                video,
                span.start as i32 * video_rows_per_latent,
                span.len() as i32 * video_rows_per_latent,
            )
        };
        let audio_span = |span: Range<usize>| -> Result<Option<Vec<f32>>> {
            if span.is_empty() {
                return Ok(None);
            }
            let count = span.len() as i32;
            let mut result = Vec::with_capacity(
                span.len() * audio.shape()[2] as usize * usize::from(AUDIO_OUTPUT_CHANNELS),
            );
            for channel in 0..i32::from(AUDIO_OUTPUT_CHANNELS) {
                let start = channel * geometry.num_audio_latents + span.start as i32;
                result.extend(read_rows(audio, start, count)?);
            }
            Ok(Some(result))
        };
        Ok(CapturedRows {
            origin: capture
                .capture_origin
                .then(|| video_span(0..1))
                .transpose()?,
            video_tail: video_span(capture.video_tail.clone())?,
            audio_tail: audio_span(capture.audio_tail.clone())?,
            video_head: (!capture.video_head.is_empty())
                .then(|| video_span(capture.video_head.clone()))
                .transpose()?,
            audio_head: audio_span(capture.audio_head.clone())?,
        })
    }
}

fn read_rows(rows: &Array, start: i32, count: i32) -> Result<Vec<f32>> {
    let copy = crate::tensor::slice_axis(rows, 1, start, start + count)?;
    let copy = mlx_gen::array::contiguous(&copy)?;
    mlx_gen::exec_policy::materialize(&copy)?;
    copy.try_as_slice::<f32>()
        .map(<[f32]>::to_vec)
        .map_err(|error| {
            Error::Msg(format!(
                "minimax-h3 continuity: cannot read packed rows: {error}"
            ))
        })
}

pub(crate) fn publish(
    plan: Option<&H3CarryPlan>,
    captured: Option<CapturedRows>,
    cancel: &CancelFlag,
) -> Result<()> {
    if let (Some(plan), Some(captured)) = (plan, captured) {
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        plan.publish(
            captured.origin,
            captured.video_tail,
            captured.audio_tail,
            captured.video_head,
            captured.audio_head,
        )?;
    }
    Ok(())
}
