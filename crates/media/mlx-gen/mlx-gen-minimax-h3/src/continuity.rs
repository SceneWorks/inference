//! Native packed-row hold and capture for linked H3 renders.

use std::ops::Range;

pub(crate) mod protection;

use gen_core_h3::h3_continuity::{H3CaptureLayout, H3CarryPlan, H3CarryPublication, H3CarrySpan};
use mlx_gen::{Error, Result};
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
        rows.mark_layout(layout)?;
        Ok(Some(rows))
    }

    /// Install compact clean predecessor rows in an early window's predictor view.
    /// The shared window solver continues to own its step-relative packed trajectory.
    pub(crate) fn prepare_window_prefix(
        layout: &mut PackedLayout,
        motion: &gen_core_h3::h3_windows::H3WindowLatents,
        video_latents: usize,
        audio_latents: usize,
        state: &MlxH3AvState,
    ) -> Result<Self> {
        let span = |frames| H3CarrySpan {
            source: 0..frames,
            target: 0..frames,
        };
        let video = if video_latents == 0 {
            Vec::new()
        } else {
            vec![held_rows(
                &span(video_latents),
                &motion.video,
                layout.num_condition_video_rows(),
                layout.rows_per_frame(),
                state.video.shape()[2],
            )?]
        };
        let audio = if audio_latents == 0 {
            Vec::new()
        } else {
            held_audio(
                &span(audio_latents),
                Some(&motion.audio),
                audio_latents,
                layout.geometry().num_audio_latents as usize,
                layout.num_condition_audio_rows(),
                state.audio.shape()[2],
            )?
        };
        let mut rows = Self { video, audio };
        rows.mark_layout(layout)?;
        Ok(rows)
    }

    fn mark_layout(&mut self, layout: &mut PackedLayout) -> Result<()> {
        // Prefix and end holds are separate per audio channel, in channel-major row order.
        self.audio.sort_unstable_by_key(|rows| rows.target.start);
        layout.mark_clean_targets(
            self.video.iter().map(|row| row.target.clone()),
            self.audio.iter().map(|row| row.target.clone()),
        )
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
    scene_tail: Option<Vec<f32>>,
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
                .origin_frame
                .map(|frame| video_span(frame..frame + 1))
                .transpose()?,
            video_tail: video_span(capture.video_tail.clone())?,
            audio_tail: audio_span(capture.audio_tail.clone())?,
            video_head: (!capture.video_head.is_empty())
                .then(|| video_span(capture.video_head.clone()))
                .transpose()?,
            audio_head: audio_span(capture.audio_head.clone())?,
            // The shared planner requests an extra read only when the last unheld reset
            // plane is outside the saved tail. Read exactly that one restored plane.
            scene_tail: capture
                .scene_tail_frame
                .map(|frame| video_span(frame..frame + 1))
                .transpose()?,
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

/// Snapshot the same unified pool for direct linked-clip and continuous generation.
pub(crate) fn live_unified_budget() -> Result<mlx_gen::gen_core::MemoryBudget> {
    let allocator_limit = mlx_rs::memory::get_memory_limit() as u64;
    let total_bytes = match mlx_gen::memory::recommended_working_set_bytes() {
        Some(recommended) if allocator_limit != 0 => recommended.min(allocator_limit),
        Some(recommended) => recommended,
        None => allocator_limit,
    };
    if total_bytes == 0 {
        return Err(Error::Unsupported(
            "minimax-h3: unified-memory capacity is unavailable".into(),
        ));
    }
    let mut budget = mlx_gen::memory::training_budget(total_bytes);
    budget.committed_bytes = mlx_rs::memory::get_active_memory() as u64;
    Ok(budget)
}

/// Direct generation can bypass an admitted execution handle. Check its incremental carry
/// allocation against the current MLX unified-memory headroom before staging components.
pub(crate) fn check_live_headroom(extra_bytes: u64) -> Result<()> {
    let budget = live_unified_budget()?;
    if !budget.fits(extra_bytes) {
        return Err(Error::Unsupported(format!(
            "minimax-h3 continuity: carry needs {extra_bytes} additional unified-memory bytes but only {} are available",
            budget.effective_bytes()
        )));
    }
    Ok(())
}

pub(crate) fn prepare_publication(
    plan: Option<&H3CarryPlan>,
    captured: Option<CapturedRows>,
) -> Result<Option<H3CarryPublication>> {
    match (plan, captured) {
        (Some(plan), Some(captured)) => Ok(Some(plan.build_publication_with_scene_tail(
            captured.origin,
            captured.video_tail,
            captured.audio_tail,
            captured.video_head,
            captured.audio_head,
            captured.scene_tail,
        )?)),
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::denoise::{
        adaln_schedule, denoise_av_with_holds, JointSchedule, JointStep, JointVelocity, TEXT_TAG,
    };

    #[test]
    fn the_solver_restores_held_bits_before_each_evaluation_and_after_the_last_step() {
        let mut layout = PackedLayout::build(
            JointGeometry::new(124, 4, 6).unwrap(),
            [1, 2, 2],
            &[TEXT_TAG; 5],
            2,
            &[],
        )
        .unwrap();
        let video_count = layout.video_indices().len();
        let audio_count = layout.audio_indices().len();
        let exact = [1.234_f32, -0.0_f32];
        let bits = exact.map(f32::to_bits);
        let holds = CarryRows {
            video: vec![HeldRows {
                target: 0..2,
                values: Array::from_slice(&exact, &[1, 2, 1]),
            }],
            audio: vec![HeldRows {
                target: 1..3,
                values: Array::from_slice(&exact, &[1, 2, 1]),
            }],
        };
        layout
            .mark_clean_targets(std::iter::once(0..2), std::iter::once(1..3))
            .unwrap();
        let schedule = JointSchedule::new(5).unwrap();
        let adaln = adaln_schedule(&schedule).unwrap();

        // A constant velocity changes every unheld row. This stub does no learned compute.
        struct Check {
            calls: usize,
            bits: [u32; 2],
        }
        impl JointVelocity for Check {
            fn forward(&mut self, step: &JointStep<'_>) -> Result<(Array, Array)> {
                assert_eq!(step.index, self.calls);
                self.calls += 1;
                for (rows, range) in [(step.video_rows, 0..2), (step.audio_rows, 1..3)] {
                    assert!(rows.as_slice::<f32>()[range]
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(self.bits));
                }
                let velocity =
                    |rows: &Array| Array::from_slice(&vec![1.0_f32; rows.size()], rows.shape());
                Ok((velocity(step.video_rows), velocity(step.audio_rows)))
            }
        }
        let mut model = Check { calls: 0, bits };
        let initial_video =
            Array::from_slice(&vec![0.0_f32; video_count], &[1, video_count as i32, 1]);
        let initial_audio =
            Array::from_slice(&vec![0.0_f32; audio_count], &[1, audio_count as i32, 1]);
        let (video, audio) = denoise_av_with_holds(
            &mut model,
            &layout,
            &schedule,
            &adaln,
            &initial_video,
            &initial_audio,
            &mlx_gen::CancelFlag::default(),
            &mut |_| {},
            None,
            Some(&holds),
        )
        .unwrap();
        assert_eq!(model.calls, schedule.num_evals());
        for (rows, held, unheld) in [(video, 0..2, 2usize), (audio, 1..3, 0)] {
            let rows = rows.as_slice::<f32>();
            assert_ne!(rows[unheld], 0.0);
            assert!(rows[held].iter().map(|x| x.to_bits()).eq(bits));
        }
    }
}
