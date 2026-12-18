//! Native latent transport for the fixed two-stage LTX-2.3 A/V trajectory.

use std::ops::Range;

use candle_gen::candle_core::{Device, Result, Tensor};
use candle_gen::gen_core::ltx_continuity::{LtxCarryStage, LtxCarryStageBuffers};
use gen_core_ltx::ltx_continuity::{LtxCaptureLayout, LtxCarryHold, LtxCarryPlan};

use crate::{
    conditioning::Keyframe,
    config::{AUDIO_LATENT_CHANNELS, AUDIO_MEL_BINS, LATENT_CHANNELS},
    pipeline::flatten_latent,
};

struct Rows {
    target: Range<usize>,
    clean: Tensor,
}

pub(crate) struct NativeCarryStage {
    video: Vec<Rows>,
    audio: Vec<Rows>,
    audio_mask: Option<Tensor>,
    scene: Option<(usize, f32, Tensor)>,
    video_tokens_per_row: usize,
}

impl NativeCarryStage {
    pub(crate) fn new(
        plan: &LtxCarryPlan,
        stage: LtxCarryStage,
        h: usize,
        w: usize,
        device: &Device,
    ) -> Result<Self> {
        let mut video = Vec::with_capacity(2);
        let mut audio = Vec::with_capacity(2);
        for (state, video_hold, audio_hold, head) in [
            (
                plan.input_state(),
                plan.video_hold(),
                plan.audio_hold(),
                false,
            ),
            (
                plan.end_state(),
                plan.end_video_hold(),
                plan.end_audio_hold(),
                true,
            ),
        ] {
            let Some(state) = state else { continue };
            if let Some(hold) = video_hold {
                let source = if head {
                    state.video_head(stage)
                } else {
                    state.video_tail(stage)
                };
                let shape = (hold.source.len(), LATENT_CHANNELS, h, w);
                let clean = Tensor::from_slice(
                    select_rows(source, hold, LATENT_CHANNELS * h * w),
                    shape,
                    device,
                )?
                .transpose(0, 1)?
                .unsqueeze(0)?
                .contiguous()?;
                video.push(Rows {
                    target: hold.target.clone(),
                    clean,
                });
            }
            if let Some(hold) = audio_hold {
                let source = if head {
                    state.audio_head(stage)
                } else {
                    state.audio_tail(stage)
                };
                let c = AUDIO_LATENT_CHANNELS as usize;
                let m = AUDIO_MEL_BINS as usize;
                let clean = Tensor::from_slice(
                    select_rows(source, hold, c * m),
                    (hold.source.len(), c, m),
                    device,
                )?
                .transpose(0, 1)?
                .unsqueeze(0)?
                .contiguous()?;
                audio.push(Rows {
                    target: hold.target.clone(),
                    clean,
                });
            }
        }
        let audio_mask = if audio.is_empty() {
            None
        } else {
            let frames = plan.audio_frames();
            let mut mask = vec![1f32; frames];
            for hold in &audio {
                mask[hold.target.clone()].fill(0.0);
            }
            Some(Tensor::from_vec(mask, (1, frames), device)?)
        };
        let scene = match (plan.scene_anchor(), plan.scene_state()) {
            (Some((row, strength)), Some(reference)) => Some((
                row,
                strength,
                Tensor::from_slice(
                    reference.scene(stage),
                    (1, LATENT_CHANNELS, 1, h, w),
                    device,
                )?,
            )),
            _ => None,
        };
        Ok(Self {
            video,
            audio,
            audio_mask,
            scene,
            video_tokens_per_row: h * w,
        })
    }

    pub(crate) fn has_video_conditioning(&self) -> bool {
        !self.video.is_empty() || self.scene.is_some()
    }

    pub(crate) fn video_keyframes(&self) -> impl Iterator<Item = Keyframe<'_>> {
        self.video
            .iter()
            .map(|hold| Keyframe {
                latent: &hold.clean,
                frame_idx: hold.target.start,
                strength: 1.0,
            })
            .chain(self.scene.iter().map(|(row, strength, latent)| Keyframe {
                latent,
                frame_idx: *row,
                strength: *strength,
            }))
    }

    pub(crate) fn audio_timesteps(&self, sigma: f32) -> Result<Option<Tensor>> {
        self.audio_mask
            .as_ref()
            .map(|mask| mask * f64::from(sigma))
            .transpose()
    }

    pub(crate) fn pin_audio(&self, audio: &Tensor) -> Result<Tensor> {
        replace_rows(
            audio,
            2,
            self.audio
                .iter()
                .map(|hold| Ok((hold.target.clone(), hold.clean.clone()))),
        )
    }

    pub(crate) fn pin_video_tokens(&self, video: &Tensor) -> Result<Tensor> {
        let n = self.video_tokens_per_row;
        replace_rows(
            video,
            1,
            self.video.iter().map(|hold| {
                Ok((
                    hold.target.start * n..hold.target.end * n,
                    flatten_latent(&hold.clean)?,
                ))
            }),
        )
    }

    pub(crate) fn immobilized(&self) -> bool {
        !self.video.is_empty() || !self.audio.is_empty()
    }
}

fn select_rows<'a>(source: &'a [f32], hold: &LtxCarryHold, stride: usize) -> &'a [f32] {
    &source[hold.source.start * stride..hold.source.end * stride]
}

// Reinsert frozen rows without arithmetic, including signed zeros and the final sigma-zero state.
pub(crate) fn replace_rows(
    base: &Tensor,
    dim: usize,
    holds: impl Iterator<Item = Result<(Range<usize>, Tensor)>>,
) -> Result<Tensor> {
    let mut holds = holds.peekable();
    if holds.peek().is_none() {
        return Ok(base.clone());
    }
    let mut parts = Vec::with_capacity(5);
    let mut cursor = 0;
    for hold in holds {
        let (target, clean) = hold?;
        if target.start > cursor {
            parts.push(base.narrow(dim, cursor, target.start - cursor)?);
        }
        parts.push(clean);
        cursor = target.end;
    }
    let len = base.dim(dim)?;
    if len > cursor {
        parts.push(base.narrow(dim, cursor, len - cursor)?);
    }
    Tensor::cat(&parts, dim)
}

pub(crate) fn capture(
    layout: &LtxCaptureLayout,
    video: &Tensor,
    audio: &Tensor,
) -> Result<LtxCarryStageBuffers> {
    let rows = &layout.rows;
    Ok(LtxCarryStageBuffers {
        video_tail: save_rows(video, rows.video_tail.clone())?,
        video_head: save_rows(video, rows.video_head.clone())?,
        audio_tail: save_rows(audio, rows.audio_tail.clone())?,
        audio_head: save_rows(audio, rows.audio_head.clone())?,
        scene: layout
            .scene_row
            .map(|row| save_rows(video, row..row + 1))
            .transpose()?
            .unwrap_or_default()
            .into(),
    })
}

fn save_rows(latent: &Tensor, rows: Range<usize>) -> Result<Vec<f32>> {
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    latent
        .narrow(2, rows.start, rows.len())?
        .transpose(1, 2)?
        .contiguous()?
        .flatten_all()?
        .to_vec1()
}

pub(crate) struct CarryRender {
    pub(crate) plan: LtxCarryPlan,
    pub(crate) weights: std::sync::Arc<gen_core_ltx::ltx_continuity::LtxCarryWeightSeal>,
    pub(crate) seed: u64,
    captured: [Option<LtxCarryStageBuffers>; 2],
}

impl CarryRender {
    pub(crate) fn new(
        plan: LtxCarryPlan,
        weights: std::sync::Arc<gen_core_ltx::ltx_continuity::LtxCarryWeightSeal>,
        seed: u64,
    ) -> candle_gen::gen_core::Result<Self> {
        plan.verify_weights(weights.digest())?;
        Ok(Self {
            plan,
            weights,
            seed,
            captured: [None, None],
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_stage(
        &mut self,
        stage: LtxCarryStage,
        steps: u32,
        video: &Tensor,
        audio: &Tensor,
        video_grid: &Tensor,
        audio_grid: &Tensor,
        native: Option<&NativeCarryStage>,
    ) -> Result<()> {
        if let Some(layout) = self.plan.capture_layout() {
            self.captured[stage as usize] = Some(capture(layout, video, audio)?);
        }
        #[cfg(feature = "model-inference-proof")]
        self.audit_stage(stage, steps, video, audio, video_grid, audio_grid, native)?;
        #[cfg(not(feature = "model-inference-proof"))]
        let _ = (steps, video_grid, audio_grid, native);
        Ok(())
    }

    pub(crate) fn finish(
        self,
        images: &[candle_gen::gen_core::Image],
        audio: &mut Option<candle_gen::gen_core::AudioTrack>,
    ) -> candle_gen::gen_core::Result<Option<gen_core_ltx::ltx_continuity::LtxCarryPublication>>
    {
        use candle_gen::gen_core::Error;
        if images.len() != self.plan.geometry().frames {
            return Err(Error::Msg(
                "ltx: continuity must return the full decoded clip".into(),
            ));
        }
        self.weights.verify_unchanged()?;
        if self.plan.audio_enabled() {
            let track = audio.as_mut().ok_or_else(|| {
                Error::Msg(
                    "ltx: the selected checkpoint cannot decode the continuity soundtrack".into(),
                )
            })?;
            let adjustment = self.plan.fit_output_audio(track)?;
            candle_gen::execution::policy(
                "ltx_carry_pcm_adjustment",
                serde_json::json!(adjustment),
            );
        } else {
            *audio = None;
        }
        match self.captured {
            [Some(first), Some(second)] => self
                .plan
                .prepare_capture(self.weights.digest(), self.seed, [first, second])
                .map(Some),
            [None, None] if self.plan.capture_layout().is_none() => Ok(None),
            _ => Err(Error::Msg(
                "ltx: continuity capture requires both stages".into(),
            )),
        }
    }

    #[cfg(feature = "model-inference-proof")]
    #[allow(clippy::too_many_arguments)]
    fn audit_stage(
        &self,
        stage: LtxCarryStage,
        steps: u32,
        video: &Tensor,
        audio: &Tensor,
        video_grid: &Tensor,
        audio_grid: &Tensor,
        native: Option<&NativeCarryStage>,
    ) -> Result<()> {
        use sha2::{Digest, Sha256};

        let native = native.expect("continuity stage is materialized");
        let (_, channels, frames, height, width) = video.dims5()?;
        let (_, audio_channels, audio_frames, bands) = audio.dims4()?;
        let mut unheld = Sha256::new();
        for row in 0..frames {
            if !native.video.iter().any(|held| held.target.contains(&row)) {
                for value in save_rows(video, row..row + 1)? {
                    unheld.update(value.to_le_bytes());
                }
            }
        }
        let read_interval = |grid: &Tensor| -> Result<Vec<f32>> {
            grid.narrow(1, 0, 1)?
                .narrow(2, 0, 1)?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        let video_pos = read_interval(video_grid)?;
        let audio_pos = read_interval(audio_grid)?;
        let fps = self.plan.geometry().fps as f32;
        // The right endpoint has no causal clamp, including at the first global audio row.
        let audio_start = ((audio_pos[1] * 100.0 - 1.0) / 4.0).round() as u64;
        candle_gen::execution::policy(
            "ltx_carry_native_stage",
            serde_json::json!({
                "stage": (stage as usize) + 1,
                "steps": steps,
                "video_shape": [frames, channels, height, width],
                "audio_shape": [audio_frames, audio_channels, bands],
                "video_held_rows": native.video.iter().map(|held| held.target.len()).sum::<usize>(),
                "audio_held_rows": native.audio.iter().map(|held| held.target.len()).sum::<usize>(),
                "video_first_interval_frames": [(video_pos[0] * fps).round() as u64, (video_pos[1] * fps).round() as u64],
                "audio_start_latent": audio_start,
                "scene_anchor_row": native.scene.as_ref().map(|(row, _, _)| *row),
                "unheld_video_sha256": format!("{:x}", unheld.finalize()),
            }),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn start_and_end_restore_exact_rows_and_leave_the_seam_free() -> Result<()> {
        let dev = &Device::Cpu;
        let base = Tensor::new(&[0f32, 11., 12., 13., 14., 15., 16., 17.], dev)?;
        let start = Tensor::new(&[-0f32, 1.5], dev)?;
        let end = Tensor::new(&[2.5f32, 3.5], dev)?;
        let pinned = replace_rows(&base, 0, [Ok((0..2, start)), Ok((6..8, end))].into_iter())?;
        let bits: Vec<u32> = pinned
            .to_vec1::<f32>()?
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(
            bits,
            [-0f32, 1.5, 12.0, 13.0, 14.0, 15.0, 2.5, 3.5].map(f32::to_bits)
        );
        Ok(())
    }

    #[test]
    fn absolute_rotary_intervals_reuse_the_parent_boundary() -> Result<()> {
        let dev = &Device::Cpu;
        let parent = crate::rope::create_position_grid_at(9, 1, 1, 24.0, 0, dev)?;
        let next = crate::rope::create_position_grid_at(9, 1, 1, 24.0, 5, dev)?;
        let interval = |grid: &Tensor, first| {
            grid.narrow(1, 0, 1)?
                .narrow(2, first, 1)?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        assert_eq!(interval(&parent, 5)?, vec![33.0 / 24.0, 41.0 / 24.0]);
        assert_eq!(interval(&parent, 5)?, interval(&next, 0)?);

        let parent = crate::rope::create_audio_position_grid_at(68, 0, dev)?;
        let next = crate::rope::create_audio_position_grid_at(67, 42, dev)?;
        assert_eq!(interval(&parent, 42)?, interval(&next, 0)?);
        Ok(())
    }
}
