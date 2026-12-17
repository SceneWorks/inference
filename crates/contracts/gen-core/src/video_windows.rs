//! Bounded video-window request, stream, and completion contracts.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::{Image, Result};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoWindowBlend {
    Uniform,
    #[default]
    Linear,
    Cosine,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VideoWindowOverride {
    pub window: usize,
    pub prompt: Option<String>,
    pub seed: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct VideoWindowRequest {
    pub total_frames: usize,
    pub window_frames: usize,
    pub overlap_frames: usize,
    /// Number of native evaluations completed before cross-window prediction fusion.
    pub handoff_step: usize,
    pub blend: VideoWindowBlend,
    pub blend_strength: f32,
    pub seed: u64,
    pub windows: Vec<VideoWindowOverride>,
    /// Local storage reserved by the caller for this specific job.
    pub workspace: PathBuf,
    /// Optional upper bound for persisted scheduler checkpoints and temporary slot writes.
    pub checkpoint_byte_limit: Option<u64>,
    /// Zero-based window to pause after its early handoff has been saved.
    pub pause_after_window: Option<usize>,
    /// Positive number of complete late sweeps to save before pausing.
    pub pause_after_blend_step: Option<usize>,
    /// Require every checkpoint through this completed late sweep without native evaluations.
    pub require_resume_after_blend_step: Option<usize>,
    /// Finish one physical window locally for a preview. Later synchronized fusion can
    /// change its output, and the preview does not apply late scene-protection settings.
    pub preview_on_pause: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoWindowStatus {
    Paused,
    Complete,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoWindowRun {
    pub status: VideoWindowStatus,
    pub window_count: usize,
    pub early_windows: usize,
    pub blend_steps: usize,
    pub reused_checkpoints: usize,
    pub written_checkpoints: usize,
    /// Native calls for clean local finishes, previews and first-plane correction.
    #[serde(default)]
    pub auxiliary_evaluations: usize,
    /// Planned terminal frame count; a paused render has not published this output.
    pub frames: u64,
    pub sample_frames: u64,
}

#[derive(Debug)]
pub struct VideoWindowChunk<'a> {
    pub window: usize,
    pub frame_start: u64,
    pub frames: &'a [Image],
    pub sample_start: u64,
    /// Interleaved PCM sample values.
    pub audio: &'a [f32],
    pub sample_rate: u32,
    pub channels: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoWindowEvaluationPhase {
    Early,
    Scene,
    Context,
    Blend,
    Preview,
    FrontTarget,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoWindowEvaluation {
    pub window: usize,
    pub step: usize,
    pub phase: VideoWindowEvaluationPhase,
    pub scene_front_applied: bool,
    pub clean_motion_video_planes: usize,
    pub clean_motion_audio_latents: usize,
}

/// Actual native conditioning selected for a physical window evaluation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoWindowConditioningObservation {
    pub checkpoint: String,
    pub task: String,
    pub count: usize,
}

/// Exact first video plane verified against the clean bootstrap immediately before decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VideoWindowCleanOrigin {
    pub bootstrap_sha256: [u8; 32],
    pub decode_input_sha256: [u8; 32],
}

/// Observed normalized velocity fusion for one window and native evaluation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VideoWindowFusion {
    pub window: usize,
    pub step: usize,
    pub video_overlap_rows: usize,
    pub audio_overlap_rows: usize,
    /// Temporary front substitutions whose velocity this output window omitted.
    pub excluded_front_video_planes: usize,
    pub max_weight_sum_error: f64,
}

/// The caller stages streamed output. Only `complete` authorizes publishing the final media.
/// Errors and cancellation may leave a partial, uncommitted staging attempt.
pub trait VideoWindowSink {
    fn push(&mut self, chunk: VideoWindowChunk<'_>) -> Result<()>;

    fn preview(&mut self, _chunk: VideoWindowChunk<'_>) -> Result<()> {
        Ok(())
    }

    fn checkpoint(&mut self, _run: &VideoWindowRun) -> Result<()> {
        Ok(())
    }

    fn evaluation(&mut self, _observed: VideoWindowEvaluation) -> Result<()> {
        Ok(())
    }

    fn conditioning(
        &mut self,
        _window: usize,
        _actual: VideoWindowConditioningObservation,
    ) -> Result<()> {
        Ok(())
    }

    fn clean_origin(&mut self, _observed: VideoWindowCleanOrigin) -> Result<()> {
        Ok(())
    }

    fn fusion(&mut self, _observed: VideoWindowFusion) -> Result<()> {
        Ok(())
    }

    fn complete(&mut self, _run: &VideoWindowRun) -> Result<()> {
        Ok(())
    }
}
