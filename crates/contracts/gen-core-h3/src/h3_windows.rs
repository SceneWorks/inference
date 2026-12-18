//! Native H3 timeline planning and portable checkpoint-backed joint AV evaluation.

use std::collections::BTreeMap;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use gen_core::h3_continuity::{
    audio_latents_for_frames, clock_boundary, h3_clip_grid, video_latents_for_span,
    H3CarryGeometry, H3_CONTINUITY_AUDIO_HZ, H3_CONTINUITY_FPS,
};
use gen_core::h3_protection::{H3Protection, H3SceneFrame, H3SceneSource};
use gen_core::video_windows::{VideoWindowBlend, VideoWindowRequest};
use gen_core::{AudioTrack, Conditioning, Error, GenerationRequest, H3Checkpoint, Image, Result};
use sha2::{Digest, Sha256};

use crate::h3_memory::{MAX_FRAMES, MIN_FRAMES};
use crate::h3_plan::{H3_DEFAULT_VIDEO_STEPS, H3_MAX_VIDEO_STEPS};
use crate::h3_protection::H3ProtectionPlan;
use crate::h3_schedule::{JointSchedule, AUDIO_SIGMA_SHIFT, VIDEO_SIGMA_SHIFT};

mod runtime;
mod store;
#[cfg(test)]
mod tests;

pub use runtime::run_windows;

const AUDIO_RATE: u32 = crate::h3_audio_config::AUDIO_SAMPLE_RATE;
// Keep global rotary positions within the exact integer range of f32 and leave room
// for the base prompt offset, the fractional video clock, and terminal padding.
const MAX_TIMELINE_FRAMES: usize = 1 << 22;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct H3Window {
    pub index: usize,
    pub start_frame: u64,
    pub frames: usize,
    pub prompt: Arc<str>,
    pub seed: u64,
    pub video_latents: Range<usize>,
    pub audio_latents: Range<usize>,
    /// Absolute output interval emitted from this physical decoded window.
    pub output_frames: Range<u64>,
}

impl H3Window {
    /// Continuous-stream sample count per channel before its final output crop.
    pub fn native_audio_samples(&self, rate: u32) -> Result<usize> {
        let end = self
            .start_frame
            .checked_add(self.frames as u64)
            .ok_or_else(|| invalid("window end overflows"))?;
        usize::try_from(sample_span(self.start_frame, end, rate)?)
            .map_err(|_| invalid("native audio length exceeds platform limits"))
    }

    /// Absolute sample corresponding to this window's first packed audio latent.
    pub fn decoder_audio_origin(&self, rate: u32) -> Result<u64> {
        if rate == 0 {
            return Err(invalid("audio sample rate must be positive"));
        }
        let hz = u128::from(H3_CONTINUITY_AUDIO_HZ);
        u64::try_from((self.audio_latents.start as u128 * u128::from(rate) + hz / 2) / hz)
            .map_err(|_| invalid("audio latent sample origin overflows"))
    }

    /// Fit decoded PCM from the latent origin through the physical window's absolute end.
    /// This can differ from the frame-to-frame sample span by one fraction of a latent tick.
    pub fn decoder_audio_samples(&self, rate: u32) -> Result<usize> {
        let end = self
            .start_frame
            .checked_add(self.frames as u64)
            .ok_or_else(|| invalid("window end overflows"))?;
        let count = clock_boundary(end, rate)?
            .checked_sub(self.decoder_audio_origin(rate)?)
            .ok_or_else(|| invalid("audio latent origin is past the physical window"))?;
        usize::try_from(count).map_err(|_| invalid("native audio length exceeds platform limits"))
    }

    /// Offset on the H3 video rotary clock. Add to target position time only.
    pub fn video_time_offset(&self) -> f32 {
        (self.start_frame as f64 * f64::from(H3_CONTINUITY_AUDIO_HZ) / f64::from(H3_CONTINUITY_FPS))
            as f32
    }

    pub fn audio_time_offset(&self) -> f32 {
        self.audio_latents.start as f32
    }

    pub fn condition_video_time(&self, local_frame: usize) -> Result<f64> {
        let frame = self.condition_absolute_frame(local_frame)?;
        Ok(frame as f64 * f64::from(H3_CONTINUITY_AUDIO_HZ) / f64::from(H3_CONTINUITY_FPS))
    }

    /// Attached guide sound starts at its exact pixel-frame time, as in native H3.
    /// Generated audio latents continue to use their own integer clock.
    pub fn condition_audio_time(&self, local_frame: usize) -> Result<f64> {
        self.condition_video_time(local_frame)
    }

    fn condition_absolute_frame(&self, local_frame: usize) -> Result<u64> {
        if local_frame >= self.frames {
            return Err(invalid("conditioning frame is outside its physical window"));
        }
        Ok(self.start_frame + local_frame as u64)
    }

    /// Canonical position of one target video plane on the shared 40 Hz rotary clock.
    /// Absolute five-plane groups carry 17 frames with the native `[1,4,4,4,4]` cadence.
    /// Accept the next virtual plane for a temporary trailing scene condition.
    pub fn video_latent_time(&self, local_plane: usize) -> Result<f64> {
        if local_plane > self.video_latents.len() {
            return Err(invalid(
                "video plane is outside the native or trailing layout",
            ));
        }
        let plane = self.video_latents.start + local_plane;
        let pixel = plane / 5 * 17 + [0, 1, 5, 9, 13][plane % 5];
        Ok(pixel as f64 * f64::from(H3_CONTINUITY_AUDIO_HZ) / f64::from(H3_CONTINUITY_FPS))
    }

    pub fn audio_latent_time(&self, local_row: usize) -> Result<f64> {
        if local_row >= self.audio_latents.len() {
            return Err(invalid("audio row is outside the native window"));
        }
        Ok((self.audio_latents.start + local_row) as f64)
    }
}

pub use gen_core::video_windows::VideoWindowEvaluationPhase as H3WindowPhase;

#[derive(Clone, Copy, Debug)]
pub struct H3WindowStep {
    pub index: usize,
    pub phase: H3WindowPhase,
    pub video_timestep: f32,
    pub audio_timestep: f32,
    pub video_sigma: f32,
    pub next_video_sigma: f32,
    pub audio_sigma: f32,
    pub next_audio_sigma: f32,
    pub held_video_latents: usize,
    pub held_audio_latents: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct H3WindowLatents {
    /// Time-major `[time, spatial, feature]`.
    pub video: Vec<f32>,
    /// Channel-major `[channel, time, feature]`.
    pub audio: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct H3WindowScene {
    pub origin: Vec<f32>,
    pub tail: Vec<f32>,
}

pub struct H3WindowDecoded {
    pub frames: Vec<Image>,
    pub audio: AudioTrack,
}

pub trait H3WindowBackend {
    /// Initialize backend-owned staging under the canonical job workspace. The scheduler
    /// holds its exclusive lock. This method performs only storage setup, not model work.
    fn begin(&mut self, _workspace: &Path) -> Result<()> {
        Ok(())
    }

    fn extra_workspace_bytes(&self) -> Result<u64> {
        Ok(0)
    }

    fn geometry(&self, window: &H3Window) -> Result<H3CarryGeometry>;

    /// Evaluate native data-ward velocity from the supplied noisy target, excluding any
    /// temporary or other conditioning from returned rows. The optional clean motion is an
    /// early model-view prefix in native video and channel-major audio order. It does not
    /// replace the noisy solver state. Execute only this evaluation.
    fn predict(
        &mut self,
        window: &H3Window,
        step: &H3WindowStep,
        latents: &H3WindowLatents,
        scene: Option<&H3WindowScene>,
        clean_motion: Option<&H3WindowLatents>,
    ) -> Result<H3WindowLatents>;

    fn decode(&mut self, window: &H3Window, latents: &H3WindowLatents) -> Result<H3WindowDecoded>;

    /// Actual conditioning policy and input inventory for the last successful model call.
    fn conditioning_observation(
        &self,
    ) -> Option<gen_core::video_windows::VideoWindowConditioningObservation> {
        None
    }

    /// Actual model-view observation for the last successful call at this evaluation.
    fn applied_scene_front(&self, _step: usize) -> bool {
        false
    }

    /// Actual incoming clean motion installed in the last model view, in video planes
    /// and audio latents per channel, before any configured context taper.
    fn applied_clean_motion(&self) -> (usize, usize) {
        (0, 0)
    }

    /// Recheck any source seals immediately before final publication.
    fn carry_weights_identity(&self) -> Option<[u8; 32]> {
        None
    }

    fn verify_unchanged(&self) -> Result<()> {
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct H3WindowAllowance {
    /// Shared checkpoint, fusion and one bounded decode chunk on the host.
    pub host_bytes: u64,
    /// Additional upload/readback staging above normal one-window native admission.
    pub device_bytes: u64,
    /// Bytes for all checkpoint slots plus one atomic replacement.
    pub checkpoint_bytes: u64,
    /// Raw size of the streamed RGB and PCM; the sink can plan its own compressed staging.
    pub output_bytes: u64,
    /// Worst-case additional native calls on an uncached run, including one opt-in preview.
    pub auxiliary_evaluations: usize,
}

impl H3WindowAllowance {
    pub fn combined_bytes(self) -> u64 {
        self.host_bytes.saturating_add(self.device_bytes)
    }
}

#[derive(Debug)]
struct FrameAttachment {
    index: usize,
    absolute: Range<u64>,
    sound_samples: usize,
    digest: [u8; 32],
}

impl FrameAttachment {
    fn local_frame(&self, window: &H3Window) -> Option<i32> {
        let physical_end = window.start_frame + window.frames as u64;
        if self.absolute.start < window.start_frame || self.absolute.end > physical_end {
            return None;
        }
        let local = (self.absolute.start - window.start_frame) as usize;
        let sample_capacity =
            crate::h3_task::guide_audio_capacity(window.audio_latents.len(), local)
                * (AUDIO_RATE / H3_CONTINUITY_AUDIO_HZ) as usize;
        (self.sound_samples <= sample_capacity).then_some(local as i32)
    }
}

#[derive(Debug)]
pub struct H3WindowPlan {
    windows: Vec<H3Window>,
    total_frames: u64,
    handoff_step: usize,
    schedule: JointSchedule,
    blend: VideoWindowBlend,
    blend_strength: f32,
    input_digest: [u8; 32],
    protection: Option<H3Protection>,
    checkpoint: H3Checkpoint,
    job_digest: [u8; 32],
    protection_sequence_rows: u64,
    attachments: Vec<FrameAttachment>,
    attachment_keys: Vec<[u8; 32]>,
    conditioning_count: usize,
    prompt_storage_bytes: u128,
    preview_on_pause: bool,
    canvas: (u32, u32),
}

impl H3WindowPlan {
    pub fn new(req: &GenerationRequest, job: &VideoWindowRequest) -> Result<Self> {
        if req.active_nag().is_some() {
            return Err(Error::Unsupported("minimax-h3: continuous video windows do not support active Normalized Attention Guidance (NAG); disable NAG".into()));
        }
        if job.total_frames == 0 || job.total_frames > MAX_TIMELINE_FRAMES {
            return Err(invalid("duration exceeds the exact H3 rotary timeline"));
        }
        if !(MIN_FRAMES as usize..=MAX_FRAMES as usize).contains(&job.window_frames)
            || !h3_clip_grid(job.window_frames)
            || !h3_clip_grid(job.overlap_frames)
            || job.overlap_frames >= job.window_frames
        {
            return Err(invalid(
                "window and overlap must be 17n + 5, within the native window limit",
            ));
        }
        if req.fps.is_some_and(|fps| fps != H3_CONTINUITY_FPS) || req.count != 1 {
            return Err(invalid("continuous H3 renders one video at 24 fps"));
        }
        if !job.blend_strength.is_finite() || !(0.0..=1.0).contains(&job.blend_strength) {
            return Err(invalid("blend strength must be finite and in 0..=1"));
        }
        if job.pause_after_window.is_some() && job.pause_after_blend_step.is_some()
            || job.preview_on_pause && job.pause_after_window.is_none()
        {
            return Err(invalid(
                "choose one pause boundary; a preview needs an early pause",
            ));
        }
        let extension = req.extensions.h3.as_ref();
        if extension.is_some_and(|h3| h3.continuity.is_some()) {
            return Err(invalid(
                "linked clip carry and continuous windows are distinct native requests",
            ));
        }
        if req.conditioning.iter().any(|entry| {
            matches!(
                entry,
                Conditioning::GuideClip {
                    trim_overlap: true,
                    ..
                }
            )
        }) {
            return Err(invalid(
                "guide trimming conflicts with the continuous timeline",
            ));
        }
        let evals = req.steps.unwrap_or(H3_DEFAULT_VIDEO_STEPS);
        if !(1..=H3_MAX_VIDEO_STEPS).contains(&evals) {
            return Err(invalid("invalid H3 native evaluation count"));
        }
        let schedule = JointSchedule::with_shifts(
            evals as usize + 1,
            req.scheduler_shift.unwrap_or(VIDEO_SIGMA_SHIFT),
            AUDIO_SIGMA_SHIFT,
        )?;
        if job.handoff_step == 0 || job.handoff_step >= schedule.num_evals() {
            return Err(invalid(
                "handoff must leave both an early and a blended native evaluation",
            ));
        }
        if job
            .pause_after_blend_step
            .is_some_and(|step| step == 0 || step > schedule.num_evals() - job.handoff_step)
        {
            return Err(invalid("pause is outside the blended evaluation count"));
        }

        let stride = job.window_frames - job.overlap_frames;
        let count = 1 + job
            .total_frames
            .saturating_sub(job.window_frames)
            .div_ceil(stride);
        if job.pause_after_window.is_some_and(|index| index >= count) {
            return Err(invalid("early pause is outside the window count"));
        }
        let mut overrides = BTreeMap::new();
        for item in &job.windows {
            if item.window >= count || overrides.insert(item.window, item).is_some() {
                return Err(invalid(
                    "window overrides must have distinct indices inside the timeline",
                ));
            }
        }
        let global_prompt: Arc<str> = Arc::from(req.prompt.as_str());
        // Global text is shared by Arc; only the actual overrides allocate another prompt.
        let prompt_bytes = |prompt: &str| (prompt.len() + 3 * std::mem::size_of::<usize>()) as u128;
        let prompt_storage_bytes = overrides
            .values()
            .filter_map(|entry| entry.prompt.as_deref())
            .fold(prompt_bytes(&global_prompt), |sum, prompt| {
                sum + prompt_bytes(prompt)
            });
        let mut windows = Vec::new();
        windows
            .try_reserve_exact(count)
            .map_err(|_| invalid("cannot allocate window plan"))?;
        for index in 0..count {
            let start = index * stride;
            let remaining = job.total_frames - start;
            let frames = if remaining >= job.window_frames {
                job.window_frames
            } else {
                let min = remaining.max(MIN_FRAMES as usize);
                5 + (min - 5).div_ceil(17) * 17
            };
            let video_start = start / 17 * 5;
            let video_count = video_latents_for_span(frames, frames)?;
            let audio_start =
                usize::try_from(clock_boundary(start as u64, H3_CONTINUITY_AUDIO_HZ)?)
                    .map_err(|_| invalid("audio timeline exceeds platform limits"))?;
            let audio_count = audio_latents_for_frames(frames)?;
            let entry = overrides.get(&index).copied();
            let prompt = entry
                .and_then(|entry| entry.prompt.as_deref())
                .map_or_else(|| global_prompt.clone(), Arc::from);
            if prompt.trim().is_empty() {
                return Err(invalid("window prompt must not be empty"));
            }
            windows.push(H3Window {
                index,
                start_frame: start as u64,
                frames,
                prompt,
                seed: entry
                    .and_then(|entry| entry.seed)
                    .unwrap_or_else(|| mix(job.seed ^ index as u64)),
                video_latents: video_start..video_start + video_count,
                audio_latents: audio_start..audio_start + audio_count,
                output_frames: 0..0,
            });
        }
        let attachments = plan_attachments(req, job.total_frames as u64, &windows)?;
        let attachment_keys = windows
            .iter()
            .map(|window| {
                let mut hash = Sha256::new();
                for attachment in &attachments {
                    if let Some(frame) = attachment.local_frame(window) {
                        hash.update(b"absolute-frame-clock");
                        hash.update(attachment.digest);
                        hash.update(frame.to_le_bytes());
                    }
                }
                hash.finalize().into()
            })
            .collect();
        let mut start = 0;
        for index in 0..windows.len() {
            let end = match windows.get(index + 1) {
                Some(next) => {
                    let current = &windows[index];
                    let end = current.start_frame + current.frames as u64;
                    next.start_frame + (end - next.start_frame) / 2
                }
                None => job.total_frames as u64,
            };
            windows[index].output_frames = start..end;
            start = end;
        }

        let protection = extension
            .and_then(|h3| h3.protection.as_deref())
            .filter(|p| !p.is_identity())
            .cloned();
        if let Some(p) = &protection {
            crate::h3_protection::validate_window_options(
                req,
                p,
                schedule.num_evals(),
                windows.len(),
            )?;
        }
        let canvas = timeline_canvas(req)?;
        let protection_sequence_rows = if protection.is_some() {
            // Price all attachments simultaneously at the largest native size. As the
            // window bindings can only remove attachments, this bounds any mapped window.
            // Row pricing reads their shape, so absolute attachment positions need no remap.
            let prompt = windows
                .iter()
                .max_by_key(|window| window.prompt.len())
                .map_or(req.prompt.as_str(), |window| window.prompt.as_ref());
            let request = gen_core::veda::workspace::Request {
                width: canvas.0,
                height: canvas.1,
                frames: job.window_frames as u32,
                prompt,
                ..req.into()
            };
            // Unit spatial patch bounds runtime rows even when provider metadata is not available here.
            crate::veda::workspace::h3_row_bound_with_patch(request, [1, 1, 1])?.0
        } else {
            0
        };
        let input_digest = crate::h3_continuity::window_inputs_digest(req)?;
        let plan = Self {
            windows,
            total_frames: job.total_frames as u64,
            handoff_step: job.handoff_step,
            schedule,
            blend: job.blend,
            blend_strength: job.blend_strength,
            input_digest,
            protection,
            checkpoint: crate::h3_task::request_task(req)?.checkpoint,
            job_digest: job_digest(job),
            protection_sequence_rows,
            attachments,
            attachment_keys,
            conditioning_count: req.conditioning.len(),
            prompt_storage_bytes,
            preview_on_pause: job.preview_on_pause,
            canvas,
        };
        plan.validate_pause(job)?;
        Ok(plan)
    }

    fn validate_pause(&self, job: &VideoWindowRequest) -> Result<()> {
        let late = self.schedule.num_evals() - self.handoff_step;
        if job.require_resume_after_blend_step.is_some_and(|step| {
            step == 0
                || step > late
                || job.pause_after_window.is_some()
                || job.pause_after_blend_step.is_some_and(|pause| pause < step)
        }) {
            return Err(invalid(
                "required recovery sweep is outside the requested resume interval",
            ));
        }
        if job
            .pause_after_window
            .is_some_and(|index| index >= self.windows.len())
            || job
                .pause_after_blend_step
                .is_some_and(|step| step == 0 || step > late)
            || (job.pause_after_window.is_some() && job.pause_after_blend_step.is_some())
            || (job.preview_on_pause && job.pause_after_window.is_none())
        {
            return Err(invalid("pause is outside the native timeline"));
        }
        Ok(())
    }

    pub fn windows(&self) -> &[H3Window] {
        &self.windows
    }

    pub fn checkpoint(&self) -> H3Checkpoint {
        self.checkpoint
    }

    pub fn canvas(&self) -> (u32, u32) {
        self.canvas
    }

    /// Assign frame-bound conditioning on the logical timeline to every complete native
    /// owner. Shared reference and RefMod context stays in the caller's original order.
    pub fn conditioning_for(
        &self,
        req: &GenerationRequest,
        window: &H3Window,
    ) -> Result<Vec<Conditioning>> {
        if req.conditioning.len() != self.conditioning_count
            || self.windows.get(window.index) != Some(window)
        {
            return Err(invalid(
                "conditioning does not belong to the planned window",
            ));
        }
        let mut attachments = self.attachments.iter().peekable();
        let mut out = Vec::with_capacity(req.conditioning.len());
        for (index, input) in req.conditioning.iter().enumerate() {
            if attachments.peek().is_some_and(|entry| entry.index == index) {
                let binding = attachments.next().expect("matching attachment");
                let Some(frame) = binding.local_frame(window) else {
                    continue;
                };
                let mut local = input.clone();
                match &mut local {
                    Conditioning::Keyframe { frame_idx, .. }
                    | Conditioning::GuideClip { frame_idx, .. } => *frame_idx = frame,
                    _ => return Err(invalid("condition type changed after timeline planning")),
                }
                out.push(local);
            } else {
                out.push(input.clone());
            }
        }
        Ok(out)
    }

    pub fn schedule(&self) -> &JointSchedule {
        &self.schedule
    }

    pub fn total_frames(&self) -> u64 {
        self.total_frames
    }

    pub fn handoff_step(&self) -> usize {
        self.handoff_step
    }

    /// Align both native intervals independently; the local audio length has its own rounded endpoint.
    pub fn incoming_overlap(&self, window: &H3Window) -> (usize, usize) {
        let Some(previous) = window
            .index
            .checked_sub(1)
            .and_then(|index| self.windows.get(index))
        else {
            return (0, 0);
        };
        (
            intersection(&previous.video_latents, &window.video_latents).len(),
            intersection(&previous.audio_latents, &window.audio_latents).len(),
        )
    }

    pub fn protection_for(
        &self,
        req: &GenerationRequest,
        window: &H3Window,
        step: &H3WindowStep,
        geometry: H3CarryGeometry,
        scene: Option<&H3WindowScene>,
    ) -> Result<Option<H3ProtectionPlan>> {
        let Some(options) = self.protection.as_ref() else {
            return Ok(None);
        };
        if matches!(
            step.phase,
            H3WindowPhase::Scene | H3WindowPhase::Context | H3WindowPhase::Preview
        ) {
            return Ok(None);
        }
        let repair = (step.phase == H3WindowPhase::FrontTarget).then(|| {
            let mut options = options.clone();
            options.front = None;
            options
        });
        let options = repair.as_ref().unwrap_or(options);
        H3ProtectionPlan::for_window(
            req,
            options,
            geometry,
            self.incoming_overlap(window).0,
            step.phase,
            scene,
        )
    }

    pub(super) fn front_active(&self, step: usize) -> bool {
        self.protection
            .as_ref()
            .and_then(|options| options.front)
            .is_some_and(|front| step >= front.start_step)
    }

    pub(super) fn pins_first_scene_origin(&self) -> bool {
        self.protection.as_ref().is_some_and(|options| {
            options.scene == H3SceneSource::Inherit
                && options
                    .front
                    .is_some_and(|front| front.frame == H3SceneFrame::Origin)
        })
    }

    pub(super) fn motion_counts(
        &self,
        successor: &H3Window,
        geometry: H3CarryGeometry,
    ) -> Result<[usize; 2]> {
        let (video, audio) = self.incoming_overlap(successor);
        let [video_width, audio_width] = units(geometry)?;
        Ok([
            video
                .checked_mul(video_width)
                .ok_or_else(|| invalid("clean video motion size overflows"))?,
            audio
                .checked_mul(audio_width)
                .ok_or_else(|| invalid("clean audio motion size overflows"))?,
        ])
    }

    pub fn initial_latents(
        &self,
        window: &H3Window,
        geometry: H3CarryGeometry,
    ) -> Result<H3WindowLatents> {
        let units = units(geometry)?;
        let fill =
            |span: &Range<usize>, width: usize, channels: usize, audio: bool| -> Result<Vec<f32>> {
                let row_values = span
                    .len()
                    .checked_mul(width)
                    .and_then(|len| len.checked_mul(channels))
                    .ok_or_else(|| invalid("initial latent shape overflow"))?;
                let mut values = Vec::new();
                values
                    .try_reserve_exact(row_values)
                    .map_err(|_| invalid("cannot allocate one latent window"))?;
                for channel in 0..channels {
                    for row in span.clone() {
                        let first = self.owners(row..row + 1, audio).start;
                        let modality = if audio {
                            0x72fa49a5d0e32c17
                        } else {
                            0x290ff057dce8eb61
                        };
                        let stream = mix(self.windows[first].seed ^ modality);
                        let row_key = mix(stream ^ mix(row as u64 ^ 0x7016e2b84365ca97));
                        let channel_key = mix(row_key ^ mix(channel as u64 ^ 0x8eca0478d7d146a3));
                        for feature in 0..width {
                            let key = mix(channel_key ^ mix(feature as u64 ^ 0x2877ac1c5e869415));
                            values.push(normal(key));
                        }
                    }
                }
                Ok(values)
            };
        Ok(H3WindowLatents {
            video: fill(&window.video_latents, units[0], 1, false)?,
            audio: fill(
                &window.audio_latents,
                geometry.audio_features,
                geometry.audio_channels,
                true,
            )?,
        })
    }

    pub fn memory_allowance(&self, geometry: H3CarryGeometry) -> Result<H3WindowAllowance> {
        let units = units(geometry)?;
        let (video, audio) =
            self.windows
                .iter()
                .fold((0usize, 0usize), |(video, audio), window| {
                    (
                        video.max(window.video_latents.len()),
                        audio.max(window.audio_latents.len()),
                    )
                });
        let state = (video as u128 * units[0] as u128 + audio as u128 * units[1] as u128) * 4;
        let physical = self.windows[0].frames as u128;
        let pcm = (physical + 1) * u128::from(AUDIO_RATE) / u128::from(H3_CONTINUITY_FPS)
            * geometry.audio_channels as u128
            * 4;
        let rgb = physical * u128::from(geometry.width) * u128::from(geometry.height) * 3;
        let slots = self.windows.len() as u128
            * (1 + self.handoff_step + 2 * (self.schedule.num_evals() - self.handoff_step)) as u128;
        let bytes = |bytes| u64::try_from(bytes).map_err(|_| invalid("window allowance overflows"));
        let mut largest_context = 0u128;
        let mut context_slots = 0u128;
        for window in self.windows.iter().skip(1) {
            let [video, audio] = self.motion_counts(window, geometry)?;
            let context = (video as u128 + audio as u128) * 4;
            largest_context = largest_context.max(context);
            context_slots += context + store::HEADER_LIMIT as u128;
        }
        let inherited_scene = self.protection.as_ref().is_some_and(|options| {
            options.scene == H3SceneSource::Inherit
                && (options.front.is_some() || options.trailing.is_some())
        });
        let finish_evaluations = self.schedule.num_evals() - self.handoff_step;
        let clean_finishes = self
            .windows
            .len()
            .saturating_sub(1)
            .max(usize::from(inherited_scene));
        let repair_evaluations = self
            .protection
            .as_ref()
            .filter(|_| !self.pins_first_scene_origin())
            .and_then(|options| options.front)
            .map_or(0, |front| {
                self.schedule.num_evals().saturating_sub(front.start_step)
            });
        let auxiliary_evaluations = (clean_finishes + usize::from(self.preview_on_pause))
            * finish_evaluations
            + repair_evaluations;
        let planned = self.windows.len() as u128;
        // Physical-window descriptors, retained geometry, both checkpoint-layout count arrays,
        // frame-attachment digests and the three simultaneous late-sweep checkpoint indices.
        // Keep the compact plan metadata separate from the fixed-window payload and media.
        let index_bytes = planned
            * (std::mem::size_of::<H3Window>()
                + std::mem::size_of::<H3CarryGeometry>()
                + 2 * std::mem::size_of::<[usize; 2]>()
                + std::mem::size_of::<[u8; 32]>()
                + 3 * std::mem::size_of::<store::Checkpoint>()) as u128
            + (self.handoff_step + 1) as u128
                * 2
                * std::mem::size_of::<store::Checkpoint>() as u128
            + self.attachments.capacity() as u128 * std::mem::size_of::<FrameAttachment>() as u128
            + self.prompt_storage_bytes;
        let protection = self.protection.as_ref().map_or(0, |settings| {
            let plane = geometry.video_rows_per_latent as u128;
            let values = units[0] as u128;
            let held = self
                .windows
                .iter()
                .map(|window| self.incoming_overlap(window).0)
                .max()
                .unwrap_or(0) as u128;
            let motion = if settings.context_noise > 0.0 {
                held * values * 5 * 4
            } else {
                0
            };
            let anchors = (usize::from(settings.front.is_some())
                + usize::from(settings.trailing.is_some())) as u128;
            let appended = if settings.trailing.is_some() {
                plane * 4 * (12 * 56 * 128 + 2 * 14_336)
            } else {
                0
            };
            let attention = if settings
                .attention
                .as_ref()
                .is_some_and(|attention| attention.balance != 1.0)
            {
                crate::h3_protection::H3_PROTECTION_SCORE_ELEMENTS as u128 * 24
                    + u128::from(self.protection_sequence_rows) * 4 * 56 * 128 * 4
            } else {
                0
            };
            state + motion + anchors * values * 4 + appended + attention
        });
        let output = u128::from(self.total_frames)
            * u128::from(geometry.width)
            * u128::from(geometry.height)
            * 3
            + u128::from(sample_span(0, self.total_frames, AUDIO_RATE)?)
                * geometry.audio_channels as u128
                * 4;
        Ok(H3WindowAllowance {
            host_bytes: bytes(5 * state + 2 * pcm + rgb + index_bytes + 2 * largest_context)?,
            device_bytes: bytes(
                2 * state
                    + protection
                    + if largest_context != 0 {
                        state + largest_context
                    } else {
                        0
                    },
            )?,
            checkpoint_bytes: bytes(
                (slots + 2) * (state + store::HEADER_LIMIT as u128) + context_slots,
            )?,
            output_bytes: bytes(output)?,
            auxiliary_evaluations,
        })
    }

    fn step(&self, window: &H3Window, index: usize, phase: H3WindowPhase) -> H3WindowStep {
        let (held_video_latents, held_audio_latents) = if phase == H3WindowPhase::Early {
            self.incoming_overlap(window)
        } else {
            (0, 0)
        };
        let video = self.schedule.video();
        let audio = self.schedule.audio();
        H3WindowStep {
            index,
            phase,
            video_timestep: video.timesteps()[index],
            audio_timestep: audio.timesteps()[index],
            video_sigma: video.sigmas()[index],
            next_video_sigma: video.sigmas()[index + 1],
            audio_sigma: audio.sigmas()[index],
            next_audio_sigma: audio.sigmas()[index + 1],
            held_video_latents,
            held_audio_latents,
        }
    }

    fn owners(&self, range: Range<usize>, audio: bool) -> Range<usize> {
        let span = |window: &H3Window| {
            if audio {
                window.audio_latents.clone()
            } else {
                window.video_latents.clone()
            }
        };
        let first = self
            .windows
            .partition_point(|window| span(window).end <= range.start);
        let end = self
            .windows
            .partition_point(|window| span(window).start < range.end);
        first..end
    }

    fn weight(&self, window: usize, row: usize, audio: bool) -> f64 {
        let span = |index: usize| {
            if audio {
                self.windows[index].audio_latents.clone()
            } else {
                self.windows[index].video_latents.clone()
            }
        };
        let current = span(window);
        let left = window
            .checked_sub(1)
            .map_or(0, |i| intersection(&span(i), &current).len());
        let right = if window + 1 == self.windows.len() {
            0
        } else {
            intersection(&span(window + 1), &current).len()
        };
        gen_core::window_fusion::raw_overlap_weight(
            row,
            &current,
            left,
            right,
            self.blend,
            self.blend_strength,
        )
    }
}

fn timeline_canvas(req: &GenerationRequest) -> Result<(u32, u32)> {
    if req.width != 0 || req.height != 0 {
        return Ok((req.width, req.height));
    }
    let keys = req.keyframes();
    if let Some(first) = keys.first() {
        crate::h3_keyframe::resolve_keyframe_canvas(first.image.width, first.image.height)
    } else {
        Ok((
            crate::h3_plan::H3_CANVAS_DEFAULT_WIDTH,
            crate::h3_plan::H3_CANVAS_DEFAULT_HEIGHT,
        ))
    }
}

/// Validate and sort at most two physical-local H3 keyframe positions for native windows.
/// Returned pairs are (frame, original index), preserving image-to-anchor binding.
pub fn resolve_window_keyframes(
    indices: impl IntoIterator<Item = i32>,
    frames: usize,
) -> Result<Vec<(usize, usize)>> {
    let mut placements = Vec::with_capacity(2);
    for (index, position) in indices.into_iter().enumerate() {
        if position < 0 || position as usize >= frames || placements.len() == 2 {
            return Err(invalid(
                "continuous H3 needs at most two distinct physical-local keyframes",
            ));
        }
        placements.push((position as usize, index));
    }
    placements.sort_unstable();
    if placements.len() == 2 && placements[0].0 == placements[1].0 {
        return Err(invalid(
            "continuous H3 keyframes cannot occupy the same position",
        ));
    }
    Ok(placements)
}

fn plan_attachments(
    req: &GenerationRequest,
    total: u64,
    windows: &[H3Window],
) -> Result<Vec<FrameAttachment>> {
    let mut attachments = Vec::new();
    let mut keys = Vec::with_capacity(2);
    for (index, entry) in req.conditioning.iter().enumerate() {
        let (position, span, sound_samples, key) = match entry {
            Conditioning::Keyframe {
                frame_idx,
                strength,
                ..
            } => {
                if *strength != 1.0 {
                    return Err(invalid("native keyframe strength must be 1"));
                }
                (*frame_idx, 1, 0, true)
            }
            Conditioning::GuideClip {
                frames,
                audio,
                frame_idx,
                ..
            } => {
                let picture = crate::h3_task::guide_kept_frames(frames.len()) as u64;
                let sound_samples = if let Some(audio) = audio {
                    if audio.sample_rate != AUDIO_RATE
                        || audio.channels == 0
                        || audio.samples.is_empty()
                        || !audio
                            .samples
                            .len()
                            .is_multiple_of(usize::from(audio.channels))
                    {
                        return Err(invalid("guide soundtrack requires nonempty aligned H3 PCM"));
                    }
                    audio.samples.len() / usize::from(audio.channels)
                } else {
                    0
                };
                let sound_frames = (sound_samples as u128 * u128::from(H3_CONTINUITY_FPS))
                    .div_ceil(u128::from(AUDIO_RATE));
                let sound_frames =
                    u64::try_from(sound_frames).map_err(|_| invalid("guide duration overflows"))?;
                let span = picture.max(sound_frames);
                if span == 0 {
                    return Err(invalid("guide needs video frames or a soundtrack"));
                }
                (*frame_idx, span, sound_samples, false)
            }
            _ => continue,
        };
        let start = if position < 0 {
            total as i64 + i64::from(position)
        } else {
            i64::from(position)
        };
        let start = u64::try_from(start)
            .map_err(|_| invalid("conditioning anchor is before the logical timeline"))?;
        let end = start
            .checked_add(span)
            .ok_or_else(|| invalid("conditioning span overflows"))?;
        if end > total {
            return Err(invalid("conditioning span exceeds the logical timeline"));
        }
        if key {
            if keys.len() == 2 || keys.contains(&start) {
                return Err(invalid(
                    "continuous H3 needs at most two distinct logical keyframes",
                ));
            }
            keys.push(start);
        }
        let binding = FrameAttachment {
            index,
            absolute: start..end,
            sound_samples,
            digest: crate::h3_continuity::window_attachment_digest(entry)?,
        };
        if !windows
            .iter()
            .any(|window| binding.local_frame(window).is_some())
        {
            return Err(invalid("no physical H3 window covers the complete attached conditioning span; enlarge the window or reposition the attachment"));
        }
        attachments.push(binding);
    }
    Ok(attachments)
}

fn job_digest(job: &VideoWindowRequest) -> [u8; 32] {
    let mut hash = Sha256::new();
    for number in [
        job.total_frames,
        job.window_frames,
        job.overlap_frames,
        job.handoff_step,
    ] {
        hash.update((number as u64).to_le_bytes());
    }
    hash.update(job.seed.to_le_bytes());
    hash.update([job.blend as u8]);
    hash.update(job.blend_strength.to_le_bytes());
    let mut overrides = job.windows.iter().collect::<Vec<_>>();
    overrides.sort_by_key(|entry| entry.window);
    for entry in overrides {
        hash.update((entry.window as u64).to_le_bytes());
        if let Some(prompt) = &entry.prompt {
            hash.update([1]);
            hash.update((prompt.len() as u64).to_le_bytes());
            hash.update(prompt.as_bytes());
        } else {
            hash.update([0]);
        }
        if let Some(seed) = entry.seed {
            hash.update([1]);
            hash.update(seed.to_le_bytes());
        } else {
            hash.update([0]);
        }
    }
    hash.finalize().into()
}

fn units(geometry: H3CarryGeometry) -> Result<[usize; 2]> {
    geometry.validate()?;
    let video = geometry
        .video_rows_per_latent
        .checked_mul(geometry.video_features)
        .ok_or_else(|| invalid("video plane overflows"))?;
    let audio = geometry
        .audio_channels
        .checked_mul(geometry.audio_features)
        .ok_or_else(|| invalid("audio plane overflows"))?;
    Ok([video, audio])
}

fn sample_span(start: u64, end: u64, rate: u32) -> Result<u64> {
    if rate == 0 {
        return Err(invalid("audio sample rate must be positive"));
    }
    clock_boundary(end, rate)?
        .checked_sub(clock_boundary(start, rate)?)
        .ok_or_else(|| invalid("audio sample interval is reversed"))
}

fn intersection(a: &Range<usize>, b: &Range<usize>) -> Range<usize> {
    a.start.max(b.start)..a.end.min(b.end)
}

fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}

fn normal(key: u64) -> f32 {
    // Independent counter draws avoid generating noise for the complete timeline or
    // changing a shared row's draw when the neighbor's window geometry changes.
    let u = ((mix(key ^ 0xbcbf45b4a117c8da) >> 11) as f64 + 0.5) / 9007199254740992.0;
    let v = ((mix(key ^ 0x073b72f5fb78b1df) >> 11) as f64 + 0.5) / 9007199254740992.0;
    ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
}

fn digest(parts: &[&[u8]]) -> [u8; 32] {
    let mut hash = Sha256::new();
    for part in parts {
        hash.update((part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    hash.finalize().into()
}

fn invalid(reason: &str) -> Error {
    Error::Msg(format!("minimax-h3 windows: {reason}"))
}
