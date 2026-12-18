//! Bounded native LTX-2.3 window planning and two-stage A/V prediction fusion.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use gen_core::ltx_continuity::{
    audio_rows, pcm_boundary, video_rows, LtxCarryGeometry, LtxCarryStage, LTX_CARRY_TEMPORAL_SCALE,
};
use gen_core::video_windows::{
    VideoWindowBlend, VideoWindowConditioningObservation, VideoWindowEvaluationPhase,
    VideoWindowRequest,
};
use gen_core::{AudioTrack, Conditioning, Error, GenerationRequest, Image, Result};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::{LTX_NATIVE_DISTILLED_STEPS, LTX_STAGE1_SIGMAS, LTX_STAGE2_SIGMAS, LTX_STAGE2_STEPS};

mod runtime;
pub use runtime::run_windows;

const AUDIO_RATE: u32 = 48_000;
const MAX_TIMELINE_FRAMES: usize = 1 << 22;
const SCENE_STRENGTH: f32 = 0.25;

#[derive(Clone, Debug)]
pub struct LtxWindow {
    pub index: usize,
    pub start_frame: u64,
    pub frames: usize,
    pub prompt: Arc<str>,
    pub seed: u64,
    pub video_latents: Range<usize>,
    pub audio_latents: Range<usize>,
    pub output_frames: Range<u64>,
    fps: u32,
}

impl LtxWindow {
    pub fn video_position_seconds(&self, local_row: usize) -> [f32; 2] {
        crate::ltx_continuity::video_position(
            self.video_latents.start as u64 + local_row as u64,
            self.fps,
        )
    }

    pub fn audio_position_seconds(&self, local_row: usize) -> [f32; 2] {
        crate::ltx_continuity::audio_position(self.audio_latents.start as u64 + local_row as u64)
    }

    pub fn output_audio_samples(&self) -> Result<Range<u64>> {
        Ok(
            pcm_boundary(self.output_frames.start, self.fps, AUDIO_RATE)?
                ..pcm_boundary(self.output_frames.end, self.fps, AUDIO_RATE)?,
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LtxWindowStep {
    pub stage: LtxCarryStage,
    pub index: usize,
    pub phase: VideoWindowEvaluationPhase,
    pub sigma: f32,
    pub next_sigma: f32,
    pub held_video_latents: usize,
    pub held_audio_latents: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LtxWindowLatents {
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
}

impl LtxWindowLatents {
    fn counts(&self) -> [usize; 2] {
        [self.video.len(), self.audio.len()]
    }
}

#[derive(Clone, Debug)]
pub struct LtxWindowScene {
    pub video: Vec<f32>,
    pub target_row: usize,
    pub strength: f32,
}

pub struct LtxWindowDecoded {
    pub frames: Vec<Image>,
    pub audio: Option<AudioTrack>,
}

pub trait LtxWindowBackend {
    fn begin(&mut self, _workspace: &Path) -> Result<()> {
        Ok(())
    }

    fn extra_workspace_bytes(&self) -> Result<u64> {
        Ok(0)
    }

    /// Predict clean native target values. The held prefixes and scene alter only the model view.
    fn predict(
        &mut self,
        window: &LtxWindow,
        step: &LtxWindowStep,
        latents: &LtxWindowLatents,
        clean_motion: Option<&LtxWindowLatents>,
        scene: Option<&LtxWindowScene>,
    ) -> Result<LtxWindowLatents>;

    fn upscale_video(&mut self, window: &LtxWindow, clean_video: &[f32]) -> Result<Vec<f32>>;

    fn decode(
        &mut self,
        window: &LtxWindow,
        latents: &LtxWindowLatents,
    ) -> Result<LtxWindowDecoded>;

    fn verify_unchanged(&self) -> Result<()> {
        Ok(())
    }

    fn applied_clean_motion(&self) -> (usize, usize) {
        (0, 0)
    }

    fn applied_scene_front(&self, _step: &LtxWindowStep) -> bool {
        false
    }

    fn conditioning_observation(
        &self,
        _window: &LtxWindow,
    ) -> Option<VideoWindowConditioningObservation> {
        None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LtxWindowAllowance {
    pub host_bytes: u64,
    pub device_bytes: u64,
    pub checkpoint_bytes: u64,
    pub output_bytes: u64,
}

impl LtxWindowAllowance {
    pub fn combined_bytes(self) -> u64 {
        self.host_bytes.saturating_add(self.device_bytes)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
struct Attachment {
    request_index: usize,
    local_row: i32,
}

#[derive(Debug)]
pub struct LtxWindowPlan {
    windows: Vec<LtxWindow>,
    width: u32,
    height: u32,
    frame_bytes: usize,
    audio_enabled: bool,
    fps: u32,
    total_frames: u64,
    handoff: [usize; 2],
    blend: VideoWindowBlend,
    blend_strength: f32,
    attachments: Vec<Vec<Attachment>>,
    keys: Option<Vec<[u8; 32]>>,
    input_identity: [u8; 32],
    job_identity: [u8; 32],
    scene_rows: Vec<Option<usize>>,
    conditioning_bytes: u64,
    prompt_storage_bytes: u64,
}

impl LtxWindowPlan {
    pub fn new(req: &GenerationRequest, job: &VideoWindowRequest) -> Result<Self> {
        if req.active_nag().is_some() {
            return Err(unsupported("continuous video windows do not support active Normalized Attention Guidance (NAG); disable NAG"));
        }
        if job.total_frames == 0
            || job.total_frames > MAX_TIMELINE_FRAMES
            || job.overlap_frames >= job.window_frames
        {
            return Err(invalid("invalid continuous duration or overlap"));
        }
        video_rows(job.overlap_frames)?;
        let fps = req.fps.unwrap_or(24);
        LtxCarryGeometry {
            width: req.width,
            height: req.height,
            frames: job.window_frames,
            fps,
        }
        .validate()?;
        let frame_bytes = (req.width as usize)
            .checked_mul(req.height as usize)
            .and_then(|pixels| pixels.checked_mul(3))
            .ok_or_else(|| invalid("physical RGB frame exceeds platform limits"))?;
        req.ensure_finite_floats()?;
        if !(1..LTX_NATIVE_DISTILLED_STEPS as usize).contains(&job.handoff_step)
            || !(0.0..=1.0).contains(&job.blend_strength)
        {
            return Err(invalid(
                "choose an interior handoff and a blend strength in [0, 1]",
            ));
        }
        if req.count != 1
            || req
                .steps
                .is_some_and(|steps| steps != LTX_NATIVE_DISTILLED_STEPS)
            || req.duration.is_some()
            || req.enhance_prompt
            || req
                .negative_prompt
                .as_ref()
                .is_some_and(|prompt| !prompt.trim().is_empty())
            || req.step_cache.is_some_and(|cache| cache.is_enabled())
            || !matches!(
                req.sampler.as_deref(),
                None | Some("euler" | "rectified-flow")
            )
        {
            return Err(unsupported("continuous generation uses one fixed native Distilled trajectory and resolved prompts"));
        }
        if req
            .extensions
            .h3
            .as_ref()
            .is_some_and(|extension| !extension.is_empty())
            || req.extensions.ltx.as_ref().is_some_and(|extension| {
                extension
                    .num_generated_keyframes
                    .is_some_and(|count| count > 0)
                    || extension
                        .temporal_upsample_rounds
                        .is_some_and(|rounds| rounds > 0)
                    || extension.auto_duration.is_some()
                    || extension.use_uncensored_enhancer
                    || extension
                        .continuity
                        .as_ref()
                        .is_some_and(|carry| !carry.is_empty())
            })
        {
            return Err(unsupported(
                "continuous generation does not combine with single-clip family extensions",
            ));
        }
        let stride = job.window_frames - job.overlap_frames;
        let count = 1 + job
            .total_frames
            .saturating_sub(job.window_frames)
            .div_ceil(stride);
        let handoff = [
            job.handoff_step,
            job.handoff_step.min(LTX_STAGE2_STEPS as usize - 1),
        ];
        let late = LTX_NATIVE_DISTILLED_STEPS as usize + LTX_STAGE2_STEPS as usize
            - handoff.into_iter().sum::<usize>();
        validate_pause(job, count, late)?;
        let mut overrides = BTreeMap::new();
        for entry in &job.windows {
            if entry.window >= count || overrides.insert(entry.window, entry).is_some() {
                return Err(invalid("window overrides must have distinct valid indices"));
            }
        }
        let global_prompt = Arc::<str>::from(req.prompt.as_str());
        // One shared allocation for the global prompt and one for each overridden prompt.
        // Include Arc counters and alignment without charging the same global text per window.
        let prompt_bytes = |prompt: &str| {
            (prompt.len() as u64).saturating_add(3 * std::mem::size_of::<usize>() as u64)
        };
        let prompt_storage_bytes = overrides
            .values()
            .filter_map(|entry| entry.prompt.as_deref())
            .fold(prompt_bytes(&global_prompt), |sum, prompt| {
                sum.saturating_add(prompt_bytes(prompt))
            });
        let total = job.total_frames as u64;
        let mut windows = Vec::new();
        windows
            .try_reserve_exact(count)
            .map_err(|_| invalid("cannot reserve window plan"))?;
        for index in 0..count {
            let start = index * stride;
            let remaining = job.total_frames - start;
            let frames = 1
                + (remaining.min(job.window_frames) - 1).div_ceil(LTX_CARRY_TEMPORAL_SCALE)
                    * LTX_CARRY_TEMPORAL_SCALE;
            let rows = audio_rows(start as u64, frames, fps)?;
            let audio_latents = checked_index(rows.start)?..checked_index(rows.end)?;
            if audio_latents.is_empty() {
                return Err(invalid("physical window has no audio latent interval"));
            }
            let video_start = start / LTX_CARRY_TEMPORAL_SCALE;
            let entry = overrides.get(&index);
            let prompt = entry
                .and_then(|e| e.prompt.as_deref())
                .map_or_else(|| Arc::clone(&global_prompt), Arc::<str>::from);
            if prompt.trim().is_empty() {
                return Err(invalid("window prompt must not be empty"));
            }
            windows.push(LtxWindow {
                index,
                start_frame: start as u64,
                frames,
                prompt,
                seed: entry
                    .and_then(|e| e.seed)
                    .unwrap_or_else(|| mix(job.seed ^ index as u64)),
                video_latents: video_start..video_start + video_rows(frames)?,
                audio_latents,
                output_frames: 0..0,
                fps,
            });
        }
        let mut owned_start = 0;
        for index in 0..count {
            let end = if let Some(next) = windows.get(index + 1) {
                let current = &windows[index];
                next.start_frame
                    + (current.start_frame + current.frames as u64 - next.start_frame) / 2
            } else {
                total
            };
            windows[index].output_frames = owned_start..end;
            owned_start = end;
        }
        if windows
            .windows(2)
            .any(|pair| intersection(&pair[0].audio_latents, &pair[1].audio_latents).is_empty())
        {
            return Err(invalid("overlap must contain video and audio latent rows"));
        }
        let attachments = attach(req, &windows, total)?;
        let mut scene_rows = vec![None; count];
        for window in windows.iter().skip(1) {
            let held = intersection(
                &windows[window.index - 1].video_latents,
                &window.video_latents,
            )
            .len();
            let occupied = attachments[window.index]
                .iter()
                .filter(|attachment| {
                    matches!(
                        req.conditioning[attachment.request_index],
                        Conditioning::Keyframe { .. }
                    )
                })
                .map(|attachment| attachment.local_row as usize)
                .collect::<BTreeSet<_>>();
            // An authored target keyframe takes precedence when it occupies
            // every generated row of a very short window.
            scene_rows[window.index] =
                (held..window.video_latents.len()).find(|row| !occupied.contains(row));
        }
        let audio_enabled = !matches!(req.video_mode.as_deref(), Some("no_audio" | "video_only"));
        let input_identity = digest(&[
            b"ltx-window-native-input-v1",
            &req.width.to_le_bytes(),
            &req.height.to_le_bytes(),
            &fps.to_le_bytes(),
            &[u8::from(audio_enabled)],
            &req.strength.unwrap_or(1.0).to_bits().to_le_bytes(),
        ]);
        // Conditioning payloads can be large. Leave their content identity
        // unbound until the provider has admitted the request and workspace.
        let keys = req.conditioning.is_empty().then(|| {
            windows
                .iter()
                .map(|window| window_key(window, &[], &[]))
                .collect()
        });
        let conditioning_bytes = conditioning_bytes(req);
        Ok(Self {
            windows,
            width: req.width,
            height: req.height,
            frame_bytes,
            audio_enabled,
            fps,
            total_frames: total,
            handoff,
            blend: job.blend,
            blend_strength: job.blend_strength,
            attachments,
            keys,
            input_identity,
            job_identity: job_identity(job),
            scene_rows,
            conditioning_bytes,
            prompt_storage_bytes,
        })
    }

    /// Check numeric workspace admission before reading adapter or model
    /// sources or hashing decoded conditioning. The locked store will also
    /// enforce the actual retained bytes and every atomic write.
    pub fn check_workspace(&self, job: &VideoWindowRequest, provider_bytes: u64) -> Result<()> {
        self.workspace_limit(job, provider_bytes).map(|_| ())
    }

    fn workspace_limit(
        &self,
        job: &VideoWindowRequest,
        provider_bytes: u64,
    ) -> Result<Option<u64>> {
        if self.job_identity != job_identity(job) {
            return Err(invalid(
                "window execution settings differ from the validated plan",
            ));
        }
        let late = LTX_NATIVE_DISTILLED_STEPS as usize + LTX_STAGE2_STEPS as usize
            - self.handoff.into_iter().sum::<usize>();
        validate_pause(job, self.windows.len(), late)?;
        if job.workspace.as_os_str().is_empty() {
            return Err(invalid("checkpoint directory is missing"));
        }
        let reserve = self.memory_allowance()?.checkpoint_bytes;
        let required = reserve
            .checked_add(provider_bytes)
            .ok_or_else(|| invalid("checkpoint and provider staging size overflows"))?;
        if job
            .checkpoint_byte_limit
            .is_some_and(|limit| limit < required)
        {
            return Err(invalid(
                "checkpoint and provider staging exceed the storage reserve",
            ));
        }
        Ok(job
            .checkpoint_byte_limit
            .map(|limit| limit - provider_bytes))
    }

    /// Bind original decoded image and guide bytes to checkpoint keys after
    /// cheap admission. A request with new conditions needs a new plan.
    pub fn bind_conditioning(&mut self, req: &GenerationRequest) -> Result<()> {
        if attach(req, &self.windows, self.total_frames)? != self.attachments
            || conditioning_bytes(req) != self.conditioning_bytes
        {
            return Err(invalid("conditioning no longer matches the window plan"));
        }
        if self.keys.is_some() {
            if req.conditioning.is_empty() {
                return Ok(());
            }
            return Err(invalid(
                "conditioning has already been bound to this window plan",
            ));
        }
        let conditions: Vec<_> = req
            .conditioning
            .iter()
            .map(crate::ltx_continuity::condition_digest)
            .collect();
        self.keys = Some(
            self.windows
                .iter()
                .zip(&self.attachments)
                .map(|(window, attached)| window_key(window, attached, &conditions))
                .collect(),
        );
        Ok(())
    }

    pub fn windows(&self) -> &[LtxWindow] {
        &self.windows
    }

    pub fn geometry(&self, window: &LtxWindow) -> LtxCarryGeometry {
        LtxCarryGeometry {
            width: self.width,
            height: self.height,
            frames: window.frames,
            fps: self.fps,
        }
    }

    pub fn scene_anchor_row(&self, window: &LtxWindow) -> Option<usize> {
        self.scene_rows[window.index]
    }

    pub fn audio_enabled(&self) -> bool {
        self.audio_enabled
    }

    pub fn conditioning_for(
        &self,
        req: &GenerationRequest,
        window: &LtxWindow,
    ) -> Result<GenerationRequest> {
        let attachments = &self.attachments[window.index];
        let mut bound = req.clone_with_conditioning(Vec::with_capacity(attachments.len()));
        bound.prompt = window.prompt.to_string();
        bound.seed = Some(window.seed);
        bound.frames = Some(window.frames as u32);
        bound.fps = Some(self.fps);
        if bound.sampler.as_deref() == Some("rectified-flow") {
            bound.sampler = Some(gen_core::SolverId::Euler);
        }
        for attachment in attachments {
            let mut condition = req
                .conditioning
                .get(attachment.request_index)
                .ok_or_else(|| invalid("conditioning no longer matches the window plan"))?
                .clone();
            match &mut condition {
                Conditioning::Reference { .. } => {}
                Conditioning::Keyframe { frame_idx, .. }
                | Conditioning::VideoClip { frame_idx, .. } => {
                    *frame_idx = attachment.local_row;
                }
                _ => return Err(invalid("conditioning no longer matches the window plan")),
            }
            bound.conditioning.push(condition);
        }
        Ok(bound)
    }

    fn metadata_bytes(&self) -> u64 {
        use gen_core::window_checkpoint::WindowCheckpoint;
        use std::mem::size_of;

        let windows = self.windows.len() as u64;
        // A plan retains its window descriptors, attachment vectors, key hashes and per-window
        // scene row selection. Attachment backing allocations are separately counted. The key
        // vector is charged before binding even when conditioning is present and keys are None.
        let per_window = (size_of::<LtxWindow>()
            + size_of::<Vec<Attachment>>()
            + size_of::<[u8; 32]>()
            + size_of::<Option<usize>>()) as u64;
        let attachments = self.attachments.iter().fold(0u64, |sum, entries| {
            // Each source condition must appear in at least one window. This also bounds
            // the temporary array of original condition digests used during key binding.
            sum.saturating_add(
                (entries.capacity() as u64).saturating_mul(size_of::<Attachment>() as u64),
            )
            .saturating_add((entries.len() as u64).saturating_mul(size_of::<[u8; 32]>() as u64))
        });
        // While Stage2 blends, Stage1's clean checkpoints coexist with the current, prediction
        // and next arrays. A checkpoint owns its formatted slot name; 64 bytes covers that name's
        // supported window/step indices and String capacity growth. Reserve the two early chains
        // (including their Vec growth) and a few boundary handles as well.
        let checkpoint_handles =
            4 * windows + 4 * (self.handoff.iter().copied().max().unwrap_or(0) as u64 + 1) + 4;
        let checkpoint_metadata =
            checkpoint_handles.saturating_mul((size_of::<WindowCheckpoint>() + 64) as u64);
        windows
            .saturating_mul(per_window)
            .saturating_add(attachments)
            .saturating_add(self.prompt_storage_bytes)
            .saturating_add(checkpoint_metadata)
    }

    pub fn memory_allowance(&self) -> Result<LtxWindowAllowance> {
        use gen_core::window_checkpoint::file_bytes;

        let mut peak = 0u64;
        let mut disk = 0u64;
        for stage in LtxCarryStage::ALL {
            let steps = sigmas(stage).len() - 1;
            let early = self.handoff(stage);
            for window in &self.windows {
                let state = file_bytes(self.counts(window, stage)?)?;
                peak = peak.max(state);
                disk = disk
                    .saturating_add(state.saturating_mul((early + 1 + 2 * (steps - early)) as u64));
                if let Some(next) = self.windows.get(window.index + 1) {
                    disk =
                        disk.saturating_add(file_bytes(self.context_counts(window, next, stage)?)?);
                }
            }
        }
        let rgb = self.frame_bytes as u64;
        let largest = self
            .windows
            .iter()
            .map(|window| window.frames as u64)
            .max()
            .unwrap_or(0);
        let audio = if self.audio_enabled {
            pcm_boundary(self.total_frames, self.fps, AUDIO_RATE)?.saturating_mul(8)
        } else {
            0
        };
        let decoded_audio = if self.audio_enabled {
            (largest * u64::from(AUDIO_RATE))
                .div_ceil(u64::from(self.fps))
                .saturating_mul(8)
        } else {
            0
        };
        Ok(LtxWindowAllowance {
            host_bytes: peak
                .saturating_mul(10)
                .saturating_add(rgb.saturating_mul(largest))
                .saturating_add(decoded_audio)
                .saturating_add(self.conditioning_bytes.saturating_mul(2))
                .saturating_add(self.metadata_bytes()),
            device_bytes: peak.saturating_mul(5),
            checkpoint_bytes: disk.saturating_add(peak),
            output_bytes: rgb.saturating_mul(self.total_frames).saturating_add(audio),
        })
    }

    fn counts(&self, window: &LtxWindow, stage: LtxCarryStage) -> Result<[usize; 2]> {
        let video = self.geometry(window).video_plane_values(stage)?;
        multiply_counts(
            [window.video_latents.len(), window.audio_latents.len()],
            video,
        )
    }

    fn context_counts(
        &self,
        window: &LtxWindow,
        next: &LtxWindow,
        stage: LtxCarryStage,
    ) -> Result<[usize; 2]> {
        let video = self.geometry(window).video_plane_values(stage)?;
        let [movies, sounds] = self.overlap(window, next);
        multiply_counts([movies + usize::from(window.index == 0), sounds], video)
    }

    fn overlap(&self, left: &LtxWindow, right: &LtxWindow) -> [usize; 2] {
        [
            intersection(&left.video_latents, &right.video_latents).len(),
            intersection(&left.audio_latents, &right.audio_latents).len(),
        ]
    }

    fn handoff(&self, stage: LtxCarryStage) -> usize {
        self.handoff[stage_index(stage)]
    }
}

fn window_key(
    window: &LtxWindow,
    attached: &[Attachment],
    condition_keys: &[[u8; 32]],
) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(digest(&[
        window.prompt.as_bytes(),
        &window.seed.to_le_bytes(),
        &window.start_frame.to_le_bytes(),
        &(window.frames as u64).to_le_bytes(),
    ]));
    for entry in attached {
        hash.update(condition_keys[entry.request_index]);
        hash.update(entry.local_row.to_le_bytes());
    }
    hash.finalize().into()
}

fn conditioning_bytes(req: &GenerationRequest) -> u64 {
    let image_bytes = |image: &Image| image.pixels.len() as u64;
    req.conditioning.iter().fold(0u64, |total, entry| {
        let bytes = match entry {
            Conditioning::Reference { image, .. } | Conditioning::Keyframe { image, .. } => {
                image_bytes(image)
            }
            Conditioning::VideoClip { frames, .. } => frames.iter().map(image_bytes).sum(),
            _ => 0,
        };
        total.saturating_add(bytes)
    })
}

fn attach(
    req: &GenerationRequest,
    windows: &[LtxWindow],
    total: u64,
) -> Result<Vec<Vec<Attachment>>> {
    let mut attachments = vec![Vec::new(); windows.len()];
    let logical_rows = (total - 1) / LTX_CARRY_TEMPORAL_SCALE as u64 + 1;
    for (request_index, condition) in req.conditioning.iter().enumerate() {
        let (raw, clip_frames) = match condition {
            Conditioning::Reference { .. } => (0, None),
            Conditioning::Keyframe { frame_idx, .. } => (*frame_idx, None),
            Conditioning::VideoClip {
                frame_idx, frames, ..
            } => {
                video_rows(frames.len())?;
                (*frame_idx, Some(frames.len() as u64))
            }
            _ => {
                return Err(unsupported(
                    "conditioning has no native LTX continuous placement",
                ))
            }
        };
        let index = if raw < 0 {
            logical_rows as i64 + i64::from(raw)
        } else {
            i64::from(raw)
        };
        if index < 0 || index as u64 >= logical_rows {
            return Err(invalid(
                "conditioning latent index is outside the logical video",
            ));
        }
        let row = index as usize;
        let end = (row as u64) * LTX_CARRY_TEMPORAL_SCALE as u64 + clip_frames.unwrap_or(1);
        if end > total {
            return Err(invalid("conditioning clip exceeds the logical video"));
        }
        let mut placed = false;
        for window in windows {
            if !window.video_latents.contains(&row)
                || end > window.start_frame + window.frames as u64
            {
                continue;
            }
            if clip_frames.is_none()
                && window.index > 0
                && windows[window.index - 1].video_latents.contains(&row)
            {
                continue;
            }
            attachments[window.index].push(Attachment {
                request_index,
                local_row: (row - window.video_latents.start) as i32,
            });
            placed = true;
        }
        if !placed {
            return Err(invalid(
                "conditioning must fit in a physical window away from a clean hold",
            ));
        }
    }
    Ok(attachments)
}

fn validate_pause(job: &VideoWindowRequest, count: usize, late: usize) -> Result<()> {
    if job.pause_after_window.is_some_and(|i| i >= count)
        || job
            .pause_after_blend_step
            .is_some_and(|i| i == 0 || i > late)
        || job
            .require_resume_after_blend_step
            .is_some_and(|i| i == 0 || i > late)
        || job.pause_after_window.is_some()
            && (job.pause_after_blend_step.is_some()
                || job.require_resume_after_blend_step.is_some())
        || job.preview_on_pause && job.pause_after_window.is_none()
        || job
            .pause_after_blend_step
            .zip(job.require_resume_after_blend_step)
            .is_some_and(|(pause, resume)| pause < resume)
    {
        return Err(invalid(
            "invalid pause, preview or verified resume boundary",
        ));
    }
    Ok(())
}

fn job_identity(job: &VideoWindowRequest) -> [u8; 32] {
    let mut hash = Sha256::new();
    for value in [
        job.total_frames,
        job.window_frames,
        job.overlap_frames,
        job.handoff_step,
    ] {
        hash.update((value as u64).to_le_bytes());
    }
    hash.update(job.seed.to_le_bytes());
    hash.update([job.blend as u8]);
    hash.update(job.blend_strength.to_bits().to_le_bytes());
    for entry in &job.windows {
        hash.update(digest(&[
            &(entry.window as u64).to_le_bytes(),
            &entry.seed.unwrap_or_default().to_le_bytes(),
            &[u8::from(entry.seed.is_some())],
            entry.prompt.as_deref().unwrap_or_default().as_bytes(),
            &[u8::from(entry.prompt.is_some())],
        ]));
    }
    hash.finalize().into()
}

fn stage_index(stage: LtxCarryStage) -> usize {
    match stage {
        LtxCarryStage::Stage1 => 0,
        LtxCarryStage::Stage2 => 1,
    }
}

fn sigmas(stage: LtxCarryStage) -> &'static [f32] {
    match stage {
        LtxCarryStage::Stage1 => &LTX_STAGE1_SIGMAS,
        LtxCarryStage::Stage2 => &LTX_STAGE2_SIGMAS,
    }
}

fn multiply_counts(rows: [usize; 2], video: usize) -> Result<[usize; 2]> {
    let count = |rows: usize, width: usize| {
        rows.checked_mul(width)
            .ok_or_else(|| invalid("packed window shape overflows"))
    };
    Ok([
        count(rows[0], video)?,
        count(rows[1], LtxCarryGeometry::AUDIO_ROW_VALUES)?,
    ])
}

fn checked_index(value: u64) -> Result<usize> {
    usize::try_from(value).map_err(|_| invalid("native time index exceeds platform limits"))
}

fn intersection(a: &Range<usize>, b: &Range<usize>) -> Range<usize> {
    a.start.max(b.start)..a.end.min(b.end)
}

fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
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
    Error::Msg(format!("LTX-2.3 windows: {reason}"))
}
fn unsupported(reason: &str) -> Error {
    Error::Unsupported(format!("LTX-2.3 windows: {reason}"))
}
