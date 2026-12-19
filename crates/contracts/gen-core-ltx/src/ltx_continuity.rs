//! Shared resolution of LTX-2.3 latent carry before model or device work.

use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use gen_core::ltx_continuity::{
    audio_boundary, audio_rows, checked_frame, pcm_boundary, video_rows, LtxCarryEndSettings,
    LtxCarryGeometry, LtxCarryMetadata, LtxCarryOverlapSettings, LtxCarryRows, LtxCarrySampling,
    LtxCarrySink, LtxCarryStage, LtxCarryStageBuffers, LtxCarryState, LtxContinuity,
    LtxSceneSource, LTX_CARRY_AUDIO_HZ, LTX_CARRY_TEMPORAL_SCALE,
};
use gen_core::{
    AudioTrack, CancelFlag, Conditioning, Error, GenerationRequest, Image, LoadSpec, Result,
    SourceInventory,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{LtxModelFamily, LtxVariant, LTX_NATIVE_DISTILLED_STEPS, LTX_STAGE2_STEPS};

/// The native continuation options that affect request admission and execution.
pub fn requested_continuity(request: &GenerationRequest) -> Option<&LtxContinuity> {
    request
        .extensions
        .ltx
        .as_ref()
        .and_then(|ltx| ltx.continuity.as_ref())
        .filter(|carry| !carry.is_empty())
}

fn carries_audio(request: &GenerationRequest) -> bool {
    !matches!(
        request.video_mode.as_deref(),
        Some("no_audio" | "video_only")
    )
}

fn carry_states(carry: &LtxContinuity) -> [Option<&LtxCarryState>; 3] {
    [
        carry.input.as_ref().map(|input| &input.state),
        carry.end.as_ref().map(|end| &end.state),
        match &carry.scene.source {
            LtxSceneSource::Replace(state) => Some(state),
            _ => None,
        },
    ]
}

/// Bind the admitted carry options, clock, and shared buffers to a prepared execution.
pub fn admitted_request_validator(
    provider_id: &'static str,
    admitted: Option<&GenerationRequest>,
    default_fps: u32,
) -> impl Fn(&GenerationRequest) -> Result<()> + Send + Sync + 'static {
    let clock = move |req: &GenerationRequest| (req.fps.unwrap_or(default_fps), carries_audio(req));
    let continuity = admitted.and_then(requested_continuity).cloned();
    let admitted_clock = admitted.map(clock);
    let nag = admitted.and_then(GenerationRequest::active_nag).cloned();
    let nag_prompt_bound = admitted
        .filter(|_| nag.is_some())
        .map(|req| req.prompt.len());
    move |request| {
        if nag.as_ref() != request.active_nag()
            || nag_prompt_bound.is_some_and(|bytes| request.prompt.len() > bytes)
        {
            return Err(Error::Unsupported(format!(
                "{provider_id}: request changed its admitted NAG settings"
            )));
        }
        match (&continuity, requested_continuity(request)) {
            (None, None) => return Ok(()),
            (Some(saved), Some(current))
                if saved == current
                    && admitted_clock == Some(clock(request))
                    && carry_states(saved)
                        .into_iter()
                        .zip(carry_states(current))
                        .all(|(saved, current)| match (saved, current) {
                            // Equal bytes can still occupy two separately allocated host buffers.
                            (Some(saved), Some(current)) => saved.shares_storage(current),
                            (None, None) => true,
                            _ => false,
                        }) =>
            {
                return Ok(());
            }
            _ => {}
        }
        Err(Error::Unsupported(format!(
            "{provider_id}: request changed its admitted continuity state or settings"
        )))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LtxCarryHold {
    /// A range relative to the saved head or tail buffer.
    pub source: Range<usize>,
    /// The same source range relative to the full source clip.
    pub source_clip: Range<usize>,
    pub target: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LtxCaptureLayout {
    pub rows: LtxCarryRows,
    /// The fresh scene plane, when the plan does not reuse a saved reference.
    pub scene_row: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LtxCarryJoin {
    pub start_frame: u64,
    pub video_join_frame: u64,
    pub audio_join_frame: u64,
    pub drop_previous_frames: usize,
    pub drop_incoming_frames: usize,
    previous_start_frame: u64,
    end_frame: u64,
    source_audio_enabled: bool,
    target_audio_enabled: bool,
    fps: u32,
}

impl LtxCarryJoin {
    /// Retain original parent PCM. Re-decoding its latents in the child gives a
    /// different causal context and can change even the held soundtrack.
    pub fn previous_audio_samples(self, sample_rate: u32) -> Result<Range<u64>> {
        let retained = self.retained_audio_samples(sample_rate)?;
        Ok(0..if self.source_audio_enabled {
            retained
        } else {
            0
        })
    }

    pub fn previous_silence_samples(self, sample_rate: u32) -> Result<u64> {
        let retained = self.retained_audio_samples(sample_rate)?;
        Ok(if self.source_audio_enabled {
            0
        } else {
            retained
        })
    }

    pub fn incoming_audio_samples(self, sample_rate: u32) -> Result<Range<u64>> {
        let start = pcm_boundary(self.start_frame, self.fps, sample_rate)?;
        Ok(if self.target_audio_enabled {
            pcm_boundary(self.audio_join_frame, self.fps, sample_rate)? - start
                ..pcm_boundary(self.end_frame, self.fps, sample_rate)? - start
        } else {
            0..0
        })
    }

    pub fn incoming_silence_samples(self, sample_rate: u32) -> Result<u64> {
        let remaining = pcm_boundary(self.end_frame, self.fps, sample_rate)?
            - pcm_boundary(self.audio_join_frame, self.fps, sample_rate)?;
        Ok(if self.target_audio_enabled {
            0
        } else {
            remaining
        })
    }

    fn retained_audio_samples(self, sample_rate: u32) -> Result<u64> {
        Ok(pcm_boundary(self.audio_join_frame, self.fps, sample_rate)?
            - pcm_boundary(self.previous_start_frame, self.fps, sample_rate)?)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LtxCarryMemory {
    pub host_bytes: u64,
    pub device_bytes: u64,
    pub capture_storage_bytes: u64,
}

impl LtxCarryMemory {
    pub fn unified_bytes(self) -> u64 {
        self.host_bytes.saturating_add(self.device_bytes)
    }
}

#[derive(Debug)]
#[must_use]
pub struct LtxCarryPublication {
    state: LtxCarryState,
    sink: LtxCarrySink,
}

impl LtxCarryPublication {
    pub fn commit(self) {
        self.sink.emit(self.state);
    }
}

#[derive(Clone, Debug)]
pub struct LtxCarryPlan {
    options: LtxContinuity,
    geometry: LtxCarryGeometry,
    audio_enabled: bool,
    start_frame: u64,
    audio_lattice: Range<u64>,
    join: Option<LtxCarryJoin>,
    video_hold: Option<LtxCarryHold>,
    audio_hold: Option<LtxCarryHold>,
    end_video_hold: Option<LtxCarryHold>,
    end_audio_hold: Option<LtxCarryHold>,
    scene: Option<LtxCarryState>,
    scene_anchor: Option<(usize, f32)>,
    capture: Option<LtxCaptureLayout>,
    invocation: [u8; 32],
    solver: String,
}

impl LtxCarryPlan {
    pub fn build(
        request: &GenerationRequest,
        family: LtxModelFamily,
        variant: LtxVariant,
        geometry: LtxCarryGeometry,
    ) -> Result<Option<Self>> {
        Self::resolve(request, family, variant, geometry, true)
    }

    pub(crate) fn for_admission(
        request: &GenerationRequest,
        family: LtxModelFamily,
        variant: LtxVariant,
        geometry: LtxCarryGeometry,
    ) -> Result<Option<Self>> {
        Self::resolve(request, family, variant, geometry, false)
    }

    fn resolve(
        request: &GenerationRequest,
        family: LtxModelFamily,
        variant: LtxVariant,
        geometry: LtxCarryGeometry,
        bind_invocation: bool,
    ) -> Result<Option<Self>> {
        let Some(options) = requested_continuity(request) else {
            return Ok(None);
        };
        if family != LtxModelFamily::Ltx23 || variant != LtxVariant::Distilled {
            return Err(Error::Unsupported(
                "native LTX continuity requires the LTX-2.3 two-stage checkpoint".into(),
            ));
        }
        geometry.validate()?;
        if (geometry.width, geometry.height) != (request.width, request.height)
            || request.fps.is_some_and(|fps| fps != geometry.fps)
            || request
                .frames
                .is_some_and(|frames| frames as usize != geometry.frames)
        {
            return Err(invalid(
                "resolved carry geometry does not match the video request",
            ));
        }
        let strength = options.scene.strength;
        if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
            return Err(invalid("scene strength must be finite and in [0, 1]"));
        }
        let alters_denoise = options.input.is_some() || options.end.is_some() || strength > 0.0;
        if alters_denoise
            && !matches!(
                request.sampler.as_deref(),
                None | Some("euler") | Some("rectified-flow")
            )
        {
            return Err(Error::Unsupported(
                "LTX-2.3 latent holds use per-token sigma; choose the native Euler sampler".into(),
            ));
        }
        if alters_denoise && request.control_clip().is_some() {
            return Err(Error::Unsupported(
                "LTX-2.3 replace-person mask injection cannot compose with native latent holds"
                    .into(),
            ));
        }
        let audio_enabled = carries_audio(request);
        let mut plan = Self {
            geometry,
            audio_enabled,
            start_frame: 0,
            audio_lattice: 0..0,
            join: None,
            video_hold: None,
            audio_hold: None,
            end_video_hold: None,
            end_audio_hold: None,
            scene: None,
            scene_anchor: None,
            capture: None,
            invocation: [0; 32],
            solver: request.sampler.as_deref().unwrap_or("euler").to_owned(),
            options: options.clone(),
        };
        if let Some(input) = &options.input {
            let source = input.state.metadata();
            validate_geometry(source.geometry, geometry)?;
            let saved = source.rows()?;
            let held_frames = input
                .overlap_frames
                .checked_sub(input.regenerate_frames)
                .ok_or_else(|| invalid("regenerated frames exceed the requested overlap"))?;
            let held = video_rows(held_frames)?;
            video_rows(input.overlap_frames)?;
            if input.overlap_frames > source.tail_frames
                || input.overlap_frames >= source.geometry.frames.min(geometry.frames)
                || input.audio_hold_frames > input.overlap_frames
            {
                return Err(invalid(
                    "overlap or audio hold exceeds the saved tail or target",
                ));
            }
            let advance = source.geometry.frames - input.overlap_frames;
            plan.start_frame = checked_frame(source.start_frame, advance)?;
            let source_row = advance / LTX_CARRY_TEMPORAL_SCALE;
            plan.video_hold = Some(hold(source_row..source_row + held, &saved.video_tail, 0)?);
            if input.audio_hold_frames > 0 {
                require_audio(source.audio_enabled, audio_enabled)?;
                let parent_start = audio_boundary(source.start_frame, geometry.fps)?;
                let overlap = audio_rows(plan.start_frame, input.audio_hold_frames, geometry.fps)?;
                plan.audio_hold = Some(audio_hold(
                    overlap.start - parent_start..overlap.end - parent_start,
                    &saved.audio_tail,
                    0,
                )?);
            }
            plan.join = Some(LtxCarryJoin {
                start_frame: plan.start_frame,
                video_join_frame: checked_frame(plan.start_frame, held_frames)?,
                audio_join_frame: checked_frame(plan.start_frame, input.audio_hold_frames)?,
                drop_previous_frames: input.regenerate_frames,
                drop_incoming_frames: held_frames,
                previous_start_frame: source.start_frame,
                end_frame: checked_frame(plan.start_frame, geometry.frames)?,
                source_audio_enabled: source.audio_enabled,
                target_audio_enabled: audio_enabled,
                fps: geometry.fps,
            });
        }
        plan.audio_lattice = audio_rows(plan.start_frame, geometry.frames, geometry.fps)?;
        if let Some(end) = &options.end {
            let source = end.state.metadata();
            validate_geometry(source.geometry, geometry)?;
            let saved = source.rows()?;
            let held = video_rows(end.frames)?;
            if end.frames >= geometry.frames
                || source.head_frames.is_none_or(|head| end.frames > head)
                || end.audio_hold_frames > end.frames
            {
                return Err(invalid("end hold exceeds the saved head or target"));
            }
            let target_frame = geometry.frames - end.frames;
            let target_row = target_frame / LTX_CARRY_TEMPORAL_SCALE;
            let prefix_rows = plan.video_hold.as_ref().map_or(0, |hold| hold.target.end);
            if target_row <= prefix_rows {
                return Err(invalid(
                    "start and end holds must leave an unheld video row",
                ));
            }
            plan.end_video_hold = Some(hold(0..held, &saved.video_head, target_row)?);
            if end.audio_hold_frames > 0 {
                require_audio(source.audio_enabled, audio_enabled)?;
                let abs = checked_frame(plan.start_frame, target_frame)?;
                let span = audio_rows(abs, end.audio_hold_frames, geometry.fps)?;
                let target = usize::try_from(span.start - plan.audio_lattice.start)
                    .map_err(|_| invalid("end audio hold exceeds platform limits"))?;
                let prefix_audio = plan.audio_hold.as_ref().map_or(0, |hold| hold.target.end);
                if target < prefix_audio {
                    return Err(invalid("start and end audio holds overlap"));
                }
                plan.end_audio_hold = Some(audio_hold(
                    0..span.end - span.start,
                    &saved.audio_head,
                    target,
                )?);
            }
        }

        plan.scene = match &options.scene.source {
            LtxSceneSource::Inherit => options.input.as_ref().map(|input| input.state.clone()),
            LtxSceneSource::Reset => {
                if options.capture.is_none() || strength != 0.0 {
                    return Err(invalid(
                        "scene reset requires capture and zero reference strength",
                    ));
                }
                None
            }
            LtxSceneSource::Replace(state) => {
                validate_geometry(state.metadata().geometry, geometry)?;
                if strength == 0.0 && options.capture.is_none() {
                    return Err(invalid(
                        "scene replacement requires capture or positive strength",
                    ));
                }
                Some(state.clone())
            }
        };
        if strength > 0.0 {
            if plan.scene.is_none() {
                return Err(invalid(
                    "positive scene strength requires a saved reference",
                ));
            }
            let row = options
                .input
                .as_ref()
                .map(|input| video_rows(input.overlap_frames))
                .transpose()?
                .unwrap_or_default();
            if plan
                .end_video_hold
                .as_ref()
                .is_some_and(|hold| hold.target.contains(&row))
            {
                return Err(invalid("the end hold occupies the scene keyframe row"));
            }
            plan.scene_anchor = Some((row, strength));
        }
        plan.validate_keyframes(request)?;
        plan.validate_positions()?;
        if let Some(capture) = &options.capture {
            let mut layout = LtxCaptureLayout {
                rows: LtxCarryRows::for_capture(
                    geometry,
                    plan.start_frame,
                    capture.tail_frames,
                    capture.head_frames,
                    plan.audio_enabled,
                )?,
                scene_row: None,
            };
            if plan.scene.is_none() {
                layout.scene_row = Some(plan.video_hold.as_ref().map_or(0, |hold| hold.target.end));
            }
            plan.capture_metadata([0; 32], 0)?.max_state_bytes()?;
            plan.capture = Some(layout);
            if bind_invocation {
                plan.invocation = invocation_digest(request, options);
            }
        }
        Ok(Some(plan))
    }

    fn validate_positions(&self) -> Result<()> {
        let collapsed = |[start, end]: [f32; 2]| start >= end;
        if (0..video_rows(self.geometry.frames)?)
            .any(|row| collapsed(self.video_position_seconds(row)))
            || (0..self.audio_frames()).any(|row| collapsed(self.audio_position_seconds(row)))
        {
            return Err(invalid(
                "window positions exceed the native rotary grid precision",
            ));
        }
        Ok(())
    }

    fn validate_keyframes(&self, request: &GenerationRequest) -> Result<()> {
        let rows = video_rows(self.geometry.frames)? as i64;
        for condition in &request.conditioning {
            let raw = match condition {
                Conditioning::Reference { .. } | Conditioning::MultiReference { .. } => 0,
                Conditioning::Keyframe { frame_idx, .. } => i64::from(*frame_idx),
                _ => continue,
            };
            let index = if raw < 0 { rows + raw } else { raw };
            if (0..rows).contains(&index) {
                let row = index as usize;
                if self
                    .video_hold
                    .as_ref()
                    .is_some_and(|hold| hold.target.contains(&row))
                    || self
                        .end_video_hold
                        .as_ref()
                        .is_some_and(|hold| hold.target.contains(&row))
                    || self.scene_anchor.is_some_and(|(anchor, _)| anchor == row)
                {
                    return Err(invalid(
                        "a decoded keyframe overlaps a native carry or scene row",
                    ));
                }
            }
        }
        Ok(())
    }

    pub fn geometry(&self) -> LtxCarryGeometry {
        self.geometry
    }
    pub fn start_frame(&self) -> u64 {
        self.start_frame
    }
    pub fn audio_enabled(&self) -> bool {
        self.audio_enabled
    }
    pub fn input_state(&self) -> Option<&LtxCarryState> {
        self.options.input.as_ref().map(|input| &input.state)
    }
    pub fn end_state(&self) -> Option<&LtxCarryState> {
        self.options.end.as_ref().map(|end| &end.state)
    }
    pub fn scene_state(&self) -> Option<&LtxCarryState> {
        self.scene.as_ref()
    }
    pub fn join(&self) -> Option<LtxCarryJoin> {
        self.join
    }
    pub fn video_hold(&self) -> Option<&LtxCarryHold> {
        self.video_hold.as_ref()
    }
    pub fn audio_hold(&self) -> Option<&LtxCarryHold> {
        self.audio_hold.as_ref()
    }
    pub fn end_video_hold(&self) -> Option<&LtxCarryHold> {
        self.end_video_hold.as_ref()
    }
    pub fn end_audio_hold(&self) -> Option<&LtxCarryHold> {
        self.end_audio_hold.as_ref()
    }
    pub fn scene_anchor(&self) -> Option<(usize, f32)> {
        self.scene_anchor
    }
    pub fn capture_layout(&self) -> Option<&LtxCaptureLayout> {
        self.capture.as_ref()
    }

    pub fn audio_start_latent(&self) -> u64 {
        self.audio_lattice.start
    }

    /// The original joint model requires at least one audio row even when the
    /// requested duration is shorter than a latent tick.
    pub fn audio_frames(&self) -> usize {
        (self.audio_lattice.end - self.audio_lattice.start).max(1) as usize
    }

    pub fn video_interval_frames(&self, row: usize) -> [u64; 2] {
        let index = self.start_frame + row as u64 * LTX_CARRY_TEMPORAL_SCALE as u64;
        [
            index.saturating_sub((LTX_CARRY_TEMPORAL_SCALE - 1) as u64),
            index + 1,
        ]
    }

    pub fn video_position_seconds(&self, row: usize) -> [f32; 2] {
        video_position(
            self.start_frame / LTX_CARRY_TEMPORAL_SCALE as u64 + row as u64,
            self.geometry.fps,
        )
    }

    pub fn audio_position_seconds(&self, row: usize) -> [f32; 2] {
        audio_position(self.audio_lattice.start + row as u64)
    }

    pub fn verify_weights(&self, weights: [u8; 32]) -> Result<()> {
        for state in [self.input_state(), self.end_state(), self.scene_state()]
            .into_iter()
            .flatten()
        {
            if state.metadata().weights != weights {
                return Err(invalid(
                    "saved carry requires the same weights, codecs and adapters",
                ));
            }
        }
        Ok(())
    }

    fn capture_metadata(&self, weights: [u8; 32], seed: u64) -> Result<LtxCarryMetadata> {
        let capture = self
            .options
            .capture
            .as_ref()
            .ok_or_else(|| invalid("capture is not enabled"))?;
        Ok(LtxCarryMetadata {
            geometry: self.geometry,
            weights,
            start_frame: self.start_frame,
            tail_frames: capture.tail_frames,
            head_frames: capture.head_frames,
            audio_enabled: self.audio_enabled,
            parent: self.input_state().map(LtxCarryState::digest),
            end_anchor: self.end_state().map(LtxCarryState::digest),
            scene_source: self.scene_state().map(|state| {
                state
                    .metadata()
                    .scene_source
                    .unwrap_or_else(|| state.digest())
            }),
            sampling: LtxCarrySampling {
                seed,
                stage1_steps: LTX_NATIVE_DISTILLED_STEPS,
                stage2_steps: LTX_STAGE2_STEPS,
                invocation: self.invocation,
                scene_strength: self.options.scene.strength,
                solver: self.solver.clone(),
                overlap: self
                    .options
                    .input
                    .as_ref()
                    .map(|input| LtxCarryOverlapSettings {
                        frames: input.overlap_frames,
                        regenerate_frames: input.regenerate_frames,
                        audio_hold_frames: input.audio_hold_frames,
                    }),
                end: self.options.end.as_ref().map(|end| LtxCarryEndSettings {
                    frames: end.frames,
                    audio_hold_frames: end.audio_hold_frames,
                }),
                scene_anchor_row: self.scene_anchor.map(|(row, _)| row),
                scene_reset: self.options.scene.source == LtxSceneSource::Reset,
                scene_reference: self.scene_state().map(LtxCarryState::digest),
            },
        })
    }

    /// Construct a checked publication only after both stages' final native
    /// tensors were captured. The caller commits it after an untrimmed output succeeds.
    pub fn prepare_capture(
        &self,
        weights: [u8; 32],
        seed: u64,
        mut stages: [LtxCarryStageBuffers; 2],
    ) -> Result<LtxCarryPublication> {
        self.verify_weights(weights)?;
        let metadata = self.capture_metadata(weights, seed)?;
        let capture = self
            .options
            .capture
            .as_ref()
            .expect("capture metadata requires a sink");
        if let Some(reference) = self.scene_state() {
            for (stage, payload) in LtxCarryStage::ALL.into_iter().zip(stages.iter_mut()) {
                payload.scene = Arc::clone(&reference.stage(stage).scene);
            }
        }
        let state = LtxCarryState::new(metadata, stages)?;
        Ok(LtxCarryPublication {
            state,
            sink: capture.sink.clone(),
        })
    }

    pub fn output_audio_samples(&self, sample_rate: u32) -> Result<u64> {
        let end = checked_frame(self.start_frame, self.geometry.frames)?;
        Ok(pcm_boundary(end, self.geometry.fps, sample_rate)?
            - pcm_boundary(self.start_frame, self.geometry.fps, sample_rate)?)
    }

    /// Align the decoded audio to the absolute video-frame clock and reconcile
    /// the causal codec endpoint. Return the net added (positive) or trimmed
    /// samples per channel for the execution receipt.
    pub fn fit_output_audio(&self, audio: &mut AudioTrack) -> Result<i64> {
        fit_window_pcm(
            audio,
            self.start_frame,
            self.geometry.frames,
            self.geometry.fps,
            self.audio_start_latent(),
        )
    }

    pub fn memory(&self) -> Result<LtxCarryMemory> {
        let mut host_bytes = 0u64;
        let mut counted: Vec<&LtxCarryState> = Vec::new();
        for state in [self.input_state(), self.end_state(), self.scene_state()]
            .into_iter()
            .flatten()
        {
            if !counted.iter().any(|saved| state.shares_storage(saved)) {
                counted.push(state);
                host_bytes = host_bytes.saturating_add(state.metadata().max_state_bytes()?);
            }
        }
        let capture_storage_bytes = if self.capture.is_some() {
            self.capture_metadata([0; 32], 0)?.max_state_bytes()?
        } else {
            0
        };
        host_bytes = host_bytes.saturating_add(capture_storage_bytes);

        let mut device_bytes = 0;
        if self.video_hold.is_some() || self.end_video_hold.is_some() || self.scene_anchor.is_some()
        {
            let plane = self.geometry.video_plane_values(LtxCarryStage::Stage2)? as u64;
            let video_values = plane.saturating_mul(video_rows(self.geometry.frames)? as u64);
            let audio_values =
                self.audio_frames() as u64 * LtxCarryGeometry::AUDIO_ROW_VALUES as u64;
            // Clean and current grids, mask application, assembled result and
            // transfer buffers are charged in FP32 at the larger second stage.
            device_bytes = video_values
                .saturating_add(audio_values)
                .saturating_mul(5 * 4);
        }
        // Includes the temporary contiguous time-major transfer, without
        // requiring both stages' captured device tensors to stay alive.
        device_bytes = device_bytes.saturating_add(capture_storage_bytes);
        Ok(LtxCarryMemory {
            host_bytes,
            device_bytes,
            capture_storage_bytes,
        })
    }
}

pub(crate) fn video_position(index: u64, fps: u32) -> [f32; 2] {
    let frame = index * LTX_CARRY_TEMPORAL_SCALE as u64;
    [
        frame.saturating_sub((LTX_CARRY_TEMPORAL_SCALE - 1) as u64),
        frame + 1,
    ]
    .map(|pos| pos as f32 / fps as f32)
}

pub(crate) fn audio_position(index: u64) -> [f32; 2] {
    [index, index + 1].map(|index| {
        let mel = (u128::from(index) * 4).saturating_sub(3);
        mel as f32 * 160.0 / 16_000.0
    })
}

/// Decoded PCM starts at the rounded audio latent, which may precede or
/// follow the requested frame origin. Fit the codec's endpoint on its own
/// clock before trimming or padding the start to match the video timeline.
pub(crate) fn fit_window_pcm(
    audio: &mut AudioTrack,
    start_frame: u64,
    frames: usize,
    fps: u32,
    audio_start_latent: u64,
) -> Result<i64> {
    let frame_origin = pcm_boundary(start_frame, fps, audio.sample_rate)?;
    let end = pcm_boundary(checked_frame(start_frame, frames)?, fps, audio.sample_rate)?;
    let latent_origin = pcm_boundary(audio_start_latent, LTX_CARRY_AUDIO_HZ, audio.sample_rate)?;
    let decoded_count = end
        .checked_sub(latent_origin)
        .ok_or_else(|| invalid("audio decoder origin is outside the physical window"))?;
    let len = stereo_pcm_values(end - frame_origin)?;
    let raw_count = audio.samples.len() / 2;
    fit_pcm(audio, decoded_count)?;
    let decoded_len = audio.samples.len();
    if decoded_len > len {
        audio.samples.drain(..decoded_len - len);
    } else if decoded_len < len {
        let prefix = len - decoded_len;
        audio.samples.resize(len, 0.0);
        audio.samples.copy_within(0..decoded_len, prefix);
        audio.samples[..prefix].fill(0.0);
    }
    Ok((len / 2) as i64 - raw_count as i64)
}

fn stereo_pcm_values(frames: u64) -> Result<usize> {
    usize::try_from(frames)
        .ok()
        .and_then(|frames| frames.checked_mul(2))
        .ok_or_else(|| invalid("PCM window exceeds platform limits"))
}

fn fit_pcm(audio: &mut AudioTrack, expected: u64) -> Result<()> {
    let channels = usize::from(audio.channels);
    if channels != 2
        || audio.sample_rate == 0
        || audio.samples.is_empty()
        || !audio.samples.len().is_multiple_of(channels)
        || !audio.stems.is_empty()
    {
        return Err(invalid(
            "expected a nonempty interleaved native stereo soundtrack",
        ));
    }
    let actual = (audio.samples.len() / channels) as u64;
    // A window can differ by one 40 ms latent tick. The audio VAE's
    // first-frame convention removes three 10 ms mel frames.
    let allowance = (u64::from(audio.sample_rate) * 70).div_ceil(1000) + 1;
    if actual.abs_diff(expected) > allowance {
        return Err(invalid(
            "decoded PCM lies outside the native audio clock tolerance",
        ));
    }
    let len = stereo_pcm_values(expected)?;
    if actual < expected {
        let fade = ((u64::from(audio.sample_rate) + 500) / 1000)
            .max(1)
            .min(actual) as usize;
        let start = audio.samples.len() - fade * channels;
        for (index, frame) in audio.samples[start..]
            .chunks_exact_mut(channels)
            .enumerate()
        {
            let gain = if fade == 1 {
                0.0
            } else {
                let phase = std::f32::consts::PI * index as f32 / (fade - 1) as f32;
                0.5 * (1.0 + phase.cos())
            };
            for channel in frame {
                *channel *= gain;
            }
        }
    }
    audio.samples.resize(len, 0.0);
    Ok(())
}

fn validate_geometry(source: LtxCarryGeometry, target: LtxCarryGeometry) -> Result<()> {
    if (source.width, source.height, source.fps) != (target.width, target.height, target.fps) {
        return Err(invalid(
            "saved carry resolution or frame rate differs from the request",
        ));
    }
    Ok(())
}

fn require_audio(source: bool, target: bool) -> Result<()> {
    if !source || !target {
        return Err(invalid("audio hold requires sound on the source and target; set hold to zero for a silent clip"));
    }
    Ok(())
}

fn hold(source: Range<usize>, saved: &Range<usize>, target: usize) -> Result<LtxCarryHold> {
    if source.is_empty() || source.start < saved.start || source.end > saved.end {
        return Err(invalid(
            "requested carry rows are outside the saved context",
        ));
    }
    Ok(LtxCarryHold {
        source: source.start - saved.start..source.end - saved.start,
        target: target..target + source.len(),
        source_clip: source,
    })
}

fn audio_hold(source: Range<u64>, saved: &Range<usize>, target: usize) -> Result<LtxCarryHold> {
    let local = |n| usize::try_from(n).map_err(|_| invalid("audio hold exceeds platform limits"));
    hold(local(source.start)?..local(source.end)?, saved, target)
}

/// Use the existing source inventory and its digest memo. Retain the seals so
/// the provider can check the loaded files before accepting a carry.
#[derive(Debug)]
pub struct LtxCarryWeightSeal {
    digest: [u8; 32],
    inventory: Arc<SourceInventory>,
    external: Vec<SourceInventory>,
}

impl LtxCarryWeightSeal {
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    pub fn verify_unchanged(&self) -> Result<()> {
        self.inventory.verify_unchanged()?;
        for inventory in &self.external {
            inventory.verify_unchanged()?;
        }
        Ok(())
    }
}

pub fn seal_weights(spec: &LoadSpec, effective: &[(&str, &Path)]) -> Result<LtxCarryWeightSeal> {
    seal_weights_with_check(spec, effective, || Ok(()))
}

pub fn seal_weights_with_cancel(
    spec: &LoadSpec,
    effective: &[(&str, &Path)],
    cancel: &CancelFlag,
) -> Result<LtxCarryWeightSeal> {
    seal_weights_with_check(spec, effective, || {
        if cancel.is_cancelled() {
            Err(Error::Canceled)
        } else {
            Ok(())
        }
    })
}

fn seal_weights_with_check(
    spec: &LoadSpec,
    effective: &[(&str, &Path)],
    mut check: impl FnMut() -> Result<()>,
) -> Result<LtxCarryWeightSeal> {
    check()?;
    let inventory = match spec.retained_source_inventory() {
        Some(inventory) => {
            inventory.verify_for(spec)?;
            inventory
        }
        None => Arc::new(SourceInventory::capture_with_check(spec, &mut check)?),
    };
    let required = |inventory: &SourceInventory, path: &Path| {
        inventory
            .source_digest(path)?
            .ok_or_else(|| invalid("missing loaded weight provenance"))
    };
    let mut hash = Sha256::new();
    hash.update(b"sceneworks-ltx23-carry-weights-v1");
    hash_bytes(
        &mut hash,
        format!("{:?}:{:?}", spec.precision, spec.quantize).as_bytes(),
    );
    let mut add_source = |role: &str, path: &Path| -> Result<()> {
        hash_bytes(&mut hash, role.as_bytes());
        hash.update(required(&inventory, path)?);
        Ok(())
    };
    add_source("primary", spec.weights.as_path())?;
    if let Some(text) = &spec.text_encoder {
        add_source("text_encoder", text.as_path())?;
    }
    for (name, component) in &spec.components {
        add_source(&format!("component:{name}"), component.as_path())?;
    }
    for adapter in &spec.adapters {
        hash.update(required(&inventory, &adapter.path)?);
        hash_bytes(
            &mut hash,
            format!(
                "{:?}:{:?}:{:?}:{:?}",
                adapter.kind, adapter.scale, adapter.pass_scales, adapter.moe_expert
            )
            .as_bytes(),
        );
    }
    let mut external = Vec::new();
    let mut effective = effective.to_vec();
    effective.sort_unstable_by_key(|(role, _)| *role);
    for (role, path) in effective {
        check()?;
        hash_bytes(&mut hash, format!("resolved:{role}").as_bytes());
        let digest = if let Some(digest) = inventory.source_digest(path)? {
            digest
        } else {
            let selected = LoadSpec::new(gen_core::WeightsSource::from_path(path));
            let verified = SourceInventory::capture_with_check(&selected, &mut check)?;
            let digest = required(&verified, path)?;
            external.push(verified);
            digest
        };
        hash.update(digest);
    }
    check()?;
    Ok(LtxCarryWeightSeal {
        digest: hash.finalize().into(),
        inventory,
        external,
    })
}

fn invocation_digest(request: &GenerationRequest, options: &LtxContinuity) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(b"sceneworks-ltx23-carry-invocation-v1");
    hash_bytes(&mut hash, request.prompt.as_bytes());
    if let Some(nag) = request.active_nag() {
        hash_bytes(&mut hash, b"active_nag");
        hash_bytes(&mut hash, nag.negative_prompt.as_bytes());
        for value in [nag.phi, nag.tau, nag.alpha] {
            hash.update(value.to_le_bytes());
        }
    }
    let parameters = (
        &request.negative_prompt,
        &request.video_mode,
        &request.sampler,
        &request.scheduler,
        request.guidance,
        request.true_cfg,
        request.strength,
        request.enhance_prompt,
        request.enhance_max_tokens,
        request.enhance_temperature,
    );
    let input = options.input.as_ref().map(|input| {
        (
            input.overlap_frames,
            input.regenerate_frames,
            input.audio_hold_frames,
        )
    });
    let end = options
        .end
        .as_ref()
        .map(|end| (end.frames, end.audio_hold_frames));
    let scene = match &options.scene.source {
        LtxSceneSource::Inherit => "inherit",
        LtxSceneSource::Reset => "reset",
        LtxSceneSource::Replace(_) => "replace",
    };
    hash_bytes(
        &mut hash,
        format!(
            "{parameters:?}:{input:?}:{end:?}:{scene}:{:?}",
            options.scene.strength
        )
        .as_bytes(),
    );
    if let Some(gen_core::StepCacheConfig {
        strategy,
        threshold,
        first_steps_to_keep,
        last_steps_to_keep,
        max_consecutive_skips,
    }) = request.step_cache
    {
        hash_bytes(&mut hash, b"step_cache");
        hash_bytes(&mut hash, strategy.as_str().as_bytes());
        hash.update(threshold.to_bits().to_le_bytes());
        for count in [
            first_steps_to_keep,
            last_steps_to_keep,
            max_consecutive_skips,
        ] {
            hash.update((count as u64).to_le_bytes());
        }
    }
    for entry in &request.conditioning {
        hash_condition(&mut hash, entry);
    }
    hash.finalize().into()
}

pub(crate) fn condition_digest(entry: &Conditioning) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash_condition(&mut hash, entry);
    hash.finalize().into()
}

fn hash_condition(hash: &mut Sha256, entry: &Conditioning) {
    match entry {
        Conditioning::Reference { image, strength } => {
            hash_bytes(hash, format!("reference:{strength:?}").as_bytes());
            hash_images(hash, std::slice::from_ref(image));
        }
        Conditioning::Keyframe {
            image,
            frame_idx,
            strength,
        } => {
            hash_bytes(
                hash,
                format!("keyframe:{frame_idx}:{strength:?}").as_bytes(),
            );
            hash_images(hash, std::slice::from_ref(image));
        }
        Conditioning::MultiReference { images } => {
            hash_bytes(hash, b"multi_reference");
            hash_images(hash, images);
        }
        Conditioning::VideoClip {
            frames,
            frame_idx,
            strength,
        } => {
            hash_bytes(hash, format!("clip:{frame_idx}:{strength:?}").as_bytes());
            hash_images(hash, frames);
        }
        Conditioning::ControlClip {
            frames,
            mask,
            masking_strength,
            start_frame,
            mode,
        } => {
            hash_bytes(
                hash,
                format!("control_clip:{start_frame}:{masking_strength:?}:{mode:?}").as_bytes(),
            );
            hash_images(hash, frames);
            hash_images(hash, mask);
        }
        _ => {}
    }
}
fn hash_images(hash: &mut Sha256, images: &[Image]) {
    hash.update((images.len() as u64).to_le_bytes());
    for image in images {
        hash.update(image.width.to_le_bytes());
        hash.update(image.height.to_le_bytes());
        hash_bytes(hash, &image.pixels);
    }
}

fn hash_bytes(hash: &mut Sha256, bytes: &[u8]) {
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

fn invalid(reason: &str) -> Error {
    Error::Msg(format!("ltx_2_3 continuity: {reason}"))
}

#[cfg(test)]
mod admission_tests {
    use super::*;

    #[test]
    fn active_nag_changes_native_invocation_and_is_frozen_at_admission() {
        let plain = GenerationRequest {
            prompt: "A moving subject".into(),
            ..Default::default()
        };
        let options = LtxContinuity::default();
        let baseline = invocation_digest(&plain, &options);
        let mut guided = plain.clone();
        guided.features.nag = Some(gen_core::NagConfig {
            negative_prompt: "blurry".into(),
            phi: 0.0,
            ..Default::default()
        });
        assert_eq!(invocation_digest(&guided, &options), baseline);
        let ordinary = admitted_request_validator("ltx_2_3", Some(&plain), 24);
        ordinary(&guided).unwrap();
        guided.features.nag.as_mut().unwrap().phi = 4.0;
        assert_ne!(invocation_digest(&guided, &options), baseline);
        assert!(matches!(ordinary(&guided), Err(Error::Unsupported(_))));
        let validate = admitted_request_validator("ltx_2_3", Some(&guided), 24);
        validate(&guided).unwrap();
        let guided_digest = invocation_digest(&guided, &options);
        guided.features.nag.as_mut().unwrap().negative_prompt = "low motion".into();
        assert_ne!(invocation_digest(&guided, &options), guided_digest);
        assert!(matches!(validate(&guided), Err(Error::Unsupported(_))));
    }
}
