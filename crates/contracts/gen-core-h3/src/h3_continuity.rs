//! Shared carry planning for both native H3 engines. Providers only move packed rows and
//! apply this plan at the sampler boundary.

use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use gen_core::h3_continuity::{
    audio_head_range, audio_tail_range, clock_boundary, h3_clip_grid, video_latents_for_span,
    window_audio_boundary, window_audio_span, H3CarryBuffers, H3CarryMetadata, H3CarrySampling,
    H3SceneLineage, H3_CONTINUITY_AUDIO_HZ, H3_CONTINUITY_FPS,
};
pub use gen_core::h3_continuity::{
    H3CarryCapture, H3CarryGeometry, H3CarryInput, H3CarrySink, H3CarryState, H3Continuity,
    H3EndAnchor,
};
use gen_core::h3_protection::H3Protection;
use gen_core::{
    AudioTrack, Conditioning, Error, GenerationRequest, H3Checkpoint, LoadSpec, Result,
    SourceInventory, WeightsSource,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::h3_protection::{H3ProtectionPlan, H3SceneSource};

fn requested_carry(req: &GenerationRequest) -> Option<&H3Continuity> {
    req.extensions.h3.as_ref()?.continuity.as_ref()
}

fn requested_protection(req: &GenerationRequest) -> Option<&H3Protection> {
    req.extensions
        .h3
        .as_ref()?
        .protection
        .as_deref()
        .filter(|options| !options.is_identity())
}

fn carry_states<'a>(
    carry: Option<&'a H3Continuity>,
    protection: Option<&'a H3Protection>,
) -> [Option<&'a H3CarryState>; 3] {
    [
        carry
            .and_then(|carry| carry.input.as_ref())
            .map(|input| &input.state),
        carry
            .and_then(|carry| carry.end.as_ref())
            .map(|end| &end.state),
        protection.and_then(|options| match &options.scene {
            H3SceneSource::Replace(state) => Some(state),
            _ => None,
        }),
    ]
}

/// Bind the native carry, scene protection, and their working-set inputs to a prepared execution.
/// Compare shared allocations as well as content: reloading an equal-sized state while the handle
/// pins the original otherwise invalidates host admission. Neutral protection and NAG remain off.
pub fn admitted_request_validator(
    provider_id: &'static str,
    admitted: Option<&GenerationRequest>,
) -> impl Fn(&GenerationRequest) -> Result<()> + Send + Sync + 'static {
    let clock = |req: &GenerationRequest| {
        (
            req.fps.unwrap_or(H3_CONTINUITY_FPS),
            crate::h3_memory::resolve_request_frames(req.frames, req.duration).ok(),
            req.steps.unwrap_or(crate::h3_plan::H3_DEFAULT_VIDEO_STEPS),
            req.video_mode.clone(),
            req.extensions.h3.as_ref().and_then(|h3| h3.checkpoint),
        )
    };
    let carry = admitted.and_then(requested_carry).cloned();
    let protection = admitted.and_then(requested_protection).cloned();
    let admitted_clock = admitted
        .filter(|_| carry.is_some() || protection.is_some())
        .map(clock);
    let nag = admitted.and_then(GenerationRequest::active_nag).cloned();
    let nag_prompt_bound = admitted
        .filter(|_| nag.is_some())
        .map(|req| req.prompt.len());
    move |request| {
        let current_carry = requested_carry(request);
        let current_protection = requested_protection(request);
        if carry.as_ref() == current_carry
            && protection.as_ref() == current_protection
            && admitted_clock
                .as_ref()
                .is_none_or(|expected| *expected == clock(request))
            && nag.as_ref() == request.active_nag()
            && nag_prompt_bound.is_none_or(|bytes| request.prompt.len() <= bytes)
            && carry_states(carry.as_ref(), protection.as_ref())
                .into_iter()
                .zip(carry_states(current_carry, current_protection))
                .all(|(saved, current)| match (saved, current) {
                    (Some(saved), Some(current)) => saved.shares_storage(current),
                    (None, None) => true,
                    _ => false,
                })
        {
            return Ok(());
        }
        Err(Error::Unsupported(format!(
            "{provider_id}: request changed its admitted H3 continuity, scene protection, or NAG settings"
        )))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct H3CarrySpan {
    pub source: Range<usize>,
    pub target: Range<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct H3CaptureLayout {
    pub video_tail: Range<usize>,
    pub audio_tail: Range<usize>,
    pub video_head: Range<usize>,
    pub audio_head: Range<usize>,
    pub capture_origin: bool,
    /// Temporal plane in the restored target from which to establish a new scene.
    pub origin_frame: Option<usize>,
    /// Additional last unheld scene plane needed outside the ordinary saved video tail.
    pub scene_tail_frame: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct H3CarryJoin {
    previous_start_frame: u64,
    previous_has_audio: bool,
    incoming_end_frame: u64,
    /// Start of the incoming untrimmed window on the absolute frame timeline.
    pub start_frame: u64,
    pub drop_previous_frames: usize,
    pub drop_incoming_frames: usize,
    pub video_join_frame: u64,
    pub audio_join_frame: u64,
}

impl H3CarryJoin {
    /// Sample frames retained from the previous untrimmed clip. Keep this range from original
    /// media; decoding identical latents in different VAE context can yield different PCM.
    pub fn previous_audio_samples(&self, sample_rate: u32) -> Result<Range<u64>> {
        let retained = sample_span(
            self.previous_start_frame,
            self.audio_join_frame,
            sample_rate,
        )?;
        Ok(0..if self.previous_has_audio { retained } else { 0 })
    }

    /// Required silence in the retained previous window if its state contains only video.
    /// Use this with the incoming samples so a silent source cannot shorten the AV timeline.
    pub fn previous_silence_samples(&self, sample_rate: u32) -> Result<u64> {
        let retained = sample_span(
            self.previous_start_frame,
            self.audio_join_frame,
            sample_rate,
        )?;
        Ok(if self.previous_has_audio { 0 } else { retained })
    }

    /// Sample frames retained from the incoming untrimmed clip, local to its absolute window.
    /// The native provider fits that clip's decoded audio to the same absolute boundaries.
    pub fn incoming_audio_samples(&self, sample_rate: u32) -> Result<Range<u64>> {
        Ok(
            sample_span(self.start_frame, self.audio_join_frame, sample_rate)?
                ..sample_span(self.start_frame, self.incoming_end_frame, sample_rate)?,
        )
    }
}

fn sample_span(start: u64, end: u64, sample_rate: u32) -> Result<u64> {
    if sample_rate == 0 {
        return Err(invalid("audio sample rate must be positive"));
    }
    clock_boundary(end, sample_rate)?
        .checked_sub(clock_boundary(start, sample_rate)?)
        .ok_or_else(|| invalid("audio sample interval is reversed"))
}

/// Conservative additions to the native H3 working set for this carry window.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct H3CarryMemoryAllowance {
    pub host_bytes: u64,
    pub device_bytes: u64,
}

impl H3CarryMemoryAllowance {
    /// Physical cost on unified memory, including host-side state and transfers.
    pub fn combined_bytes(self) -> u64 {
        self.host_bytes.saturating_add(self.device_bytes)
    }
}

/// Verified capture awaiting success at the outer generation boundary. Dropping it discards
/// the state without notifying the caller, including when cancellation wins after decoding.
#[derive(Debug)]
#[must_use]
pub struct H3CarryPublication {
    state: H3CarryState,
    sink: H3CarrySink,
}

impl H3CarryPublication {
    pub fn commit(self) {
        self.sink.emit(self.state);
    }
}

#[derive(Debug)]
pub struct H3CarryPlan {
    options: H3Continuity,
    geometry: H3CarryGeometry,
    checkpoint: H3Checkpoint,
    weights: [u8; 32],
    start_frame: u64,
    invocation: [u8; 32],
    sampling: Option<H3CarrySampling>,
    join: Option<H3CarryJoin>,
    video_holds: Vec<H3CarrySpan>,
    audio_hold: Option<H3CarrySpan>,
    end_video: Option<H3CarrySpan>,
    end_audio: Option<H3CarrySpan>,
    capture_layout: Option<H3CaptureLayout>,
    protection: Option<H3ProtectionPlan>,
}

impl H3CarryPlan {
    pub fn weights(&self) -> [u8; 32] {
        self.weights
    }

    pub fn input(&self) -> Option<&H3CarryState> {
        self.options.input.as_ref().map(|input| &input.state)
    }

    pub fn end_input(&self) -> Option<&H3CarryState> {
        self.options.end.as_ref().map(|end| &end.state)
    }

    /// Motion holds reading from the preceding window's stored tail.
    pub fn video_holds(&self) -> &[H3CarrySpan] {
        &self.video_holds
    }

    pub fn audio_hold(&self) -> Option<&H3CarrySpan> {
        self.audio_hold.as_ref()
    }

    /// End holds read from the selected source window's stored head.
    pub fn end_video_hold(&self) -> Option<&H3CarrySpan> {
        self.end_video.as_ref()
    }

    pub fn end_audio_hold(&self) -> Option<&H3CarrySpan> {
        self.end_audio.as_ref()
    }

    pub fn join(&self) -> Option<&H3CarryJoin> {
        self.join.as_ref()
    }

    /// PCM sample frames per channel in this untrimmed native window. Rounding each
    /// boundary on the absolute frame timeline prevents accumulated drift along the chain.
    pub fn output_audio_samples(&self, sample_rate: u32) -> Result<usize> {
        let end = checked_frame(self.start_frame, self.geometry.frames)?;
        let samples = sample_span(self.start_frame, end, sample_rate)?;
        usize::try_from(samples).map_err(|_| invalid("PCM length exceeds platform limits"))
    }

    /// Fit native PCM to the untrimmed clip at its position on the absolute frame timeline.
    /// Linked audio row zero is on the nearest absolute 40 Hz latent boundary, so its decoded
    /// samples may start earlier or later than the nominal picture boundary.
    pub fn fit_audio_to_output(
        &self,
        track: AudioTrack,
        pad_join_ramp_seconds: f64,
    ) -> Result<AudioTrack> {
        let rate = track.sample_rate;
        let end = checked_frame(self.start_frame, self.geometry.frames)?;
        let latent = clock_boundary(self.start_frame, H3_CONTINUITY_AUDIO_HZ)?;
        let origin = crate::h3_audio_pcm::decoder_audio_origin(latent, rate)?;
        let absolute = clock_boundary(self.start_frame, rate)?..clock_boundary(end, rate)?;
        crate::h3_audio_pcm::fit_audio_to_interval(
            track,
            self.geometry.frames,
            origin,
            absolute,
            pad_join_ramp_seconds,
        )
    }

    pub fn capture_layout(&self) -> Option<&H3CaptureLayout> {
        self.capture_layout.as_ref()
    }

    pub fn protection(&self) -> Option<&H3ProtectionPlan> {
        self.protection.as_ref()
    }

    fn scene_source(&self) -> Option<&H3CarryState> {
        match self.protection() {
            Some(protection) => protection.scene(),
            None => self.input(),
        }
    }

    fn scene_lineage(&self) -> Option<H3SceneLineage> {
        let source = self.scene_source();
        if !self
            .protection()
            .is_some_and(H3ProtectionPlan::establishes_scene_lineage)
            && source.is_none_or(|state| state.metadata().scene.is_none())
        {
            return None;
        }
        match source {
            None => Some(H3SceneLineage {
                source: None,
                has_tail: true,
            }),
            Some(state) => {
                let upstream = state.metadata();
                let source = upstream
                    .scene
                    .as_ref()
                    .and_then(|scene| scene.source)
                    .unwrap_or_else(|| state.digest());
                let has_tail = upstream
                    .scene
                    .as_ref()
                    .map_or_else(|| upstream.parent.is_none(), |scene| scene.has_tail);
                Some(H3SceneLineage {
                    source: Some(source),
                    has_tail,
                })
            }
        }
    }

    fn fresh_scene_tail_frame(&self) -> Result<usize> {
        let end = match &self.end_video {
            Some(hold) => hold.target.start,
            None => video_latents_for_span(self.geometry.frames, self.geometry.frames)?,
        };
        end.checked_sub(1)
            .ok_or_else(|| invalid("fresh scene has no unheld trailing plane"))
    }

    pub fn record_sampling(&mut self, seed: u64, steps: usize, guidance: f32, shift: f32) {
        self.sampling = Some(H3CarrySampling {
            seed,
            steps,
            guidance,
            shift,
        });
    }

    /// Build verified state from the final, untrimmed rows. Publishers commit only after the
    /// outermost generation boundary has accepted the render and checked cancellation.
    pub fn build_publication(
        &self,
        origin: Option<Vec<f32>>,
        video_tail: Vec<f32>,
        audio_tail: Option<Vec<f32>>,
        video_head: Option<Vec<f32>>,
        audio_head: Option<Vec<f32>>,
    ) -> Result<H3CarryPublication> {
        self.build_publication_with_scene_tail(
            origin, video_tail, audio_tail, video_head, audio_head, None,
        )
    }

    /// Build publication with the additional unheld plane requested by the capture layout.
    pub fn build_publication_with_scene_tail(
        &self,
        origin: Option<Vec<f32>>,
        video_tail: Vec<f32>,
        audio_tail: Option<Vec<f32>>,
        video_head: Option<Vec<f32>>,
        audio_head: Option<Vec<f32>>,
        extra_scene_tail: Option<Vec<f32>>,
    ) -> Result<H3CarryPublication> {
        let capture = self
            .options
            .capture
            .as_ref()
            .ok_or_else(|| invalid("capture was not requested"))?;
        let origin = match (self.scene_source(), origin) {
            (Some(input), None) => input.shared_scene_origin(),
            (None, Some(origin)) => Arc::new(origin),
            _ => {
                return Err(invalid(
                    "expected a first-window origin or an inherited origin",
                ))
            }
        };
        let mut metadata = self.metadata(capture);
        metadata.sampling = self
            .sampling
            .ok_or_else(|| invalid("missing effective sampling settings"))?;
        let layout = self
            .capture_layout()
            .ok_or_else(|| invalid("missing capture layout"))?;
        if layout.scene_tail_frame.is_some() != extra_scene_tail.is_some() {
            return Err(invalid(
                "additional scene tail does not match the capture layout",
            ));
        }
        let scene_tail = if metadata.scene.as_ref().is_some_and(|scene| scene.has_tail) {
            match (self.scene_source(), extra_scene_tail) {
                (Some(state), _) => Some(
                    state
                        .shared_scene_tail()
                        .unwrap_or_else(|| Arc::new(state.last_video_plane().to_vec())),
                ),
                (None, Some(plane)) => Some(Arc::new(plane)),
                (None, None) => {
                    let frame = self.fresh_scene_tail_frame()?;
                    let offset = (frame - layout.video_tail.start) * origin.len();
                    let plane = video_tail
                        .get(offset..offset + origin.len())
                        .ok_or_else(|| {
                            invalid("captured video tail is missing the last unheld plane")
                        })?;
                    Some(Arc::new(plane.to_vec()))
                }
            }
        } else {
            None
        };
        let state = H3CarryState::new(
            metadata,
            H3CarryBuffers {
                origin,
                video_tail,
                audio_tail,
                video_head,
                audio_head,
                scene_tail,
            },
        )?;
        Ok(H3CarryPublication {
            state,
            sink: capture.sink.clone(),
        })
    }

    /// Publish at a generation boundary that has already completed all fallible work.
    pub fn publish(
        &self,
        origin: Option<Vec<f32>>,
        video_tail: Vec<f32>,
        audio_tail: Option<Vec<f32>>,
        video_head: Option<Vec<f32>>,
        audio_head: Option<Vec<f32>>,
    ) -> Result<()> {
        self.build_publication(origin, video_tail, audio_tail, video_head, audio_head)?
            .commit();
        Ok(())
    }

    /// Additional host and device peaks above the existing packed AV and decode plan. A
    /// replacement allocates a new packed destination while its input and uploaded spans
    /// are live. Capture can retain the final packed pair during native layout conversion
    /// and gathers a single span at a time before copying it to the host.
    pub fn memory_allowance(
        &self,
        condition_video_rows: usize,
        condition_audio_rows: usize,
    ) -> Result<H3CarryMemoryAllowance> {
        let geometry = self.geometry;
        let video_values = geometry.video_rows_per_latent as u64 * geometry.video_features as u64;
        let audio_values = geometry.audio_channels as u64 * geometry.audio_features as u64;
        let video_latents = video_latents_for_span(geometry.frames, geometry.frames)? as u64;
        let audio_latents =
            window_audio_boundary(self.start_frame, geometry.frames, geometry.frames)? as u64;
        let video_held = self
            .video_holds
            .iter()
            .chain(&self.end_video)
            .map(|span| span.target.len() as u64 * video_values)
            .sum::<u64>();
        let audio_held = self
            .audio_hold
            .iter()
            .chain(&self.end_audio)
            .map(|span| span.target.len() as u64 * audio_values)
            .sum::<u64>();
        let packed_replacement = |held, target: u64, condition_rows, features| {
            if held == 0 {
                return Ok(0);
            }
            let condition_values = (condition_rows as u64)
                .checked_mul(features as u64)
                .ok_or_else(|| invalid("conditioning row allowance overflows"))?;
            Ok::<u64, Error>(target.saturating_add(condition_values))
        };
        let video_replacement = packed_replacement(
            video_held,
            video_latents * video_values,
            condition_video_rows,
            geometry.video_features,
        )?;
        let audio_replacement = packed_replacement(
            audio_held,
            audio_latents * audio_values,
            condition_audio_rows,
            geometry.audio_features,
        )?;
        let replacement = (video_held + audio_held)
            .saturating_add(video_replacement)
            .saturating_add(audio_replacement);

        let mut host = video_held + audio_held;
        if let Some(input) = self.input() {
            host += input.metadata().value_counts()?.into_iter().sum::<usize>() as u64;
        }
        if let Some(end) = self.end_input().filter(|end| Some(*end) != self.input()) {
            host += end.metadata().value_counts()?.into_iter().sum::<usize>() as u64;
        }
        if let Some(source) = self
            .scene_source()
            .filter(|source| Some(*source) != self.input() && Some(*source) != self.end_input())
        {
            host += source.metadata().value_counts()?.into_iter().sum::<usize>() as u64;
        }
        let protection_device_bytes = self.protection().map_or(0, |protection| {
            protection.extra_device_bytes(
                video_latents.saturating_mul(video_values),
                (condition_video_rows as u64).saturating_mul(geometry.video_features as u64),
                video_values,
            )
        });
        let mut capture_device = 0;
        if let Some(capture) = &self.options.capture {
            let counts = self.metadata(capture).value_counts()?;
            host += counts.into_iter().sum::<usize>() as u64;
            // MLX reads each audio channel in a separate pass before combining the host result.
            host += counts[2].max(counts[4]) as u64;
            capture_device = video_latents * video_values
                + audio_latents * audio_values
                + counts.into_iter().max().unwrap_or(0) as u64;
        }
        let f32_bytes = std::mem::size_of::<f32>() as u64;
        Ok(H3CarryMemoryAllowance {
            host_bytes: host.saturating_mul(f32_bytes),
            device_bytes: replacement
                .saturating_mul(f32_bytes)
                .saturating_add(protection_device_bytes)
                .max(capture_device.saturating_mul(f32_bytes)),
        })
    }

    fn metadata(&self, capture: &H3CarryCapture) -> H3CarryMetadata {
        H3CarryMetadata {
            geometry: self.geometry,
            checkpoint: self.checkpoint,
            weights: self.weights,
            start_frame: self.start_frame,
            tail_frames: capture.tail_frames,
            head_frames: capture.head_frames,
            parent: self.input().map(H3CarryState::digest),
            end_anchor: self.end_input().map(H3CarryState::digest),
            invocation: self.invocation,
            sampling: self.sampling.unwrap_or(H3CarrySampling {
                seed: 0,
                steps: 1,
                guidance: 1.,
                shift: 1.,
            }),
            scene: self.scene_lineage(),
        }
    }
}

pub fn prepare(
    req: &GenerationRequest,
    geometry: &H3CarryGeometry,
    checkpoint: H3Checkpoint,
    weights: [u8; 32],
) -> Result<Option<H3CarryPlan>> {
    prepare_with_weights(req, geometry, checkpoint, || Ok(weights))
}

/// Reject malformed holds, geometry and capture bounds before resolving weight identity.
pub fn prepare_with_weights(
    req: &GenerationRequest,
    geometry: &H3CarryGeometry,
    checkpoint: H3Checkpoint,
    resolve_weights: impl FnOnce() -> Result<[u8; 32]>,
) -> Result<Option<H3CarryPlan>> {
    let Some(mut plan) = plan_layout(req, geometry, checkpoint)? else {
        return Ok(None);
    };
    plan.weights = resolve_weights()?;
    if [plan.input(), plan.end_input(), plan.scene_source()]
        .into_iter()
        .flatten()
        .any(|state| state.metadata().weights != plan.weights)
    {
        return Err(invalid(
            "state was made with different model weights or codec",
        ));
    }
    if plan.options.capture.is_some() {
        plan.invocation = request_digest(req, &plan.options, plan.protection())?;
    }
    Ok(Some(plan))
}

/// Resolve rows and capture bounds without hashing either weights or caller-provided media.
pub(crate) fn plan_layout(
    req: &GenerationRequest,
    geometry: &H3CarryGeometry,
    checkpoint: H3Checkpoint,
) -> Result<Option<H3CarryPlan>> {
    let protection = requested_protection(req);
    let requested_carry = requested_carry(req);
    let no_carry = H3Continuity::default();
    let options = match requested_carry {
        Some(options) => options,
        None if protection.is_some() => &no_carry,
        None => return Ok(None),
    };
    if options.input.is_none()
        && options.end.is_none()
        && options.capture.is_none()
        && protection.is_none()
    {
        return Err(invalid("choose a carry input, end anchor or capture"));
    }
    let geometry = *geometry;
    geometry.validate()?;
    if req.fps.is_some_and(|fps| fps != H3_CONTINUITY_FPS) {
        return Err(invalid("native carry requires 24 fps"));
    }
    crate::h3_memory::validate_request_geometry(
        geometry.width,
        geometry.height,
        geometry.frames as u64,
        req.count,
    )?;
    // A captured state describes the same untrimmed timeline as future joins.
    if requested_carry.is_some()
        && req.conditioning.iter().any(|entry| {
            matches!(
                entry,
                Conditioning::GuideClip {
                    trim_overlap: true,
                    ..
                }
            )
        })
    {
        return Err(invalid(
            "guide trimming conflicts with the untrimmed carry timeline",
        ));
    }
    let mut plan = H3CarryPlan {
        options: options.clone(),
        geometry,
        checkpoint,
        weights: [0; 32],
        start_frame: 0,
        invocation: [0; 32],
        sampling: None,
        join: None,
        video_holds: Vec::new(),
        audio_hold: None,
        end_video: None,
        end_audio: None,
        capture_layout: None,
        protection: None,
    };
    if let Some(input) = &options.input {
        validate_source(&input.state, geometry, checkpoint, input.audio_hold_frames)?;
        plan_overlaps(input, &mut plan)?;
    }
    if let Some(end) = &options.end {
        validate_source(&end.state, geometry, checkpoint, end.audio_hold_frames)?;
        plan_end(end, &mut plan)?;
    }
    if let Some(protection) = protection {
        let selected = match &protection.scene {
            H3SceneSource::Inherit => plan.input().cloned(),
            H3SceneSource::Replace(state) => {
                validate_source(state, geometry, checkpoint, 0)?;
                Some(state.clone())
            }
            H3SceneSource::Reset => None,
        };
        let held = plan.video_holds.last().map_or(0, |span| span.target.end);
        let new_end = plan.end_video.as_ref().map_or(
            video_latents_for_span(geometry.frames, geometry.frames)?,
            |span| span.target.start,
        );
        plan.protection = Some(H3ProtectionPlan::new(
            req,
            protection,
            selected,
            geometry,
            video_latents_for_span(geometry.frames, geometry.frames)?,
            held..new_end,
            options.capture.is_some(),
        )?);
    }
    if let Some(capture) = &options.capture {
        plan.metadata(capture).value_counts()?;
        plan.capture_layout = Some(capture_layout(&plan, capture)?);
    }
    Ok(Some(plan))
}

fn validate_source(
    state: &H3CarryState,
    mut geometry: H3CarryGeometry,
    checkpoint: H3Checkpoint,
    audio_hold_frames: usize,
) -> Result<()> {
    let source = state.metadata();
    crate::h3_memory::validate_request_geometry(
        source.geometry.width,
        source.geometry.height,
        source.geometry.frames as u64,
        1,
    )?;
    geometry.frames = source.geometry.frames;
    if !source.geometry.has_audio() {
        if audio_hold_frames != 0 {
            return Err(invalid(
                "audio hold requires a soundtrack; the selected carry state is silent",
            ));
        }
        // A video-only state carries no audio rows. Its video layout and model provenance
        // are still validated against the current native render.
        geometry.audio_channels = 0;
        geometry.audio_features = 0;
    }
    if source.geometry != geometry {
        return Err(invalid(
            "state canvas or packed latent geometry is incompatible",
        ));
    }
    if source.checkpoint != checkpoint {
        return Err(invalid("state was made with a different H3 checkpoint"));
    }
    Ok(())
}

fn plan_overlaps(input: &H3CarryInput, plan: &mut H3CarryPlan) -> Result<()> {
    let source = input.state.metadata();
    let incoming = plan.geometry.frames;
    let overlap = input.overlap_frames;
    let regen = input.regenerate_frames;
    let audio_hold = input.audio_hold_frames;
    if !h3_clip_grid(overlap)
        || overlap > source.tail_frames
        || overlap >= source.geometry.frames
        || overlap >= incoming
        || !regen.is_multiple_of(17)
        || regen >= overlap
        || audio_hold > overlap
    {
        return Err(invalid("overlap must be 17n + 5, fit the saved tail and leave new frames; regeneration advances by 17 frames"));
    }
    let retained = overlap - regen;
    let previous_offset = source.geometry.frames - overlap;
    let start = checked_frame(source.start_frame, previous_offset)?;
    let total = input.state.video_tail_latents();
    let tail_offset = total - video_latents_for_span(overlap, source.geometry.frames)?;
    let hold = video_latents_for_span(retained, incoming)?;
    plan.video_holds.push(H3CarrySpan {
        source: tail_offset..tail_offset + hold,
        target: 0..hold,
    });
    plan.start_frame = start;
    plan.join = Some(H3CarryJoin {
        previous_start_frame: source.start_frame,
        previous_has_audio: source.geometry.has_audio(),
        incoming_end_frame: checked_frame(start, incoming)?,
        start_frame: start,
        drop_previous_frames: regen,
        drop_incoming_frames: retained,
        video_join_frame: checked_frame(start, retained)?,
        audio_join_frame: checked_frame(start, audio_hold)?,
    });
    if audio_hold != 0 {
        if !plan.geometry.has_audio() {
            return Err(invalid("audio hold requested for a silent render"));
        }
        let captured = audio_tail_range(
            source.start_frame,
            source.geometry.frames,
            source.tail_frames,
        )?;
        let source_end = previous_offset + audio_hold;
        let mut source_rows = window_audio_span(
            source.start_frame,
            source.geometry.frames,
            previous_offset..source_end,
        )?;
        let target = window_audio_span(start, incoming, 0..audio_hold)?;
        if source_rows.len() != target.len() {
            // Both spans share absolute bounds. Only the fixed native end of the previous
            // window can disagree by a tick. Use the saved edge row to match the target
            // exactly while keeping the previous render's audio anchored at its end.
            if source_end != source.geometry.frames || source_rows.len().abs_diff(target.len()) != 1
            {
                return Err(invalid(
                    "audio overlap does not share native clock boundaries",
                ));
            }
            source_rows.start = source_rows
                .end
                .checked_sub(target.len())
                .ok_or_else(|| invalid("audio overlap exceeds prior native window"))?;
        }
        if source_rows.start < captured.start || source_rows.end > captured.end {
            return Err(invalid(
                "audio hold exceeds the captured tail on the shared clock",
            ));
        }
        plan.audio_hold = Some(H3CarrySpan {
            source: source_rows.start - captured.start..source_rows.end - captured.start,
            target,
        });
    }
    Ok(())
}

fn plan_end(end: &H3EndAnchor, plan: &mut H3CarryPlan) -> Result<()> {
    let source = end.state.metadata();
    let incoming = plan.geometry.frames;
    if !h3_clip_grid(end.frames)
        || end.frames > source.head_frames.unwrap_or(0)
        || end.frames >= incoming
        || end.audio_hold_frames > end.frames
    {
        return Err(invalid(
            "end anchor must be a 17n + 5 span that fits the captured head and target",
        ));
    }
    let window_latents = video_latents_for_span(incoming, incoming)?;
    let count = video_latents_for_span(end.frames, incoming)?;
    let target_start = window_latents - count;
    if plan
        .video_holds
        .last()
        .is_some_and(|hold| hold.target.end > target_start)
    {
        return Err(invalid("motion carry and end anchor overlap"));
    }
    plan.end_video = Some(H3CarrySpan {
        source: 0..count,
        target: target_start..window_latents,
    });
    if end.audio_hold_frames != 0 {
        if !plan.geometry.has_audio() {
            return Err(invalid("end audio hold requested for a silent render"));
        }
        let start = incoming - end.frames;
        let target = window_audio_span(
            plan.start_frame,
            incoming,
            start..start + end.audio_hold_frames,
        )?;
        if target.len() > end.state.audio_head_latents() {
            return Err(invalid(
                "end audio hold exceeds the captured head on the shared clock",
            ));
        }
        if plan
            .audio_hold
            .as_ref()
            .is_some_and(|hold| hold.target.end > target.start)
        {
            return Err(invalid("incoming and end audio holds overlap"));
        }
        plan.end_audio = Some(H3CarrySpan {
            source: 0..target.len(),
            target,
        });
    }
    Ok(())
}

fn capture_layout(plan: &H3CarryPlan, capture: &H3CarryCapture) -> Result<H3CaptureLayout> {
    let frames = plan.geometry.frames;
    let video_total = video_latents_for_span(frames, frames)?;
    let video_tail = video_latents_for_span(capture.tail_frames, frames)?;
    let video_head = capture
        .head_frames
        .map_or(Ok(0), |n| video_latents_for_span(n, frames))?;
    let (audio_tail, audio_head) = if plan.geometry.has_audio() {
        (
            audio_tail_range(plan.start_frame, frames, capture.tail_frames)?,
            audio_head_range(frames, capture.head_frames.unwrap_or(0))?,
        )
    } else {
        (0..0, 0..0)
    };
    let video_tail = video_total - video_tail..video_total;
    let scene_tail_frame = if plan.scene_source().is_none() && plan.scene_lineage().is_some() {
        let frame = plan.fresh_scene_tail_frame()?;
        (!video_tail.contains(&frame)).then_some(frame)
    } else {
        None
    };
    Ok(H3CaptureLayout {
        video_tail,
        scene_tail_frame,
        audio_tail,
        video_head: 0..video_head,
        audio_head,
        capture_origin: plan.scene_source().is_none(),
        origin_frame: plan.scene_source().is_none().then(|| {
            if plan
                .protection()
                .is_some_and(H3ProtectionPlan::resets_scene)
            {
                plan.video_holds.last().map_or(0, |span| span.target.end)
            } else {
                0
            }
        }),
    })
}

fn checked_frame(start: u64, count: usize) -> Result<u64> {
    start
        .checked_add(count as u64)
        .ok_or_else(|| invalid("window exceeds the frame timeline"))
}

fn invalid(reason: &str) -> Error {
    Error::Msg(format!("minimax-h3 continuity: {reason}"))
}

/// Bind a carry to the actual loaded sources and ordered adapter composition. Existing
/// inventory seals are reused when supplied. Otherwise acquire through the ordinary proven-digest
/// cache, which never rehashes unchanged files. Placement and offload policy do not change this
/// identity.
pub fn weights_identity(spec: &LoadSpec) -> Result<[u8; 32]> {
    weights_identity_with_sources(spec, &[])
}

/// Include provider-resolved effective paths, such as a sibling reference DiT in a split pack.
/// An already covered path derives from the same seals. An uncovered source gets its own
/// inventory and retains the ordinary proven-digest cache behavior.
pub fn weights_identity_with_sources(
    spec: &LoadSpec,
    effective: &[(&str, &Path)],
) -> Result<[u8; 32]> {
    Ok(seal_weights_with_sources(spec, effective)?.digest())
}

/// Weight identity paired with the directory and file seals that established it. Verification
/// trusts only unchanged inventory tokens and never rereads checkpoint contents.
#[derive(Debug)]
pub struct H3CarryWeightSeal {
    digest: [u8; 32],
    inventory: Arc<SourceInventory>,
    resolved: Vec<SourceInventory>,
}

impl H3CarryWeightSeal {
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    pub fn verify_unchanged(&self) -> Result<()> {
        self.inventory.verify_unchanged()?;
        for inventory in &self.resolved {
            inventory.verify_unchanged()?;
        }
        Ok(())
    }
}

pub fn seal_weights_with_sources(
    spec: &LoadSpec,
    effective: &[(&str, &Path)],
) -> Result<H3CarryWeightSeal> {
    let inventory = match spec.retained_source_inventory() {
        Some(inventory) => {
            inventory.verify_for(spec)?;
            inventory
        }
        None => Arc::new(SourceInventory::capture(spec)?),
    };
    let mut resolved = Vec::new();
    let required = |inventory: &SourceInventory, path: &Path| {
        inventory
            .source_digest(path)?
            .ok_or_else(|| invalid("missing weight provenance"))
    };
    let mut hash = Sha256::new();
    hash.update(b"sceneworks-h3-continuity-weights-v1");
    hash_config(
        &mut hash,
        format_args!("{:?}:{:?}", spec.precision, spec.quantize),
    );
    let mut source = |role: &str, source: &WeightsSource| -> Result<()> {
        let path = match source {
            WeightsSource::Dir(path) | WeightsSource::File(path) => path,
        };
        hash_bytes(&mut hash, role.as_bytes());
        hash.update(required(&inventory, path)?);
        Ok(())
    };
    source("primary", &spec.weights)?;
    if let Some(text) = &spec.text_encoder {
        source("text_encoder", text)?;
    }
    for (name, component) in &spec.components {
        source(&format!("component:{name}"), component)?;
    }
    for adapter in &spec.adapters {
        hash.update(required(&inventory, &adapter.path)?);
        hash_config(
            &mut hash,
            format_args!(
                "{:?}:{:?}:{:?}:{:?}",
                adapter.kind, adapter.scale, adapter.pass_scales, adapter.moe_expert
            ),
        );
    }
    for (role, path) in effective {
        hash_bytes(&mut hash, format!("resolved:{role}").as_bytes());
        let digest = match inventory.source_digest(path)? {
            Some(existing) => existing,
            None => {
                let selected = LoadSpec::new(WeightsSource::from_path(path));
                let acquired = SourceInventory::capture(&selected)?;
                let digest = required(&acquired, path)?;
                resolved.push(acquired);
                digest
            }
        };
        hash.update(digest);
    }
    Ok(H3CarryWeightSeal {
        digest: hash.finalize().into(),
        inventory,
        resolved,
    })
}

fn request_digest(
    req: &GenerationRequest,
    options: &H3Continuity,
    protection: Option<&H3ProtectionPlan>,
) -> Result<[u8; 32]> {
    request_digest_with_prompt(req, &req.prompt, options, protection, false)
}

pub(crate) fn window_inputs_digest(req: &GenerationRequest) -> Result<[u8; 32]> {
    let inputs = request_digest_with_prompt(req, "", &H3Continuity::default(), None, true)?;
    let mut hash = Sha256::new();
    hash.update(b"sceneworks-h3-window-inputs-v1");
    hash.update(inputs);
    let h3 = req.extensions.h3.as_ref();
    hash_config(
        &mut hash,
        format_args!(
            "{:?}:{:?}:{:?}:{:?}:{:?}:{}:{}",
            h3.and_then(|h3| h3.checkpoint),
            req.features.nag,
            req.memory,
            req.approximation,
            req.step_cache,
            req.width,
            req.height,
        ),
    );
    hash_config(
        &mut hash,
        format_args!(
            "{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}",
            req.true_cfg,
            req.guidance,
            req.guidance_method,
            req.guidance_eta,
            req.guidance_momentum,
            req.guidance_norm_threshold,
            req.cfg_interval,
            req.features.pag,
            req.caption_overflow,
        ),
    );
    if let Some(protection) = h3
        .and_then(|h3| h3.protection.as_deref())
        .filter(|p| !p.is_identity())
    {
        use crate::h3_protection::H3SceneFrame;

        match &protection.scene {
            H3SceneSource::Inherit => hash.update([1, 0]),
            H3SceneSource::Reset => hash.update([1, 1]),
            H3SceneSource::Replace(state) => {
                hash.update([1, 2]);
                hash.update(state.digest());
            }
        }
        for anchor in [protection.front, protection.trailing] {
            if let Some(anchor) = anchor {
                hash.update([1, u8::from(anchor.frame == H3SceneFrame::Tail)]);
                hash.update((anchor.start_step as u64).to_le_bytes());
            } else {
                hash.update([0]);
            }
        }
        hash.update(protection.context_noise.to_le_bytes());
        if let Some(attention) = protection.attention.as_ref().filter(|a| a.balance != 1.0) {
            hash.update([1]);
            hash.update(attention.balance.to_le_bytes());
            hash.update((attention.blocks.len() as u64).to_le_bytes());
            for &block in &attention.blocks {
                hash.update((block as u64).to_le_bytes());
            }
        } else {
            hash.update([0]);
        }
    } else {
        hash.update([0]);
    }
    Ok(hash.finalize().into())
}

fn request_digest_with_prompt(
    req: &GenerationRequest,
    prompt: &str,
    options: &H3Continuity,
    protection: Option<&H3ProtectionPlan>,
    skip_window_attachments: bool,
) -> Result<[u8; 32]> {
    let mut hash = Sha256::new();
    hash.update(b"sceneworks-h3-continuity-invocation-v1");
    hash_bytes(&mut hash, prompt.as_bytes());
    hash_config(
        &mut hash,
        format_args!(
            "{:?}:{:?}:{:?}:{:?}:{:?}:{:?}:{:?}",
            req.negative_prompt,
            req.video_mode,
            req.sampler,
            req.scheduler,
            req.enhance_prompt,
            req.enhance_max_tokens,
            req.enhance_temperature
        ),
    );
    if let Some(nag) = req.active_nag() {
        hash_bytes(&mut hash, b"active_nag");
        hash_bytes(&mut hash, nag.negative_prompt.as_bytes());
        for value in [nag.phi, nag.tau, nag.alpha] {
            hash.update(value.to_le_bytes());
        }
    }
    if let Some(h3) = &req.extensions.h3 {
        hash_config(
            &mut hash,
            format_args!(
                "{:?}:{:?}:{:?}:{:?}",
                h3.veda, h3.reference_image_short_edge, h3.reference_image_resize_mode, h3.refmods
            ),
        );
    }
    if let Some(input) = &options.input {
        hash_config(
            &mut hash,
            format_args!(
                "carry:{}:{}:{}",
                input.overlap_frames, input.regenerate_frames, input.audio_hold_frames
            ),
        );
    }
    if let Some(end) = &options.end {
        hash_config(
            &mut hash,
            format_args!("end:{}:{}", end.frames, end.audio_hold_frames),
        );
    }
    if let Some(protection) = protection {
        let settings = req
            .extensions
            .h3
            .as_ref()
            .and_then(|h3| h3.protection.as_ref())
            .ok_or_else(|| invalid("missing resolved protection settings"))?;
        hash_config(
            &mut hash,
            format_args!(
                "protection:{:?}:{:?}:{:?}:{}:{:?}",
                settings.scene,
                settings.front,
                settings.trailing,
                settings.context_noise,
                settings.attention,
            ),
        );
        if let Some(scene) = protection.scene() {
            hash.update(scene.digest());
        }
    }
    for condition in &req.conditioning {
        if skip_window_attachments
            && matches!(
                condition,
                Conditioning::GuideClip { .. } | Conditioning::Keyframe { .. }
            )
        {
            continue;
        }
        hash_conditioning(&mut hash, condition)?;
    }
    Ok(hash.finalize().into())
}

pub(crate) fn window_attachment_digest(condition: &Conditioning) -> Result<[u8; 32]> {
    let mut hash = Sha256::new();
    hash.update(b"h3-window-frame-attachment-v1");
    hash_conditioning(&mut hash, condition)?;
    Ok(hash.finalize().into())
}

fn hash_conditioning(hash: &mut Sha256, condition: &Conditioning) -> Result<()> {
    hash_config(hash, format_args!("{:?}", condition.kind()));
    match condition {
        Conditioning::Reference { image, strength } => {
            hash_config(hash, format_args!("{strength:?}"));
            hash_images(hash, std::slice::from_ref(image));
        }
        Conditioning::ReferenceAudio { audio, strength } => {
            hash_config(hash, format_args!("{strength:?}"));
            hash_audio(hash, Some(audio));
        }
        Conditioning::ReferenceVideo { frames, fps, audio } => {
            hash.update(fps.to_le_bytes());
            hash_images(hash, frames);
            hash_audio(hash, audio.as_ref());
        }
        Conditioning::Keyframe {
            image,
            frame_idx,
            strength,
        } => {
            hash.update(frame_idx.to_le_bytes());
            hash.update(strength.to_le_bytes());
            hash_images(hash, std::slice::from_ref(image));
        }
        Conditioning::GuideClip {
            frames,
            audio,
            frame_idx,
            trim_overlap,
        } => {
            hash.update(frame_idx.to_le_bytes());
            hash.update([u8::from(*trim_overlap)]);
            hash_images(hash, frames);
            hash_audio(hash, audio.as_ref());
        }
        Conditioning::RefModLatent {
            latent,
            strength,
            options,
        } => {
            hash_config(
                hash,
                format_args!("{:?}:{strength}:{options:?}", latent.shape()),
            );
            hash_floats(hash, latent.data());
        }
        _ => return Err(invalid("unsupported conditioning for native H3 continuity")),
    }
    Ok(())
}

fn hash_config(hash: &mut Sha256, args: std::fmt::Arguments<'_>) {
    hash_bytes(hash, args.to_string().as_bytes());
}

fn hash_bytes(hash: &mut Sha256, bytes: &[u8]) {
    hash.update((bytes.len() as u64).to_le_bytes());
    hash.update(bytes);
}

fn hash_images(hash: &mut Sha256, images: &[gen_core::Image]) {
    hash.update((images.len() as u64).to_le_bytes());
    for image in images {
        hash.update(image.width.to_le_bytes());
        hash.update(image.height.to_le_bytes());
        hash_bytes(hash, &image.pixels);
    }
}

fn hash_audio(hash: &mut Sha256, audio: Option<&gen_core::AudioTrack>) {
    hash.update([u8::from(audio.is_some())]);
    if let Some(audio) = audio {
        hash.update(audio.channels.to_le_bytes());
        hash.update(audio.sample_rate.to_le_bytes());
        hash_floats(hash, &audio.samples);
    }
}

fn hash_floats(hash: &mut Sha256, values: &[f32]) {
    hash.update((values.len() as u64).to_le_bytes());
    let mut bytes = [0; 8192];
    for chunk in values.chunks(bytes.len() / 4) {
        for (value, dst) in chunk.iter().zip(bytes.chunks_exact_mut(4)) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
        hash.update(&bytes[..chunk.len() * 4]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    const WEIGHTS: [u8; 32] = [7; 32];

    fn geometry(frames: usize, audio: bool) -> H3CarryGeometry {
        let (audio_channels, audio_features) = if audio { (2, 3) } else { (0, 0) };
        H3CarryGeometry {
            width: 64,
            height: 64,
            frames,
            video_rows_per_latent: 2,
            video_features: 3,
            audio_channels,
            audio_features,
        }
    }

    fn request(continuity: H3Continuity) -> GenerationRequest {
        let mut req = GenerationRequest::default();
        req.extensions.h3_mut().continuity = Some(continuity);
        req
    }

    fn capture(req: &mut GenerationRequest, geometry: H3CarryGeometry) -> H3CarryState {
        capture_with_spans(req, geometry, 39, 5)
    }

    fn capture_with_spans(
        req: &mut GenerationRequest,
        geometry: H3CarryGeometry,
        tail_frames: usize,
        head_frames: usize,
    ) -> H3CarryState {
        let stored = Arc::new(Mutex::new(None));
        let observed = stored.clone();
        req.extensions.h3_mut().continuity.as_mut().unwrap().capture = Some(H3CarryCapture {
            tail_frames,
            head_frames: Some(head_frames),
            sink: H3CarrySink::new(move |state| *observed.lock().unwrap() = Some(state)),
        });
        let mut plan = prepare(req, &geometry, H3Checkpoint::Base, WEIGHTS)
            .unwrap()
            .unwrap();
        plan.record_sampling(123, 8, 1.0, 12.0);
        let layout = plan.capture_layout().unwrap();
        let video = |n| vec![1.0; n * geometry.video_rows_per_latent * geometry.video_features];
        let audio = |n| {
            geometry
                .has_audio()
                .then(|| vec![0.25; n * geometry.audio_channels * geometry.audio_features])
        };
        plan.build_publication_with_scene_tail(
            layout.capture_origin.then(|| video(1)),
            video(layout.video_tail.len()),
            audio(layout.audio_tail.len()),
            Some(video(layout.video_head.len())),
            audio(layout.audio_head.len()),
            layout.scene_tail_frame.map(|_| video(1)),
        )
        .unwrap()
        .commit();
        let state = stored.lock().unwrap().take().unwrap();
        state
    }

    fn continue_from(state: H3CarryState, audio: usize) -> H3Continuity {
        H3Continuity {
            input: Some(H3CarryInput {
                state,
                overlap_frames: 39,
                regenerate_frames: 17,
                audio_hold_frames: audio,
            }),
            ..Default::default()
        }
    }

    #[test]
    fn prepared_h3_admission_rejects_changes_to_carry_capture_and_protection() {
        use gen_core::h3_protection::{H3SceneAnchor, H3SceneFrame};

        let state = capture(&mut request(H3Continuity::default()), geometry(192, true));
        let mut req = request(continue_from(state.clone(), 13));
        let extension = req.extensions.h3_mut();
        let carry = extension.continuity.as_mut().unwrap();
        carry.end = Some(H3EndAnchor {
            state: state.clone(),
            frames: 5,
            audio_hold_frames: 0,
        });
        carry.capture = Some(H3CarryCapture {
            tail_frames: 39,
            head_frames: Some(5),
            sink: H3CarrySink::new(|_| {}),
        });
        extension.protection = Some(Box::new(H3Protection {
            scene: H3SceneSource::Replace(state.clone()),
            front: Some(H3SceneAnchor {
                frame: H3SceneFrame::Origin,
                start_step: 2,
            }),
            ..Default::default()
        }));
        req.frames = Some(192);
        let validate = admitted_request_validator("minimax_h3", Some(&req));
        let mut explicit_default = req.clone();
        explicit_default.fps = Some(24);
        validate(&explicit_default).unwrap();
        let changes: [fn(&mut GenerationRequest); 7] = [
            |req| req.fps = Some(30),
            |req| req.frames = Some(209),
            |req| req.video_mode = Some("no_audio".into()),
            |req| {
                req.extensions
                    .h3_mut()
                    .continuity
                    .as_mut()
                    .unwrap()
                    .input
                    .as_mut()
                    .unwrap()
                    .audio_hold_frames = 0
            },
            |req| {
                req.extensions
                    .h3_mut()
                    .continuity
                    .as_mut()
                    .unwrap()
                    .capture
                    .as_mut()
                    .unwrap()
                    .head_frames = None
            },
            |req| {
                req.extensions
                    .h3_mut()
                    .continuity
                    .as_mut()
                    .unwrap()
                    .capture
                    .as_mut()
                    .unwrap()
                    .sink = H3CarrySink::new(|_| {})
            },
            |req| {
                req.extensions
                    .h3_mut()
                    .protection
                    .as_mut()
                    .unwrap()
                    .trailing = Some(H3SceneAnchor {
                    frame: H3SceneFrame::Tail,
                    start_step: 1,
                })
            },
        ];
        for change in changes {
            let mut edited = req.clone();
            change(&mut edited);
            assert!(matches!(validate(&edited), Err(Error::Unsupported(_))));
        }
        let mut saved = Vec::new();
        state.write_to(&mut saved).unwrap();
        let equal = H3CarryState::read_from(saved.as_slice()).unwrap();
        assert_eq!(equal, state);
        assert!(!equal.shares_storage(&state));
        for slot in 0..3 {
            let mut edited = req.clone();
            let h3 = edited.extensions.h3_mut();
            match slot {
                0 => {
                    h3.continuity
                        .as_mut()
                        .unwrap()
                        .input
                        .as_mut()
                        .unwrap()
                        .state = equal.clone()
                }
                1 => h3.continuity.as_mut().unwrap().end.as_mut().unwrap().state = equal.clone(),
                _ => h3.protection.as_mut().unwrap().scene = H3SceneSource::Replace(equal.clone()),
            }
            assert!(matches!(validate(&edited), Err(Error::Unsupported(_))));
        }
        assert!(matches!(
            admitted_request_validator("minimax_h3", None)(&req),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn prepared_h3_admission_binds_active_nag_but_allows_neutral_settings() {
        let mut request = GenerationRequest {
            prompt: "a moving dog".into(),
            ..Default::default()
        };
        request.extensions.h3_mut().protection = Some(Box::new(H3Protection::default()));
        request.features.nag = Some(gen_core::NagConfig {
            negative_prompt: "bokeh".into(),
            phi: 0.0,
            ..Default::default()
        });
        let mut plain = request.clone();
        plain.features.nag = None;
        let options = H3Continuity::default();
        let digest = |req: &GenerationRequest| request_digest(req, &options, None).unwrap();
        assert_eq!(digest(&plain), digest(&request));
        let ordinary = admitted_request_validator("minimax_h3", Some(&request));
        ordinary(&GenerationRequest::default()).unwrap();
        request.features.nag.as_mut().unwrap().phi = 4.0;
        assert!(matches!(ordinary(&request), Err(Error::Unsupported(_))));
        assert_ne!(digest(&plain), digest(&request));
        let nag = admitted_request_validator("minimax_h3", Some(&request));
        nag(&request).unwrap();
        let mut edited = request.clone();
        edited.prompt.push_str(" and a moving cat");
        assert!(matches!(nag(&edited), Err(Error::Unsupported(_))));
        edited = request;
        edited
            .features
            .nag
            .as_mut()
            .unwrap()
            .negative_prompt
            .push_str(" and blur");
        assert!(matches!(nag(&edited), Err(Error::Unsupported(_))));
    }

    #[test]
    fn planned_motion_regeneration_and_independent_end_targets_use_matched_rows() {
        let shape = geometry(192, true);
        let state = capture(&mut request(H3Continuity::default()), shape);
        let mut options = continue_from(state.clone(), 13);
        options.end = Some(H3EndAnchor {
            state: state.clone(),
            frames: 5,
            audio_hold_frames: 5,
        });
        let req = request(options);
        let plan = prepare(&req, &shape, H3Checkpoint::Base, WEIGHTS)
            .unwrap()
            .unwrap();
        assert_eq!(
            plan.video_holds(),
            &[H3CarrySpan {
                source: 0..7,
                target: 0..7
            }]
        );
        assert_eq!(
            plan.audio_hold(),
            Some(&H3CarrySpan {
                source: 0..22,
                target: 0..22
            })
        );
        assert_eq!(
            plan.end_video_hold(),
            Some(&H3CarrySpan {
                source: 0..2,
                target: 55..57
            })
        );
        let end_audio = plan.end_audio_hold().unwrap();
        assert_eq!(end_audio.target.end, 320);
        assert_eq!(end_audio.source.len(), end_audio.target.len());
        assert!(state.audio_head_latents() >= end_audio.source.len());
        let join = plan.join().unwrap();
        assert_eq!(join.start_frame, 153);
        assert_eq!(
            (join.drop_previous_frames, join.drop_incoming_frames),
            (17, 22)
        );
        assert_eq!((join.video_join_frame, join.audio_join_frame), (175, 166));
    }

    #[test]
    fn absolute_sample_ranges_telescope_through_multiple_nonintegral_windows() {
        let shape = geometry(124, true);
        let original = capture(&mut request(H3Continuity::default()), shape);
        let mut state = original.clone();
        let mut total = clock_boundary(124, 32_000).unwrap();
        let mut naive = total;
        for i in 1..=4 {
            let mut options = continue_from(state.clone(), 13);
            options.end = Some(H3EndAnchor {
                state: original.clone(),
                frames: 5,
                audio_hold_frames: 5,
            });
            let mut req = request(options);
            let plan = prepare(&req, &shape, H3Checkpoint::Base, WEIGHTS)
                .unwrap()
                .unwrap();
            let join = plan.join().unwrap();
            let previous = join.previous_audio_samples(32_000).unwrap();
            let incoming = join.incoming_audio_samples(32_000).unwrap();
            assert_eq!(
                plan.output_audio_samples(32_000).unwrap() as u64,
                incoming.end
            );
            let end_audio = plan.end_audio_hold().unwrap();
            assert_eq!(end_audio.target.end, 207);
            assert_eq!(end_audio.source.len(), end_audio.target.len());
            let previous_start = state.metadata().start_frame;
            let previous_total = sample_span(previous_start, previous_start + 124, 32_000).unwrap();
            total = total - (previous_total - previous.end) + (incoming.end - incoming.start);
            naive += clock_boundary(85, 32_000).unwrap();
            let absolute_end = 124 + i * 85;
            assert_eq!(total, clock_boundary(absolute_end, 32_000).unwrap());
            if i == 1 {
                assert_eq!((total, naive), (278_667, 278_666));
                assert_eq!(plan.output_audio_samples(32_000).unwrap(), 165_334);
            }
            let next = capture(&mut req, shape);
            assert_eq!(next.metadata().parent, Some(state.digest()));
            assert_eq!(next.metadata().end_anchor, Some(original.digest()));
            assert_eq!(next.metadata().start_frame, i * 85);
            assert!(Arc::ptr_eq(
                &next.shared_scene_origin(),
                &original.shared_scene_origin()
            ));
            state = next;
        }
        assert_ne!(total, naive);
    }

    #[test]
    fn linked_pcm_is_aligned_to_absolute_frame_boundaries_before_export() {
        use gen_core::AudioStem;

        let shape = geometry(124, true);
        let mut req = request(H3Continuity::default());
        let original = capture(&mut req, shape);
        // Each decoded channel carries its absolute sample index. A tail-only length
        // correction cannot make the samples at the retained join match across clock phases.
        let tagged = |absolute: u64| [absolute as f32 + 1.0, -(absolute as f32 + 1.0)];
        let make_pcm = |origin| {
            let samples = (origin..origin + 165_600)
                .flat_map(tagged)
                .collect::<Vec<_>>();
            AudioTrack {
                stems: vec![AudioStem {
                    name: "probe".into(),
                    samples: samples.iter().map(|value| value * 2.0).collect(),
                }],
                samples,
                sample_rate: 32_000,
                channels: 2,
            }
        };
        for fade in [0.0, 0.001] {
            let root = prepare(&req, &shape, H3Checkpoint::Base, WEIGHTS)
                .unwrap()
                .unwrap();
            let mut previous = root.fit_audio_to_output(make_pcm(0), fade).unwrap();
            let mut rendered = previous.samples.clone();
            let mut previous_start = 0;
            let mut last_state = original.clone();
            for (start, origin, nominal, length) in [
                (85, 113_600, 113_333, 165_334),
                (170, 226_400, 226_667, 165_333),
                (255, 340_000, 340_000, 165_333),
            ] {
                let mut options = continue_from(last_state, 13);
                options.end = Some(H3EndAnchor {
                    state: original.clone(),
                    frames: 5,
                    audio_hold_frames: 5,
                });
                let mut request = request(options);
                let plan = prepare(&request, &shape, H3Checkpoint::Base, WEIGHTS)
                    .unwrap()
                    .unwrap();
                let join = plan.join().unwrap();
                assert_eq!(join.start_frame, start);
                assert_eq!(plan.output_audio_samples(32_000).unwrap(), length);
                let out = plan.fit_audio_to_output(make_pcm(origin), fade).unwrap();
                assert_eq!(out.channels, 2);
                assert_eq!(out.sample_rate, 32_000);
                assert_eq!(out.samples.len(), length * 2);
                assert_eq!(out.stems[0].name, "probe");
                assert_eq!(out.stems[0].samples.len(), out.samples.len());
                let head = origin.saturating_sub(nominal) as usize;
                assert!(out.samples[..head * 2].iter().all(|&value| value == 0.0));
                assert_eq!(
                    &out.samples[head * 2..head * 2 + 2],
                    &tagged(nominal + head as u64)
                );
                assert_eq!(
                    &out.samples[out.samples.len() - 2..],
                    &tagged(nominal + length as u64 - 1)
                );
                for (&mix, &stem) in out.samples.iter().zip(&out.stems[0].samples) {
                    assert_eq!(stem, mix * 2.0);
                }
                let old = join.previous_audio_samples(32_000).unwrap();
                let incoming = join.incoming_audio_samples(32_000).unwrap();
                let absolute_join = clock_boundary(join.audio_join_frame, 32_000).unwrap();
                assert_eq!(
                    &previous.samples[old.end as usize * 2 - 2..old.end as usize * 2],
                    &tagged(absolute_join - 1)
                );
                assert_eq!(
                    &out.samples[incoming.start as usize * 2..incoming.start as usize * 2 + 2],
                    &tagged(absolute_join)
                );
                // Export retains previous media, crops the incoming aligned PCM by the join's
                // local sample range, and concatenates. Prove every delivered channel-frame
                // has the corresponding absolute sample index, all the way through the tail.
                rendered.truncate((previous_start + old.end) as usize * 2);
                rendered.extend_from_slice(
                    &out.samples[incoming.start as usize * 2..incoming.end as usize * 2],
                );
                assert_eq!(rendered.len(), (nominal + length as u64) as usize * 2);
                assert!(rendered
                    .chunks_exact(2)
                    .enumerate()
                    .all(|(index, pair)| pair == tagged(index as u64)));
                previous = out;
                previous_start = nominal;
                last_state = capture(&mut request, shape);
            }
        }
    }

    #[test]
    fn linked_pcm_preserves_tail_padding_policy_and_raw_geometry_guard() {
        use gen_core::AudioStem;

        let shape = geometry(158, true);
        let mut state = capture(&mut request(H3Continuity::default()), shape);
        let track = |frames: usize| AudioTrack {
            samples: vec![1.0; frames * 2],
            sample_rate: 32_000,
            channels: 2,
            stems: vec![AudioStem {
                name: "probe".into(),
                samples: vec![-1.0; frames * 2],
            }],
        };
        for start in [119, 238, 357] {
            let mut req = request(continue_from(state, 13));
            let plan = prepare(&req, &shape, H3Checkpoint::Base, WEIGHTS)
                .unwrap()
                .unwrap();
            assert_eq!(plan.join().unwrap().start_frame, start);
            for fade in [0.0, 0.001] {
                let out = plan.fit_audio_to_output(track(210_400), fade).unwrap();
                let length = plan.output_audio_samples(32_000).unwrap();
                assert_eq!(out.samples.len(), length * 2);
                assert_eq!(out.stems[0].samples.len(), out.samples.len());
                assert!(out
                    .samples
                    .iter()
                    .zip(&out.stems[0].samples)
                    .all(|(&a, &b)| a == -b));
                let tail = match start {
                    119 => 533,
                    238 => 0,
                    _ => 267,
                };
                if tail != 0 {
                    let join = length - tail;
                    assert!(out.samples[join * 2..].iter().all(|&value| value == 0.0));
                    if fade > 0.0 {
                        assert_eq!(&out.samples[(join - 1) * 2..join * 2], &[0.0; 2]);
                        assert_eq!(out.samples[(join - 33) * 2], 1.0);
                    } else {
                        assert_eq!(&out.samples[(join - 1) * 2..join * 2], &[1.0; 2]);
                    }
                } else {
                    assert_eq!(&out.samples[out.samples.len() - 2..], &[1.0; 2]);
                }
                // A whole missing or extra codec row is still a geometry error in every phase.
                for bad in [209_600, 211_200] {
                    let error = plan
                        .fit_audio_to_output(track(bad), fade)
                        .unwrap_err()
                        .to_string();
                    assert!(error.contains("geometry error"), "{error}");
                }
                let mut malformed = track(210_400);
                malformed.samples.pop();
                assert!(plan.fit_audio_to_output(malformed, fade).is_err());
                let mut malformed = track(210_400);
                malformed.channels = 0;
                assert!(plan.fit_audio_to_output(malformed, fade).is_err());
                let mut malformed = track(210_400);
                malformed.sample_rate = 0;
                assert!(plan.fit_audio_to_output(malformed, fade).is_err());
            }
            state = capture(&mut req, shape);
        }
    }

    #[test]
    fn adjacent_motion_and_end_audio_share_one_native_boundary() {
        let source = capture_with_spans(
            &mut request(H3Continuity::default()),
            geometry(141, true),
            39,
            141,
        );
        let options = H3Continuity {
            input: Some(H3CarryInput {
                state: source.clone(),
                overlap_frames: 22,
                regenerate_frames: 17,
                audio_hold_frames: 17,
            }),
            end: Some(H3EndAnchor {
                state: source,
                frames: 141,
                audio_hold_frames: 141,
            }),
            capture: None,
        };
        let plan = prepare(
            &request(options),
            &geometry(158, true),
            H3Checkpoint::Base,
            WEIGHTS,
        )
        .unwrap()
        .unwrap();
        assert_eq!(plan.join().unwrap().start_frame, 119);
        assert_eq!(plan.audio_hold().unwrap().target, 0..29);
        assert_eq!(plan.end_audio_hold().unwrap().target, 29..263);
        assert_eq!(plan.end_audio_hold().unwrap().source, 0..234);
        assert_eq!(plan.video_holds()[0].target, 0..2);
        assert_eq!(plan.end_video_hold().unwrap().target, 5..47);
        let allowance = plan.memory_allowance(2, 3).unwrap();
        assert!(allowance.host_bytes > 0 && allowance.device_bytes > 0);
        assert_eq!(
            allowance.combined_bytes(),
            allowance.host_bytes + allowance.device_bytes
        );
    }

    #[test]
    fn full_audio_overlap_reuses_the_saved_end_across_all_clock_phases() {
        let shape = geometry(158, true);
        let mut state = capture(&mut request(H3Continuity::default()), shape);
        for phase in [0, 2, 1, 0] {
            assert_eq!(state.metadata().start_frame % 3, phase);
            let mut req = request(continue_from(state.clone(), 39));
            let plan = prepare(&req, &shape, H3Checkpoint::Base, WEIGHTS)
                .unwrap()
                .unwrap();
            let span = plan.audio_hold().unwrap();
            assert_eq!(span.target, 0..65);
            assert_eq!(span.source.len(), 65);
            assert_eq!(span.source.end, state.audio_tail_latents());
            state = capture(&mut req, shape);
        }
    }

    #[test]
    fn a_prepared_capture_only_publishes_when_committed() {
        let observed = Arc::new(Mutex::new(Vec::new()));
        let observed_in_sink = observed.clone();
        let req = request(H3Continuity {
            capture: Some(H3CarryCapture {
                tail_frames: 5,
                head_frames: None,
                sink: H3CarrySink::new(move |state| observed_in_sink.lock().unwrap().push(state)),
            }),
            ..Default::default()
        });
        let mut plan = prepare(&req, &geometry(124, false), H3Checkpoint::Base, WEIGHTS)
            .unwrap()
            .unwrap();
        plan.record_sampling(1, 8, 1.0, 12.0);
        let stage = || {
            plan.build_publication(Some(vec![0.; 6]), vec![1.; 12], None, None, None)
                .unwrap()
        };
        drop(stage());
        let pending = stage();
        assert!(observed.lock().unwrap().is_empty());
        pending.commit();
        assert_eq!(observed.lock().unwrap().len(), 1);
    }

    #[test]
    fn silent_carry_refuses_audio_and_incompatible_requests_precede_weight_reads() {
        let shape = geometry(124, false);
        let state = capture(&mut request(H3Continuity::default()), shape);
        assert!(state.audio_tail().is_none());
        let supported = request(continue_from(state.clone(), 0));
        assert!(prepare(&supported, &shape, H3Checkpoint::Base, WEIGHTS)
            .unwrap()
            .unwrap()
            .audio_hold()
            .is_none());
        let audio = request(continue_from(state.clone(), 1));
        let invalid_audio = prepare_with_weights(&audio, &shape, H3Checkpoint::Base, || {
            panic!("weight lookup")
        });
        assert!(invalid_audio.err().unwrap().to_string().contains("silent"));
        let wrong_canvas = H3CarryGeometry { width: 96, ..shape };
        let invalid_geometry =
            prepare_with_weights(&supported, &wrong_canvas, H3Checkpoint::Base, || {
                panic!("weight lookup")
            });
        assert!(invalid_geometry
            .err()
            .unwrap()
            .to_string()
            .contains("geometry"));
        let invalid_checkpoint =
            prepare_with_weights(&supported, &shape, H3Checkpoint::Reference, || {
                panic!("weight lookup")
            });
        assert!(invalid_checkpoint
            .err()
            .unwrap()
            .to_string()
            .contains("checkpoint"));
        let invalid_weights = prepare(&supported, &shape, H3Checkpoint::Base, [0; 32]);
        assert!(invalid_weights
            .err()
            .unwrap()
            .to_string()
            .contains("weights"));
        let mut overlap = continue_from(state, 0);
        overlap.input.as_mut().unwrap().regenerate_frames = 16;
        let invalid_overlap =
            prepare_with_weights(&request(overlap), &shape, H3Checkpoint::Base, || {
                panic!("weight lookup")
            });
        assert!(invalid_overlap
            .err()
            .unwrap()
            .to_string()
            .contains("17 frames"));
    }

    #[test]
    fn video_only_state_can_continue_to_stereo_without_losing_timeline_silence() {
        let state = capture(&mut request(H3Continuity::default()), geometry(124, false));
        let stereo = H3CarryGeometry {
            audio_features: usize::from(crate::h3_plan::H3_AUDIO_LATENT_CHANNELS),
            ..geometry(124, true)
        };
        let mut options = continue_from(state.clone(), 0);
        options.end = Some(H3EndAnchor {
            state: state.clone(),
            frames: 5,
            audio_hold_frames: 0,
        });
        let plan = prepare(
            &request(options.clone()),
            &stereo,
            H3Checkpoint::Base,
            WEIGHTS,
        )
        .unwrap()
        .unwrap();
        assert!(plan.audio_hold().is_none());
        assert!(plan.end_audio_hold().is_none());
        assert!(plan.end_video_hold().is_some());
        let join = plan.join().unwrap();
        assert_eq!(join.previous_audio_samples(32_000).unwrap(), 0..0);
        assert_eq!(join.previous_silence_samples(32_000).unwrap(), 113_333);
        assert_eq!(join.incoming_audio_samples(32_000).unwrap(), 0..165_334);
        assert_eq!(plan.output_audio_samples(32_000).unwrap(), 165_334);

        options.input.as_mut().unwrap().audio_hold_frames = 1;
        let prefix = prepare_with_weights(
            &request(options.clone()),
            &stereo,
            H3Checkpoint::Base,
            || panic!("weight lookup"),
        )
        .unwrap_err();
        assert!(prefix
            .to_string()
            .contains("selected carry state is silent"));
        options.input.as_mut().unwrap().audio_hold_frames = 0;
        options.end.as_mut().unwrap().audio_hold_frames = 1;
        let end = prepare_with_weights(&request(options), &stereo, H3Checkpoint::Base, || {
            panic!("weight lookup")
        })
        .unwrap_err();
        assert!(end.to_string().contains("selected carry state is silent"));
        let end_source = capture(&mut request(H3Continuity::default()), stereo);
        let mut mixed = continue_from(state, 0);
        mixed.end = Some(H3EndAnchor {
            state: end_source,
            frames: 5,
            audio_hold_frames: 3,
        });
        let mut mixed = request(mixed);
        mixed.prompt = "A held visual cut into new audio".into();
        mixed.width = stereo.width;
        mixed.height = stereo.height;
        mixed.frames = Some(stereo.frames as u32);
        assert!(prepare(&mixed, &stereo, H3Checkpoint::Base, WEIGHTS)
            .unwrap()
            .unwrap()
            .end_audio_hold()
            .is_some());
        assert!(
            crate::h3_plan::H3RenderPlan::from_video_generation_request(
                &mixed,
                crate::h3_plan::H3BudgetDomainKey::UnifiedMemory,
                crate::h3_plan::H3EnvelopeSpec::m5_24gib(),
            )
            .unwrap()
            .continuity_memory_allowance()
            .unwrap()
            .device_bytes
                > 0
        );
    }

    #[test]
    fn an_ordinary_guide_still_skips_the_native_carry_path() {
        let shape = geometry(124, true);
        let mut req = GenerationRequest::default();
        req.conditioning.push(Conditioning::GuideClip {
            frames: vec![gen_core::Image {
                width: 1,
                height: 1,
                pixels: vec![0, 0, 0],
            }],
            audio: None,
            frame_idx: 0,
            trim_overlap: true,
        });
        assert!(
            prepare_with_weights(&req, &shape, H3Checkpoint::Base, || panic!("weight lookup"))
                .unwrap()
                .is_none()
        );
        let state = capture(&mut request(H3Continuity::default()), shape);
        req.extensions.h3_mut().continuity = Some(continue_from(state, 0));
        let error =
            prepare_with_weights(&req, &shape, H3Checkpoint::Base, || panic!("weight lookup"))
                .unwrap_err();
        assert!(error.to_string().contains("guide trimming"));
    }

    #[test]
    fn capture_requires_untrimmed_media_for_head_and_tail_guides() {
        use crate::h3_task::{output_trim, plan_guides, request_guides};

        let shape = geometry(124, true);
        for (frame_idx, ordinary_trim) in [(0, (5, 0)), (-5, (0, 5))] {
            let guide = |trim_overlap| Conditioning::GuideClip {
                frames: vec![
                    gen_core::Image {
                        width: 1,
                        height: 1,
                        pixels: vec![0, 0, 0],
                    };
                    5
                ],
                audio: None,
                frame_idx,
                trim_overlap,
            };
            let mut req = GenerationRequest {
                conditioning: vec![guide(true)],
                ..Default::default()
            };
            let guides = plan_guides(&request_guides(&req.conditioning), shape.frames).unwrap();
            let trim = output_trim(&guides, shape.frames).unwrap();
            assert_eq!((trim.head, trim.tail), ordinary_trim);
            assert!(
                prepare_with_weights(&req, &shape, H3Checkpoint::Base, || panic!("weight lookup"))
                    .unwrap()
                    .is_none()
            );

            req.extensions.h3_mut().continuity = Some(H3Continuity {
                capture: Some(H3CarryCapture {
                    tail_frames: 39,
                    head_frames: Some(5),
                    sink: H3CarrySink::new(|_| panic!("trimmed capture published")),
                }),
                ..Default::default()
            });
            let error =
                prepare_with_weights(&req, &shape, H3Checkpoint::Base, || panic!("weight lookup"))
                    .unwrap_err();
            assert!(error.to_string().contains("guide trimming"));

            req.conditioning[0] = guide(false);
            let state = capture(&mut req, shape);
            assert_eq!(state.metadata().geometry.frames, shape.frames);
            let child = request(continue_from(state, 13));
            let next = prepare(&child, &shape, H3Checkpoint::Base, WEIGHTS)
                .unwrap()
                .unwrap();
            assert_eq!(next.join().unwrap().start_frame, 85);
        }
    }

    #[test]
    fn protected_scene_survives_different_motion_tails_and_unprotected_links() {
        use crate::h3_protection::{H3Protection, H3SceneAnchor, H3SceneFrame};

        let shape = geometry(124, false);
        let original = capture(&mut request(H3Continuity::default()), shape);
        let selected = H3CarryState::new(
            original.metadata().clone(),
            H3CarryBuffers {
                origin: Arc::new(vec![2.0; original.scene_origin().len()]),
                video_tail: vec![3.0; original.video_tail().len()],
                video_head: original.video_head().map(<[f32]>::to_vec),
                audio_tail: None,
                audio_head: None,
                scene_tail: None,
            },
        )
        .unwrap();
        let mut old_bytes = Vec::new();
        selected.write_to(&mut old_bytes).unwrap();
        assert_eq!(old_bytes[7], 1);
        let selected = H3CarryState::read_from(old_bytes.as_slice()).unwrap();
        let mut exact_round_trip = Vec::new();
        selected.write_to(&mut exact_round_trip).unwrap();
        assert_eq!(exact_round_trip, old_bytes);

        let tail = H3SceneAnchor {
            frame: H3SceneFrame::Tail,
            start_step: 2,
        };
        let legacy_child = capture(&mut request(continue_from(original, 0)), shape);
        let mut req = request(continue_from(legacy_child.clone(), 0));
        req.extensions.h3_mut().protection = Some(Box::new(H3Protection {
            trailing: Some(tail),
            ..Default::default()
        }));
        let error =
            prepare_with_weights(&req, &shape, H3Checkpoint::Base, || panic!("weight lookup"))
                .unwrap_err();
        assert!(error.to_string().contains("select the first capture"));

        req.extensions.h3_mut().protection.as_mut().unwrap().scene =
            H3SceneSource::Replace(selected.clone());
        let child = capture(&mut req, shape);
        assert_eq!(child.metadata().parent, Some(legacy_child.digest()));
        assert_eq!(
            child.metadata().scene.as_ref().unwrap().source,
            Some(selected.digest())
        );
        assert_eq!(child.scene_origin(), selected.scene_origin());
        assert_eq!(child.scene_tail().unwrap(), selected.last_video_plane());
        assert_ne!(child.scene_tail().unwrap(), child.last_video_plane());
        let mut v2 = Vec::new();
        child.write_to(&mut v2).unwrap();
        assert_eq!(v2[7], 2);
        assert!(v2.len() as u64 <= shape.max_capture_state_bytes(39, Some(5), true).unwrap());

        let child = H3CarryState::read_from(v2.as_slice()).unwrap();
        let skipped = capture(&mut request(continue_from(child, 0)), shape);
        let mut resumed = request(continue_from(skipped, 0));
        resumed.extensions.h3_mut().protection = Some(Box::new(H3Protection {
            trailing: Some(tail),
            ..Default::default()
        }));
        let resumed = prepare(&resumed, &shape, H3Checkpoint::Base, WEIGHTS)
            .unwrap()
            .unwrap();
        let protected = resumed.protection().unwrap();
        assert!(protected.trailing(1).is_none());
        assert_eq!(protected.trailing(2).unwrap(), selected.last_video_plane());
    }

    #[test]
    fn reset_captures_first_unheld_plane_and_starts_fresh_scene_lineage() {
        use crate::h3_protection::H3Protection;

        let shape = geometry(124, false);
        let source = capture(&mut request(H3Continuity::default()), shape);
        let mut req = request(continue_from(source.clone(), 0));
        req.extensions.h3_mut().protection = Some(Box::new(H3Protection {
            scene: H3SceneSource::Reset,
            ..Default::default()
        }));
        let error =
            prepare_with_weights(&req, &shape, H3Checkpoint::Base, || panic!("weight lookup"))
                .unwrap_err();
        assert!(error.to_string().contains("reset requires a capture"));
        let reset = capture(&mut req, shape);
        assert_eq!(reset.metadata().parent, Some(source.digest()));
        assert_eq!(reset.metadata().scene.as_ref().unwrap().source, None);
        assert!(reset.scene_tail().is_some());
        let planned = prepare(&req, &shape, H3Checkpoint::Base, WEIGHTS)
            .unwrap()
            .unwrap();
        assert_eq!(planned.capture_layout().unwrap().origin_frame, Some(7));
    }

    #[test]
    fn protected_queries_and_motion_donors_follow_active_slots_only() {
        use crate::h3_protection::{
            H3Protection, H3ProtectionAttention, H3SceneAnchor, H3SceneFrame,
        };

        let shape = geometry(124, true);
        let source = capture(&mut request(H3Continuity::default()), shape);
        let mut options = continue_from(source.clone(), 13);
        options.end = Some(H3EndAnchor {
            state: source,
            frames: 5,
            audio_hold_frames: 0,
        });
        let original_req = request(options);
        let mut req = original_req.clone();
        req.steps = Some(4);
        req.extensions.h3_mut().protection = Some(Box::new(H3Protection {
            front: Some(H3SceneAnchor {
                frame: H3SceneFrame::Origin,
                start_step: 1,
            }),
            trailing: Some(H3SceneAnchor {
                frame: H3SceneFrame::Tail,
                start_step: 2,
            }),
            context_noise: 0.8,
            attention: Some(H3ProtectionAttention::lighting(10.0)),
            ..Default::default()
        }));
        let plan = prepare(&req, &shape, H3Checkpoint::Base, WEIGHTS)
            .unwrap()
            .unwrap();
        let protected = plan.protection().unwrap();
        assert!(protected.front(0).is_none());
        assert!(protected.front(1).is_some());
        assert!(protected.trailing(1).is_none());
        assert!(protected.trailing(2).is_some());
        assert_eq!(protected.extra_condition_video_rows(), 2);
        assert!((protected.context_noise_weight(0, 0.5) - 0.4).abs() < 1e-6);
        assert!((protected.context_noise_weight(3, 0.5) - 0.2).abs() < 1e-6);
        assert_eq!(protected.context_noise_weight(6, 0.5), 0.0);
        assert!(protected
            .attention_layout(0, 31, 100, None)
            .unwrap()
            .is_none());
        assert!(protected
            .attention_layout(1, 30, 100, None)
            .unwrap()
            .is_none());
        let front_only = protected
            .attention_layout(1, 31, 100, None)
            .unwrap()
            .unwrap();
        assert_eq!(front_only.queries, 114..170);
        assert_eq!(front_only.motion_keys, 102..114);
        assert_eq!(front_only.front_keys, Some(100..102));
        assert_eq!(front_only.trailing_keys, None);
        assert!(protected.attention_layout(2, 31, 100, None).is_err());
        let both = protected
            .attention_layout(2, 31, 100, Some(174))
            .unwrap()
            .unwrap();
        assert_eq!(both.trailing_keys, Some(174..176));
        let original_plan = prepare(&original_req, &shape, H3Checkpoint::Base, WEIGHTS)
            .unwrap()
            .unwrap();
        assert!(
            plan.memory_allowance(6, 0).unwrap().device_bytes
                > original_plan.memory_allowance(6, 0).unwrap().device_bytes
        );
    }

    #[test]
    fn sparse_paths_keep_fixed_scene_rows_and_refuse_changing_layout_or_balance() {
        use crate::h3_protection::{
            H3Protection, H3ProtectionAttention, H3SceneAnchor, H3SceneFrame,
        };

        let shape = geometry(124, false);
        let source = capture(&mut request(H3Continuity::default()), shape);
        let mut req = request(continue_from(source, 0));
        req.width = shape.width;
        req.height = shape.height;
        req.frames = Some(shape.frames as u32);
        req.extensions.h3_mut().veda = Some(gen_core::VedaRequest {
            enabled: true,
            ..Default::default()
        });
        let base = crate::veda::workspace::h3_row_bound((&req).into()).unwrap();
        req.extensions.h3_mut().protection = Some(Box::new(H3Protection {
            trailing: Some(H3SceneAnchor {
                frame: H3SceneFrame::Tail,
                start_step: 0,
            }),
            ..Default::default()
        }));
        let fixed = crate::veda::workspace::h3_row_bound((&req).into()).unwrap();
        assert_eq!((fixed.0 - base.0, fixed.1 - base.1), (4, 4));
        assert!(prepare(&req, &shape, H3Checkpoint::Base, WEIGHTS)
            .unwrap()
            .is_some());
        req.extensions
            .h3_mut()
            .protection
            .as_mut()
            .unwrap()
            .trailing
            .as_mut()
            .unwrap()
            .start_step = 1;
        let delayed =
            prepare_with_weights(&req, &shape, H3Checkpoint::Base, || panic!("weight lookup"))
                .unwrap_err();
        assert!(delayed.to_string().contains("changes the sparse layout"));
        let options = req.extensions.h3_mut().protection.as_mut().unwrap();
        options.trailing.as_mut().unwrap().start_step = 0;
        options.attention = Some(H3ProtectionAttention::lighting(10.0));
        let balanced =
            prepare_with_weights(&req, &shape, H3Checkpoint::Base, || panic!("weight lookup"))
                .unwrap_err();
        assert!(balanced.to_string().contains("requires exact attention"));
    }

    #[test]
    fn neutral_protection_preserves_v1_and_an_anchor_alone_accepts_ordinary_trim() {
        use crate::h3_protection::{
            H3Protection, H3ProtectionAttention, H3SceneAnchor, H3SceneFrame,
        };

        let shape = geometry(124, false);
        let mut req = request(H3Continuity::default());
        let ordinary = capture(&mut req, shape);
        req.extensions.h3_mut().protection = Some(Box::new(H3Protection {
            attention: Some(H3ProtectionAttention::lighting(1.0)),
            ..Default::default()
        }));
        let neutral = capture(&mut req, shape);
        assert_eq!(ordinary.digest(), neutral.digest());

        let mut front_only = request(continue_from(ordinary.clone(), 0));
        front_only.extensions.h3_mut().protection = Some(Box::new(H3Protection {
            front: Some(H3SceneAnchor {
                frame: H3SceneFrame::Origin,
                start_step: 0,
            }),
            ..Default::default()
        }));
        let front_only = capture(&mut front_only, shape);
        assert!(front_only.metadata().scene.is_none());

        let mut anchor_only = GenerationRequest {
            conditioning: vec![Conditioning::GuideClip {
                frames: vec![gen_core::Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0; 3],
                }],
                audio: None,
                frame_idx: 0,
                trim_overlap: true,
            }],
            ..Default::default()
        };
        anchor_only.extensions.h3_mut().protection = Some(Box::new(H3Protection {
            scene: H3SceneSource::Replace(ordinary.clone()),
            front: Some(H3SceneAnchor {
                frame: H3SceneFrame::Origin,
                start_step: 0,
            }),
            ..Default::default()
        }));
        let plan = prepare(&anchor_only, &shape, H3Checkpoint::Base, WEIGHTS)
            .unwrap()
            .unwrap();
        assert!(plan.join().is_none());
        assert!(plan.capture_layout().is_none());
        assert_eq!(
            plan.protection().unwrap().front(0).unwrap(),
            ordinary.scene_origin()
        );
    }

    #[test]
    fn reset_scene_tail_excludes_restored_end_hold_inside_or_outside_saved_tail() {
        use crate::h3_protection::H3Protection;

        let shape = geometry(124, false);
        let source = capture_with_spans(&mut request(H3Continuity::default()), shape, 39, 39);
        for (end_frames, tail_frames, extra_plane) in [(39, 5, Some(24)), (5, 39, None)] {
            let stored = Arc::new(Mutex::new(None));
            let observed = stored.clone();
            let mut options = continue_from(source.clone(), 0);
            options.end = Some(H3EndAnchor {
                state: source.clone(),
                frames: end_frames,
                audio_hold_frames: 0,
            });
            options.capture = Some(H3CarryCapture {
                tail_frames,
                head_frames: None,
                sink: H3CarrySink::new(move |state| *observed.lock().unwrap() = Some(state)),
            });
            let mut req = request(options);
            req.extensions.h3_mut().protection = Some(Box::new(H3Protection {
                scene: H3SceneSource::Reset,
                ..Default::default()
            }));
            let mut plan = prepare(&req, &shape, H3Checkpoint::Base, WEIGHTS)
                .unwrap()
                .unwrap();
            plan.record_sampling(1, 8, 1.0, 12.0);
            let layout = plan.capture_layout().unwrap();
            assert_eq!(layout.origin_frame, Some(7));
            assert_eq!(layout.scene_tail_frame, extra_plane);
            let mut ordinary_tail = vec![1.0; layout.video_tail.len() * 6];
            if extra_plane.is_none() {
                let fresh = plan.end_video_hold().unwrap().target.start - 1;
                let offset = (fresh - layout.video_tail.start) * 6;
                ordinary_tail[offset..offset + 6].fill(7.0);
            } else {
                let missing = plan.build_publication(
                    Some(vec![2.0; 6]),
                    ordinary_tail.clone(),
                    None,
                    None,
                    None,
                );
                assert!(missing
                    .unwrap_err()
                    .to_string()
                    .contains("additional scene tail"));
            }
            plan.build_publication_with_scene_tail(
                Some(vec![2.0; 6]),
                ordinary_tail,
                None,
                None,
                None,
                extra_plane.map(|_| vec![7.0; 6]),
            )
            .unwrap()
            .commit();
            let state = stored.lock().unwrap().take().unwrap();
            assert_eq!(state.scene_tail().unwrap(), &[7.0; 6]);
            assert_eq!(state.last_video_plane(), &[1.0; 6]);
        }
    }

    #[test]
    fn replacing_with_legacy_scene_preserves_its_unavailable_tail() {
        use crate::h3_protection::{H3Protection, H3SceneAnchor, H3SceneFrame};

        let shape = geometry(124, false);
        let first = capture(&mut request(H3Continuity::default()), shape);
        let legacy = capture(&mut request(continue_from(first, 0)), shape);
        assert!(legacy.metadata().scene.is_none() && legacy.metadata().parent.is_some());
        let mut standalone = request(H3Continuity::default());
        standalone.extensions.h3_mut().protection = Some(Box::new(H3Protection {
            scene: H3SceneSource::Replace(legacy.clone()),
            front: Some(H3SceneAnchor {
                frame: H3SceneFrame::Origin,
                start_step: 0,
            }),
            ..Default::default()
        }));
        let captured = capture(&mut standalone, shape);
        assert_eq!(captured.metadata().parent, None);
        let scene = captured.metadata().scene.as_ref().unwrap();
        assert_eq!(scene.source, Some(legacy.digest()));
        assert!(!scene.has_tail);
        assert!(captured.scene_tail().is_none());
        let mut bytes = Vec::new();
        captured.write_to(&mut bytes).unwrap();
        let loaded = H3CarryState::read_from(bytes.as_slice()).unwrap();
        assert_eq!(loaded, captured);
        assert!(loaded.scene_tail().is_none());
        let mut request = request(continue_from(loaded, 0));
        request.extensions.h3_mut().protection = Some(Box::new(H3Protection {
            trailing: Some(H3SceneAnchor {
                frame: H3SceneFrame::Tail,
                start_step: 0,
            }),
            ..Default::default()
        }));
        let refused = prepare_with_weights(&request, &shape, H3Checkpoint::Base, || {
            panic!("weight lookup")
        })
        .unwrap_err();
        assert!(refused.to_string().contains("no original scene tail"));
    }

    #[test]
    fn packed_state_rejects_an_empty_undeclared_scene_tail() {
        let state = capture(&mut request(H3Continuity::default()), geometry(124, false));
        let inconsistent = H3CarryState::new(
            state.metadata().clone(),
            H3CarryBuffers {
                origin: state.shared_scene_origin(),
                video_tail: state.video_tail().to_vec(),
                audio_tail: None,
                video_head: state.video_head().map(<[f32]>::to_vec),
                audio_head: None,
                scene_tail: Some(Arc::new(vec![])),
            },
        )
        .unwrap_err();
        assert!(inconsistent.to_string().contains("scene tail presence"));
    }

    #[test]
    fn tapered_noise_prices_the_entire_107_frame_motion_prefix() {
        use crate::h3_protection::H3Protection;

        let shape = geometry(141, false);
        let source = capture_with_spans(&mut request(H3Continuity::default()), shape, 107, 5);
        let mut options = continue_from(source, 0);
        let input = options.input.as_mut().unwrap();
        input.overlap_frames = 107;
        input.regenerate_frames = 0;
        let mut req = request(options);
        let clean = prepare(&req, &shape, H3Checkpoint::Base, WEIGHTS)
            .unwrap()
            .unwrap();
        req.extensions.h3_mut().protection = Some(Box::new(H3Protection {
            context_noise: 0.8,
            ..Default::default()
        }));
        let noisy = prepare(&req, &shape, H3Checkpoint::Base, WEIGHTS)
            .unwrap()
            .unwrap();
        let planes = noisy.video_holds()[0].target.len() as u64;
        assert_eq!(planes, 32);
        let mixed_values = planes * 6 * 5;
        let extra_bytes = noisy.memory_allowance(0, 0).unwrap().device_bytes
            - clean.memory_allowance(0, 0).unwrap().device_bytes;
        assert!(extra_bytes >= mixed_values * std::mem::size_of::<f32>() as u64);
    }

    #[test]
    fn weight_identity_reuses_inventory_and_detects_changed_source_or_adapter_settings() {
        let snapshot = tempfile::tempdir().unwrap();
        let weight = snapshot.path().join("dit.safetensors");
        let adapter = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(&weight, b"the original model bytes").unwrap();
        std::fs::write(adapter.path(), b"synthetic adapter bytes").unwrap();
        let mut spec =
            LoadSpec::new(WeightsSource::Dir(snapshot.path().to_owned())).with_adapters(vec![
                gen_core::AdapterSpec::new(
                    adapter.path().to_owned(),
                    0.5,
                    gen_core::AdapterKind::Lora,
                ),
            ]);
        let selected = tempfile::tempdir().unwrap();
        let selected_weight = selected.path().join("ref.safetensors");
        let effective = [("selected_dit", selected.path())];
        std::fs::write(&selected_weight, b"selected reference model").unwrap();
        let selected_seal = seal_weights_with_sources(&spec, &effective).unwrap();
        let selected_digest = selected_seal.digest();
        selected_seal.verify_unchanged().unwrap();
        std::fs::write(&selected_weight, b"replacement reference model").unwrap();
        assert!(selected_seal.verify_unchanged().is_err());
        assert_ne!(
            weights_identity_with_sources(&spec, &effective).unwrap(),
            selected_digest
        );
        let digest = weights_identity(&spec).unwrap();
        spec.bind_source_inventory(SourceInventory::capture(&spec).unwrap())
            .unwrap();
        assert_eq!(weights_identity(&spec).unwrap(), digest);
        spec.adapters[0].scale = 0.75;
        assert_ne!(weights_identity(&spec).unwrap(), digest);
        std::fs::write(&weight, b"new weight content").unwrap();
        assert!(weights_identity(&spec).is_err());
    }

    #[test]
    fn state_round_trips_and_rejects_changed_data_before_carry() {
        let state = capture(&mut request(H3Continuity::default()), geometry(124, true));
        let mut encoded = Vec::new();
        state.write_to(&mut encoded).unwrap();
        let restored = H3CarryState::read_from(encoded.as_slice()).unwrap();
        assert_eq!(restored, state);
        assert_eq!(restored.video_tail(), state.video_tail());
        assert_eq!(restored.audio_tail(), state.audio_tail());
        assert_eq!(restored.scene_origin(), state.scene_origin());
        assert_eq!(restored.metadata().sampling.seed, 123);
        let altered = encoded.len() - 33;
        encoded[altered] ^= 1;
        assert!(H3CarryState::read_from(encoded.as_slice()).is_err());
        encoded[altered] ^= 1;
        assert!(H3CarryState::read_from(&encoded[..encoded.len() - 1]).is_err());
        encoded.push(0);
        assert!(H3CarryState::read_from(encoded.as_slice()).is_err());
        encoded[7] ^= 1;
        assert!(H3CarryState::read_from(encoded.as_slice())
            .err()
            .unwrap()
            .to_string()
            .contains("version"));
    }
}
