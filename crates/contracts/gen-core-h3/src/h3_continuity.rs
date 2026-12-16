//! Shared carry planning for both native H3 engines. Providers only move packed rows and
//! apply this plan at the sampler boundary.

use std::ops::Range;
use std::sync::Arc;

use gen_core::h3_continuity::{
    audio_head_range, audio_tail_range, clock_boundary, h3_clip_grid, video_latents_for_span,
    window_audio_span, H3CarryBuffers, H3CarryMetadata, H3CarrySampling, H3_CONTINUITY_FPS,
};
pub use gen_core::h3_continuity::{
    H3CarryCapture, H3CarryGeometry, H3CarryInput, H3CarrySink, H3CarryState, H3Continuity,
    H3EndAnchor,
};
use gen_core::{
    Conditioning, Error, GenerationRequest, H3Checkpoint, LoadSpec, Result, SourceInventory,
    WeightsSource,
};
use sha2::{Digest, Sha256};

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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct H3CarryJoin {
    previous_start_frame: u64,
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
        Ok(0..sample_span(
            self.previous_start_frame,
            self.audio_join_frame,
            sample_rate,
        )?)
    }

    /// Sample frames retained from the incoming untrimmed clip, local to its absolute window.
    /// Standalone audio is rounded from a zero-start frame clock and can be one sample shorter
    /// or longer. Assembly reconciles that boundary sample against the requested range.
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
    Ok(clock_boundary(end, sample_rate)? - clock_boundary(start, sample_rate)?)
}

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
}

impl H3CarryPlan {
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

    pub fn capture_layout(&self) -> Option<&H3CaptureLayout> {
        self.capture_layout.as_ref()
    }

    pub fn record_sampling(&mut self, seed: u64, steps: usize, guidance: f32, shift: f32) {
        self.sampling = Some(H3CarrySampling {
            seed,
            steps,
            guidance,
            shift,
        });
    }

    /// Call only after successful media production, passing slices of the final, untrimmed
    /// target rows. Ownership of state passes to the request's receipt sink.
    pub fn publish(
        &self,
        origin: Option<Vec<f32>>,
        video_tail: Vec<f32>,
        audio_tail: Option<Vec<f32>>,
        video_head: Option<Vec<f32>>,
        audio_head: Option<Vec<f32>>,
    ) -> Result<()> {
        let capture = self
            .options
            .capture
            .as_ref()
            .ok_or_else(|| invalid("capture was not requested"))?;
        let origin = match (self.input(), origin) {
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
        let state = H3CarryState::new(
            metadata,
            H3CarryBuffers {
                origin,
                video_tail,
                audio_tail,
                video_head,
                audio_head,
            },
        )?;
        capture.sink.emit(state);
        Ok(())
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
    let h3 = req.extensions.h3.as_ref();
    let Some(options) = h3.and_then(|h3| h3.continuity.as_ref()) else {
        return Ok(None);
    };
    if options.input.is_none() && options.end.is_none() && options.capture.is_none() {
        return Err(invalid("choose a carry input, end anchor or capture"));
    }
    let geometry = *geometry;
    geometry.validate()?;
    if req.count != 1 || req.fps.is_some_and(|fps| fps != H3_CONTINUITY_FPS) {
        return Err(invalid("native carry requires one video at 24 fps"));
    }
    if (options.input.is_some() || options.end.is_some())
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
    };
    if let Some(input) = &options.input {
        validate_source(&input.state, geometry, checkpoint)?;
        plan_overlaps(input, &mut plan)?;
    }
    if let Some(end) = &options.end {
        validate_source(&end.state, geometry, checkpoint)?;
        plan_end(end, &mut plan)?;
    }
    if let Some(capture) = &options.capture {
        plan.metadata(capture).value_counts()?;
        plan.capture_layout = Some(capture_layout(&plan, capture)?);
    }
    plan.weights = resolve_weights()?;
    if [plan.input(), plan.end_input()]
        .into_iter()
        .flatten()
        .any(|state| state.metadata().weights != plan.weights)
    {
        return Err(invalid(
            "state was made with different model weights or codec",
        ));
    }
    if options.capture.is_some() {
        plan.invocation = request_digest(req, options)?;
    }
    Ok(Some(plan))
}

fn validate_source(
    state: &H3CarryState,
    mut geometry: H3CarryGeometry,
    checkpoint: H3Checkpoint,
) -> Result<()> {
    let source = state.metadata();
    geometry.frames = source.geometry.frames;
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
        let source_rows = window_audio_span(
            source.start_frame,
            source.geometry.frames,
            previous_offset..previous_offset + audio_hold,
        )?;
        let target = window_audio_span(start, incoming, 0..audio_hold)?;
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
    Ok(H3CaptureLayout {
        video_tail: video_total - video_tail..video_total,
        audio_tail,
        video_head: 0..video_head,
        audio_head,
        capture_origin: plan.input().is_none(),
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
    let captured;
    let inventory = match spec.source_inventory() {
        Some(inventory) => {
            inventory.verify_for(spec)?;
            inventory
        }
        None => {
            captured = SourceInventory::capture(spec)?;
            &captured
        }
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
        hash.update(inventory.source_digest(path)?);
        Ok(())
    };
    source("primary", &spec.weights)?;
    if let Some(text) = &spec.text_encoder {
        source("text_encoder", text)?;
    }
    for (name, component) in &spec.components {
        source(name, component)?;
    }
    for adapter in &spec.adapters {
        hash.update(inventory.source_digest(&adapter.path)?);
        hash_config(
            &mut hash,
            format_args!(
                "{:?}:{:?}:{:?}:{:?}",
                adapter.kind, adapter.scale, adapter.pass_scales, adapter.moe_expert
            ),
        );
    }
    Ok(hash.finalize().into())
}

fn request_digest(req: &GenerationRequest, options: &H3Continuity) -> Result<[u8; 32]> {
    let mut hash = Sha256::new();
    hash.update(b"sceneworks-h3-continuity-invocation-v1");
    hash_bytes(&mut hash, req.prompt.as_bytes());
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
    for condition in &req.conditioning {
        hash_config(&mut hash, format_args!("{:?}", condition.kind()));
        match condition {
            Conditioning::Reference { image, strength } => {
                hash_config(&mut hash, format_args!("{strength:?}"));
                hash_images(&mut hash, std::slice::from_ref(image));
            }
            Conditioning::ReferenceAudio { audio, strength } => {
                hash_config(&mut hash, format_args!("{strength:?}"));
                hash_audio(&mut hash, Some(audio));
            }
            Conditioning::ReferenceVideo { frames, fps, audio } => {
                hash.update(fps.to_le_bytes());
                hash_images(&mut hash, frames);
                hash_audio(&mut hash, audio.as_ref());
            }
            Conditioning::Keyframe {
                image,
                frame_idx,
                strength,
            } => {
                hash.update(frame_idx.to_le_bytes());
                hash.update(strength.to_le_bytes());
                hash_images(&mut hash, std::slice::from_ref(image));
            }
            Conditioning::GuideClip {
                frames,
                audio,
                frame_idx,
                trim_overlap,
            } => {
                hash.update(frame_idx.to_le_bytes());
                hash.update([u8::from(*trim_overlap)]);
                hash_images(&mut hash, frames);
                hash_audio(&mut hash, audio.as_ref());
            }
            Conditioning::RefModLatent {
                latent,
                strength,
                options,
            } => {
                hash_config(
                    &mut hash,
                    format_args!("{:?}:{strength}:{options:?}", latent.shape()),
                );
                hash_floats(&mut hash, latent.data());
            }
            _ => return Err(invalid("unsupported conditioning for native H3 continuity")),
        }
    }
    Ok(hash.finalize().into())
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
