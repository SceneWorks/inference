//! **MiniMax-H3 task and checkpoint resolution, and guide clips** (SW-6060), shared by both engines
//! and every admission pricer.
//!
//! # Why one resolver
//!
//! The two video checkpoints — `transformer/` ([`H3Checkpoint::Base`]: text-to-video and
//! first/last-frame) and `transformer_ref/` ([`H3Checkpoint::Reference`]: Ref2VA) — are
//! structurally identical and differ only in their values, so a request resolved to the wrong one
//! renders a plausible clip rather than failing. Every site that decides which DiT a request
//! denoises on (both engines' `generate`, their `validate`, the render plan, the memory and Veda
//! pricers) calls [`resolve_task`] so they cannot disagree.
//!
//! # How conditioning composes (upstream ComfyUI core `PackedLayout`)
//!
//! Upstream packs one sequence for every task: `text | keyframe/guide condition rows | reference
//! rows (native, then RefMods) | target audio | target video`, on whichever checkpoint the workflow
//! loaded. Keyframes (`MiniMaxH3ImageToVideo`, `MiniMaxH3AddGuide`) and references
//! (`MiniMaxH3ReferenceToVideo`, `MiniMaxH3RefModApply`) coexist in one conditioning; the reference
//! RefMod workflow wires the RefMod Apply node after `MiniMaxH3ImageToVideo`, and the community
//! `fbc_refmod_standard` workflow applies RefMods on the fl2va (base) checkpoint. So no
//! combination of keyframes, guide clips, native references and RefMods is refused for being a
//! "different task": this resolver picks the checkpoint, the prompt presentation and whether the
//! render takes the composed path.
//!
//! # The checkpoint rule
//!
//! An explicit [`H3Checkpoint`] on the request (`extensions.h3.checkpoint`) is honoured or
//! refused, never replaced. Unset, it is derived:
//!
//! | conditioning | checkpoint |
//! |---|---|
//! | any native image / video / audio reference | `Reference` |
//! | RefMods without keyframes or guide clips | `Reference` (SW-6056, the reference RefMod workflow) |
//! | keyframes and/or guide clips (with or without RefMods) | `Base` (the checkpoint fl2va anchors are trained on) |
//! | nothing | `Base` (t2va) |
//!
//! Refused, with the reason: native references on an explicit `Base` (their `<Picture i>` /
//! `<Video k>` presentation is the reference checkpoint's training). An explicit `Reference` with
//! no conditioning at all — or only zero-strength RefMods, which inject nothing — is a plain
//! text-to-video render on the reference checkpoint, as upstream can run it; that is what makes a
//! zero-strength comparison on the reference checkpoint render identically to the same request
//! with no RefMods.
//!
//! # The prompt presentation
//!
//! * native references present → the Ref2VA presentation (`<Picture i>` / `<Audio j>` /
//!   `<Video k>`); keyframes and guide clips are then latent-only, exactly as upstream's
//!   `MiniMaxH3AddGuide` anchors frames after `MiniMaxH3ReferenceToVideo` without re-tokenizing;
//! * else first/last keyframes → the grounded fl2va presentation over the keyframe images;
//! * else plain text. RefMods and guide clips never reach the text encoder.
//!
//! # Guide clips (clip continuation)
//!
//! [`Conditioning::GuideClip`] is upstream `MiniMaxH3AddGuide`: frames and/or a soundtrack anchored
//! at a pixel frame of the generated clip. [`plan_guides`] resolves every guide against the request's
//! frame count exactly as the node does (fewer than five frames → the first frame alone, otherwise
//! cropped down to `17k + 5`; a negative index counts from the end; the guide must fit; its audio is
//! cropped to the target track's remaining latents) and [`output_trim`] resolves the requested
//! overlap trimming.

use gen_core::refmod::RefModComposition;
use gen_core::{AudioTrack, Conditioning, Error, GenerationRequest, H3Checkpoint, Image, Result};

/// The rotary time one pixel frame occupies (`FRAME_RESCALE` upstream, `5/3`).
pub const FRAME_RESCALE: f64 = 5.0 / 3.0;

/// The fewest frames a guide clip keeps as a clip; fewer anchor the first frame alone.
pub const GUIDE_MIN_CLIP_FRAMES: usize = 5;

/// The audio latents of a `num_frames`-frame clip — `round(num_frames / 24 · 40)`, the same
/// arithmetic both engines' joint geometry uses (and upstream's `temporal_shape`).
pub fn audio_latents_for_frames(num_frames: usize) -> usize {
    (num_frames as f64 / 24.0 * 40.0).round() as usize
}

/// The video latent frames a `17k + 5` pixel clip encodes to (`5k + 2`); one frame is one latent.
pub fn video_latents_for_frames(frames: usize) -> usize {
    match frames {
        0 => 0,
        1 => 1,
        n => (n.saturating_sub(5)) / 17 * 5 + 2,
    }
}

/// Which MiniMax-H3 video task a request is. The task names the prompt family and the checkpoint;
/// whether references or guide clips ride along is [`H3TaskResolution::is_composed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H3Task {
    /// Text only, on the base checkpoint (plus RefMods/guides when composed).
    T2va,
    /// First/last-frame keyframes and/or guide clips on the base checkpoint.
    Fl2va,
    /// The reference checkpoint.
    Ref2va,
}

/// How the prompt is presented to the text encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum H3Presentation {
    /// Plain text — no vision block.
    Text,
    /// The fl2va presentation grounded on the first/last keyframe images.
    GroundedKeyframes,
    /// The Ref2VA `<Picture i>` / `<Audio j>` / `<Video k>` presentation of the native references.
    References,
}

/// What a request conditions on, counted the way the resolver needs it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct H3ConditioningShape {
    /// First/last-frame [`Conditioning::Keyframe`]s.
    pub keyframes: usize,
    /// [`Conditioning::GuideClip`]s.
    pub guides: usize,
    /// Native image / video / audio references.
    pub native_references: usize,
    /// Effective RefMod blocks after composition (zero strength removed, copies expanded).
    pub refmods: usize,
}

impl H3ConditioningShape {
    /// Count a request's conditioning. RefMods are counted after the shared composition resolver,
    /// so a zero-strength RefMod — which injects nothing — does not move the checkpoint.
    pub fn of(
        conditioning: &[Conditioning],
        composition: Option<&RefModComposition>,
    ) -> Result<Self> {
        let mut shape = Self {
            refmods: crate::h3_refmod::request_refmods(conditioning, composition)?.len(),
            ..Self::default()
        };
        for c in conditioning {
            match c {
                Conditioning::Keyframe { .. } => shape.keyframes += 1,
                Conditioning::GuideClip { .. } => shape.guides += 1,
                // `MultiReference` is not an H3 kind (the routes default-deny it), but a pricer
                // handed one before validation counts it as the reference it would be.
                Conditioning::Reference { .. }
                | Conditioning::MultiReference { .. }
                | Conditioning::ReferenceVideo { .. }
                | Conditioning::ReferenceAudio { .. } => shape.native_references += 1,
                _ => {}
            }
        }
        Ok(shape)
    }

    /// Whether anything anchors the generated timeline (keyframes or guide clips).
    pub fn has_anchors(&self) -> bool {
        self.keyframes > 0 || self.guides > 0
    }
}

/// A resolved request: which task, on which checkpoint, presented how.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct H3TaskResolution {
    pub task: H3Task,
    pub checkpoint: H3Checkpoint,
    pub presentation: H3Presentation,
    /// The checkpoint was stated by the request rather than derived.
    pub explicit: bool,
    pub shape: H3ConditioningShape,
}

impl H3TaskResolution {
    /// Whether the render takes the **composed** path — anchors and/or references packed in one
    /// sequence — rather than the plain t2va / fl2va body. Plain means no guide clip, no native
    /// reference and no RefMod.
    pub fn is_composed(&self) -> bool {
        self.shape.guides > 0 || self.shape.native_references > 0 || self.shape.refmods > 0
    }
}

/// Resolve a conditioning shape and an optional explicit checkpoint. See the module docs for the
/// rule table.
pub fn resolve_task(
    shape: H3ConditioningShape,
    requested: Option<H3Checkpoint>,
) -> Result<H3TaskResolution> {
    let derived = if shape.native_references > 0 || (shape.refmods > 0 && !shape.has_anchors()) {
        H3Checkpoint::Reference
    } else {
        H3Checkpoint::Base
    };
    let checkpoint = requested.unwrap_or(derived);
    if checkpoint == H3Checkpoint::Base && shape.native_references > 0 {
        return Err(Error::Unsupported(format!(
            "minimax-h3: the request asks for the base checkpoint (`transformer/`) but carries \
                 {} native image/video/audio reference(s) — their `<Picture i>` / `<Video k>` / \
                 `<Audio j>` presentation is what the reference checkpoint (`transformer_ref/`) is \
                 trained on. Request checkpoint `reference`, or send the identity as a RefMod, \
                 which is latent-only and composes on either checkpoint",
            shape.native_references
        )));
    }
    let task = match checkpoint {
        H3Checkpoint::Reference => H3Task::Ref2va,
        H3Checkpoint::Base if shape.has_anchors() => H3Task::Fl2va,
        H3Checkpoint::Base => H3Task::T2va,
    };
    let presentation = if shape.native_references > 0 {
        H3Presentation::References
    } else if shape.keyframes > 0 {
        H3Presentation::GroundedKeyframes
    } else {
        H3Presentation::Text
    };
    Ok(H3TaskResolution {
        task,
        checkpoint,
        presentation,
        explicit: requested.is_some(),
        shape,
    })
}

/// [`resolve_task`] for borrowed request parts (the pricers' view).
pub fn conditioning_task(
    conditioning: &[Conditioning],
    composition: Option<&RefModComposition>,
    requested: Option<H3Checkpoint>,
) -> Result<H3TaskResolution> {
    resolve_task(
        H3ConditioningShape::of(conditioning, composition)?,
        requested,
    )
}

/// [`resolve_task`] for a whole request.
pub fn request_task(req: &GenerationRequest) -> Result<H3TaskResolution> {
    let h3 = req.extensions.h3.as_ref();
    conditioning_task(
        &req.conditioning,
        h3.and_then(|h| h.refmods.as_ref()),
        h3.and_then(|h| h.checkpoint),
    )
}

/// One guide clip, borrowed from the request.
#[derive(Debug, Clone, Copy)]
pub struct GuideClipRef<'a> {
    pub frames: &'a [Image],
    pub audio: Option<&'a AudioTrack>,
    pub frame_idx: i32,
    pub trim_overlap: bool,
}

/// Every guide clip the request carries, in request order.
pub fn request_guides(conditioning: &[Conditioning]) -> Vec<GuideClipRef<'_>> {
    conditioning
        .iter()
        .filter_map(|c| match c {
            Conditioning::GuideClip {
                frames,
                audio,
                frame_idx,
                trim_overlap,
            } => Some(GuideClipRef {
                frames,
                audio: audio.as_ref(),
                frame_idx: *frame_idx,
                trim_overlap: *trim_overlap,
            }),
            _ => None,
        })
        .collect()
}

/// The frames of a `supplied`-frame guide clip that are kept: none, the first frame alone when
/// fewer than [`GUIDE_MIN_CLIP_FRAMES`] are supplied, else the longest `17k + 5` prefix
/// (`MiniMaxH3AddGuide`: `while guide_frames % 17 != 5: guide_frames -= 1`).
pub fn guide_kept_frames(supplied: usize) -> usize {
    match supplied {
        0 => 0,
        n if n < GUIDE_MIN_CLIP_FRAMES => 1,
        n => n - (n + 17 - 5) % 17,
    }
}

/// Which end of the output a guide's overlap is trimmed from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuideTrim {
    /// The guide starts at frame 0: drop the first `n` output frames.
    Head(usize),
    /// The guide ends on the last frame: drop the last `n` output frames.
    Tail(usize),
}

/// One guide clip resolved against the generated clip.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GuidePlan {
    /// The pixel frame of the generated clip the guide's first frame (and its audio) anchor at.
    pub frame_idx: usize,
    /// Pixel frames kept from the supplied frames (`0` for an audio-only guide).
    pub frames: usize,
    /// Video latent frames those encode to.
    pub latent_frames: usize,
    /// The most audio latents (per channel) the guide's soundtrack may keep — the target track's
    /// remaining time after `frame_idx` — or `None` when it carries no soundtrack.
    pub max_audio_latents: Option<usize>,
    /// The requested overlap trim.
    pub trim: Option<GuideTrim>,
}

impl GuidePlan {
    /// The rotary time offset of the anchor from the target timeline's origin.
    pub fn time_offset(&self) -> f64 {
        FRAME_RESCALE * self.frame_idx as f64
    }

    /// The most samples per channel of the guide's soundtrack the render can use: the
    /// [`Self::max_audio_latents`] it may keep, at one latent per `sample_rate / 40` samples (800
    /// at the audio VAE's 32 kHz). `None` when it carries no soundtrack.
    pub fn max_audio_samples_per_channel(&self, sample_rate: u32) -> Option<usize> {
        self.max_audio_latents
            .map(|l| l.saturating_mul(sample_rate as usize / 40))
    }

    /// The guide's soundtrack truncated to [`Self::max_audio_samples_per_channel`] **before** it
    /// is encoded, on a whole sample frame (as [`crate::truncate_reference_audio`] cuts a
    /// reference soundtrack), so the encoder never processes audio past the clip and the
    /// admission pricer's bound is the executed one. Stems are cut the same way.
    pub fn truncate_audio(&self, track: &AudioTrack) -> AudioTrack {
        let mut out = track.clone();
        if let Some(per_channel) = self.max_audio_samples_per_channel(track.sample_rate) {
            let keep = per_channel.saturating_mul(usize::from(track.channels.max(1)));
            out.samples.truncate(keep);
            for stem in &mut out.stems {
                stem.samples.truncate(keep);
            }
        }
        out
    }

    /// Price a guide's soundtrack: audio latents per channel the encoder yields for `audio`
    /// (`samples / 800` rounded up at 32 kHz), cropped to [`Self::max_audio_latents`].
    pub fn audio_latents(&self, audio: &AudioTrack) -> usize {
        let Some(max) = self.max_audio_latents else {
            return 0;
        };
        let channels = usize::from(audio.channels.max(1));
        let per_channel = audio.samples.len() / channels;
        let latents = (per_channel as u128 * 40)
            .div_ceil(u128::from(audio.sample_rate.max(1)))
            .min(usize::MAX as u128) as usize;
        latents.min(max)
    }
}

// Physical H3 audio capacity after this anchor, using the same clock as guide packing.
pub(crate) fn guide_audio_capacity(native_latents: usize, frame_idx: usize) -> usize {
    (native_latents as f64 - FRAME_RESCALE * frame_idx as f64).floor() as usize
}

/// Resolve every guide clip against a `num_frames`-frame request, in request order — upstream
/// `MiniMaxH3AddGuide` arithmetic, refusing (never clamping) a guide that does not fit.
pub fn plan_guides(guides: &[GuideClipRef<'_>], num_frames: usize) -> Result<Vec<GuidePlan>> {
    let audio_latents = audio_latents_for_frames(num_frames);
    let mut plans = Vec::with_capacity(guides.len());
    for (i, g) in guides.iter().enumerate() {
        if g.frames.is_empty() && g.audio.is_none() {
            return Err(Error::Msg(format!(
                "minimax-h3: guide clip {i} carries neither frames nor audio"
            )));
        }
        if let Some(first) = g.frames.first() {
            for (k, f) in g.frames.iter().enumerate() {
                if f.width == 0 || f.height == 0 {
                    return Err(Error::Msg(format!(
                        "minimax-h3: guide clip {i} frame {k} has a zero extent"
                    )));
                }
                if (f.width, f.height) != (first.width, first.height) {
                    return Err(Error::Msg(format!(
                        "minimax-h3: guide clip {i} frame {k} is {}x{} but frame 0 is {}x{} — \
                         every frame of a guide clip shares one size",
                        f.width, f.height, first.width, first.height
                    )));
                }
            }
        }
        let frames = guide_kept_frames(g.frames.len());
        let resolved = if g.frame_idx >= 0 {
            g.frame_idx as i64
        } else {
            num_frames as i64 + i64::from(g.frame_idx)
        };
        let span = frames.max(1) as i64;
        if resolved < 0 || resolved + span > num_frames as i64 {
            return Err(Error::Msg(if span == 1 {
                format!(
                    "minimax-h3: guide clip {i} anchors at frame_idx {}, outside the clip's \
                     {num_frames} frames",
                    g.frame_idx
                )
            } else {
                format!(
                    "minimax-h3: guide clip {i} keeps {span} frames (the `17k + 5` prefix of the \
                     {} supplied) at frame_idx {}, which does not fit in the clip's {num_frames} \
                     frames",
                    g.frames.len(),
                    g.frame_idx
                )
            }));
        }
        let frame_idx = resolved as usize;
        let max_audio_latents = match g.audio {
            None => None,
            Some(a) => {
                if a.sample_rate != crate::h3_audio_config::AUDIO_SAMPLE_RATE {
                    return Err(Error::Msg(format!(
                        "minimax-h3: guide clip {i} carries a {} Hz soundtrack, but this engine \
                         has no resampler — it must already be at the audio VAE's {} Hz",
                        a.sample_rate,
                        crate::h3_audio_config::AUDIO_SAMPLE_RATE
                    )));
                }
                if a.channels == 0
                    || a.samples.is_empty()
                    || a.samples.len() % usize::from(a.channels) != 0
                {
                    return Err(Error::Msg(format!(
                        "minimax-h3: guide clip {i} carries a malformed soundtrack ({} samples, \
                         {} channels)",
                        a.samples.len(),
                        a.channels
                    )));
                }
                let remaining = guide_audio_capacity(audio_latents, frame_idx);
                if remaining == 0 {
                    return Err(Error::Msg(format!(
                        "minimax-h3: guide clip {i} anchors its soundtrack at frame {frame_idx}, \
                         past the end of the {audio_latents}-latent audio track"
                    )));
                }
                Some(remaining)
            }
        };
        let trim = if g.trim_overlap {
            if frames == 0 {
                return Err(Error::Msg(format!(
                    "minimax-h3: guide clip {i} asks to trim its overlap but carries no frames — \
                     an audio-only guide overlaps no output frame; trim the soundtrack downstream"
                )));
            }
            if frame_idx == 0 {
                Some(GuideTrim::Head(frames))
            } else if frame_idx + frames == num_frames {
                Some(GuideTrim::Tail(frames))
            } else {
                return Err(Error::Msg(format!(
                    "minimax-h3: guide clip {i} at frame {frame_idx} lies inside the clip; only a \
                     guide at the start (continuation) or ending on the last frame can trim its \
                     overlap without splitting the output"
                )));
            }
        } else {
            None
        };
        plans.push(GuidePlan {
            frame_idx,
            frames,
            latent_frames: video_latents_for_frames(frames),
            max_audio_latents,
            trim,
        });
    }
    Ok(plans)
}

/// A guide clip's kept frames fitted onto the `width x height` target canvas — upstream
/// `_resize(image[:guide_frames], width, height, "center")`, the aspect-preserving cover crop
/// ([`crate::h3_keyframe::KeyframeFit::CoverCrop`]). Empty for an audio-only guide.
pub fn fit_guide_frames(
    guide: &GuideClipRef<'_>,
    plan: &GuidePlan,
    width: u32,
    height: u32,
) -> Result<Vec<Image>> {
    guide.frames[..plan.frames]
        .iter()
        .map(|f| {
            crate::h3_keyframe::fit_keyframe(
                f,
                width,
                height,
                crate::h3_keyframe::KeyframeFit::CoverCrop,
            )
        })
        .collect()
}

/// The first/last keyframes fitted onto the `width x height` target canvas for the request's
/// prompt presentation.
///
/// * fl2va (grounded or text presentation): the reference fl2va fit — the first keyframe, the
///   canvas' geometry anchor, stretched; the last cover-cropped ([`crate::h3_keyframe::fit_keyframes`]).
/// * Beside native references ([`H3Presentation::References`]): every keyframe is a latent-only
///   guide, as upstream's `MiniMaxH3ReferenceToVideo -> MiniMaxH3AddGuide` anchors it, and
///   `AddGuide` cover-crops every guide (`_resize(..., "center")`) — so every keyframe is
///   cover-cropped.
pub fn fit_anchor_keyframes(
    images: &[&Image],
    width: u32,
    height: u32,
    presentation: H3Presentation,
) -> Result<Vec<Image>> {
    match presentation {
        H3Presentation::References => images
            .iter()
            .map(|img| {
                crate::h3_keyframe::fit_keyframe(
                    img,
                    width,
                    height,
                    crate::h3_keyframe::KeyframeFit::CoverCrop,
                )
            })
            .collect(),
        H3Presentation::GroundedKeyframes | H3Presentation::Text => {
            crate::h3_keyframe::fit_keyframes(images, width, height)
        }
    }
}

/// The output frames dropped by the guides' overlap trims.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OutputTrim {
    pub head: usize,
    pub tail: usize,
}

impl OutputTrim {
    pub fn is_empty(&self) -> bool {
        self.head == 0 && self.tail == 0
    }
}

/// Combine the guides' trims for a `num_frames`-frame clip: the widest head trim and the widest
/// tail trim, refused when together they would leave no frame.
pub fn output_trim(plans: &[GuidePlan], num_frames: usize) -> Result<OutputTrim> {
    let mut trim = OutputTrim::default();
    for p in plans {
        match p.trim {
            Some(GuideTrim::Head(n)) => trim.head = trim.head.max(n),
            Some(GuideTrim::Tail(n)) => trim.tail = trim.tail.max(n),
            None => {}
        }
    }
    if trim.head + trim.tail >= num_frames && !trim.is_empty() {
        return Err(Error::Msg(format!(
            "minimax-h3: trimming {} head and {} tail guide frames leaves nothing of the \
             {num_frames}-frame clip — request more frames than the guides cover",
            trim.head, trim.tail
        )));
    }
    Ok(trim)
}

/// The interleaved-sample index at the start of pixel frame `frame` (`floor(frame · rate / fps)`).
fn frame_sample(frame: usize, sample_rate: u32, fps: f64) -> usize {
    (frame as f64 * f64::from(sample_rate) / fps).floor() as usize
}

/// Apply an [`OutputTrim`] to a decoded clip and its soundtrack: drop the trimmed frames and the
/// audio covering exactly those frames, keeping the two tracks aligned.
pub fn apply_output_trim(
    frames: Vec<Image>,
    audio: AudioTrack,
    trim: OutputTrim,
    fps: f64,
) -> Result<(Vec<Image>, AudioTrack)> {
    if trim.is_empty() {
        return Ok((frames, audio));
    }
    let n = frames.len();
    if trim.head + trim.tail >= n {
        return Err(Error::Msg(format!(
            "minimax-h3: an output trim of {} + {} frames leaves nothing of {n}",
            trim.head, trim.tail
        )));
    }
    let keep_end = n - trim.tail;
    let channels = usize::from(audio.channels.max(1));
    let per_channel = audio.samples.len() / channels;
    let start = frame_sample(trim.head, audio.sample_rate, fps).min(per_channel);
    let end = frame_sample(keep_end, audio.sample_rate, fps).min(per_channel);
    let samples = audio.samples[start * channels..end.max(start) * channels].to_vec();
    let frames = frames
        .into_iter()
        .skip(trim.head)
        .take(keep_end - trim.head)
        .collect();
    Ok((
        frames,
        AudioTrack {
            samples,
            stems: Vec::new(),
            ..audio
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(k: usize, g: usize, n: usize, r: usize) -> H3ConditioningShape {
        H3ConditioningShape {
            keyframes: k,
            guides: g,
            native_references: n,
            refmods: r,
        }
    }

    #[test]
    fn the_derived_checkpoint_follows_the_rule_table() {
        use H3Checkpoint::*;
        let cases = [
            // (shape, task, checkpoint, presentation)
            (shape(0, 0, 0, 0), H3Task::T2va, Base, H3Presentation::Text),
            (
                shape(2, 0, 0, 0),
                H3Task::Fl2va,
                Base,
                H3Presentation::GroundedKeyframes,
            ),
            (
                shape(0, 0, 1, 0),
                H3Task::Ref2va,
                Reference,
                H3Presentation::References,
            ),
            (
                shape(0, 0, 0, 1),
                H3Task::Ref2va,
                Reference,
                H3Presentation::Text,
            ),
            (
                shape(1, 0, 0, 2),
                H3Task::Fl2va,
                Base,
                H3Presentation::GroundedKeyframes,
            ),
            (shape(0, 1, 0, 1), H3Task::Fl2va, Base, H3Presentation::Text),
            (shape(0, 1, 0, 0), H3Task::Fl2va, Base, H3Presentation::Text),
            (
                shape(2, 0, 1, 0),
                H3Task::Ref2va,
                Reference,
                H3Presentation::References,
            ),
            (
                shape(1, 1, 2, 3),
                H3Task::Ref2va,
                Reference,
                H3Presentation::References,
            ),
        ];
        for (s, task, checkpoint, presentation) in cases {
            let r = resolve_task(s, None).unwrap();
            assert_eq!(
                (r.task, r.checkpoint, r.presentation, r.explicit),
                (task, checkpoint, presentation, false),
                "{s:?}"
            );
        }
        assert!(!resolve_task(shape(2, 0, 0, 0), None).unwrap().is_composed());
        assert!(!resolve_task(shape(0, 0, 0, 0), None).unwrap().is_composed());
        assert!(resolve_task(shape(2, 0, 0, 1), None).unwrap().is_composed());
        assert!(resolve_task(shape(0, 1, 0, 0), None).unwrap().is_composed());
    }

    #[test]
    fn an_explicit_checkpoint_is_honoured_or_refused_never_replaced() {
        use H3Checkpoint::*;
        // RefMods alone on the base checkpoint (the community fbc workflow) stay t2va on Base.
        let r = resolve_task(shape(0, 0, 0, 1), Some(Base)).unwrap();
        assert_eq!(
            (r.task, r.checkpoint, r.explicit),
            (H3Task::T2va, Base, true)
        );
        // Keyframes + RefMods on the reference checkpoint (ImageToVideo -> RefMod Apply on the
        // Ref2VA checkpoint) keep the grounded keyframe presentation.
        let r = resolve_task(shape(2, 0, 0, 1), Some(Reference)).unwrap();
        assert_eq!(
            (r.task, r.checkpoint, r.presentation),
            (H3Task::Ref2va, Reference, H3Presentation::GroundedKeyframes)
        );
        // A continuation on the reference checkpoint.
        assert_eq!(
            resolve_task(shape(0, 1, 0, 0), Some(Reference))
                .unwrap()
                .task,
            H3Task::Ref2va
        );
        let e = resolve_task(shape(0, 0, 1, 1), Some(Base)).unwrap_err();
        assert!(matches!(e, Error::Unsupported(_)), "{e}");
        assert!(e.to_string().contains("checkpoint `reference`"), "{e}");
        // A text-only render on the explicit reference checkpoint (upstream can run it): t2va
        // shape, plain prompt, not composed.
        let r = resolve_task(shape(0, 0, 0, 0), Some(Reference)).unwrap();
        assert_eq!(
            (r.task, r.checkpoint, r.presentation, r.is_composed()),
            (H3Task::Ref2va, Reference, H3Presentation::Text, false)
        );
        assert_eq!(
            resolve_task(shape(0, 0, 0, 0), Some(Base)).unwrap().task,
            H3Task::T2va
        );
    }

    #[test]
    fn zero_strength_refmods_do_not_move_the_checkpoint() {
        use gen_core::refmod::{RefModEntryOptions, RefModLatentTensor, RefModSourceDtype};
        let rm = |strength: f32| Conditioning::RefModLatent {
            latent: RefModLatentTensor::new([24, 1, 2, 2], vec![0.0; 96], RefModSourceDtype::F16)
                .unwrap(),
            strength,
            options: RefModEntryOptions::default(),
        };
        let r = conditioning_task(&[rm(0.0)], None, None).unwrap();
        assert_eq!((r.task, r.shape.refmods), (H3Task::T2va, 0));
        let r = conditioning_task(&[rm(1.0)], None, None).unwrap();
        assert_eq!((r.task, r.shape.refmods), (H3Task::Ref2va, 1));
        // On an explicit reference checkpoint a zero-strength RefMod resolves exactly as no RefMod.
        assert_eq!(
            conditioning_task(&[rm(0.0)], None, Some(H3Checkpoint::Reference)).unwrap(),
            conditioning_task(&[], None, Some(H3Checkpoint::Reference)).unwrap()
        );
    }

    fn frame(w: u32, h: u32) -> Image {
        Image {
            width: w,
            height: h,
            pixels: vec![0; (w * h * 3) as usize],
        }
    }

    fn track(seconds: f64) -> AudioTrack {
        let n = (seconds * 32_000.0) as usize;
        AudioTrack {
            samples: vec![0.0; n * 2],
            sample_rate: 32_000,
            channels: 2,
            stems: Vec::new(),
        }
    }

    #[test]
    fn guide_clips_keep_the_17k_plus_5_prefix_and_anchor_like_add_guide() {
        assert_eq!(
            [0, 1, 4, 5, 6, 21, 22, 38, 39, 40].map(guide_kept_frames),
            [0, 1, 1, 5, 5, 5, 22, 22, 39, 39]
        );
        assert_eq!(
            [0, 1, 5, 22, 39, 124].map(video_latents_for_frames),
            [0, 1, 2, 7, 12, 37]
        );
        assert_eq!(audio_latents_for_frames(124), 207);

        let frames: Vec<Image> = (0..30).map(|_| frame(64, 32)).collect();
        let audio = track(1.0);
        fn clip<'a>(
            frames: &'a [Image],
            idx: i32,
            n: usize,
            audio: Option<&'a AudioTrack>,
            trim: bool,
        ) -> GuideClipRef<'a> {
            GuideClipRef {
                frames: &frames[..n],
                audio,
                frame_idx: idx,
                trim_overlap: trim,
            }
        }
        let guide = |idx, n, audio, trim| clip(&frames, idx, n, audio, trim);
        // A continuation: the source's last 22 frames + its audio at frame 0, trimmed from the head.
        let plans = plan_guides(&[guide(0, 30, Some(&audio), true)], 124).unwrap();
        assert_eq!(
            plans[0],
            GuidePlan {
                frame_idx: 0,
                frames: 22,
                latent_frames: 7,
                max_audio_latents: Some(207),
                trim: Some(GuideTrim::Head(22)),
            }
        );
        // 1 s of 32 kHz audio is 40 latents, under the cap.
        assert_eq!(plans[0].audio_latents(&audio), 40);
        // A negative index counts from the end; a tail guide trims the tail.
        let plans = plan_guides(&[guide(-5, 5, None, true)], 124).unwrap();
        assert_eq!(
            (plans[0].frame_idx, plans[0].trim),
            (119, Some(GuideTrim::Tail(5)))
        );
        // Audio anchored late is cropped to the remaining track: floor(207 - 5/3 * 100) = 40.
        let plans = plan_guides(&[guide(100, 1, Some(&audio), false)], 124).unwrap();
        assert_eq!(plans[0].max_audio_latents, Some(40));
        assert_eq!(plans[0].time_offset(), FRAME_RESCALE * 100.0);
        // Refused, not clamped.
        assert!(plan_guides(&[guide(110, 22, None, false)], 124).is_err());
        assert!(plan_guides(&[guide(-125, 1, None, false)], 124).is_err());
        let e = plan_guides(&[guide(40, 5, None, true)], 124).unwrap_err();
        assert!(e.to_string().contains("inside the clip"), "{e}");
        let audio_only = GuideClipRef {
            frames: &[],
            audio: Some(&audio),
            frame_idx: 0,
            trim_overlap: true,
        };
        assert!(plan_guides(&[audio_only], 124).is_err());
        let mut wrong_rate = track(0.5);
        wrong_rate.sample_rate = 44_100;
        assert!(plan_guides(&[guide(0, 1, Some(&wrong_rate), false)], 124).is_err());
        let ragged = [frame(64, 32), frame(32, 64)];
        let e = plan_guides(
            &[GuideClipRef {
                frames: &ragged,
                audio: None,
                frame_idx: 0,
                trim_overlap: false,
            }],
            124,
        )
        .unwrap_err();
        assert!(e.to_string().contains("shares one size"), "{e}");
    }

    #[test]
    fn the_output_trim_drops_exactly_the_guided_frames_and_their_audio() {
        let frames = vec![frame(4, 4); 22];
        let plans = plan_guides(
            &[GuideClipRef {
                frames: &frames[..5],
                audio: None,
                frame_idx: 0,
                trim_overlap: true,
            }],
            22,
        )
        .unwrap();
        let trim = output_trim(&plans, 22).unwrap();
        assert_eq!(trim, OutputTrim { head: 5, tail: 0 });
        let mut out = Vec::new();
        for i in 0..22u8 {
            out.push(Image {
                width: 1,
                height: 1,
                pixels: vec![i, i, i],
            });
        }
        // 22 frames at 24 fps of 32 kHz stereo: 29_333 samples per channel.
        let audio = AudioTrack {
            samples: (0..29_333 * 2).map(|i| i as f32).collect(),
            sample_rate: 32_000,
            channels: 2,
            stems: Vec::new(),
        };
        let (kept, kept_audio) = apply_output_trim(out, audio, trim, 24.0).unwrap();
        assert_eq!(kept.len(), 17);
        assert_eq!(kept[0].pixels[0], 5);
        // Frame 5 starts at floor(5 * 32000 / 24) = 6666 samples per channel.
        assert_eq!(kept_audio.samples[0], (6666 * 2) as f32);
        assert_eq!(kept_audio.samples.len(), (29_333 - 6666) * 2);
        // A trim that would consume the clip is refused.
        let whole = [GuidePlan {
            frame_idx: 0,
            frames: 22,
            latent_frames: 7,
            max_audio_latents: None,
            trim: Some(GuideTrim::Head(22)),
        }];
        assert!(output_trim(&whole, 22).is_err());
        assert_eq!(output_trim(&[], 22).unwrap(), OutputTrim::default());
    }

    #[test]
    fn guide_audio_is_truncated_to_the_priced_latents_before_encoding() {
        let frames: Vec<Image> = (0..5).map(|_| frame(64, 32)).collect();
        // 3 s of stereo audio anchored at frame 100 of 124: floor(207 - 5/3 * 100) = 40 latents.
        let long = track(3.0);
        let plans = plan_guides(
            &[GuideClipRef {
                frames: &frames,
                audio: Some(&long),
                frame_idx: 100,
                trim_overlap: false,
            }],
            124,
        )
        .unwrap();
        let p = plans[0];
        assert_eq!(p.max_audio_latents, Some(40));
        assert_eq!(p.max_audio_samples_per_channel(32_000), Some(32_000));
        let cut = p.truncate_audio(&long);
        assert_eq!(cut.samples.len(), 32_000 * 2, "1 s of stereo survives");
        assert_eq!(&cut.samples[..], &long.samples[..32_000 * 2]);
        // The pricer's latent count is the one the truncated waveform yields.
        assert_eq!(p.audio_latents(&long), p.audio_latents(&cut));
        assert_eq!(p.audio_latents(&cut), 40);
        // A soundtrack already inside the bound is untouched.
        let short = track(0.25);
        assert_eq!(p.truncate_audio(&short), short);
    }

    #[test]
    fn keyframes_beside_native_references_are_cover_cropped_like_add_guide() {
        // A 2:1 frame on a 64x64 canvas: the fl2va first keyframe stretches, a guide cover-crops.
        let wide = Image {
            width: 128,
            height: 64,
            pixels: (0..128 * 64)
                .flat_map(|i| {
                    let x = (i % 128) as u8;
                    [x, x, x]
                })
                .collect(),
        };
        let fl2va =
            fit_anchor_keyframes(&[&wide], 64, 64, H3Presentation::GroundedKeyframes).unwrap();
        let guided = fit_anchor_keyframes(&[&wide], 64, 64, H3Presentation::References).unwrap();
        let stretch = crate::h3_keyframe::fit_keyframe(
            &wide,
            64,
            64,
            crate::h3_keyframe::KeyframeFit::Stretch,
        )
        .unwrap();
        let cover = crate::h3_keyframe::fit_keyframe(
            &wide,
            64,
            64,
            crate::h3_keyframe::KeyframeFit::CoverCrop,
        )
        .unwrap();
        assert_eq!(fl2va[0], stretch);
        assert_eq!(guided[0], cover);
        assert_ne!(stretch, cover, "the two fits differ on a non-canvas aspect");
        // The cover crop keeps the centre: its left edge is source column 32, not 0.
        assert!(guided[0].pixels[0] >= 30, "{}", guided[0].pixels[0]);
        assert!(fl2va[0].pixels[0] <= 2, "{}", fl2va[0].pixels[0]);
        assert!(guided.iter().all(|g| (g.width, g.height) == (64, 64)));
    }
}
