//! The **extraction plan** (SW-6057): a pure (no model, no VAE, no pixels) preview of exactly what an
//! extraction will do, and the single source of every geometric decision the extractors execute.
//!
//! [`plan_extraction`] resolves the ordered inputs (dropping unreadable ones with their reason),
//! then decides, per source, upstream's preprocessing (`nodes:1326-1405`):
//!
//! 1. **classification** — a supplied video is a video iff it has more than one frame;
//! 2. **frame sampling** — `encode` mode keeps `round_half_even(linspace(0, T−1, latentFrames))`
//!    of a longer video; `training` mode keeps every frame;
//! 3. **resize** — `encode` mode fits every source onto one canvas (source 0's short-edge target
//!    when there are several sources, or a fixed canvas), centre-cropped or stretched; `training`
//!    mode and a lone `encode` source resize onto their own short-edge target; downscale only, sides
//!    onto 32;
//! 4. **minimum size** — a source below 320 px is upscaled so its short side reaches 320;
//! 5. **frame snap** — a video's frame count is trimmed per [`RefModFrameSnap`] (first frames kept);
//! 6. **latent geometry** — the encoder's spatial factor and temporal clip grid give the encoded
//!    latent `T x H x W`; `training` mode pools it to `min(latentFrames, T)` (1 for a still) x the
//!    aspect grid of source 0.
//!
//! and then the stack: sources concatenated along time, the whole stack repeated `multiplier` times,
//! the token budget fitted. Extractors run **from the plan** and refuse an encoder output whose shape
//! disagrees with it, so the plan's geometry is the artifact's geometry. The one value the plan
//! cannot know without latents is how many near-duplicate frames the budget fit drops: when the
//! fit applies, the planned frame count is an upper bound and [`RefModPlan::exact`] is `false`.

use serde::{Deserialize, Serialize};

use super::artifact::RefModKind;
use super::math::{
    aspect_grid, ensure_min_size, linspace_indices, resize_target_short_edge, snap_causal_4k1,
    snap_clip_17k5, token_count,
};
use super::media::{
    RefModMaskLayout, RefModMediaKind, RefModSourceInfo, REFMOD_MAX_REQUEST_PIXELS,
    REFMOD_MAX_SOURCES, REFMOD_MAX_SOURCE_EDGE, REFMOD_MAX_SOURCE_PIXELS, REFMOD_MAX_VIDEO_FRAMES,
};
use super::recipe::{auto_tags, RefModCanvas, RefModConcept, RefModCrop, RefModFrameSnap};
use super::{
    RefModError, RefModMode, RefModRecipe, REFMOD_LATENT_CHANNELS, REFMOD_MAX_TOKENS,
    REFMOD_SPATIAL_PATCH,
};

/// `nodes._ensure_min_size`'s floor: a source below it is upscaled so the VAE's tiled encode never
/// sees a sliver tile.
pub const REFMOD_MIN_SOURCE_EDGE: u32 = 320;

/// The encoder geometry a plan derives latent shapes from: the VAE's spatial compression and its
/// temporal clip grid. Each extractor builds it from its loaded VAE config; SceneWorks previews
/// with [`RefModEncoderGeometry::MINIMAX_H3`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModEncoderGeometry {
    /// Pixels per latent cell on each spatial axis.
    pub spatial_factor: u32,
    /// Pixel frames per encoded clip (a longer video is padded to whole clips).
    pub clip_length: u32,
    /// Latent frames each clip encodes to.
    pub latents_per_clip: u32,
    /// Latent frames dropped from the encoded tail of a multi-frame video.
    pub token_drop: u32,
}

impl RefModEncoderGeometry {
    /// The shipped MiniMax-H3 video VAE: 16x spatial, 17-frame clips of 5 latent frames, 3 dropped
    /// (`T_lat = 5·ceil(T/17) − 3`; a single frame encodes to one latent frame).
    pub const MINIMAX_H3: Self = Self {
        spatial_factor: 16,
        clip_length: 17,
        latents_per_clip: 5,
        token_drop: 3,
    };

    /// Latent frames `pixel_frames` encode to: one for a single frame, else
    /// `latents_per_clip · ceil(pixel_frames / clip_length) − token_drop`.
    pub fn latent_frames(&self, pixel_frames: usize) -> usize {
        if pixel_frames <= 1 {
            return 1;
        }
        pixel_frames.div_ceil(self.clip_length as usize) * self.latents_per_clip as usize
            - self.token_drop as usize
    }

    /// How the VAE encodes `pixel_frames` frames, clip by clip: one span per clip of
    /// `clip_length` frames, the last one padded by repeating its final frame (`pad` copies), and
    /// [`Self::token_drop`] latent frames dropped from the encoded tail. A single frame is one
    /// unpadded span with no drop (the VAE's `T == 1` path). Encoding the spans one at a time and
    /// concatenating their latents is identical to one whole-clip encode: the H3 VAE pads the
    /// whole input to whole clips by repeating its last frame and encodes each clip independently
    /// (`encode` / `encode_clip`), so only the last clip ever carries padding.
    ///
    /// [`Self::token_drop`]: RefModEncoderGeometry::token_drop
    pub fn clip_spans(&self, pixel_frames: usize) -> Vec<RefModClipSpan> {
        if pixel_frames <= 1 {
            return vec![RefModClipSpan {
                start: 0,
                end: pixel_frames,
                pad: 0,
            }];
        }
        let clip = self.clip_length as usize;
        (0..pixel_frames.div_ceil(clip))
            .map(|i| {
                let start = i * clip;
                let end = (start + clip).min(pixel_frames);
                RefModClipSpan {
                    start,
                    end,
                    pad: clip - (end - start),
                }
            })
            .collect()
    }

    /// Latent frames dropped from the encoded tail of `pixel_frames` frames (`0` for one frame).
    pub fn tail_drop(&self, pixel_frames: usize) -> usize {
        if pixel_frames <= 1 {
            0
        } else {
            self.token_drop as usize
        }
    }

    /// Check the geometry is usable.
    pub fn validate(&self) -> Result<(), RefModError> {
        if self.spatial_factor == 0
            || self.clip_length == 0
            || self.latents_per_clip == 0
            || self.token_drop >= self.latents_per_clip
        {
            return Err(RefModError::Recipe(format!(
                "encoder geometry {self:?} is unusable: every factor must be positive and the tail \
                 drop smaller than one clip's latent frames"
            )));
        }
        Ok(())
    }
}

/// One encoder clip of a source's planned frames: positions `start..end` of
/// [`RefModPlannedSource::frame_indices`], then `pad` repeats of the last of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModClipSpan {
    /// First planned-frame position.
    pub start: usize,
    /// One past the last planned-frame position.
    pub end: usize,
    /// Repeats of the last frame appended to fill the clip.
    pub pad: usize,
}

/// One ordered plan input: a probed source, or one the caller could not read.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum RefModPlanInput {
    /// A readable source.
    Media(RefModSourceInfo),
    /// A source that failed to load — excluded, as upstream's folder loader skips it.
    Unreadable {
        /// The caller's label.
        label: String,
        /// Why it could not be read.
        reason: String,
    },
}

/// An input the plan excluded.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModExclusion {
    /// Position in the caller's input list.
    pub input_index: usize,
    /// The caller's label.
    pub label: String,
    /// Why it is excluded.
    pub reason: String,
}

/// How a source is fitted to its resize target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RefModFit {
    /// Its own short-edge target (aspect kept up to the /32 rounding), no crop.
    Own,
    /// The shared canvas, cover-cropped about the centre.
    CenterCrop,
    /// The shared canvas, stretched.
    Stretch,
}

/// A crop box in source pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModCropBox {
    /// Left edge.
    pub x: u32,
    /// Top edge.
    pub y: u32,
    /// Width.
    pub width: u32,
    /// Height.
    pub height: u32,
}

/// ComfyUI `common_upscale(..., crop="center")`'s crop of a `width x height` source to the aspect of
/// `target_w x target_h` (Python `round`, half to even), or `None` when the aspects already match.
pub fn center_crop_box(
    width: u32,
    height: u32,
    target_w: u32,
    target_h: u32,
) -> Option<RefModCropBox> {
    let (ow, oh) = (f64::from(width), f64::from(height));
    let old_aspect = ow / oh;
    let new_aspect = f64::from(target_w) / f64::from(target_h);
    let (mut x, mut y) = (0u32, 0u32);
    if old_aspect > new_aspect {
        x = ((ow - ow * (new_aspect / old_aspect)) / 2.0).round_ties_even() as u32;
    } else if old_aspect < new_aspect {
        y = ((oh - oh * (old_aspect / new_aspect)) / 2.0).round_ties_even() as u32;
    }
    (x != 0 || y != 0).then(|| RefModCropBox {
        x,
        y,
        width: width.saturating_sub(2 * x).max(1),
        height: height.saturating_sub(2 * y).max(1),
    })
}

/// Every decision for one source.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModPlannedSource {
    /// Position in the caller's input list.
    pub input_index: usize,
    /// The caller's label.
    pub label: String,
    /// The kind the caller supplied.
    pub supplied_kind: RefModMediaKind,
    /// The kind it is treated as (a one-frame video is a still).
    pub kind: RefModMediaKind,
    /// Source width.
    pub source_width: u32,
    /// Source height.
    pub source_height: u32,
    /// Source frames.
    pub source_frames: usize,
    /// Source frame rate, for a video.
    pub fps: Option<f32>,
    /// The source frames encoded, in order (after sampling and the frame snap).
    pub frame_indices: Vec<usize>,
    /// Centre crop applied before the resize, in source pixels.
    pub crop: Option<RefModCropBox>,
    /// How the resize target was chosen.
    pub fit: RefModFit,
    /// Size after the resize (before the minimum-size floor).
    pub resize_width: u32,
    /// Height after the resize.
    pub resize_height: u32,
    /// Whether the 320 px floor upscaled it.
    pub min_size_upscaled: bool,
    /// Pixel width handed to the VAE.
    pub pixel_width: u32,
    /// Pixel height handed to the VAE.
    pub pixel_height: u32,
    /// The encoder's latent `[T, H, W]` for this source.
    pub encoded_latent: [usize; 3],
    /// The latent `[T, H, W]` this source contributes to the stack (pooled in training mode).
    pub stored_latent: [usize; 3],
    /// Whether a subject mask applies.
    pub masked: bool,
}

/// The whole plan. Serializes camelCase for SceneWorks' preview.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModPlan {
    /// The recipe that runs (validated; the name sanitized, tags trimmed).
    pub recipe: RefModRecipe,
    /// The encoder geometry planned against.
    pub encoder: RefModEncoderGeometry,
    /// The mask layout.
    pub mask: RefModMaskLayout,
    /// Included sources, in stack order.
    pub sources: Vec<RefModPlannedSource>,
    /// Excluded inputs, in input order.
    pub excluded: Vec<RefModExclusion>,
    /// The shared `encode` canvas `[width, height]`, when there is one.
    pub canvas: Option<[u32; 2]>,
    /// The training pool grid `[H, W]`.
    pub pool_grid: Option<[usize; 2]>,
    /// Sources treated as stills.
    pub image_count: usize,
    /// Sources treated as videos.
    pub video_count: usize,
    /// Latent frames after stacking, before the multiplier.
    pub stacked_frames: usize,
    /// Latent frames after the multiplier, before the budget fit.
    pub repeated_frames: usize,
    /// Tokens per latent frame, `(H/2)·(W/2)`.
    pub tokens_per_frame: usize,
    /// The budget applied.
    pub token_budget: usize,
    /// Whether the stack exceeds the budget (near-duplicates dropped, then evenly resampled).
    pub budget_fit: bool,
    /// The artifact latent `[24, T, H, W]` (`T` an upper bound when `budget_fit`).
    pub latent_shape: [usize; 4],
    /// Tokens the artifact injects (an upper bound when `budget_fit`).
    pub estimated_tokens: usize,
    /// Whether `latent_shape` / `estimated_tokens` are exact (no budget fit).
    pub exact: bool,
    /// Upstream's `kind` for the predicted frame count.
    pub kind: RefModKind,
    /// Upstream's `source` (`image` / `video` / `stack`).
    pub source: String,
    /// Upstream's `source_shape` (per-source encoded `TxHxW`, joined by `" +"`).
    pub source_shape: String,
    /// The metadata `tags` (upstream's auto tags, then the recipe's).
    pub tags: Vec<String>,
    /// Upstream's console notes that apply (ignored settings, trims, budget).
    pub warnings: Vec<String>,
}

impl RefModPlan {
    /// Upstream's `pool` metadata note for a final frame count `t`.
    pub fn pool_note(&self, t: usize) -> String {
        match (self.recipe.mode, self.pool_grid) {
            (RefModMode::Training, Some([gh, gw])) => format!("{t}x{gh}x{gw}"),
            _ => {
                let s = self.encoder.spatial_factor as usize;
                format!(
                    "full-res {}x{}px (short-edge cap {}px)",
                    self.latent_shape[3] * s,
                    self.latent_shape[2] * s,
                    self.recipe.short_edge
                )
            }
        }
    }
}

/// Plan an extraction (see the module docs). Pure: reads no file, loads no weight.
///
/// **Source order is the caller's order** (SW-6062): `inputs` are stacked along time exactly as
/// listed, so an explicit ordered list (SceneWorks' sources) keeps the order the user chose.
/// Upstream's extract node concatenates its image slots before its video slots, then a folder
/// bundle (`nodes:1296-1318`), and its folder loader lists a directory's images before its videos,
/// each group sorted by name (`nodes:1055`, `nodes:1068`). This port applies that ordering only to
/// a folder listing ([`super::media::plan_folder`]), where it is upstream's behaviour for the same
/// input; an explicit list is never reordered.
pub fn plan_extraction(
    inputs: &[RefModPlanInput],
    mask: RefModMaskLayout,
    recipe: &RefModRecipe,
    encoder: RefModEncoderGeometry,
) -> Result<RefModPlan, RefModError> {
    recipe.validate()?;
    encoder.validate()?;
    let mut effective = recipe.clone();
    effective.name = recipe.sanitized_name()?;
    effective.tags = recipe.user_tags();
    let recipe = effective;

    let mut excluded = Vec::new();
    let mut decoded_total = 0u64;
    let mut infos: Vec<(usize, &RefModSourceInfo)> = Vec::new();
    for (i, input) in inputs.iter().enumerate() {
        match input {
            RefModPlanInput::Unreadable { label, reason } => excluded.push(RefModExclusion {
                input_index: i,
                label: label.clone(),
                reason: format!("unreadable: {reason}"),
            }),
            RefModPlanInput::Media(info) => {
                if info.width == 0 || info.height == 0 || info.frames == 0 {
                    return Err(RefModError::Recipe(format!(
                        "source {i} ({:?}) is {}x{} with {} frames — an empty source; check the \
                         image/video",
                        info.label, info.width, info.height, info.frames
                    )));
                }
                if info.width > REFMOD_MAX_SOURCE_EDGE || info.height > REFMOD_MAX_SOURCE_EDGE {
                    return Err(RefModError::Recipe(format!(
                        "source {i} ({:?}) is {}x{}; sides above {REFMOD_MAX_SOURCE_EDGE} px are \
                         refused — downscale it first",
                        info.label, info.width, info.height
                    )));
                }
                let decoded = info.frames as u64 * u64::from(info.width) * u64::from(info.height);
                if decoded > REFMOD_MAX_SOURCE_PIXELS {
                    return Err(RefModError::PixelBudget {
                        scope: format!("source {i} ({:?}) as decoded", info.label),
                        pixels: decoded,
                        max: REFMOD_MAX_SOURCE_PIXELS,
                    });
                }
                decoded_total += decoded;
                if info.frames > REFMOD_MAX_VIDEO_FRAMES {
                    return Err(RefModError::Recipe(format!(
                        "source {i} ({:?}) has {} frames, above the {REFMOD_MAX_VIDEO_FRAMES}-frame \
                         bound — decode it with fewer frames",
                        info.label, info.frames
                    )));
                }
                if let Some(fps) = info.fps {
                    if !fps.is_finite() || fps <= 0.0 {
                        return Err(RefModError::Recipe(format!(
                            "source {i} ({:?}) has frame rate {fps}; a video needs a finite, \
                             positive fps",
                            info.label
                        )));
                    }
                }
                infos.push((i, info));
            }
        }
    }
    if infos.is_empty() {
        return Err(RefModError::Recipe(if excluded.is_empty() {
            "a RefMod needs at least one source image or video".into()
        } else {
            format!(
                "none of the {} sources could be read — a RefMod needs at least one readable \
                 image or video",
                excluded.len()
            )
        }));
    }
    if decoded_total > REFMOD_MAX_REQUEST_PIXELS {
        return Err(RefModError::PixelBudget {
            scope: "the request's sources as decoded".into(),
            pixels: decoded_total,
            max: REFMOD_MAX_REQUEST_PIXELS,
        });
    }
    if infos.len() > REFMOD_MAX_SOURCES {
        return Err(RefModError::Recipe(format!(
            "{} sources exceeds the {REFMOD_MAX_SOURCES}-source bound",
            infos.len()
        )));
    }
    if let RefModMaskLayout::PerSource { count } = mask {
        if count != infos.len() {
            return Err(RefModError::Recipe(format!(
                "{count} masks for {} sources — supply one mask (it broadcasts to every source) \
                 or exactly one per source, in source order",
                infos.len()
            )));
        }
    }

    let mut warnings = Vec::new();
    let encode = recipe.mode == RefModMode::Encode;
    let (first_w, first_h) = (infos[0].1.width, infos[0].1.height);
    let canvas = match (encode, recipe.canvas) {
        (true, RefModCanvas::Fixed { width, height }) => Some((width, height)),
        (true, RefModCanvas::FirstSource) if infos.len() > 1 => Some(resize_target_short_edge(
            first_w,
            first_h,
            recipe.short_edge,
        )),
        _ => None,
    };
    let pool_grid = (!encode).then(|| {
        let (gh, gw) = aspect_grid(
            recipe.pool_h,
            recipe.pool_w,
            f64::from(first_h) / f64::from(first_w),
        );
        if (gh, gw) != (recipe.pool_h as usize, recipe.pool_w as usize) {
            warnings.push(format!(
                "pooled grid {}x{} -> {gh}x{gw} to match source aspect {first_w}x{first_h}",
                recipe.pool_h, recipe.pool_w
            ));
        }
        (gh, gw)
    });
    if recipe.concept_type == RefModConcept::Identity
        && !encode
        && recipe.pool_h.max(recipe.pool_w) < 16
    {
        warnings.push(format!(
            "concept 'identity' in training mode at a {}x{} grid: pooling averages away the detail \
             that carries a face — use mode 'encode' or a grid of 32x32 or more",
            recipe.pool_h, recipe.pool_w
        ));
    }
    if encode && recipe.refine_steps > 0 {
        warnings.push(format!(
            "refineSteps {} only applies to training mode — encode mode stores the actual encode, \
             so it is ignored",
            recipe.refine_steps
        ));
    }

    let spatial = encoder.spatial_factor;
    let mut sources = Vec::with_capacity(infos.len());
    let mut encoded_total = 0u64;
    for (input_index, info) in infos {
        // A video is a video iff it has more than one frame (`nodes:1330`); an image slot keeps
        // only frame 0 of whatever it was given (`nodes:1331`).
        let kind = if info.kind == RefModMediaKind::Video && info.frames > 1 {
            RefModMediaKind::Video
        } else {
            RefModMediaKind::Image
        };
        let label = &info.label;
        // A video keeps every frame, sampled in encode mode (`nodes:1380-1382`).
        let mut frame_indices: Vec<usize> = match kind {
            RefModMediaKind::Video if encode && (recipe.latent_frames as usize) < info.frames => {
                linspace_indices(info.frames, recipe.latent_frames as usize)
            }
            RefModMediaKind::Video => (0..info.frames).collect(),
            RefModMediaKind::Image => vec![0],
        };
        let (crop, fit, (rw, rh)) = match canvas {
            Some((cw, ch)) => match recipe.crop {
                RefModCrop::Center => (
                    center_crop_box(info.width, info.height, cw, ch),
                    RefModFit::CenterCrop,
                    (cw, ch),
                ),
                RefModCrop::Stretch => (None, RefModFit::Stretch, (cw, ch)),
            },
            None => (
                None,
                RefModFit::Own,
                resize_target_short_edge(info.width, info.height, recipe.short_edge),
            ),
        };
        let (pw, ph) = ensure_min_size(rw, rh, REFMOD_MIN_SOURCE_EDGE);
        if kind == RefModMediaKind::Video && frame_indices.len() > 1 {
            let n = frame_indices.len();
            let keep = match recipe.frame_snap {
                RefModFrameSnap::Causal4k1 => snap_causal_4k1(n),
                RefModFrameSnap::None => n,
                RefModFrameSnap::Clip17k5 => snap_clip_17k5(n).ok_or_else(|| {
                    RefModError::Recipe(format!(
                        "source {input_index} ({label:?}) keeps {n} frames; frameSnap \"clip17k5\" \
                         needs at least 5 — use frameSnap \"causal4k1\" or \"none\", or a longer \
                         video"
                    ))
                })?,
            };
            if keep != n {
                warnings.push(format!(
                    "source {input_index} ({label:?}): trimming {n} -> {keep} frames ({:?} frame \
                     snap)",
                    recipe.frame_snap
                ));
                frame_indices.truncate(keep);
            }
        }
        if !pw.is_multiple_of(spatial) || !ph.is_multiple_of(spatial) {
            return Err(RefModError::Recipe(format!(
                "source {input_index} ({label:?}) is prepared at {pw}x{ph} px, which the encoder's \
                 {spatial}x spatial factor does not divide"
            )));
        }
        let (lh, lw) = ((ph / spatial) as usize, (pw / spatial) as usize);
        let lt = encoder.latent_frames(frame_indices.len());
        let stored = match pool_grid {
            Some((gh, gw)) => {
                let pool_t = if kind == RefModMediaKind::Video {
                    (recipe.latent_frames as usize).min(lt)
                } else {
                    1
                };
                [pool_t, gh, gw]
            }
            None => [lt, lh, lw],
        };
        if !stored[1].is_multiple_of(REFMOD_SPATIAL_PATCH)
            || !stored[2].is_multiple_of(REFMOD_SPATIAL_PATCH)
        {
            return Err(RefModError::Recipe(format!(
                "source {input_index} ({label:?}) would store a {}x{} latent; the H3 DiT patches \
                 2x2, so both must be even — use a canvas or short edge that is a multiple of {}",
                stored[1],
                stored[2],
                2 * spatial
            )));
        }
        let encoded = frame_indices.len() as u64 * u64::from(pw) * u64::from(ph);
        if encoded > REFMOD_MAX_SOURCE_PIXELS {
            return Err(RefModError::PixelBudget {
                scope: format!("source {input_index} ({label:?}) as encoded"),
                pixels: encoded,
                max: REFMOD_MAX_SOURCE_PIXELS,
            });
        }
        encoded_total += encoded;
        sources.push(RefModPlannedSource {
            input_index,
            label: label.clone(),
            supplied_kind: info.kind,
            kind,
            source_width: info.width,
            source_height: info.height,
            source_frames: info.frames,
            fps: info.fps,
            frame_indices,
            crop,
            fit,
            resize_width: rw,
            resize_height: rh,
            min_size_upscaled: (pw, ph) != (rw, rh),
            pixel_width: pw,
            pixel_height: ph,
            encoded_latent: [lt, lh, lw],
            stored_latent: stored,
            masked: mask != RefModMaskLayout::None,
        });
    }

    if encoded_total > REFMOD_MAX_REQUEST_PIXELS {
        return Err(RefModError::PixelBudget {
            scope: "the request's sources as encoded".into(),
            pixels: encoded_total,
            max: REFMOD_MAX_REQUEST_PIXELS,
        });
    }
    let [_, h, w] = sources[0].stored_latent;
    if let Some(s) = sources
        .iter()
        .find(|s| s.stored_latent[1] != h || s.stored_latent[2] != w)
    {
        return Err(RefModError::Recipe(format!(
            "source {} ({:?}) stores a {}x{} latent but source 0 stores {h}x{w}; stacked sources \
             must share one latent size",
            s.input_index, s.label, s.stored_latent[1], s.stored_latent[2]
        )));
    }
    let per_frame = token_count(1, h, w);
    if per_frame > REFMOD_MAX_TOKENS {
        return Err(RefModError::Recipe(format!(
            "one latent frame is {h}x{w} = {per_frame} tokens, above the {REFMOD_MAX_TOKENS}-token \
             RefMod bound — lower shortEdge (or use a smaller canvas)"
        )));
    }
    let stacked: usize = sources.iter().map(|s| s.stored_latent[0]).sum();
    let repeated = stacked * recipe.multiplier as usize;
    let budget = recipe.token_budget();
    let budget_fit = per_frame.saturating_mul(repeated) > budget;
    let final_t = if budget_fit {
        repeated.min((budget / per_frame).max(1))
    } else {
        repeated
    };
    // Name the budget that applies: the recipe's cap, or — for upstream's "0 = no cap" — the
    // per-RefMod token bound this engine validates every artifact against.
    let budget_name = if recipe.max_tokens == 0 {
        format!("the {REFMOD_MAX_TOKENS}-token RefMod bound (maxTokens 0 = no cap of its own)")
    } else {
        format!("maxTokens {budget}")
    };
    if per_frame > budget {
        warnings.push(format!(
            "one latent frame ({per_frame} tokens) exceeds {budget_name}; one frame is kept"
        ));
    } else if budget_fit {
        warnings.push(format!(
            "{repeated} frames x {per_frame} tokens exceeds {budget_name}: near-duplicate frames \
             are dropped, then at most {final_t} frames are kept"
        ));
    }
    if canvas.is_none() && recipe.crop != RefModCrop::Center {
        warnings.push(format!(
            "crop {:?} has no effect: no shared canvas applies ({}), so every source is resized \
             onto its own short-edge target",
            recipe.crop,
            if encode {
                "a single source with canvas firstSource"
            } else {
                "training mode"
            }
        ));
    }
    let image_count = sources
        .iter()
        .filter(|s| s.kind == RefModMediaKind::Image)
        .count();
    let video_count = sources.len() - image_count;
    let source = if sources.len() > 1 {
        "stack"
    } else if video_count > 0 {
        "video"
    } else {
        "image"
    }
    .to_string();
    let source_shape = sources
        .iter()
        .map(|s| {
            let [t, h, w] = s.encoded_latent;
            format!("{t}x{h}x{w}")
        })
        .collect::<Vec<_>>()
        .join(" +");
    let mut tags = auto_tags(
        image_count,
        video_count,
        recipe.multiplier,
        (mask != RefModMaskLayout::None).then_some(recipe.background_retention),
    );
    tags.extend(recipe.tags.iter().cloned());

    Ok(RefModPlan {
        encoder,
        mask,
        canvas: canvas.map(|(w, h)| [w, h]),
        pool_grid: pool_grid.map(|(h, w)| [h, w]),
        image_count,
        video_count,
        stacked_frames: stacked,
        repeated_frames: repeated,
        tokens_per_frame: per_frame,
        token_budget: budget,
        budget_fit,
        latent_shape: [REFMOD_LATENT_CHANNELS, final_t, h, w],
        estimated_tokens: final_t * per_frame,
        exact: !budget_fit,
        kind: RefModKind::for_frames(final_t),
        source,
        source_shape,
        tags,
        warnings,
        sources,
        excluded,
        recipe,
    })
}
