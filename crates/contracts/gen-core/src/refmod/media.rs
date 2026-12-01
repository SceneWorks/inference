//! RefMod extraction **inputs** (SW-6057): the ordered media items an extraction encodes, subject
//! masks, and upstream's folder expansion as a pure helper.
//!
//! # Media items
//!
//! An extraction takes an **ordered** list of [`RefModSource`]s — stills, decoded videos and decoded
//! GIFs — and stacks their latents along time in that order (upstream: image slots, then video
//! slots, then the folder bundle, `nodes:1297-1324`; SceneWorks passes its own order). Each item is
//! one of:
//!
//! * [`RefModMedia::Image`] — one still (an upstream image slot keeps only frame 0 of whatever it
//!   was given, so a caller passes the first frame);
//! * [`RefModMedia::Video`] — decoded frames plus their frame rate; a decoded animated GIF is a
//!   video. Upstream classifies a source as a video **iff it has more than one frame**
//!   (`nodes:1330`), so a one-frame video is treated as a still. The frame rate is carried for the
//!   plan and the record; upstream samples frames by index and never reads it.
//!
//! # Masks
//!
//! Upstream takes one subject mask that broadcasts to every source, or one mask per source in
//! source order (`nodes:1356-1364`) — [`RefModMaskInput`].
//!
//! # Folders
//!
//! [`plan_folder`] reproduces upstream's `MiniMaxH3RefModFolderLoader` selection (`nodes:1065-1097`,
//! `common:26-137`) over a directory listing the caller reads — so SceneWorks expands a folder
//! exactly as upstream does without the engine touching the filesystem: top-level regular files
//! only, sorted by name (code-point order, Python's `sorted(os.listdir(...))`), images
//! (`.png .jpg .jpeg .webp .bmp .gif`, case-insensitive) first, then videos
//! (`.mp4 .webm .mov .mkv .avi .m4v`), truncated to `max_items`. The load-time caps upstream applies
//! while decoding are [`folder_image_size`] and [`folder_video_frame_indices`]. A file that then
//! fails to decode is **skipped** upstream; SceneWorks reports it to [`super::plan_extraction`] as
//! [`super::RefModPlanInput::Unreadable`] and it appears in the plan's exclusions.
//!
//! **GIFs.** Upstream's folder loader opens a `.gif` with PIL and converts it to RGB, which keeps
//! **only the first frame** ([`RefModFolderOptions::gif_frames`] = [`RefModGifFrames::First`]).
//! Through the media API a decoded GIF is a [`RefModMedia::Video`]; a caller who wants GIF motion
//! from a folder chooses [`RefModGifFrames::All`].

use serde::{Deserialize, Serialize};

use super::RefModError;
use crate::media::Image;

/// Port decision: the most source items one extraction accepts (upstream's folder loader tops out
/// at 256 items).
pub const REFMOD_MAX_SOURCES: usize = 256;
/// Port decision: the most decoded frames one video source may carry (upstream's folder loader
/// `max_frames` widget tops out at 4800, `nodes:1052`).
pub const REFMOD_MAX_VIDEO_FRAMES: usize = 4800;
/// Port decision: the longest source side, in pixels, an extraction accepts.
pub const REFMOD_MAX_SOURCE_EDGE: u32 = 16_384;
/// Port decision: the most pixel-frames (`frames · width · height`) one source may carry — both as
/// decoded (what the caller holds in memory) and as handed to the VAE after resizing. 2^30 is 240
/// frames of 2048 x 2048, ~3 GiB of RGB8; the encoded latent of that volume is ~120 MB of f32.
pub const REFMOD_MAX_SOURCE_PIXELS: u64 = 1 << 30;
/// Port decision: the most pixel-frames one extraction may carry over all its sources, decoded and
/// as encoded.
pub const REFMOD_MAX_REQUEST_PIXELS: u64 = 1 << 32;
/// Upstream's folder image extensions (`common:10`).
pub const REFMOD_FOLDER_IMAGE_EXTENSIONS: [&str; 6] =
    [".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"];
/// Upstream's folder video extensions (`common:11`).
pub const REFMOD_FOLDER_VIDEO_EXTENSIONS: [&str; 6] =
    [".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"];

/// One decoded media item.
#[derive(Clone, Debug, PartialEq)]
pub enum RefModMedia {
    /// A still (RGB8).
    Image(Image),
    /// Decoded frames (RGB8, all one size) and their frame rate.
    Video {
        /// The frames, in time order.
        frames: Vec<Image>,
        /// Frames per second (finite, positive).
        fps: f32,
    },
}

/// What kind of item the caller supplied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RefModMediaKind {
    /// A still.
    Image,
    /// A video or animated image.
    Video,
}

/// One ordered extraction source.
#[derive(Clone, Debug, PartialEq)]
pub struct RefModSource {
    /// A caller label (file name, asset id) echoed in the plan and in errors.
    pub label: String,
    /// The decoded media.
    pub media: RefModMedia,
}

/// The geometry of one source — all [`super::plan_extraction`] needs, so a caller can plan from
/// probed dimensions before decoding anything.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModSourceInfo {
    /// The caller's label.
    pub label: String,
    /// Image or video, as supplied.
    pub kind: RefModMediaKind,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Frames (`1` for an image).
    pub frames: usize,
    /// Frame rate, for a video.
    pub fps: Option<f32>,
}

impl RefModSource {
    /// A still.
    pub fn image(label: impl Into<String>, image: Image) -> Self {
        Self {
            label: label.into(),
            media: RefModMedia::Image(image),
        }
    }

    /// A decoded video or animated image.
    pub fn video(label: impl Into<String>, frames: Vec<Image>, fps: f32) -> Self {
        Self {
            label: label.into(),
            media: RefModMedia::Video { frames, fps },
        }
    }

    /// The frames, in order (one for an image).
    pub fn frames(&self) -> &[Image] {
        match &self.media {
            RefModMedia::Image(i) => std::slice::from_ref(i),
            RefModMedia::Video { frames, .. } => frames,
        }
    }

    /// Check the decoded media: at least one frame, every frame a positive-extent RGB8 buffer of
    /// one size, a finite positive frame rate, and the frame bound.
    pub fn validate(&self, index: usize) -> Result<(), RefModError> {
        let frames = self.frames();
        let label = &self.label;
        let Some(first) = frames.first() else {
            return Err(RefModError::Recipe(format!(
                "source {index} ({label:?}) is a video with no frames — check the source video"
            )));
        };
        if frames.len() > REFMOD_MAX_VIDEO_FRAMES {
            return Err(RefModError::Recipe(format!(
                "source {index} ({label:?}) has {} frames, above the {REFMOD_MAX_VIDEO_FRAMES}-frame \
                 bound — decode it with fewer frames",
                frames.len()
            )));
        }
        if let RefModMedia::Video { fps, .. } = &self.media {
            if !fps.is_finite() || *fps <= 0.0 {
                return Err(RefModError::Recipe(format!(
                    "source {index} ({label:?}) has frame rate {fps}; a video needs a finite, \
                     positive fps"
                )));
            }
        }
        for (f, img) in frames.iter().enumerate() {
            let expected = img.width as usize * img.height as usize * 3;
            if img.width == 0 || img.height == 0 || img.pixels.len() != expected {
                return Err(RefModError::Recipe(format!(
                    "source {index} ({label:?}) frame {f} is {}x{} with {} bytes; an RGB8 frame \
                     needs a positive extent and {expected} bytes",
                    img.width,
                    img.height,
                    img.pixels.len()
                )));
            }
            if img.width > REFMOD_MAX_SOURCE_EDGE || img.height > REFMOD_MAX_SOURCE_EDGE {
                return Err(RefModError::Recipe(format!(
                    "source {index} ({label:?}) frame {f} is {}x{}; sides above \
                     {REFMOD_MAX_SOURCE_EDGE} px are refused — downscale it first",
                    img.width, img.height
                )));
            }
            if (img.width, img.height) != (first.width, first.height) {
                return Err(RefModError::Recipe(format!(
                    "source {index} ({label:?}) frame {f} is {}x{} but frame 0 is {}x{} — every \
                     frame of a video shares one size",
                    img.width, img.height, first.width, first.height
                )));
            }
        }
        Ok(())
    }

    /// The source's geometry for planning.
    pub fn info(&self) -> RefModSourceInfo {
        let frames = self.frames();
        let (width, height) = frames.first().map_or((0, 0), |f| (f.width, f.height));
        let (kind, fps) = match &self.media {
            RefModMedia::Image(_) => (RefModMediaKind::Image, None),
            RefModMedia::Video { fps, .. } => (RefModMediaKind::Video, Some(*fps)),
        };
        RefModSourceInfo {
            label: self.label.clone(),
            kind,
            width,
            height,
            frames: frames.len(),
            fps,
        }
    }
}

/// A single-frame subject mask: row-major `height x width` weights, `1` = keep, `0` = suppress
/// toward a blurred copy. Values are clamped to `0..=1` as upstream does; any size (it is resized
/// to each source's final pixel size).
#[derive(Clone, Debug, PartialEq)]
pub struct RefModMask {
    /// Width in mask pixels.
    pub width: u32,
    /// Height in mask pixels.
    pub height: u32,
    /// `width · height` weights.
    pub values: Vec<f32>,
}

impl RefModMask {
    /// Check the extent, length and finiteness.
    pub fn validate(&self, what: &str) -> Result<(), RefModError> {
        let expected = self.width as usize * self.height as usize;
        if self.width == 0 || self.height == 0 || self.values.len() != expected {
            return Err(RefModError::Recipe(format!(
                "{what} is {}x{} with {} values; a mask needs a positive extent and {expected} values",
                self.width,
                self.height,
                self.values.len()
            )));
        }
        if let Some(i) = self.values.iter().position(|v| !v.is_finite()) {
            return Err(RefModError::Recipe(format!(
                "{what} value {i} is {}; mask values must be finite",
                self.values[i]
            )));
        }
        Ok(())
    }
}

/// Upstream's mask input: one mask for every source, or one per source in source order.
#[derive(Clone, Debug, PartialEq)]
pub enum RefModMaskInput {
    /// One mask broadcast to every source.
    Broadcast(RefModMask),
    /// One mask per (included) source, in source order.
    PerSource(Vec<RefModMask>),
}

/// The mask layout a plan needs (no mask values).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase")]
pub enum RefModMaskLayout {
    /// No mask.
    #[default]
    None,
    /// One mask for every source.
    Broadcast,
    /// `count` masks, one per included source.
    PerSource {
        /// Number of masks supplied.
        count: usize,
    },
}

impl RefModMaskInput {
    /// The layout of this input.
    pub fn layout(&self) -> RefModMaskLayout {
        match self {
            Self::Broadcast(_) => RefModMaskLayout::Broadcast,
            Self::PerSource(m) => RefModMaskLayout::PerSource { count: m.len() },
        }
    }

    /// The mask for source `index`.
    pub fn mask_for(&self, index: usize) -> Option<&RefModMask> {
        match self {
            Self::Broadcast(m) => Some(m),
            Self::PerSource(m) => m.get(index),
        }
    }
}

/// What a folder loader does with an animated `.gif`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RefModGifFrames {
    /// Upstream: PIL keeps the first frame; the GIF is a still.
    #[default]
    First,
    /// Decode every frame; the GIF is a video (still listed among the images, as upstream orders it).
    All,
}

/// Upstream folder-loader controls (`nodes:1046-1056`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default, deny_unknown_fields)]
pub struct RefModFolderOptions {
    /// Most media files taken (1..=256, default 32).
    pub max_items: usize,
    /// Most frames decoded per video (2..=4800, default 240).
    pub max_frames: usize,
    /// Longest edge after the load-time downscale (256..=4096 in steps of 64, default 1024).
    pub max_edge: u32,
    /// GIF handling.
    pub gif_frames: RefModGifFrames,
}

impl Default for RefModFolderOptions {
    fn default() -> Self {
        Self {
            max_items: 32,
            max_frames: 240,
            max_edge: 1024,
            gif_frames: RefModGifFrames::First,
        }
    }
}

impl RefModFolderOptions {
    /// Check the widget ranges.
    pub fn validate(&self) -> Result<(), RefModError> {
        let checks: [(&str, usize, std::ops::RangeInclusive<usize>); 3] = [
            ("maxItems", self.max_items, 1..=REFMOD_MAX_SOURCES),
            ("maxFrames", self.max_frames, 2..=REFMOD_MAX_VIDEO_FRAMES),
            ("maxEdge", self.max_edge as usize, 256..=4096),
        ];
        for (field, v, range) in checks {
            if !range.contains(&v) {
                return Err(RefModError::Recipe(format!(
                    "folder {field} {v} must be within {}..={}",
                    range.start(),
                    range.end()
                )));
            }
        }
        if !self.max_edge.is_multiple_of(64) {
            return Err(RefModError::Recipe(format!(
                "folder maxEdge {} must be a multiple of 64 (upstream's widget step)",
                self.max_edge
            )));
        }
        Ok(())
    }
}

/// One directory entry the caller read (name only, no path).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModFolderEntry {
    /// File name.
    pub name: String,
    /// Whether it is a regular file (directories and other entries are skipped).
    pub is_file: bool,
}

/// One selected folder item, in extraction order.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModFolderItem {
    /// File name.
    pub name: String,
    /// How to decode it: a still (frame 0) or a video (all frames, capped).
    pub kind: RefModMediaKind,
    /// Whether it is a `.gif`.
    pub gif: bool,
}

/// Why a directory entry was not selected.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum RefModFolderSkipReason {
    /// Not a regular file.
    NotAFile,
    /// Not one of upstream's image/video extensions.
    UnsupportedExtension,
    /// Beyond `maxItems`.
    BeyondMaxItems,
}

/// A skipped directory entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModFolderSkip {
    /// File name.
    pub name: String,
    /// Why.
    pub reason: RefModFolderSkipReason,
}

/// [`plan_folder`]'s result.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefModFolderListing {
    /// Selected items, in extraction order.
    pub items: Vec<RefModFolderItem>,
    /// Entries not selected, with the reason.
    pub skipped: Vec<RefModFolderSkip>,
}

/// Python's `os.path.splitext(name)[1].lower()` — the last dot-suffix, ignoring leading dots.
fn extension(name: &str) -> String {
    let stem_start = name.len() - name.trim_start_matches('.').len();
    match name[stem_start..].rfind('.') {
        Some(i) => name[stem_start + i..].to_lowercase(),
        None => String::new(),
    }
}

/// Upstream's folder selection over a directory listing (see the module docs). Refuses a folder
/// with no selectable media, as upstream does.
pub fn plan_folder(
    entries: &[RefModFolderEntry],
    options: &RefModFolderOptions,
) -> Result<RefModFolderListing, RefModError> {
    options.validate()?;
    let mut sorted: Vec<&RefModFolderEntry> = entries.iter().collect();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));
    let (mut images, mut videos, mut skipped) = (Vec::new(), Vec::new(), Vec::new());
    for e in sorted {
        let ext = extension(&e.name);
        let skip = |reason| RefModFolderSkip {
            name: e.name.clone(),
            reason,
        };
        if !e.is_file {
            skipped.push(skip(RefModFolderSkipReason::NotAFile));
        } else if REFMOD_FOLDER_IMAGE_EXTENSIONS.contains(&ext.as_str()) {
            let gif = ext == ".gif";
            let kind = if gif && options.gif_frames == RefModGifFrames::All {
                RefModMediaKind::Video
            } else {
                RefModMediaKind::Image
            };
            images.push(RefModFolderItem {
                name: e.name.clone(),
                kind,
                gif,
            });
        } else if REFMOD_FOLDER_VIDEO_EXTENSIONS.contains(&ext.as_str()) {
            videos.push(RefModFolderItem {
                name: e.name.clone(),
                kind: RefModMediaKind::Video,
                gif: false,
            });
        } else {
            skipped.push(skip(RefModFolderSkipReason::UnsupportedExtension));
        }
    }
    let mut items = images;
    items.extend(videos);
    if items.is_empty() {
        return Err(RefModError::Recipe(
            "the folder has no images or videos (images: png/jpg/jpeg/webp/bmp/gif, videos: \
             mp4/webm/mov/mkv/avi/m4v)"
                .into(),
        ));
    }
    for over in items.split_off(items.len().min(options.max_items)) {
        skipped.push(RefModFolderSkip {
            name: over.name,
            reason: RefModFolderSkipReason::BeyondMaxItems,
        });
    }
    Ok(RefModFolderListing { items, skipped })
}

/// `common.load_image_file`'s load-time downscale: when the longest edge exceeds `max_edge`, both
/// sides scale by `max_edge / max(w, h)` and round half to even, floored at 1 (upstream resamples
/// with PIL Lanczos; video frames use OpenCV bilinear).
pub fn folder_image_size(width: u32, height: u32, max_edge: u32) -> (u32, u32) {
    let (w, h) = (f64::from(width), f64::from(height));
    let scale = (f64::from(max_edge) / w.max(h)).min(1.0);
    if scale >= 1.0 {
        return (width, height);
    }
    let side = |x: f64| ((x * scale).round_ties_even() as u32).max(1);
    (side(w), side(h))
}

/// `common.load_video_file`'s frame selection for a video of `total` frames: every frame when
/// `total <= max_frames`, else the distinct indices of `numpy.linspace(0, total − 1, max_frames)`
/// rounded half to even, ascending.
pub fn folder_video_frame_indices(total: usize, max_frames: usize) -> Vec<usize> {
    if total <= max_frames {
        return (0..total).collect();
    }
    let last = (total - 1) as f64;
    let step = last / (max_frames - 1) as f64;
    let mut idx: Vec<usize> = (0..max_frames)
        .map(|i| {
            let v = if i + 1 == max_frames {
                last
            } else {
                i as f64 * step
            };
            v.round_ties_even() as usize
        })
        .collect();
    idx.dedup();
    idx
}
