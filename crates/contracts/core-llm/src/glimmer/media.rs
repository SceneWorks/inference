use super::{check_positions, IMAGE_TOKEN_ID, VIDEO_TOKEN_ID};
use crate::vision_preprocess::{resize_lanczos_u8, PatchRows};
use crate::{Content, Error, ImageRef, Result, TextLlmRequest, Tokenizer};
use std::ops::Range;

pub const PATCH_SIZE: usize = 14;
pub const TEMPORAL_PATCH_SIZE: usize = 2;
pub const PATCH_FEATURES: usize = 3 * PATCH_SIZE * PATCH_SIZE * TEMPORAL_PATCH_SIZE;
pub const VISION_WINDOW: usize = 32;
pub const MAX_VIDEO_FRAMES: usize = 600;
pub const MAX_IMAGE_TOKENS: usize = 4096;
pub const MAX_VIDEO_FRAME_TOKENS: usize = 256;
pub const IMAGE_START: u32 = 200080;
pub const IMAGE_END: u32 = 200081;
pub const VIDEO_START: u32 = 200082;
pub const VIDEO_END: u32 = 200083;
pub const VIDEO_SEPARATOR: u32 = 200087;

/// For hosts sampling a decoded video. VideoRef already holds sampled frames,
/// so encoding it must keep the supplied timestamps and never resample it.
pub fn sample_frames(total: usize, fps: f64) -> Result<Vec<(usize, f32)>> {
    if total == 0 || !fps.is_finite() || fps <= 0. {
        return Err(Error::InvalidRequest(
            "invalid Glimmer video duration".into(),
        ));
    }
    let n = ((total as f64 * 2. / fps) as usize)
        .min(total)
        .clamp(2, MAX_VIDEO_FRAMES)
        / 2
        * 2;
    (0..n)
        .map(|i| {
            let index = ((i as u128 * (total - 1) as u128) / (n - 1) as u128) as usize;
            let timestamp = (index as f64 / fps) as f32;
            if !timestamp.is_finite() {
                return Err(Error::InvalidRequest(
                    "Glimmer video timestamp out of range".into(),
                ));
            }
            Ok((index, timestamp))
        })
        .collect()
}

/// One independent vision sequence, before optional 2×2 video pooling and
/// channel-major 2×2 pixel unshuffle. Coordinates are always (row, column).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub height: usize,
    pub width: usize,
    pub video: bool,
}

/// Publisher smart_resize uses min(set(product(...)), key=aspect_error).
/// Ties therefore follow 64-bit CPython's iteration order, including the
/// discarded zero-sized candidates. Four integer pairs fit in the initial
/// eight slots. Reproduce just this fixed case (CPython 3.12 tupleobject.c,
/// tuplehash and setobject.c, set_add_entry).
fn candidates(h: f64, w: f64) -> impl Iterator<Item = (usize, usize)> {
    const P5: u64 = 2_870_177_450_012_600_261;
    let mut slots = [None; 8];
    for rows in [h.floor() as usize, h.ceil() as usize] {
        for cols in [w.floor() as usize, w.ceil() as usize] {
            let mut hash = P5;
            for component in [rows, cols] {
                hash = hash
                    .wrapping_add((component as u64).wrapping_mul(14_029_467_366_897_019_727))
                    .rotate_left(31)
                    .wrapping_mul(11_400_714_785_074_694_791);
            }
            hash = hash.wrapping_add(2 ^ P5 ^ 3_527_539);
            if hash == u64::MAX {
                hash = 1_546_275_796;
            }
            let mut slot = (hash & 7) as usize;
            while slots[slot].is_some_and(|pair| pair != (rows, cols)) {
                hash >>= 5;
                slot = (5 * slot + 1 + (hash & 7) as usize) & 7;
            }
            slots[slot] = Some((rows, cols));
        }
    }
    slots.into_iter().flatten()
}

impl Grid {
    pub fn new(height: u32, width: u32, video: bool) -> Result<Self> {
        if height == 0 || width == 0 {
            return Err(Error::InvalidRequest("empty Glimmer media".into()));
        }
        let (merge, cap) = if video {
            (4, MAX_VIDEO_FRAME_TOKENS)
        } else {
            (2, MAX_IMAGE_TOKENS)
        };
        let tile = (PATCH_SIZE * merge) as f64;
        let (mut h, mut w) = (height as f64 / tile, width as f64 / tile);
        let ratio = w / h;
        if h * w > cap as f64 {
            h = (cap as f64 / ratio).sqrt();
            w = h * ratio;
        }
        let target = height as f64 / width as f64;
        let error = |(rows, cols): (usize, usize)| (rows as f64 / cols as f64 - target).abs();
        let (rows, cols) = candidates(h, w)
            .filter(|&(rows, cols)| rows > 0 && cols > 0 && rows * cols <= cap)
            .min_by(|&a, &b| error(a).total_cmp(&error(b)))
            .ok_or_else(|| {
                Error::InvalidRequest("Glimmer image aspect ratio exceeds token limit".into())
            })?;
        Ok(Self {
            height: rows * merge,
            width: cols * merge,
            video,
        })
    }

    pub fn tokens(self) -> usize {
        self.height * self.width / if self.video { 16 } else { 4 }
    }

    /// Bilinear 32×32 table indices and weights, align_corners=false with
    /// zero padding. Flatten in ij order. Vision RoPE uses columns then rows.
    pub fn positions(self) -> impl Iterator<Item = [(usize, f32); 4]> {
        fn axis(i: usize, len: usize) -> [(usize, f32); 2] {
            let x = (i as f32 + 0.5) * (VISION_WINDOW as f32 / len as f32) - 0.5;
            let floor = x.floor() as i32;
            let frac = x - floor as f32;
            [(floor, 1. - frac), (floor + 1, frac)].map(|(pos, weight)| {
                let clipped = pos.clamp(0, VISION_WINDOW as i32 - 1);
                (clipped as usize, if clipped == pos { weight } else { 0. })
            })
        }
        (0..self.height * self.width).map(move |index| {
            let rows = axis(index / self.width, self.height);
            let cols = axis(index % self.width, self.width);
            std::array::from_fn(|i| {
                (
                    rows[i / 2].0 * VISION_WINDOW + cols[i % 2].0,
                    rows[i / 2].1 * cols[i % 2].1,
                )
            })
        })
    }

    /// Gather positions for local attention. Each window is independent,
    /// including partial edge windows. Global attention spans this pair only.
    pub fn windows(self) -> impl Iterator<Item = Vec<usize>> {
        (0..self.height).step_by(VISION_WINDOW).flat_map(move |y| {
            (0..self.width).step_by(VISION_WINDOW).map(move |x| {
                (y..(y + VISION_WINDOW).min(self.height))
                    .flat_map(|row| {
                        (x..(x + VISION_WINDOW).min(self.width))
                            .map(move |col| row * self.width + col)
                    })
                    .collect()
            })
        })
    }
}

/// One image (duplicated) or video pair, borrowing the source pixels. Build
/// patches on demand so a long clip need not hold every resized frame at once.
#[derive(Debug)]
pub struct Media<'a> {
    pub grid: Grid,
    pub frames: [&'a ImageRef; 2],
    pub tokens: Range<usize>,
}
impl Media<'_> {
    /// Input order `[grid_h,grid_w,temporal,channel,patch_y,patch_x]`.
    pub fn patches(&self) -> Result<PatchRows> {
        let (h, w) = (self.grid.height, self.grid.width);
        let mut values = vec![0.; h * w * PATCH_FEATURES];
        for (t, frame) in self.frames.iter().enumerate() {
            let pixels = resize_lanczos_u8(
                &frame.pixels,
                frame.height as usize,
                frame.width as usize,
                h * PATCH_SIZE,
                w * PATCH_SIZE,
            )
            .map_err(|e| Error::InvalidRequest(e.to_string()))?;
            for (i, rgb) in pixels.chunks_exact(3).enumerate() {
                let (y, x) = (i / (w * PATCH_SIZE), i % (w * PATCH_SIZE));
                let start = (y / PATCH_SIZE * w + x / PATCH_SIZE) * PATCH_FEATURES;
                for (c, p) in rgb.iter().enumerate() {
                    let offset =
                        ((t * 3 + c) * PATCH_SIZE + y % PATCH_SIZE) * PATCH_SIZE + x % PATCH_SIZE;
                    let v = (p / 255. - 0.5) / 0.5;
                    values[start + offset] = if self.grid.video {
                        half::bf16::from_f32(v).to_f32()
                    } else {
                        v
                    };
                }
            }
        }
        Ok(PatchRows {
            values,
            rows: h * w,
            features: PATCH_FEATURES,
        })
    }
}

#[derive(Debug)]
pub struct Prompt<'a> {
    pub ids: Vec<u32>,
    pub media: Vec<Media<'a>>,
}
impl<'a> Prompt<'a> {
    fn insert(&mut self, frames: [&'a ImageRef; 2], video: bool) -> Result<()> {
        let first = frames[0];
        for frame in frames {
            if (frame.height, frame.width) != (first.height, first.width)
                || (frame.height as usize)
                    .checked_mul(frame.width as usize)
                    .and_then(|n| n.checked_mul(3))
                    != Some(frame.pixels.len())
            {
                return Err(Error::InvalidRequest(
                    "Glimmer inconsistent RGB frame".into(),
                ));
            }
        }
        let grid = Grid::new(first.height, first.width, video)?;
        let start = self.ids.len();
        check_positions(start, grid.tokens())?;
        self.ids.resize(
            start + grid.tokens(),
            if video {
                VIDEO_TOKEN_ID
            } else {
                IMAGE_TOKEN_ID
            },
        );
        self.media.push(Media {
            grid,
            frames,
            tokens: start..self.ids.len(),
        });
        Ok(())
    }

    pub(super) fn expand(
        req: &'a TextLlmRequest,
        tokenizer: &Tokenizer,
        ids: &[u32],
    ) -> Result<Self> {
        let mut parts = req
            .messages
            .iter()
            .flat_map(|m| &m.content)
            .filter(|c| c.is_image() || c.is_video());
        let mut out = Self {
            ids: Vec::with_capacity(ids.len()),
            media: Vec::new(),
        };
        let mismatch =
            || Error::InvalidRequest("Glimmer media placeholders disagree with attachments".into());
        for &id in ids {
            match id {
                IMAGE_TOKEN_ID => {
                    let Some(Content::Image(image)) = parts.next() else {
                        return Err(mismatch());
                    };
                    out.ids.push(IMAGE_START);
                    out.insert([image, image], false)?;
                    out.ids.push(IMAGE_END);
                }
                VIDEO_TOKEN_ID => {
                    let Some(Content::Video(video)) = parts.next() else {
                        return Err(mismatch());
                    };
                    video.validate().map_err(Error::InvalidRequest)?;
                    let first = &video.frames[0];
                    if video.len() > MAX_VIDEO_FRAMES
                        || video
                            .frames
                            .iter()
                            .any(|f| (f.height, f.width) != (first.height, first.width))
                    {
                        return Err(Error::InvalidRequest(
                            "Glimmer requires at most 600 uniformly sized video frames".into(),
                        ));
                    }
                    out.ids.push(VIDEO_START);
                    for (group, pair) in video.frames.chunks(2).enumerate() {
                        if group > 0 {
                            out.ids.push(VIDEO_SEPARATOR);
                        }
                        let time = video.timestamps[group * 2];
                        out.ids
                            .extend(tokenizer.encode(&format!("Time: {time:.1}s"), false)?);
                        out.insert([&pair[0], pair.get(1).unwrap_or(&pair[0])], true)?;
                    }
                    out.ids.push(VIDEO_END);
                }
                _ => out.ids.push(id),
            }
        }
        if parts.next().is_some() {
            return Err(mismatch());
        }
        check_positions(out.ids.len(), req.max_new_tokens as usize)?;
        Ok(out)
    }
}
