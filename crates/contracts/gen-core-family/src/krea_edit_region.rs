//! Finishing a Krea 2 edit on the region it changes: where the edit is going, read from the model's
//! early prediction, and the paste-back into the source. Shared by the MLX and Candle providers
//! (SW-7694), which own the denoise loop and hand decoded pixels to this module.
//!
//! Ported from <https://github.com/BenDLH/comfyui-krea2-efficient-edit> (`region.py`, Apache-2.0);
//! see this crate's `NOTICE`. The thresholds are the reference's, in 0..255 levels and in pixels of
//! a frame of about one megapixel. A larger frame finds its region on a downscaled copy.
//!
//! Decoded pixels cross this boundary as RGB HWC `f32` in `0..=1`; the source is the RGB8 image the
//! edit received, already fitted to the output size.

use gen_core::imageops::{resize_bicubic_f32, resize_bilinear_f32};
use gen_core::{Error, Image, Result};

/// Blur applied to both pictures before they are compared.
const LEVEL_SIGMA: f32 = 6.0;
/// A pixel counts as changed above this level, or above [`CHANGED_MULTIPLE`] times the median change.
const CHANGED_FLOOR: f32 = 20.0;
const CHANGED_MULTIPLE: f32 = 2.5;
/// Openings that drop specks: a change must hold a square of this side to start a region.
const SEED_SIDE: usize = 41;
const SPECK_SIDE: usize = 5;
/// A small but strong change (glasses, a smile) starts a region from a smaller square.
const STRONG_FLOOR: f32 = 50.0;
const STRONG_MULTIPLE: f32 = 8.0;
const STRONG_SEED_SIDE: usize = 15;
/// Coverage above which a pixel of the quarter-size masks counts as set.
const COVERED: f32 = 100.0 / 255.0;

const BOX_PAD: usize = 96;
/// Box edges land on the DiT's token grid.
const BOX_GRID: usize = 16;
const BOX_MIN_SIDE: i64 = 256;
const FEATHER: usize = 32;

const DRIFT_LIMIT: f32 = 60.0 / 255.0;

/// A pixel rectangle; `x1` and `y1` are exclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegionBox {
    pub x0: usize,
    pub y0: usize,
    pub x1: usize,
    pub y1: usize,
}

impl RegionBox {
    pub fn width(&self) -> usize {
        self.x1 - self.x0
    }

    pub fn height(&self) -> usize {
        self.y1 - self.y0
    }

    /// Share of a `width × height` frame the box covers.
    pub fn frame_share(&self, width: usize, height: usize) -> f64 {
        (self.width() * self.height()) as f64 / (width * height) as f64
    }
}

/// Where an edit is going: the changed pixels and the padded box around them.
#[derive(Clone, Debug)]
pub struct EditRegion {
    pub bounds: RegionBox,
    /// Changed pixels of the whole frame, row-major.
    core: Vec<bool>,
    scale: usize,
}

/// Compare the early `prediction` with the `source` it edits. `None` when nothing changed.
pub fn find_edit_region(prediction: &[f32], source: &Image) -> Result<Option<EditRegion>> {
    let (width, height) = frame_size(source)?;
    check_rgb_len("prediction", prediction, width, height)?;
    let scale = region_scale(width, height);
    let reading = Reading::new(prediction, &unit_pixels(source), width, height, scale)?;
    let core = reading.changed(None)?;
    let Some(small) = box_around(&core, reading.width, reading.height) else {
        return Ok(None);
    };
    // An edge on the small copy's own edge is the frame's edge. Scaled up it can fall a few pixels
    // short, because the frame need not divide by the scale.
    let grow = |edge: usize, small_limit: usize, limit: usize| {
        if edge == small_limit {
            limit
        } else {
            edge * scale
        }
    };
    Ok(Some(EditRegion {
        bounds: RegionBox {
            x0: small.x0 * scale,
            y0: small.y0 * scale,
            x1: grow(small.x1, reading.width, width),
            y1: grow(small.y1, reading.height, height),
        },
        core: resize_nearest(&core, (reading.width, reading.height), (width, height)),
        scale,
    }))
}

/// Paste the finished `crop` (the size of `region.bounds`) into the source: tone-matched, with a
/// feathered border on every side that is not the frame's own edge. Pixels outside the box are the
/// source's bytes.
pub fn paste_edit_region(source: &Image, crop: &[f32], region: &EditRegion) -> Result<Image> {
    let (width, height) = frame_size(source)?;
    let RegionBox { x0, y0, x1, y1 } = region.bounds;
    if x0 >= x1 || y0 >= y1 || x1 > width || y1 > height || region.core.len() != width * height {
        return Err(Error::Msg(format!(
            "krea edit region: {:?} does not belong to a {width}x{height} source",
            region.bounds
        )));
    }
    let (crop_width, crop_height) = (region.bounds.width(), region.bounds.height());
    check_rgb_len("crop", crop, crop_width, crop_height)?;

    let mut source_crop = Vec::with_capacity(crop.len());
    let mut core_crop = Vec::with_capacity(crop_width * crop_height);
    for y in y0..y1 {
        let row = &source.pixels[(y * width + x0) * 3..(y * width + x1) * 3];
        source_crop.extend(row.iter().map(|&value| f32::from(value) / 255.0));
        core_crop.extend_from_slice(&region.core[y * width + x0..y * width + x1]);
    }
    let open = OpenSides {
        left: x0 > 0,
        top: y0 > 0,
        right: x1 < width,
        bottom: y1 < height,
    };
    let crop: Vec<f32> = crop.iter().map(|value| value.clamp(0.0, 1.0)).collect();
    let matched = tone_matched(
        crop,
        &source_crop,
        core_crop,
        (crop_width, crop_height),
        region.scale,
        open,
    )?;

    let across = feather_profile(x0, x1, width, region.scale);
    let down = feather_profile(y0, y1, height, region.scale);
    let mut pixels = source.pixels.clone();
    for (row, alpha_y) in down.iter().enumerate() {
        let start = ((y0 + row) * width + x0) * 3;
        for (column, alpha_x) in across.iter().enumerate() {
            let alpha = alpha_x * alpha_y;
            for channel in 0..3 {
                let at = (row * crop_width + column) * 3 + channel;
                let value = matched[at] * alpha + source_crop[at] * (1.0 - alpha);
                pixels[start + column * 3 + channel] =
                    (value.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    Ok(Image {
        width: source.width,
        height: source.height,
        pixels,
    })
}

/// How far a reference may be cropped to fill the target grid instead of leaving a thin margin.
const FILL_TOLERANCE: f64 = 0.08;

/// The resize a provider fits its edit references with, `(pixels, in_h, in_w, out_h, out_w)`:
/// `resize_lanczos_u8` or `resize_bicubic_u8` of `gen_core::imageops`.
pub type ReferenceResize = fn(&[u8], usize, usize, usize, usize) -> Result<Vec<f32>>;

/// The edit's source at the output size: with the provider's own `resize`, the pixels the model sees
/// and the paste-back keeps.
pub fn fit_source(
    source: &Image,
    width: u32,
    height: u32,
    resize: ReferenceResize,
) -> Result<Image> {
    let whole = (0, 0, source.width, source.height);
    resized(source, whole, width, height, resize)
}

/// Cut `bounds` out of `image`.
pub fn crop_image(image: &Image, bounds: &RegionBox) -> Result<Image> {
    let (width, height) = frame_size(image)?;
    if bounds.x0 >= bounds.x1 || bounds.y0 >= bounds.y1 || bounds.x1 > width || bounds.y1 > height {
        return Err(Error::Msg(format!(
            "krea edit region: {bounds:?} lies outside a {width}x{height} image"
        )));
    }
    let pixels = (bounds.y0..bounds.y1)
        .flat_map(|y| &image.pixels[(y * width + bounds.x0) * 3..(y * width + bounds.x1) * 3])
        .copied()
        .collect();
    Ok(Image {
        width: bounds.width() as u32,
        height: bounds.height() as u32,
        pixels,
    })
}

/// Fit a further reference inside a `width × height` region without stretching it. The result's
/// sides are multiples of 16 and no larger than the region's; the provider centres it on the
/// region's token grid. Port of the `fit` mode of <https://github.com/lbouaraba/comfyui-krea2edit>,
/// which matches how the edit LoRA was trained.
pub fn fit_reference(
    image: &Image,
    width: u32,
    height: u32,
    resize: ReferenceResize,
) -> Result<Image> {
    frame_size(image)?;
    let (from_w, from_h) = (f64::from(image.width), f64::from(image.height));
    let (to_w, to_h) = (f64::from(width), f64::from(height));
    let inside = (to_w / from_w).min(to_h / from_h);
    let fills = from_w * inside >= to_w * (1.0 - FILL_TOLERANCE)
        && from_h * inside >= to_h * (1.0 - FILL_TOLERANCE);
    let (scale, out_w, out_h) = if fills {
        ((to_w / from_w).max(to_h / from_h), width, height)
    } else {
        let snap = |side: f64, limit: u32| (side as u32 / 16 * 16).max(16).min(limit);
        (
            inside,
            snap(from_w * inside, width),
            snap(from_h * inside, height),
        )
    };
    let cut = |out: u32, side: u32| ((f64::from(out) / scale).round() as u32).clamp(1, side);
    let (cut_w, cut_h) = (cut(out_w, image.width), cut(out_h, image.height));
    let corner = ((image.width - cut_w) / 2, (image.height - cut_h) / 2);
    resized(
        image,
        (corner.0, corner.1, cut_w, cut_h),
        out_w,
        out_h,
        resize,
    )
}

/// The `(x, y, width, height)` part of `image`, resized.
fn resized(
    image: &Image,
    part: (u32, u32, u32, u32),
    width: u32,
    height: u32,
    resize: ReferenceResize,
) -> Result<Image> {
    frame_size(image)?;
    let (x, y, part_w, part_h) = (part.0 as usize, part.1 as usize, part.2, part.3);
    let bounds = RegionBox {
        x0: x,
        y0: y,
        x1: x + part_w as usize,
        y1: y + part_h as usize,
    };
    let cut = crop_image(image, &bounds)?;
    if (cut.width, cut.height) == (width, height) {
        return Ok(cut);
    }
    let pixels = resize(
        &cut.pixels,
        part_h as usize,
        part_w as usize,
        height as usize,
        width as usize,
    )?;
    Ok(Image {
        width,
        height,
        pixels: pixels.into_iter().map(|value| value as u8).collect(),
    })
}

fn frame_size(image: &Image) -> Result<(usize, usize)> {
    let (width, height) = (image.width as usize, image.height as usize);
    if width == 0 || height == 0 || image.pixels.len() != width * height * 3 {
        return Err(Error::Msg(format!(
            "krea edit region: source buffer {} is not {width}x{height} RGB",
            image.pixels.len()
        )));
    }
    Ok((width, height))
}

fn check_rgb_len(what: &str, pixels: &[f32], width: usize, height: usize) -> Result<()> {
    if pixels.len() != width * height * 3 {
        return Err(Error::Msg(format!(
            "krea edit region: {what} buffer {} is not {width}x{height} RGB",
            pixels.len()
        )));
    }
    Ok(())
}

/// RGB8 as `f32` in `0..=1`.
pub fn unit_pixels(image: &Image) -> Vec<f32> {
    image.pixels.iter().map(|&v| f32::from(v) / 255.0).collect()
}

/// How many times smaller than the frame the copy it is read on is.
fn region_scale(width: usize, height: usize) -> usize {
    let megapixels = (width * height) as f64 / (1024.0 * 1024.0);
    (megapixels.sqrt().round_ties_even() as usize).max(1)
}

/// How far each pixel moved from the source, on a copy `scale` times smaller.
struct Reading {
    level: Vec<f32>,
    width: usize,
    height: usize,
}

impl Reading {
    fn new(
        image: &[f32],
        source: &[f32],
        width: usize,
        height: usize,
        scale: usize,
    ) -> Result<Self> {
        let (small_width, small_height) = ((width / scale).max(1), (height / scale).max(1));
        let shrink = |pixels: &[f32]| -> Result<Vec<f32>> {
            let mut small = if scale > 1 {
                resize_bicubic_f32(pixels, height, width, small_height, small_width)?
            } else {
                pixels.to_vec()
            };
            small.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
            Ok(small)
        };
        let (image, source) = (shrink(image)?, shrink(source)?);
        let mut level = vec![0.0; small_width * small_height];
        for channel in 0..3 {
            let mut difference: Vec<f32> = image[channel..]
                .iter()
                .step_by(3)
                .zip(source[channel..].iter().step_by(3))
                .map(|(a, b)| a - b)
                .collect();
            gaussian(&mut difference, small_width, small_height, LEVEL_SIGMA);
            for (sum, value) in level.iter_mut().zip(difference) {
                *sum += value.abs() * (255.0 / 3.0);
            }
        }
        Ok(Self {
            level,
            width: small_width,
            height: small_height,
        })
    }

    /// The pixels an edit has moved away from the source.
    ///
    /// On a whole frame the threshold is set against the frame's median change, and a frame more
    /// than half changed is all region. A crop is mostly edit by design, so with `background`
    /// (where the picture is known to be left alone) it is set against the change there instead.
    fn changed(&self, background: Option<&[bool]>) -> Result<Vec<bool>> {
        let median = match background {
            None => {
                let moved = self.level.iter().filter(|&&v| v >= CHANGED_FLOOR).count();
                if moved * 2 > self.level.len() {
                    return Ok(vec![true; self.level.len()]);
                }
                median(self.level.clone())
            }
            Some(background) => median(selected(self.level.iter().copied(), background)),
        }
        .unwrap_or(0.0);
        let above = |limit: f32| -> Vec<bool> { self.level.iter().map(|&v| v >= limit).collect() };
        let open = |mask: &[bool], side| opened(mask, self.width, self.height, side);

        let over = above(CHANGED_FLOOR.max(CHANGED_MULTIPLE * median));
        let strong = above(STRONG_FLOOR.max(STRONG_MULTIPLE * median));
        let seeds = union(open(&over, SEED_SIDE), &open(&strong, STRONG_SEED_SIDE));
        let allowed = union(open(&over, SPECK_SIDE), &seeds);
        attached(&seeds, &allowed, self.width, self.height)
    }
}

fn union(mut a: Vec<bool>, b: &[bool]) -> Vec<bool> {
    a.iter_mut().zip(b).for_each(|(a, b)| *a |= b);
    a
}

fn selected(values: impl Iterator<Item = f32>, mask: &[bool]) -> Vec<f32> {
    values
        .zip(mask)
        .filter_map(|(value, &keep)| keep.then_some(value))
        .collect()
}

/// The lower median, as `torch.median` takes it.
fn median(mut values: Vec<f32>) -> Option<f32> {
    let middle = values.len().checked_sub(1)? / 2;
    Some(*values.select_nth_unstable_by(middle, f32::total_cmp).1)
}

/// Everything in `allowed` connected to a seed, worked out at quarter size.
fn attached(seeds: &[bool], allowed: &[bool], width: usize, height: usize) -> Result<Vec<bool>> {
    let (small_width, small_height) = ((width / 4).max(1), (height / 4).max(1));
    // The shared resize takes three channels; both masks ride in one pass.
    let stacked: Vec<f32> = seeds
        .iter()
        .zip(allowed)
        .flat_map(|(&seed, &allow)| [f32::from(seed), f32::from(allow), 0.0])
        .collect();
    let small = resize_bilinear_f32(&stacked, height, width, small_height, small_width)?;
    let allowed: Vec<bool> = small.chunks_exact(3).map(|p| p[1] > COVERED).collect();
    let mut reached: Vec<bool> = small
        .chunks_exact(3)
        .zip(&allowed)
        .map(|(p, &allow)| p[0] > COVERED && allow)
        .collect();
    let mut pending: Vec<usize> = (0..reached.len()).filter(|&at| reached[at]).collect();
    while let Some(at) = pending.pop() {
        let (x, y) = (at % small_width, at / small_width);
        for ny in y.saturating_sub(1)..=(y + 1).min(small_height - 1) {
            for nx in x.saturating_sub(1)..=(x + 1).min(small_width - 1) {
                let next = ny * small_width + nx;
                if allowed[next] && !reached[next] {
                    reached[next] = true;
                    pending.push(next);
                }
            }
        }
    }
    Ok(resize_nearest(
        &reached,
        (small_width, small_height),
        (width, height),
    ))
}

fn resize_nearest(mask: &[bool], from: (usize, usize), to: (usize, usize)) -> Vec<bool> {
    if from == to {
        return mask.to_vec();
    }
    let mut out = Vec::with_capacity(to.0 * to.1);
    for y in 0..to.1 {
        let row = y * from.1 / to.1 * from.0;
        out.extend((0..to.0).map(|x| mask[row + x * from.0 / to.0]));
    }
    out
}

/// Morphological opening with a `side × side` square; what lies outside the frame is ignored.
fn opened(mask: &[bool], width: usize, height: usize, side: usize) -> Vec<bool> {
    let inverted: Vec<bool> = mask.iter().map(|v| !v).collect();
    let eroded: Vec<bool> = dilated(&inverted, width, height, side)
        .iter()
        .map(|v| !v)
        .collect();
    dilated(&eroded, width, height, side)
}

/// Dilation with an odd `side × side` square, one axis at a time from running counts.
fn dilated(mask: &[bool], width: usize, height: usize, side: usize) -> Vec<bool> {
    let reach = side / 2;
    let mut across = vec![false; mask.len()];
    let mut counts = vec![0u32; width + 1];
    for (row, out) in mask.chunks_exact(width).zip(across.chunks_exact_mut(width)) {
        for (x, &set) in row.iter().enumerate() {
            counts[x + 1] = counts[x] + u32::from(set);
        }
        for (x, out) in out.iter_mut().enumerate() {
            *out = counts[(x + reach + 1).min(width)] > counts[x.saturating_sub(reach)];
        }
    }
    let mut out = vec![false; mask.len()];
    let mut counts = vec![0u32; (height + 1) * width];
    for y in 0..height {
        for x in 0..width {
            counts[(y + 1) * width + x] = counts[y * width + x] + u32::from(across[y * width + x]);
        }
    }
    for (y, out) in out.chunks_exact_mut(width).enumerate() {
        let low = y.saturating_sub(reach) * width;
        let high = (y + reach + 1).min(height) * width;
        for (x, out) in out.iter_mut().enumerate() {
            *out = counts[high + x] > counts[low + x];
        }
    }
    out
}

/// The changed pixels' bounding box, padded, at least [`BOX_MIN_SIDE`] a side and on the grid.
fn box_around(core: &[bool], width: usize, height: usize) -> Option<RegionBox> {
    let (mut left, mut right) = (usize::MAX, 0);
    let (mut top, mut bottom) = (usize::MAX, 0);
    for (y, row) in core.chunks_exact(width).enumerate() {
        let Some(first) = row.iter().position(|&set| set) else {
            continue;
        };
        let last = row.iter().rposition(|&set| set).unwrap_or(first);
        left = left.min(first);
        right = right.max(last);
        top = top.min(y);
        bottom = y;
    }
    if left == usize::MAX {
        return None;
    }
    let span = |low: usize, high: usize, limit: usize| {
        let (mut low, mut high) = (low as i64 - BOX_PAD as i64, (high + 1 + BOX_PAD) as i64);
        let short = BOX_MIN_SIDE - (high - low);
        if short > 0 {
            low -= short / 2;
            high += (short + 1) / 2;
        }
        let low = low.max(0) as usize / BOX_GRID * BOX_GRID;
        let high = (high as usize).div_ceil(BOX_GRID) * BOX_GRID;
        (low, high.min(limit))
    };
    let (x0, x1) = span(left, right, width);
    let (y0, y1) = span(top, bottom, height);
    Some(RegionBox { x0, y0, x1, y1 })
}

/// The sides of the crop that meet the source, as opposed to the frame's own edge.
#[derive(Clone, Copy)]
struct OpenSides {
    left: bool,
    top: bool,
    right: bool,
    bottom: bool,
}

/// The crop brought back to the source's tone, measured where the edit left the picture alone.
///
/// First one median offset per channel for the whole crop. Then, near the open sides, the local
/// drift that is left, so a flat area (sky, a wall) meets the source without a step; that correction
/// fades out [`BOX_PAD`] pixels in, before it reaches what the edit drew. A correction spread over
/// the whole crop would smear the edit's own light (shadows, bounce) across it. The early region can
/// miss part of what the finished crop drew, so that counts as edited too.
fn tone_matched(
    mut crop: Vec<f32>,
    source_crop: &[f32],
    core: Vec<bool>,
    (width, height): (usize, usize),
    scale: usize,
    open: OpenSides,
) -> Result<Vec<f32>> {
    let reading = Reading::new(&crop, source_crop, width, height, scale)?;
    let background = untouched(&core, (width, height), (reading.width, reading.height));
    let edited = reading.changed(Some(&background))?;
    let edited = resize_nearest(&edited, (reading.width, reading.height), (width, height));
    let mut near_edit: Vec<f32> = union(core, &edited)
        .iter()
        .map(|&set| if set { 255.0 } else { 0.0 })
        .collect();
    gaussian(&mut near_edit, width, height, 12.0 * scale as f32);
    let kept: Vec<bool> = near_edit.iter().map(|&v| v <= 8.0).collect();
    if (kept.iter().filter(|&&v| v).count() as f64) < 0.05 * kept.len() as f64 {
        return Ok(crop);
    }

    let mut support: Vec<f32> = kept.iter().map(|&v| f32::from(v)).collect();
    let sigma = 24.0 * scale as f32;
    let any_open = open.left || open.top || open.right || open.bottom;
    if any_open {
        gaussian(&mut support, width, height, sigma);
    }
    let across = border_distance(width, open.left, open.right);
    let down = border_distance(height, open.top, open.bottom);
    let reach = (BOX_PAD * scale) as f32;
    for channel in 0..3 {
        let drift: Vec<f32> = crop[channel..]
            .iter()
            .step_by(3)
            .zip(source_crop[channel..].iter().step_by(3))
            .map(|(a, b)| (a - b).clamp(-DRIFT_LIMIT, DRIFT_LIMIT))
            .collect();
        let offset = median(selected(drift.iter().copied(), &kept)).unwrap_or(0.0);
        crop[channel..]
            .iter_mut()
            .step_by(3)
            .for_each(|v| *v -= offset);
        if !any_open {
            continue;
        }
        let mut local: Vec<f32> = drift
            .iter()
            .zip(&kept)
            .map(|(&drift, &keep)| if keep { drift - offset } else { 0.0 })
            .collect();
        gaussian(&mut local, width, height, sigma);
        for (at, value) in crop[channel..].iter_mut().step_by(3).enumerate() {
            let distance = across[at % width].min(down[at / width]);
            if distance >= reach {
                continue;
            }
            let ramp = 0.5 - 0.5 * (std::f32::consts::PI * (1.0 - distance / reach)).cos();
            let confidence = (support[at] / 0.3).clamp(0.0, 1.0);
            *value -= local[at] / support[at].max(1e-3) * ramp * confidence;
        }
    }
    Ok(crop)
}

/// Pixels of the smaller copy that lie almost wholly outside `core` (`torch`'s `area` resize).
fn untouched(core: &[bool], from: (usize, usize), to: (usize, usize)) -> Vec<bool> {
    let mut out = Vec::with_capacity(to.0 * to.1);
    for y in 0..to.1 {
        let rows = y * from.1 / to.1..((y + 1) * from.1).div_ceil(to.1);
        for x in 0..to.0 {
            let columns = x * from.0 / to.0..((x + 1) * from.0).div_ceil(to.0);
            let area = rows.len() * columns.len();
            let edited: usize = rows
                .clone()
                .map(|row| {
                    let row = &core[row * from.0..][columns.clone()];
                    row.iter().filter(|&&set| set).count()
                })
                .sum();
            out.push((area - edited) as f64 > 0.99 * area as f64);
        }
    }
    out
}

/// Distance of each position to the nearest open side of its axis.
fn border_distance(length: usize, low_open: bool, high_open: bool) -> Vec<f32> {
    let distance = |open: bool, value: usize| if open { value as f32 } else { f32::INFINITY };
    (0..length)
        .map(|at| distance(low_open, at).min(distance(high_open, length - 1 - at)))
        .collect()
}

/// One axis of the paste mask over `low..high`: 1 inside, fading over the outer [`FEATHER`] pixels.
/// A side on the frame's own edge does not fade. The mask is the product of its two axes.
fn feather_profile(low: usize, high: usize, limit: usize, scale: usize) -> Vec<f32> {
    let span = FEATHER * scale;
    let inset = span / 2;
    let solid =
        if low > 0 { low + inset } else { 0 }..if high < limit { high - inset } else { limit };
    let mut profile: Vec<f32> = (0..limit)
        .map(|at| f32::from(solid.contains(&at)))
        .collect();
    gaussian(&mut profile, limit, 1, span as f32 / 5.0);
    profile[low..high].to_vec()
}

/// Separable Gaussian blur of one plane, cut at three sigma, with the edge pixels repeated.
fn gaussian(plane: &mut [f32], width: usize, height: usize, sigma: f32) {
    let radius = ((3.0 * sigma).ceil() as usize).max(1);
    let mut kernel: Vec<f32> = (0..=2 * radius)
        .map(|at| {
            let offset = at as f32 - radius as f32;
            (-(offset * offset) / (2.0 * sigma * sigma)).exp()
        })
        .collect();
    let sum: f32 = kernel.iter().sum();
    kernel.iter_mut().for_each(|weight| *weight /= sum);

    let mut padded = vec![0.0f32; width + 2 * radius];
    for row in plane.chunks_exact_mut(width) {
        padded[..radius].fill(row[0]);
        padded[radius..radius + width].copy_from_slice(row);
        padded[radius + width..].fill(row[width - 1]);
        row.fill(0.0);
        for (at, &weight) in kernel.iter().enumerate() {
            add_scaled(row, &padded[at..at + width], weight);
        }
    }
    if height == 1 {
        return;
    }
    let across = plane.to_vec();
    for (y, row) in plane.chunks_exact_mut(width).enumerate() {
        row.fill(0.0);
        for (at, &weight) in kernel.iter().enumerate() {
            let from = (y + at).saturating_sub(radius).min(height - 1);
            add_scaled(row, &across[from * width..(from + 1) * width], weight);
        }
    }
}

fn add_scaled(out: &mut [f32], values: &[f32], weight: f32) {
    for (out, value) in out.iter_mut().zip(values) {
        *out += value * weight;
    }
}

#[cfg(test)]
mod tests;
