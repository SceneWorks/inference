//! Exact upstream host math and tiled execution driver for Kandinsky ImageSR 2.0.
//!
//! Mirrors `kandinsky_image_sr/{tiling.py,pipeline.py,image_processor.py}`:
//! - replicate right/bottom padding to `lq_tile`,
//! - boundary-aware Hanning window blending in F32,
//! - PyTorch-compatible non-antialiased bicubic upsampling (`align_corners=False`, Keys `a = -0.75`),
//! - chunked tile iteration with cooperative cancellation and per-chunk progress reporting.

use gen_core::media::Image;
use gen_core::runtime::{CancelFlag, Progress};
use gen_core::{Error, Result};

use crate::constants::MODEL_ID;
use crate::plan::{Dims, ImageSrPlan};

/// Convert an interleaved RGB8 [`Image`] to contiguous planar NCHW `[1, 3, H, W]` F32 in `[0, 1]`.
pub fn rgb8_to_nchw_f32(image: &Image) -> Result<Vec<f32>> {
    let w = image.width as usize;
    let h = image.height as usize;
    let expected = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(Image::CHANNELS))
        .ok_or_else(|| Error::Msg(format!("{MODEL_ID}: image byte count overflow")))?;
    if expected == 0 || image.pixels.len() != expected {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: a {w}x{h} RGB image needs {expected} bytes, got {}",
            image.pixels.len()
        )));
    }
    let plane = w * h;
    let mut out = vec![0.0f32; 3 * plane];
    for (idx, px) in image.pixels.chunks_exact(3).enumerate() {
        out[idx] = px[0] as f32 / 255.0;
        out[plane + idx] = px[1] as f32 / 255.0;
        out[2 * plane + idx] = px[2] as f32 / 255.0;
    }
    Ok(out)
}

/// Convert planar `[3, H, W]` F32 in `[0, 1]` to an interleaved RGB8 [`Image`], matching upstream
/// `tensor_to_pil`: `(v * 255.0).clamp(0.0, 255.0) as u8`.
pub fn nchw_f32_to_rgb8(nchw: &[f32], height: usize, width: usize) -> Result<Image> {
    let plane = height
        .checked_mul(width)
        .ok_or_else(|| Error::Msg(format!("{MODEL_ID}: output pixel count overflow")))?;
    let expected = plane
        .checked_mul(Image::CHANNELS)
        .ok_or_else(|| Error::Msg(format!("{MODEL_ID}: output element count overflow")))?;
    if plane == 0 || nchw.len() != expected {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: expected {expected} planar F32 elements for {width}x{height}, got {}",
            nchw.len()
        )));
    }
    let out_w = u32::try_from(width)
        .map_err(|_| Error::Msg(format!("{MODEL_ID}: output width {width} overflows u32")))?;
    let out_h = u32::try_from(height)
        .map_err(|_| Error::Msg(format!("{MODEL_ID}: output height {height} overflows u32")))?;
    let mut pixels = vec![0u8; expected];
    for idx in 0..plane {
        pixels[idx * 3] = (nchw[idx] * 255.0).clamp(0.0, 255.0) as u8;
        pixels[idx * 3 + 1] = (nchw[plane + idx] * 255.0).clamp(0.0, 255.0) as u8;
        pixels[idx * 3 + 2] = (nchw[2 * plane + idx] * 255.0).clamp(0.0, 255.0) as u8;
    }
    Ok(Image {
        width: out_w,
        height: out_h,
        pixels,
    })
}

/// Start offsets along one axis, matching upstream `tiling.py::tile_positions`.
///
/// Returns `[0]` when `length <= tile`; otherwise steps from `0` by `stride` while `< length - tile`
/// and appends `length - tile` flush with the far edge.
pub fn tile_positions(length: usize, tile: usize, stride: usize) -> Vec<usize> {
    if length <= tile {
        return vec![0];
    }
    let stride = stride.max(1);
    let mut positions: Vec<usize> = (0..(length - tile)).step_by(stride).collect();
    if positions.last().copied().unwrap_or(0) + tile < length {
        positions.push(length - tile);
    }
    positions
}

/// Replicate-pad a planar `[3, height, width]` F32 RGB image on the bottom and right so both
/// sides are at least `min_tile`, matching upstream `tiling.py::pad_to_min_tile`.
///
/// Returns `(padded_nchw, padded_height, padded_width)`.
pub fn pad_to_min_tile_rgb_f32(
    nchw: &[f32],
    height: usize,
    width: usize,
    min_tile: usize,
) -> Result<(Vec<f32>, usize, usize)> {
    let expected = height
        .checked_mul(width)
        .and_then(|px| px.checked_mul(Image::CHANNELS))
        .ok_or_else(|| Error::Msg(format!("{MODEL_ID}: pad input size overflow")))?;
    if height == 0 || width == 0 || nchw.len() != expected {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: pad_to_min_tile_rgb_f32 expected {expected} elements for non-empty \
             {width}x{height} RGB, got {}",
            nchw.len()
        )));
    }
    let padded_h = height.max(min_tile);
    let padded_w = width.max(min_tile);
    if padded_h == height && padded_w == width {
        return Ok((nchw.to_vec(), height, width));
    }
    let src_plane = height * width;
    let dst_plane = padded_h * padded_w;
    let mut out = vec![0.0f32; 3 * dst_plane];
    for c in 0..3 {
        let src = &nchw[c * src_plane..(c + 1) * src_plane];
        let dst = &mut out[c * dst_plane..(c + 1) * dst_plane];
        for y in 0..padded_h {
            let sy = y.min(height - 1);
            let src_row = &src[sy * width..(sy + 1) * width];
            let dst_row = &mut dst[y * padded_w..(y + 1) * padded_w];
            dst_row[..width].copy_from_slice(src_row);
            let last = src_row[width - 1];
            dst_row[width..].fill(last);
        }
    }
    Ok((out, padded_h, padded_w))
}

/// Keys cubic kernel (`|x| <= 1`, `a = -0.75`).
#[inline]
fn cubic1(x: f32) -> f32 {
    const A: f32 = -0.75;
    ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
}

/// Keys cubic kernel (`1 < |x| < 2`, `a = -0.75`).
#[inline]
fn cubic2(x: f32) -> f32 {
    const A: f32 = -0.75;
    ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
}

/// Precompute 4-tap Keys cubic (`a = -0.75`) indices and weights for one axis, matching PyTorch's
/// `F.interpolate(..., mode="bicubic", align_corners=False)`.
fn bicubic_axis_taps(in_size: usize, out_size: usize) -> Vec<([usize; 4], [f32; 4])> {
    let scale = (in_size as f64 / out_size as f64) as f32;
    let max_idx = (in_size - 1) as i64;
    (0..out_size)
        .map(|dst| {
            let src = scale * (dst as f32 + 0.5) - 0.5;
            let base = (src.floor() as i64).min(max_idx);
            let t = (src - base as f32).clamp(0.0, 1.0);
            let weights = [
                cubic2(t + 1.0),
                cubic1(t),
                cubic1(1.0 - t),
                cubic2((1.0 - t) + 1.0),
            ];
            let indices = [
                (base - 1).clamp(0, max_idx) as usize,
                base.clamp(0, max_idx) as usize,
                (base + 1).clamp(0, max_idx) as usize,
                (base + 2).clamp(0, max_idx) as usize,
            ];
            (indices, weights)
        })
        .collect()
}

/// Separable 2-pass (H then W) bicubic upsampling matching PyTorch
/// `F.interpolate(x, size=(out_h, out_w), mode="bicubic", align_corners=False).clamp(0.0, 1.0)`.
///
/// Uses Keys cubic (`a = -0.75`), half-pixel mapping `src = (dst + 0.5) * (in_size / out_size) - 0.5`,
/// edge-clamped indices, and clamps only the final output to `[0.0, 1.0]`.
pub fn bicubic_upsample_nchw(
    input: &[f32],
    batch: usize,
    channels: usize,
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> Result<Vec<f32>> {
    if batch == 0 || channels == 0 || in_h == 0 || in_w == 0 || out_h == 0 || out_w == 0 {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: bicubic_upsample_nchw requires all dimensions to be positive"
        )));
    }
    let planes = batch
        .checked_mul(channels)
        .ok_or_else(|| Error::Msg(format!("{MODEL_ID}: bicubic plane count overflow")))?;
    let in_plane = in_h
        .checked_mul(in_w)
        .ok_or_else(|| Error::Msg(format!("{MODEL_ID}: bicubic input plane overflow")))?;
    let in_total = planes
        .checked_mul(in_plane)
        .ok_or_else(|| Error::Msg(format!("{MODEL_ID}: bicubic input size overflow")))?;
    if input.len() != in_total {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: bicubic_upsample_nchw expected {in_total} elements, got {}",
            input.len()
        )));
    }
    let out_plane = out_h
        .checked_mul(out_w)
        .ok_or_else(|| Error::Msg(format!("{MODEL_ID}: bicubic output plane overflow")))?;
    let out_total = planes
        .checked_mul(out_plane)
        .ok_or_else(|| Error::Msg(format!("{MODEL_ID}: bicubic output size overflow")))?;

    if in_h == out_h && in_w == out_w {
        return Ok(input.iter().map(|&v| v.clamp(0.0, 1.0)).collect());
    }

    let y_taps = bicubic_axis_taps(in_h, out_h);
    let x_taps = bicubic_axis_taps(in_w, out_w);

    let mut out = vec![0.0f32; out_total];
    let mut tmp = vec![0.0f32; out_h * in_w];

    for p in 0..planes {
        let src_plane = &input[p * in_plane..(p + 1) * in_plane];
        let dst_plane = &mut out[p * out_plane..(p + 1) * out_plane];

        // Pass 1: vertical (H) interpolation -> [out_h, in_w] (unclamped to preserve cubic lobes).
        for (oy, (yi, yw)) in y_taps.iter().enumerate() {
            let r0 = &src_plane[yi[0] * in_w..(yi[0] + 1) * in_w];
            let r1 = &src_plane[yi[1] * in_w..(yi[1] + 1) * in_w];
            let r2 = &src_plane[yi[2] * in_w..(yi[2] + 1) * in_w];
            let r3 = &src_plane[yi[3] * in_w..(yi[3] + 1) * in_w];
            let tmp_row = &mut tmp[oy * in_w..(oy + 1) * in_w];
            for x in 0..in_w {
                tmp_row[x] = r0[x] * yw[0] + r1[x] * yw[1] + r2[x] * yw[2] + r3[x] * yw[3];
            }
        }

        // Pass 2: horizontal (W) interpolation -> [out_h, out_w], then clamp [0.0, 1.0].
        for oy in 0..out_h {
            let tmp_row = &tmp[oy * in_w..(oy + 1) * in_w];
            let dst_row = &mut dst_plane[oy * out_w..(oy + 1) * out_w];
            for (ox, (xi, xw)) in x_taps.iter().enumerate() {
                let v = tmp_row[xi[0]] * xw[0]
                    + tmp_row[xi[1]] * xw[1]
                    + tmp_row[xi[2]] * xw[2]
                    + tmp_row[xi[3]] * xw[3];
                dst_row[ox] = v.clamp(0.0, 1.0);
            }
        }
    }

    Ok(out)
}

/// 2D boundary-aware Hanning blend window of shape `[height, width]` (row-major F32),
/// matching upstream `tiling.py::boundary_aware_window`.
pub fn boundary_aware_window(
    height: usize,
    width: usize,
    top: bool,
    bottom: bool,
    left: bool,
    right: bool,
) -> Vec<f32> {
    if height == 0 || width == 0 {
        return Vec::new();
    }
    let mut wy: Vec<f32> = (0..height)
        .map(|i| {
            let angle = (2.0 * std::f32::consts::PI * (i as f32)) / (height as f32);
            0.5 - 0.5 * angle.cos()
        })
        .collect();
    let mut wx: Vec<f32> = (0..width)
        .map(|i| {
            let angle = (2.0 * std::f32::consts::PI * (i as f32)) / (width as f32);
            0.5 - 0.5 * angle.cos()
        })
        .collect();

    if top {
        wy[..height / 2].fill(1.0);
    }
    if bottom {
        wy[height / 2..].fill(1.0);
    }
    if left {
        wx[..width / 2].fill(1.0);
    }
    if right {
        wx[width / 2..].fill(1.0);
    }

    let mut out = Vec::with_capacity(height * width);
    for &y in &wy {
        for &x in &wx {
            out.push(y * x);
        }
    }
    out
}

fn crop_rgb_nchw(
    padded: &[f32],
    padded_h: usize,
    padded_w: usize,
    top: usize,
    left: usize,
    crop_h: usize,
    crop_w: usize,
) -> Vec<f32> {
    let src_plane = padded_h * padded_w;
    let dst_plane = crop_h * crop_w;
    let mut out = vec![0.0f32; 3 * dst_plane];
    for c in 0..3 {
        let src = &padded[c * src_plane..(c + 1) * src_plane];
        let dst = &mut out[c * dst_plane..(c + 1) * dst_plane];
        for y in 0..crop_h {
            let src_start = (top + y) * padded_w + left;
            let dst_start = y * crop_w;
            dst[dst_start..dst_start + crop_w].copy_from_slice(&src[src_start..src_start + crop_w]);
        }
    }
    out
}

/// Drive a planned Kandinsky ImageSR 2.0 tiled super-resolution run.
///
/// The backend supplies only `infer_tiles(tiles_nchw, batch) -> Result<Vec<f32>>`, receiving a
/// contiguous `[batch, 3, plan.tile_size, plan.tile_size]` F32 slice in `[0.0, 1.0]` and returning
/// the super-resolved `[batch, 3, plan.tile_size, plan.tile_size]` F32 slice in `[0.0, 1.0]`.
///
/// Cancellation (`cancel`) is checked before and after every tile chunk (returning
/// [`Error::Canceled`]). [`Progress::Step`] is emitted after each completed chunk with the
/// cumulative completed tile count out of `plan.tile_count()`.
pub fn run_tiled_imagesr<F>(
    image: &Image,
    plan: &ImageSrPlan,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
    mut infer_tiles: F,
) -> Result<Image>
where
    F: FnMut(&[f32], usize) -> Result<Vec<f32>>,
{
    if Dims::new(image.width, image.height) != plan.source {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: plan is for a {}x{} image, got {}x{}",
            plan.source.width, plan.source.height, image.width, image.height
        )));
    }
    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }

    let orig_h = plan.source.height as usize;
    let orig_w = plan.source.width as usize;
    let factor = plan.upscale_factor as usize;
    let tile_size = plan.tile_size as usize;
    let lq_tile = plan.lq_tile;

    let input_nchw = rgb8_to_nchw_f32(image)?;
    let (padded, padded_h, padded_w) =
        pad_to_min_tile_rgb_f32(&input_nchw, orig_h, orig_w, lq_tile)?;
    debug_assert_eq!(padded_h, plan.padded_h);
    debug_assert_eq!(padded_w, plan.padded_w);

    let out_canvas_h = plan.padded_output_h();
    let out_canvas_w = plan.padded_output_w();
    let canvas_plane = out_canvas_h * out_canvas_w;
    let mut accumulator = vec![0.0f32; 3 * canvas_plane];
    let mut weights = vec![0.0f32; canvas_plane];

    let tile_plane = tile_size * tile_size;
    let tile_elements = 3 * tile_plane;
    let total_tiles = u32::try_from(plan.tile_count()).unwrap_or(u32::MAX);
    let mut completed_tiles: usize = 0;

    let last_row = plan.tops.len() - 1;
    let last_col = plan.lefts.len() - 1;

    for chunk in plan.cells.chunks(plan.tile_batch_size) {
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }

        let batch = chunk.len();
        let mut batch_input = Vec::with_capacity(batch * tile_elements);
        for &(row, col) in chunk {
            let crop = crop_rgb_nchw(
                &padded,
                padded_h,
                padded_w,
                plan.tops[row],
                plan.lefts[col],
                lq_tile,
                lq_tile,
            );
            if factor != 1 {
                let upsampled =
                    bicubic_upsample_nchw(&crop, 1, 3, lq_tile, lq_tile, tile_size, tile_size)?;
                batch_input.extend_from_slice(&upsampled);
            } else {
                batch_input.extend(crop.into_iter().map(|v| v.clamp(0.0, 1.0)));
            }
        }

        let predictions = infer_tiles(&batch_input, batch)?;
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let expected_pred_len = batch * tile_elements;
        if predictions.len() != expected_pred_len {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: tile backend returned {} elements for batch {batch} \
                 (expected {expected_pred_len})",
                predictions.len()
            )));
        }

        for (idx, &(row, col)) in chunk.iter().enumerate() {
            // Treat any edge that does not overlap its neighbor (e.g. `overlap == 0.0`, where
            // `stride == lq_tile`) as a flat boundary so pixel 0 of an abutting tile never gets
            // zero Hanning weight and turns into a black seam. When tiles overlap by >= 1 pixel,
            // this reduces identically to `(row == 0, row == last_row, col == 0, col == last_col)`.
            let no_top_overlap = row == 0 || plan.tops[row - 1] + lq_tile <= plan.tops[row];
            let no_bottom_overlap =
                row == last_row || plan.tops[row] + lq_tile <= plan.tops[row + 1];
            let no_left_overlap = col == 0 || plan.lefts[col - 1] + lq_tile <= plan.lefts[col];
            let no_right_overlap =
                col == last_col || plan.lefts[col] + lq_tile <= plan.lefts[col + 1];
            let window = boundary_aware_window(
                tile_size,
                tile_size,
                no_top_overlap,
                no_bottom_overlap,
                no_left_overlap,
                no_right_overlap,
            );
            let top_hr = plan.tops[row] * factor;
            let left_hr = plan.lefts[col] * factor;
            let pred_tile = &predictions[idx * tile_elements..(idx + 1) * tile_elements];

            for c in 0..3 {
                let pred_c = &pred_tile[c * tile_plane..(c + 1) * tile_plane];
                let acc_c = &mut accumulator[c * canvas_plane..(c + 1) * canvas_plane];
                for y in 0..tile_size {
                    let dst_off = (top_hr + y) * out_canvas_w + left_hr;
                    let src_off = y * tile_size;
                    for x in 0..tile_size {
                        acc_c[dst_off + x] += pred_c[src_off + x] * window[src_off + x];
                    }
                }
            }
            for y in 0..tile_size {
                let dst_off = (top_hr + y) * out_canvas_w + left_hr;
                let src_off = y * tile_size;
                for x in 0..tile_size {
                    weights[dst_off + x] += window[src_off + x];
                }
            }
        }

        completed_tiles += batch;
        on_progress(Progress::Step {
            current: u32::try_from(completed_tiles).unwrap_or(u32::MAX),
            total: total_tiles,
        });
    }

    if cancel.is_cancelled() {
        return Err(Error::Canceled);
    }

    // Normalize by the actual positive accumulated weight (never clamping small positive sums
    // like tiny-overlap Hanning corners up to 1e-6, which would darken valid pixels), crop to
    // exact scaled (orig_h * factor, orig_w * factor), and quantize via upstream `tensor_to_pil`:
    // `(v * 255.0).clamp(0.0, 255.0) as u8`.
    let out_h = plan.output.height as usize;
    let out_w = plan.output.width as usize;
    let mut pixels = vec![0u8; out_h * out_w * Image::CHANNELS];
    for y in 0..out_h {
        let canvas_row = y * out_canvas_w;
        let out_row = y * out_w;
        for x in 0..out_w {
            let w = weights[canvas_row + x];
            if w > 0.0 {
                let px_off = (out_row + x) * 3;
                for c in 0..3 {
                    let v = accumulator[c * canvas_plane + canvas_row + x] / w;
                    pixels[px_off + c] = (v * 255.0).clamp(0.0, 255.0) as u8;
                }
            }
        }
    }

    Ok(Image {
        width: plan.output.width,
        height: plan.output.height,
        pixels,
    })
}
