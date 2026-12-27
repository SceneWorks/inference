//! PIL-compatible image resampling and host-side mask/geometry — the shared, model-agnostic image
//! math used by the provider crates' img2img / edit / control preprocessing (e.g. the fork's
//! `scale_to_dimensions` and the Qwen2-VL image processor). Pure host code (no tensors), so it lives
//! in gen-core and every backend reuses one copy.
//!
//! `resize_u8` bit-matches PIL's `ImagingResample` 8-bit path: float filter coefficients
//! quantized to `PRECISION_BITS` fixed-point, an integer multiply-accumulate seeded with the
//! rounding bias, then `clip8` (`>>PRECISION_BITS` + clamp). Reproducing PIL's *fixed-point*
//! arithmetic (not just "a bicubic") is what gives the edit/img2img conditioning images
//! pixel-parity with the frozen Python fork — an f64-coefficient resampler diverges ±1–2 ULP at
//! gradient cliffs (sc-2465: 24% e2e px>8).
//!
//! (The VAE-decoded-tensor → [`Image`] denormalize step, `decoded_to_image`, is **not** here — it
//! operates on a backend tensor and stays in `mlx_gen::image`.)

use crate::media::Image;
use crate::Error;

mod jpeg;

pub use jpeg::round_trip as jpeg_round_trip_rgb8;

/// Returns the number of scalar elements in an interleaved image buffer without overflowing.
///
/// Zero-sized images remain representable as a zero-length buffer; validation of whether zero
/// dimensions are permitted belongs to the caller's image contract.
#[inline]
pub fn checked_image_buffer_len(width: usize, height: usize, channels: usize) -> Option<usize> {
    width.checked_mul(height)?.checked_mul(channels)
}

/// PIL `bicubic_filter` (Keys cubic, a = -0.5), support 2.0.
fn cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// PIL `Image.BILINEAR` filter: a triangle of support radius 1.0.
fn triangle(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        1.0 - x
    } else {
        0.0
    }
}

/// Normalized sinc, `sin(πx)/(πx)`.
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

/// PIL `lanczos_filter` (a = 3): `sinc(x)·sinc(x/3)`, support 3.0.
fn lanczos3(x: f64) -> f64 {
    if x.abs() < 3.0 {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// Per-output-pixel resampling coefficients for a 1-D axis resize, matching PIL's
/// `precompute_coeffs`: antialias by scaling the filter support when downscaling, clamp the
/// window to the input bounds, and renormalize the (possibly truncated) weights to sum to 1.
/// `support_radius` is the filter's base support (2.0 bicubic, 3.0 lanczos).
fn precompute_coeffs(
    in_size: usize,
    out_size: usize,
    support_radius: f64,
    filter: &dyn Fn(f64) -> f64,
) -> Vec<(usize, Vec<f64>)> {
    precompute_coeffs_scaled(
        in_size,
        in_size as f64 / out_size as f64,
        0,
        out_size,
        support_radius,
        filter,
    )
}

fn precompute_coeffs_scaled(
    in_size: usize,
    scale: f64,
    start: usize,
    count: usize,
    support_radius: f64,
    filter: &dyn Fn(f64) -> f64,
) -> Vec<(usize, Vec<f64>)> {
    let filterscale = scale.max(1.0);
    let support = support_radius * filterscale;
    let mut out = Vec::with_capacity(count);
    for xx in start..start + count {
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5).floor() as i64).max(0) as usize;
        let xmax = ((center + support + 0.5).floor() as i64).min(in_size as i64) as usize;
        let mut weights = Vec::with_capacity(xmax - xmin);
        let mut total = 0.0;
        for x in xmin..xmax {
            let w = filter((x as f64 - center + 0.5) / filterscale);
            weights.push(w);
            total += w;
        }
        if total != 0.0 {
            for w in &mut weights {
                *w /= total;
            }
        }
        out.push((xmin, weights));
    }
    out
}

/// PIL's `PRECISION_BITS` for the 8-bit resample path (`32 - 8 - 2`): filter coefficients are
/// quantized to this many fractional bits and the convolution is accumulated in integers.
const PRECISION_BITS: u32 = 32 - 8 - 2;

/// PIL `clip8` for the resample accumulator (which already carries the `1<<(PRECISION_BITS-1)`
/// rounding bias): shift down by `PRECISION_BITS` and clamp to `[0,255]`.
#[inline]
fn clip8(acc: i64) -> u8 {
    (acc >> PRECISION_BITS).clamp(0, 255) as u8
}

/// Quantize PIL float coefficients to fixed-point integers — `normalize_coeffs_8bpc`: round half
/// away from zero at `1<<PRECISION_BITS` (matches C's `(int)(±0.5 + w·2^PRECISION_BITS)`).
fn quantize_coeffs(coeffs: &[(usize, Vec<f64>)]) -> Vec<(usize, Vec<i64>)> {
    let scale = (1i64 << PRECISION_BITS) as f64;
    coeffs
        .iter()
        .map(|(xmin, w)| {
            let ik = w
                .iter()
                .map(|&c| {
                    if c < 0.0 {
                        (c * scale - 0.5) as i64
                    } else {
                        (c * scale + 0.5) as i64
                    }
                })
                .collect();
            (*xmin, ik)
        })
        .collect()
}

/// Two-pass (horizontal then vertical) separable resize of a uint8 HWC image, bit-matching PIL's
/// `ImagingResample` 8-bit path: float coefficients quantized to `PRECISION_BITS` fixed-point, an
/// integer multiply-accumulate seeded with the rounding bias, then `clip8` (`>>PRECISION_BITS` +
/// clamp) between/after passes. Returns f32 HWC with integer-valued samples in `[0, 255]`.
///
/// `c` is the interleaved channel count — 3 (RGB) for every caller that predates sc-24111, 4
/// (RGBA) for [`resize_lanczos_rgba_u8`]. The two resampling passes accumulate **per channel and
/// independently of the others**, so resizing a 4-channel buffer produces byte-identical R/G/B
/// planes to resizing the same image's 3-channel buffer; widening is therefore free of any
/// numerical consequence for the existing callers, and an all-255 alpha plane resamples to all-255
/// (the quantized coefficients of each output sample sum to exactly one unit).
// Eight parameters, one over the lint's threshold: `src`/`in_h`/`in_w`/`out_h`/`out_w` are the
// image, `c` the channel count (sc-24111), and `support_radius`/`filter` the kernel. Bundling any
// of them into a struct would be ceremony around a private, single-module helper with three
// call sites, all of which spell the kernel pair as literals.
#[allow(clippy::too_many_arguments)]
fn resize_u8(
    src: &[u8],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    c: usize,
    support_radius: f64,
    filter: &dyn Fn(f64) -> f64,
) -> crate::Result<Vec<f32>> {
    resize_u8_window::<_, false>(
        src,
        (in_w, in_h),
        (out_w, out_h),
        [0, 0, out_w, out_h],
        c,
        support_radius,
        filter,
    )
}

// Resample only the kept rectangle of a virtual resize. Cover/crop must not allocate an
// arbitrarily wide/tall intermediate for a narrow input fitted to a landscape output.
fn resize_u8_window<T: From<u8> + Clone, const VERTICAL_FIRST: bool>(
    src: &[u8],
    input: (usize, usize),
    resized: (usize, usize),
    region: [usize; 4],
    c: usize,
    support_radius: f64,
    filter: &dyn Fn(f64) -> f64,
) -> crate::Result<Vec<T>> {
    resize_u8_window_scaled::<_, VERTICAL_FIRST>(
        src,
        input,
        resized,
        region,
        c,
        (support_radius, filter),
        (
            input.0 as f64 / resized.0 as f64,
            input.1 as f64 / resized.1 as f64,
        ),
    )
}

fn resize_u8_window_scaled<T: From<u8> + Clone, const VERTICAL_FIRST: bool>(
    src: &[u8],
    input: (usize, usize),
    resized: (usize, usize),
    region: [usize; 4],
    c: usize,
    kernel: (f64, &dyn Fn(f64) -> f64),
    scales: (f64, f64),
) -> crate::Result<Vec<T>> {
    let (in_w, in_h) = input;
    let (full_w, full_h) = resized;
    let [left, top, right, bottom] = region;
    if left >= right || top >= bottom || right > full_w || bottom > full_h {
        return Err(Error::Msg("resize: invalid kept rectangle".into()));
    }
    let (out_w, out_h) = (right - left, bottom - top);
    // Reject zero/degenerate dims up front (F-008/L-E): a 0 source edge makes the buffer guard below
    // vacuous (`in_h*in_w*c == 0`) and yields a silent uniform-black output instead of a rejection,
    // and a 0 target edge later divides by zero in `precompute_coeffs`. The shipped envelope never
    // hits this (validate_request bounds size), but a request-supplied mask/conditioning image can —
    // so this is a typed Err (matching `union_masks` in this file), not a panic (F-055).
    if !(in_h > 0 && in_w > 0 && out_h > 0 && out_w > 0) {
        return Err(Error::Msg(format!(
            "resize_u8: zero dimension — {in_w}×{in_h} → {out_w}×{out_h} (all edges must be > 0)"
        )));
    }
    // The inner loops index `src[(y*in_w + xmin + k)*c + ch]` trusting the caller's `in_h`/`in_w`. A
    // buffer inconsistent with those dims (e.g. a request-supplied conditioning image whose
    // `pixels.len()` doesn't match `width*height*3`) would otherwise panic deep in the loop with an
    // opaque out-of-bounds index. Fail fast at the top with a clear message (F-007). All three public
    // entry points funnel through here, and this is a no-op for every well-formed image.
    let image_len = |width, height| {
        checked_image_buffer_len(width, height, c)
            .ok_or_else(|| Error::Msg("resize_u8: image buffer length overflows".into()))
    };
    let input_len = image_len(in_w, in_h)?;
    if src.len() < input_len {
        return Err(Error::Msg(format!(
            "resize_u8: pixel buffer too small — {} bytes for a {in_w}×{in_h} {c}-channel \
             image (need {input_len})",
            src.len()
        )));
    }
    let output_len = image_len(out_w, out_h)?;

    let hcoeffs = quantize_coeffs(&precompute_coeffs_scaled(
        in_w, scales.0, left, out_w, kernel.0, kernel.1,
    ));
    let vcoeffs = quantize_coeffs(&precompute_coeffs_scaled(
        in_h, scales.1, top, out_h, kernel.0, kernel.1,
    ));
    if VERTICAL_FIRST {
        let mut vertical = vec![0u8; image_len(in_w, out_h)?];
        resize_u8_vertical(src, in_w, c, &vcoeffs, 0, &mut vertical);
        let mut out = vec![T::from(0); output_len];
        resize_u8_horizontal(&vertical, in_w, c, &hcoeffs, &mut out);
        return Ok(out);
    }

    // Horizontal-first cover/crop only allocates the rows touched by the vertical filter.
    let first_row = vcoeffs.iter().map(|(y, _)| *y).min().unwrap_or(0);
    let end_row = vcoeffs
        .iter()
        .map(|(y, weights)| y + weights.len())
        .max()
        .unwrap_or(0);
    let row_stride = in_w * c;
    let mut horizontal = vec![0u8; image_len(out_w, end_row - first_row)?];
    resize_u8_horizontal(
        &src[first_row * row_stride..end_row * row_stride],
        in_w,
        c,
        &hcoeffs,
        &mut horizontal,
    );
    let mut out = vec![T::from(0); output_len];
    resize_u8_vertical(&horizontal, out_w, c, &vcoeffs, first_row, &mut out);
    Ok(out)
}

fn resize_u8_horizontal<T: From<u8>>(
    src: &[u8],
    in_w: usize,
    channels: usize,
    coefficients: &[(usize, Vec<i64>)],
    out: &mut [T],
) {
    let bias = 1i64 << (PRECISION_BITS - 1);
    let rows = src
        .chunks_exact(in_w * channels)
        .zip(out.chunks_exact_mut(coefficients.len() * channels));
    for (src_row, out_row) in rows {
        for (pixel, (xmin, weights)) in out_row.chunks_exact_mut(channels).zip(coefficients) {
            for (channel, dst) in pixel.iter_mut().enumerate() {
                let mut acc = bias;
                for (offset, &weight) in weights.iter().enumerate() {
                    acc += i64::from(src_row[(xmin + offset) * channels + channel]) * weight;
                }
                *dst = T::from(clip8(acc));
            }
        }
    }
}

fn resize_u8_vertical<T: From<u8>>(
    src: &[u8],
    width: usize,
    channels: usize,
    coefficients: &[(usize, Vec<i64>)],
    first_row: usize,
    out: &mut [T],
) {
    let bias = 1i64 << (PRECISION_BITS - 1);
    let row_stride = width * channels;
    for (out_row, (ymin, weights)) in out.chunks_exact_mut(row_stride).zip(coefficients) {
        let start = (ymin - first_row) * row_stride;
        for (column, dst) in out_row.iter_mut().enumerate() {
            let mut acc = bias;
            for (offset, &weight) in weights.iter().enumerate() {
                acc += i64::from(src[start + offset * row_stride + column]) * weight;
            }
            *dst = T::from(clip8(acc));
        }
    }
}

/// PIL `Image.BICUBIC` resize of a uint8 RGB HWC image. Returns f32 HWC, integer-valued `[0,255]`.
/// `Err` (never a panic) on a zero dimension or a `src` buffer smaller than `in_h·in_w·3` (F-055).
pub fn resize_bicubic_u8(
    src: &[u8],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> crate::Result<Vec<f32>> {
    resize_u8(src, in_h, in_w, out_h, out_w, 3, 2.0, &cubic)
}

/// Pillow 13 RGB bicubic resize, retaining byte storage throughout both passes.
pub fn resize_bicubic_rgb8(
    src: &[u8],
    input: (usize, usize),
    output: (usize, usize),
) -> crate::Result<Vec<u8>> {
    resize_bicubic_rgb8_scaled(src, input, output, (input.0 as f64, input.1 as f64))
}

fn resize_bicubic_rgb8_scaled(
    src: &[u8],
    input: (usize, usize),
    output: (usize, usize),
    spans: (f64, f64),
) -> crate::Result<Vec<u8>> {
    let (out_w, out_h) = output;
    let region = [0, 0, out_w, out_h];
    let scales = (spans.0 / out_w as f64, spans.1 / out_h as f64);
    // Pillow 13's ImagingResampleInner filters vertically first when height shrinks
    // by more than twice the width reduction. Clipping the intermediate makes order observable.
    let width_reduction = input.0.saturating_sub(out_w);
    let height_reduction = input.1.saturating_sub(out_h);
    if height_reduction > width_reduction.saturating_mul(2) {
        resize_u8_window_scaled::<_, true>(src, input, output, region, 3, (2.0, &cubic), scales)
    } else {
        resize_u8_window_scaled::<_, false>(src, input, output, region, 3, (2.0, &cubic), scales)
    }
}

/// RGB8 bicubic resize with Pillow thumbnail's default reducing gap of two. First
/// average integer blocks when the shrink ratio permits it, then resample the
/// fractional source extent so partial edge blocks retain the original geometry.
pub fn resize_bicubic_rgb8_reducing_gap_2(
    src: &[u8],
    input: (usize, usize),
    output: (usize, usize),
) -> crate::Result<Vec<u8>> {
    let (width, height) = input;
    let (out_w, out_h) = output;
    if width == 0 || height == 0 || out_w == 0 || out_h == 0 {
        return Err(Error::Msg(
            "RGB8 thumbnail: dimensions must be positive".into(),
        ));
    }
    let (factor_x, factor_y) = ((width / out_w / 2).max(1), (height / out_h / 2).max(1));
    if factor_x == 1 && factor_y == 1 {
        return resize_bicubic_rgb8(src, input, output);
    }
    let channels = 3;
    let input_len = checked_image_buffer_len(width, height, channels)
        .filter(|&len| len <= src.len())
        .ok_or_else(|| Error::Msg("RGB8 thumbnail: invalid input buffer".into()))?;
    let size = (width.div_ceil(factor_x), height.div_ceil(factor_y));
    let mut reduced = Vec::with_capacity(size.0 * size.1 * channels);
    let stride = width * channels;
    let rows = &src[..input_len];
    for first_y in (0..height).step_by(factor_y) {
        let end_y = first_y.saturating_add(factor_y).min(height);
        for first_x in (0..width).step_by(factor_x) {
            let end_x = first_x.saturating_add(factor_x).min(width);
            let area = ((end_x - first_x) * (end_y - first_y)) as u64;
            let mut sums = [area / 2; 3];
            for row in rows[first_y * stride..end_y * stride].chunks_exact(stride) {
                for pixel in row[first_x * channels..end_x * channels].chunks_exact(channels) {
                    for (sum, &channel) in sums.iter_mut().zip(pixel) {
                        *sum += u64::from(channel);
                    }
                }
            }
            // Pillow's 8-bit reduction uses a float32 reciprocal with 24 fraction bits.
            let multiplier = (16_777_216.0_f32 / area as f32) as u64;
            reduced.extend(sums.map(|sum| ((sum * multiplier) >> 24) as u8));
        }
    }
    let source_spans = (
        f64::from((width as f64 / factor_x as f64) as f32),
        f64::from((height as f64 / factor_y as f64) as f32),
    );
    resize_bicubic_rgb8_scaled(&reduced, size, output, source_spans)
}

/// PIL `box_filter` (`-0.5 < x ≤ 0.5`), support 0.5.
fn box_filter(x: f64) -> f64 {
    if x > -0.5 && x <= 0.5 {
        1.0
    } else {
        0.0
    }
}

/// PIL `Image.BOX` resize of a uint8 RGB HWC image (the guided-diffusion crop helpers' power-of-two
/// halving, used by the Iris restoration trainer's crops). Returns f32 HWC, integer-valued
/// `[0,255]`.
pub fn resize_box_u8(
    src: &[u8],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> crate::Result<Vec<f32>> {
    resize_u8(src, in_h, in_w, out_h, out_w, 3, 0.5, &box_filter)
}

/// PIL `Image.BILINEAR` resize of a uint8 RGB HWC image (SAM2's preprocessing filter). Returns
/// f32 HWC, integer-valued `[0,255]`.
pub fn resize_bilinear_u8(
    src: &[u8],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> crate::Result<Vec<f32>> {
    resize_u8(src, in_h, in_w, out_h, out_w, 3, 1.0, &triangle)
}

/// Counted host-payload bound of `resize_lanczos_u8` before allocation. Horizontal samples and
/// coefficient tables follow `resize_u8`; quantizing a table temporarily owns both f64/i64 weights.
/// Two endpoint slots cover the floor rounding of the support window, clipped to the source axis.
/// This counts payload, not allocator/driver overhead or measured physical footprint.
pub fn resize_lanczos_u8_host_bytes(
    in_h: u32,
    in_w: u32,
    out_h: u32,
    out_w: u32,
) -> crate::Result<u64> {
    let overflow = || Error::Msg("Lanczos host-payload accounting overflow".into());
    if [in_h, in_w, out_h, out_w].contains(&0) {
        return Err(Error::Msg(
            "Lanczos host-payload dimensions must be positive".into(),
        ));
    }
    let axis = |input: u32, output: u32| -> crate::Result<u64> {
        let support = 3.0 * (f64::from(input) / f64::from(output)).max(1.0);
        let taps = ((2.0 * support).ceil() as u64)
            .checked_add(2)
            .ok_or_else(overflow)?
            .min(u64::from(input));
        let row = taps
            .checked_mul(std::mem::size_of::<f64>() as u64)
            .and_then(|weights| {
                weights.checked_add(std::mem::size_of::<(usize, Vec<f64>)>() as u64)
            })
            .ok_or_else(overflow)?;
        row.checked_mul(u64::from(output)).ok_or_else(overflow)
    };
    let hc = axis(in_w, out_w)?;
    let vc = axis(in_h, out_h)?;
    let plane = |height: u32, width: u32| {
        u64::from(height)
            .checked_mul(u64::from(width))
            .and_then(|pixels| pixels.checked_mul(3 * std::mem::size_of::<f32>() as u64))
            .ok_or_else(overflow)
    };
    let horizontal = plane(in_h, out_w)?;
    let output = plane(out_h, out_w)?;
    let first = hc.checked_mul(2).ok_or_else(overflow)?;
    let vertical = horizontal
        .checked_add(hc)
        .and_then(|sum| sum.checked_add(vc.checked_mul(2)?))
        .ok_or_else(overflow)?;
    let result = horizontal
        .checked_add(hc)
        .and_then(|sum| sum.checked_add(vc))
        .and_then(|sum| sum.checked_add(output))
        .ok_or_else(overflow)?;
    Ok(first.max(vertical).max(result))
}

/// PIL `Image.LANCZOS` resize of a uint8 RGB HWC image (the fork's `scale_to_dimensions`). Returns
/// f32 HWC, integer-valued `[0,255]`.
pub fn resize_lanczos_u8(
    src: &[u8],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> crate::Result<Vec<f32>> {
    resize_u8(src, in_h, in_w, out_h, out_w, 3, 3.0, &lanczos3)
}

/// PIL `Image.LANCZOS` resize of a uint8 **RGBA** HWC image — the four-channel sibling of
/// [`resize_lanczos_u8`] (sc-24111). Returns f32 HWC, integer-valued `[0,255]`, `out_h·out_w·4`,
/// **straight (un-premultiplied)** alpha in and out.
///
/// This is upstream's own order of operations for a transparent condition image: diffusers
/// converts to `RGBA` **first** and resizes all four channels together
/// (`image_processor.resize(img, …)` on the RGBA PIL image), and only then flattens a copy over
/// white for the vision tower.
///
/// ## The resample runs in PREMULTIPLIED space
///
/// `PIL.Image.resize` does not resample an `RGBA` image's four bands straight. It special-cases
/// `LA`/`RGBA` for every filter but `NEAREST`:
///
/// ```text
/// if self.mode in ["LA", "RGBA"] and resample != Resampling.NEAREST:
///     im = self.convert({"LA": "La", "RGBA": "RGBa"}[self.mode])
///     im = im.resize(size, resample, box)
///     return im.convert(self.mode)
/// ```
///
/// so the real pipeline is **premultiply → resample the four premultiplied bands (with `clip8`
/// between passes, exactly as [`resize_lanczos_u8`] does) → un-premultiply**. That is not a
/// rounding detail: on a soft matte edge, resampling straight colour lets the colour of
/// nearly-transparent pixels bleed into visible ones at full weight, which is the classic dark
/// (or, here, arbitrary) halo. Reproducing it is what makes a transparent reference's fitted
/// pixels match upstream's rather than merely resemble them.
///
/// Both conversions use PIL's integer rules, verified exhaustively over all 256×256
/// (channel, alpha) pairs against Pillow itself:
///
/// * premultiply `c' = (c·a + 127) / 255` (round-half-up — `floor(c·a/255)` is off by one);
/// * un-premultiply `c = min(255, c'·255 / a)` for `a > 0`, and `c = c'` for `a = 0` (which only
///   arises for a fully transparent pixel, where the stored colour is already `0` on legal input).
///
/// For a fully opaque image (`a = 255` everywhere) both conversions are the identity and the
/// alpha band resamples to a constant 255, so this is **byte-identical** to widening an RGB image
/// and calling [`resize_lanczos_u8`] on it — which is what keeps the ordinary RGB reference path
/// unchanged.
///
/// `Err` (never a panic) on a zero dimension or a `src` buffer smaller than `in_h·in_w·4`.
pub fn resize_lanczos_rgba_u8(
    src: &[u8],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> crate::Result<Vec<f32>> {
    if src.len() < in_h * in_w * 4 {
        return Err(Error::Msg(format!(
            "resize_lanczos_rgba_u8: pixel buffer too small — {} bytes for a {in_w}×{in_h} RGBA \
             image (need {})",
            src.len(),
            in_h * in_w * 4
        )));
    }
    // RGBA -> RGBa.
    let mut premultiplied = vec![0u8; in_h * in_w * 4];
    for (dst, px) in premultiplied
        .chunks_exact_mut(4)
        .zip(src.chunks_exact(4).take(in_h * in_w))
    {
        let a = u32::from(px[3]);
        for ch in 0..3 {
            dst[ch] = ((u32::from(px[ch]) * a + 127) / 255) as u8;
        }
        dst[3] = px[3];
    }

    let resampled = resize_u8(&premultiplied, in_h, in_w, out_h, out_w, 4, 3.0, &lanczos3)?;

    // RGBa -> RGBA.
    let mut out = vec![0f32; out_h * out_w * 4];
    for (dst, px) in out.chunks_exact_mut(4).zip(resampled.chunks_exact(4)) {
        // `resize_u8` applies `clip8`, so every sample is already an integer in [0, 255].
        let a = px[3] as u32;
        for ch in 0..3 {
            let c = px[ch] as u32;
            // NOT a `checked_div`: the zero-alpha branch does not fall back to a neutral value,
            // it passes the stored channel through UNCHANGED, which is what Pillow does (verified
            // exhaustively over all 256x256 premultiplied pairs). `checked_div(...).unwrap_or(0)`
            // would be a different, wrong rule.
            #[allow(clippy::manual_checked_ops)]
            {
                dst[ch] = if a == 0 {
                    c as f32
                } else {
                    (c * 255 / a).min(255) as f32
                };
            }
        }
        dst[3] = px[3];
    }
    Ok(out)
}

/// PIL `Image.LANCZOS` resize of an **unbounded f32** RGB HWC image — the HDR counterpart of
/// [`resize_lanczos_u8`] (sc-18790).
///
/// Shares the uint8 path's filter-coefficient precomputation, so the sampling geometry is identical, but
/// accumulates in `f64` and **never quantizes or clips**. That difference is the whole point: the
/// uint8 path's fixed-point accumulator and `clip8` saturate at 255, which would crush every
/// scene-linear highlight above diffuse white to the same value. HDR conditioning must preserve
/// them, so this path stays unbounded — negative lobes from the Lanczos kernel included, which
/// the caller's colour transform clamps at the point it actually matters.
///
/// `Err` (never a panic) on a zero dimension or a `src` buffer smaller than `in_h·in_w·3`.
pub fn resize_lanczos_f32(
    src: &[f32],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> crate::Result<Vec<f32>> {
    resize_f32(src, in_h, in_w, out_h, out_w, 3.0, &lanczos3)
}

/// PIL `Image.BICUBIC` resize of an unbounded f32 RGB HWC image. See [`resize_lanczos_f32`].
pub fn resize_bicubic_f32(
    src: &[f32],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> crate::Result<Vec<f32>> {
    resize_f32(src, in_h, in_w, out_h, out_w, 2.0, &cubic)
}

/// PIL `Image.BILINEAR` resize of an unbounded f32 RGB HWC image. See [`resize_lanczos_f32`].
pub fn resize_bilinear_f32(
    src: &[f32],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> crate::Result<Vec<f32>> {
    resize_f32(src, in_h, in_w, out_h, out_w, 1.0, &triangle)
}

/// Two-pass separable resize of an unbounded f32 RGB HWC image. Assumes 3 channels.
fn resize_f32(
    src: &[f32],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
    support_radius: f64,
    filter: &dyn Fn(f64) -> f64,
) -> crate::Result<Vec<f32>> {
    let c = 3usize;
    if !(in_h > 0 && in_w > 0 && out_h > 0 && out_w > 0) {
        return Err(Error::Msg(format!(
            "resize_f32: zero dimension — {in_w}×{in_h} → {out_w}×{out_h} (all edges must be > 0)"
        )));
    }
    if src.len() < in_h * in_w * c {
        return Err(Error::Msg(format!(
            "resize_f32: pixel buffer too small — {} samples for a {in_w}×{in_h} RGB image (need {})",
            src.len(),
            in_h * in_w * c
        )));
    }

    // Horizontal pass: (in_h, in_w) -> (in_h, out_w).
    let hcoeffs = precompute_coeffs(in_w, out_w, support_radius, filter);
    let mut horiz = vec![0f32; in_h * out_w * c];
    for y in 0..in_h {
        for (xx, (xmin, w)) in hcoeffs.iter().enumerate() {
            for ch in 0..c {
                let mut acc = 0f64;
                for (k, &wk) in w.iter().enumerate() {
                    acc += src[(y * in_w + xmin + k) * c + ch] as f64 * wk;
                }
                horiz[(y * out_w + xx) * c + ch] = acc as f32;
            }
        }
    }

    // Vertical pass: (in_h, out_w) -> (out_h, out_w).
    let vcoeffs = precompute_coeffs(in_h, out_h, support_radius, filter);
    let mut out = vec![0f32; out_h * out_w * c];
    for (yy, (ymin, w)) in vcoeffs.iter().enumerate() {
        for x in 0..out_w {
            for ch in 0..c {
                let mut acc = 0f64;
                for (k, &wk) in w.iter().enumerate() {
                    acc += horiz[((ymin + k) * out_w + x) * c + ch] as f64 * wk;
                }
                out[(yy * out_w + x) * c + ch] = acc as f32;
            }
        }
    }
    Ok(out)
}

/// Nearest-neighbour resize of a uint8 HWC image (`C = len / (in_h·in_w)`), torch
/// `F.interpolate(mode="nearest")`: each destination samples source index `floor(dst · in/out)`.
/// Unlike the windowed filters above it introduces **no** intermediate values, so it's the right
/// resampler for masks / label maps where interpolation would create spurious grays that flip a
/// downstream binarize threshold. Returns f32 HWC, integer-valued `[0,255]`.
pub fn resize_nearest_u8(
    src: &[u8],
    in_h: usize,
    in_w: usize,
    out_h: usize,
    out_w: usize,
) -> crate::Result<Vec<f32>> {
    // Fail fast on a zero/degenerate dimension (F-008): `c = src.len() / (in_h*in_w)` divides by zero
    // when a source edge is 0, `(in_h - 1)` / `(in_w - 1)` underflow `usize`, and a 0 target edge
    // divides by zero in the index map. Reachable from a request-supplied mask/conditioning image
    // (e.g. inpaint mask) — `validate_request`'s min-size does not cover conditioning images — so turn
    // the opaque arithmetic panic into a typed Err (matching `union_masks`), not a panic (F-055).
    if !(in_h > 0 && in_w > 0 && out_h > 0 && out_w > 0) {
        return Err(Error::Msg(format!(
            "resize_nearest_u8: zero dimension — {in_w}×{in_h} → {out_w}×{out_h} (all edges must be > 0)"
        )));
    }
    let c = src.len() / (in_h * in_w);
    let mut out = vec![0f32; out_h * out_w * c];
    for oy in 0..out_h {
        let sy = ((oy * in_h) / out_h).min(in_h - 1);
        for ox in 0..out_w {
            let sx = ((ox * in_w) / out_w).min(in_w - 1);
            for ch in 0..c {
                out[(oy * out_w + ox) * c + ch] = src[(sy * in_w + sx) * c + ch] as f32;
            }
        }
    }
    Ok(out)
}

/// Round-half-to-even (Python `round`), for pixel-geometry parity with the worker's `_contain_box`
/// (Rust's `f64::round` is half-away-from-zero, which differs at exact `.5`).
fn round_half_even(x: f64) -> i64 {
    x.round_ties_even() as i64
}

/// Where a `src_w`×`src_h` image lands when **contained** (long edge fits) and centered in a
/// `width`×`height` box: `(new_w, new_h, left, top)`. Mirrors the worker's `_contain_box` (Python
/// `round` = half-to-even) so the kept rect and a padded source line up exactly.
pub fn contain_box(src_w: u32, src_h: u32, width: u32, height: u32) -> (u32, u32, i32, i32) {
    // Preconditions (the caller's `validate_request` enforces both; dims come from the bounded request
    // size, L-E): the source edges are non-zero — else the `width/src_w` ratio divides by zero — and
    // every edge is `<= i32::MAX`, since the `as i32` casts below wrap on a larger value. These are
    // `debug_assert`s rather than a hard error because this is pure host geometry on already-validated
    // sizes; making the precondition explicit catches an out-of-envelope caller in debug/test.
    debug_assert!(
        src_w > 0 && src_h > 0,
        "contain_box: zero source dimension {src_w}×{src_h}"
    );
    debug_assert!(
        width <= i32::MAX as u32 && height <= i32::MAX as u32,
        "contain_box: target {width}×{height} exceeds i32::MAX (the `as i32` casts would wrap)"
    );
    let ratio = (width as f64 / src_w as f64).min(height as f64 / src_h as f64);
    let new_w = round_half_even(src_w as f64 * ratio).max(1) as u32;
    let new_h = round_half_even(src_h as f64 * ratio).max(1) as u32;
    let left = (width as i32 - new_w as i32) / 2;
    let top = (height as i32 - new_h as i32) / 2;
    (new_w, new_h, left, top)
}

/// Outpaint inpaint mask (the worker's `outpaint_border_mask`): an RGB8 grayscale mask —
/// **white (255) = the padded border to GENERATE, black (0) = the centered source rect to KEEP**
/// (inpaint convention: white = repaint). Geometry matches a "pad"/contain fit so the mask aligns
/// with the padded source. Pure host-side op; the engine consumes it as a `Conditioning::Mask`.
///
/// The worker's optional gaussian **feather** is intentionally omitted: the inpaint pipeline
/// binarizes the mask (`do_binarize`), and a symmetric blur's 0.5 crossing stays on the original
/// edge, so after the 8× latent downsample the feather is a no-op (it only rounds corners
/// sub-latent-pixel). Callers that want the seam softened should feather post-decode, not here.
pub fn outpaint_border_mask(src_w: u32, src_h: u32, width: u32, height: u32) -> Image {
    let (w, h) = (width.max(1), height.max(1));
    let (new_w, new_h, left, top) = contain_box(src_w, src_h, w, h);
    let mut pixels = vec![255u8; (w * h * 3) as usize]; // white = generate
    for y in 0..new_h as i32 {
        let cy = top + y;
        if cy < 0 || cy >= h as i32 {
            continue;
        }
        for x in 0..new_w as i32 {
            let cx = left + x;
            if cx < 0 || cx >= w as i32 {
                continue;
            }
            let idx = ((cy as u32 * w + cx as u32) * 3) as usize;
            pixels[idx] = 0; // black = keep
            pixels[idx + 1] = 0;
            pixels[idx + 2] = 0;
        }
    }
    Image {
        width: w,
        height: h,
        pixels,
    }
}

/// Per-pixel max ("white wins" — PIL `ImageChops.lighter`) of two equal-size RGB8 masks. Unions a
/// user edit region with a generated outpaint border.
pub fn union_masks(a: &Image, b: &Image) -> crate::Result<Image> {
    // For well-formed Images the `pixels.len()` check is implied by the dimension check; it is kept
    // to also guard the malformed case (a buffer whose length ≠ width·height·channels) so the
    // element-wise `zip` below can't silently truncate to the shorter buffer.
    if (a.width, a.height) != (b.width, b.height) || a.pixels.len() != b.pixels.len() {
        return Err(Error::Msg(format!(
            "union_masks: size mismatch {}x{} vs {}x{}",
            a.width, a.height, b.width, b.height
        )));
    }
    let pixels = a
        .pixels
        .iter()
        .zip(&b.pixels)
        .map(|(&x, &y)| x.max(y))
        .collect();
    Ok(Image {
        width: a.width,
        height: a.height,
        pixels,
    })
}

// =================================================================================================
// Shared VLM / edit conditioning host geometry and alpha compositing (`COMP-6`).
// =================================================================================================

/// Aspect-preserving factor-aligned resize dimensions (`(h_bar, w_bar)`) bounded to
/// `[min_pixels, max_pixels]` (`COMP-6`, Qwen2-VL / Qwen2.5-VL / Boogu `smart_resize`).
///
/// Rounds `height` and `width` to the nearest multiple of `factor` (at least `factor`), then clamps
/// the resulting pixel area `h_bar * w_bar` into `[min_pixels, max_pixels]` using `floor` for the
/// upper bound and `ceil` for the lower bound.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> (usize, usize) {
    let factor = factor.max(1);
    let height = height.max(1);
    let width = width.max(1);
    let mut h_bar = ((height as f64 / factor as f64).round_ties_even() as usize).max(1) * factor;
    let mut w_bar = ((width as f64 / factor as f64).round_ties_even() as usize).max(1) * factor;

    if h_bar * w_bar > max_pixels {
        let beta = ((height * width) as f64 / max_pixels.max(1) as f64).sqrt();
        h_bar = (((height as f64 / beta / factor as f64).floor() as usize) * factor).max(factor);
        w_bar = (((width as f64 / beta / factor as f64).floor() as usize) * factor).max(factor);
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (height * width) as f64).sqrt();
        h_bar = (((height as f64 * beta / factor as f64).ceil() as usize) * factor).max(factor);
        w_bar = (((width as f64 * beta / factor as f64).ceil() as usize) * factor).max(factor);
    }

    (h_bar, w_bar)
}

/// Factor-aligned aspect-preserving PIL bicubic resize of a uint8 RGB HWC image (`COMP-6`).
/// Returns `(out_h, out_w, resized_f32_hwc)`.
pub fn smart_resize_bicubic_u8(
    src: &[u8],
    in_h: usize,
    in_w: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> crate::Result<(usize, usize, Vec<f32>)> {
    if !(in_h > 0 && in_w > 0 && factor > 0) {
        return Err(Error::Msg(format!(
            "smart_resize_bicubic_u8: zero dimension or factor ({in_w}x{in_h}, factor={factor})"
        )));
    }
    let (out_h, out_w) = smart_resize(in_h, in_w, factor, min_pixels, max_pixels);
    let resized = resize_bicubic_u8(src, in_h, in_w, out_h, out_w)?;
    Ok((out_h, out_w, resized))
}

/// Convert a uint8 HWC RGBA buffer (`[H, W, 4]`, `[0, 255]`) to a planar NCHW float buffer
/// (`[1, 4, H, W]`) normalized to `[-1.0, 1.0]` via `byte / 127.5 - 1.0` (`COMP-6`).
pub fn rgba8_to_nchw_f32(rgba_hwc: &[u8], width: usize, height: usize) -> crate::Result<Vec<f32>> {
    let hw = width
        .checked_mul(height)
        .ok_or_else(|| Error::Msg("rgba8_to_nchw_f32: dimension overflow".into()))?;
    let expected = hw
        .checked_mul(4)
        .ok_or_else(|| Error::Msg("rgba8_to_nchw_f32: byte length overflow".into()))?;
    if rgba_hwc.len() != expected {
        return Err(Error::Msg(format!(
            "rgba8_to_nchw_f32: expected {expected} bytes for {width}x{height} RGBA8, got {}",
            rgba_hwc.len()
        )));
    }
    let mut nchw = vec![0.0f32; expected];
    for i in 0..hw {
        let base = i * 4;
        nchw[i] = (rgba_hwc[base] as f32 / 127.5) - 1.0;
        nchw[hw + i] = (rgba_hwc[base + 1] as f32 / 127.5) - 1.0;
        nchw[2 * hw + i] = (rgba_hwc[base + 2] as f32 / 127.5) - 1.0;
        nchw[3 * hw + i] = (rgba_hwc[base + 3] as f32 / 127.5) - 1.0;
    }
    Ok(nchw)
}

/// Composite a straight-alpha uint8 HWC RGBA buffer (`[H, W, 4]`) over solid white `(255, 255, 255)`,
/// returning a uint8 HWC RGB buffer (`[H, W, 3]`) (`COMP-6`).
pub fn rgba_to_rgb_over_white_u8(rgba: &[u8]) -> crate::Result<Vec<u8>> {
    if !rgba.len().is_multiple_of(4) {
        return Err(Error::Msg(format!(
            "rgba_to_rgb_over_white_u8: buffer length {} is not a multiple of 4",
            rgba.len()
        )));
    }
    let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
    for px in rgba.chunks_exact(4) {
        let a = u32::from(px[3]);
        let inv_a = 255 - a;
        for &c in &px[..3] {
            let comp = (u32::from(c) * a + 255 * inv_a + 127) / 255;
            rgb.push(comp as u8);
        }
    }
    Ok(rgb)
}

/// Composite a planar NCHW RGBA float buffer (`[B, 4, H, W]` in `[-1.0, 1.0]`) over solid white
/// (`+1.0` in normalized `[-1.0, 1.0]` space), returning a planar NCHW RGB float buffer
/// (`[B, 3, H, W]` in `[-1.0, 1.0]`) (`COMP-6`):
/// `alpha = (a + 1) * 0.5`, `rgb_out = rgb * alpha + 1.0 * (1.0 - alpha)`.
pub fn rgba_to_rgb_over_white_nchw_f32(
    rgba_nchw: &[f32],
    batch: usize,
    height: usize,
    width: usize,
) -> crate::Result<Vec<f32>> {
    let hw = height
        .checked_mul(width)
        .ok_or_else(|| Error::Msg("rgba_to_rgb_over_white_nchw_f32: H*W overflow".into()))?;
    let expected = batch
        .checked_mul(4)
        .and_then(|n| n.checked_mul(hw))
        .ok_or_else(|| Error::Msg("rgba_to_rgb_over_white_nchw_f32: buffer overflow".into()))?;
    if rgba_nchw.len() != expected {
        return Err(Error::Msg(format!(
            "rgba_to_rgb_over_white_nchw_f32: expected {expected} elements for [{batch}, 4, {height}, {width}], got {}",
            rgba_nchw.len()
        )));
    }
    let mut rgb_nchw = vec![0.0f32; batch * 3 * hw];
    for b in 0..batch {
        let in_b = b * 4 * hw;
        let out_b = b * 3 * hw;
        let a_plane = &rgba_nchw[in_b + 3 * hw..in_b + 4 * hw];
        for c in 0..3 {
            let in_c = &rgba_nchw[in_b + c * hw..in_b + (c + 1) * hw];
            let out_c = &mut rgb_nchw[out_b + c * hw..out_b + (c + 1) * hw];
            for i in 0..hw {
                let alpha = (a_plane[i] + 1.0) * 0.5;
                out_c[i] = in_c[i] * alpha + (1.0 - alpha);
            }
        }
    }
    Ok(rgb_nchw)
}

#[cfg(test)]
mod tests {
    use super::{checked_image_buffer_len, resize_bicubic_f32, resize_bicubic_u8};

    #[test]
    fn bicubic_f32_matches_the_byte_resize_and_keeps_out_of_range_values() {
        let bytes: Vec<u8> = (0..12 * 9 * 3).map(|i| (60 + i * 37 % 120) as u8).collect();
        let floats: Vec<f32> = bytes.iter().map(|&v| f32::from(v)).collect();
        let expected = resize_bicubic_u8(&bytes, 9, 12, 4, 5).unwrap();
        let actual = resize_bicubic_f32(&floats, 9, 12, 4, 5).unwrap();
        for (a, b) in actual.iter().zip(&expected) {
            assert!((a - b).abs() <= 1.0, "{a} vs {b}");
        }
        let bright = resize_bicubic_f32(&[400.0; 12], 2, 2, 1, 1).unwrap();
        assert!(bright.iter().all(|v| (v - 400.0).abs() < 1e-3));
    }

    #[test]
    fn checked_image_buffer_len_handles_valid_zero_and_overflow_dimensions() {
        assert_eq!(checked_image_buffer_len(640, 480, 3), Some(921_600));
        assert_eq!(checked_image_buffer_len(0, usize::MAX, 4), Some(0));
        assert_eq!(checked_image_buffer_len(usize::MAX, 2, 1), None);
        assert_eq!(checked_image_buffer_len(usize::MAX / 2 + 1, 1, 2), None);
    }

    use super::*;

    #[test]
    fn resize_nearest_introduces_no_intermediate_values() {
        // F-075: nearest copies source samples (`floor(dst·in/out)`), never blends — so a mask can't
        // gain grays that flip a binarize. 1×2 [0,255] → 1×4 replicates each pixel; 1×4 → 1×2 picks
        // the floor-sampled source indices (0 and 2).
        assert_eq!(
            resize_nearest_u8(&[0u8, 255], 1, 2, 1, 4).unwrap(),
            vec![0.0, 0.0, 255.0, 255.0]
        );
        assert_eq!(
            resize_nearest_u8(&[10u8, 20, 30, 40], 1, 4, 1, 2).unwrap(),
            vec![10.0, 30.0]
        );
    }

    #[test]
    fn bicubic_rgb8_matches_pillow_13_pass_order() {
        use sha2::{Digest, Sha256};

        // Pillow 13.0.0 Image.resize(..., Resampling.BICUBIC) over this RGB pattern. Full
        // output digests cover rounding and saturation between passes as well as edge taps.
        let fixtures = [
            (
                (327, 281),
                (320, 256),
                "f6234ee5a7337641a111fbb515388ca7627d5f4d781a730f7a27c12a6ba2fb9f",
            ),
            (
                (263, 355),
                (256, 352),
                "53a827bec295d98351a455dde08a58ee4351d6f3525d100d414609f175a03636",
            ),
            (
                (23, 21),
                (20, 15),
                "b727b7e08ac4275ac3a8390883382b1ff84917cbd81bdd28053500d1e51af9fd",
            ),
            (
                (23, 21),
                (20, 14),
                "f97da4ae577a917c1b01c72c1a713afe8f2d1df30b3417289789e6aedb90aa8d",
            ),
            (
                (19, 21),
                (25, 15),
                "6ecfa431100dc80ead9c1afd1e8d2fe0756323a78dbacef6e1b50b86d9314a6c",
            ),
            (
                (19, 21),
                (25, 29),
                "c9c5ff9b0a28ead58d7363bdc0134055f85c763fd9a230c2e57e0a3f35398649",
            ),
            (
                (19, 21),
                (19, 15),
                "0e5d0a048cde931a7c87775c45ecea264e5db685ce01d43ae9ddf1da57537628",
            ),
        ];
        for (input, output, expected) in fixtures {
            let (width, height) = input;
            let src: Vec<_> = (0..height)
                .flat_map(|y| {
                    (0..width).flat_map(move |x| {
                        let edge = ((x / 7 + y / 9) % 2) * 37;
                        [
                            (13 * x + 3 * y + edge) as u8,
                            (7 * x + 19 * y + 256 - edge) as u8,
                            (x * x + 5 * y + edge) as u8,
                        ]
                    })
                })
                .collect();
            let got = resize_bicubic_rgb8(&src, input, output).unwrap();
            assert_eq!(
                format!("{:x}", Sha256::digest(&got)),
                expected,
                "resize {input:?} to {output:?}"
            );
        }
    }

    #[test]
    fn resize_accepts_correctly_sized_buffer() {
        // A well-formed 2×2 RGB buffer (12 bytes) resizes without erroring (the F-007 guard is a
        // no-op for valid inputs).
        let src = vec![0u8; 2 * 2 * 3];
        let out = resize_bicubic_u8(&src, 2, 2, 4, 4).unwrap();
        assert_eq!(out.len(), 4 * 4 * 3);
    }

    #[test]
    fn resize_rejects_undersized_buffer() {
        // F-007/F-055: claiming a 4×4 image from an 8-byte buffer must fail fast with a typed Err,
        // not an opaque out-of-bounds index deep in the resample loop (and not a panic).
        let src = vec![0u8; 8];
        let err = resize_bilinear_u8(&src, 4, 4, 2, 2).unwrap_err();
        assert!(err.to_string().contains("pixel buffer too small"));
    }

    #[test]
    fn resize_nearest_rejects_zero_source_dim() {
        // F-008/F-055: a 0-width source would make `c = len / (in_h*in_w)` divide by zero. Typed Err.
        let err = resize_nearest_u8(&[], 4, 0, 4, 4).unwrap_err();
        assert!(err.to_string().contains("zero dimension"));
    }

    #[test]
    fn resize_nearest_rejects_zero_target_dim() {
        // F-008/F-055: a 0 target edge divides by zero in the index map. Typed Err.
        let src = vec![0u8; 4 * 4 * 3];
        let err = resize_nearest_u8(&src, 4, 4, 0, 4).unwrap_err();
        assert!(err.to_string().contains("zero dimension"));
    }

    #[test]
    fn resize_windowed_rejects_zero_source_dim() {
        // L-E/F-055: the windowed path's buffer guard is vacuous when a source edge is 0
        // (`in_h*in_w*c == 0`); the dims guard returns a typed Err instead of silent uniform-black.
        let err = resize_bicubic_u8(&[], 0, 4, 4, 4).unwrap_err();
        assert!(err.to_string().contains("zero dimension"));
    }

    #[test]
    #[should_panic(expected = "exceeds i32::MAX")]
    fn contain_box_rejects_oversized_target_in_debug() {
        // L-E: a target edge above i32::MAX would wrap the `as i32` centering math. The debug_assert
        // makes the precondition explicit (this test runs in debug, like all `cargo test`).
        let _ = contain_box(100, 100, i32::MAX as u32 + 1, 200);
    }

    #[test]
    fn outpaint_border_mask_keeps_centered_source() {
        // A 50×100 source contained in a 200×200 canvas: long edge (100) fits → ratio 2.0 →
        // 100×200 kept rect, centered at left=50, top=0. White border L/R, black center column.
        let m = outpaint_border_mask(50, 100, 200, 200);
        assert_eq!((m.width, m.height), (200, 200));
        let px = |x: u32, y: u32| m.pixels[((y * 200 + x) * 3) as usize];
        assert_eq!(px(0, 100), 255, "left border = generate");
        assert_eq!(px(199, 100), 255, "right border = generate");
        assert_eq!(px(100, 100), 0, "center = keep");
        assert_eq!(px(50, 100), 0, "kept rect starts at left=50");
        assert_eq!(px(49, 100), 255, "just outside kept rect = generate");
    }

    #[test]
    fn union_masks_white_wins() {
        let a = Image {
            width: 2,
            height: 1,
            pixels: vec![255, 255, 255, 0, 0, 0],
        };
        let b = Image {
            width: 2,
            height: 1,
            pixels: vec![0, 0, 0, 0, 0, 0],
        };
        let u = union_masks(&a, &b).unwrap();
        assert_eq!(u.pixels, vec![255, 255, 255, 0, 0, 0]);
    }

    #[test]
    fn comp6_smart_resize_and_rgba_over_white_helpers() {
        let (h, w) = smart_resize(1024, 1024, 32, 32 * 32, 1024 * 1024);
        assert_eq!((h, w), (1024, 1024));

        // Half-factor ties-to-even (banker's rounding, matching Python's `round()`):
        // 238 / 28 = 8.5 -> 8 * 28 = 224; 280 / 28 = 10.0 -> 280
        assert_eq!(smart_resize(238, 280, 28, 3136, 12_845_056), (224, 280));
        // 42 / 28 = 1.5 -> 2 * 28 = 56; 70 / 28 = 2.5 -> 2 * 28 = 56
        assert_eq!(smart_resize(42, 70, 28, 3136, 12_845_056), (56, 56));
        // 98 / 28 = 3.5 -> 4 * 28 = 112
        assert_eq!(smart_resize(98, 28, 28, 3136, 12_845_056), (112, 28));

        // Large dimensions clamp down to <= max_pixels while staying multiples of 32
        let (h_down, w_down) = smart_resize(2048, 2048, 32, 32 * 32, 384 * 384);
        assert_eq!(h_down % 32, 0);
        assert_eq!(w_down % 32, 0);
        assert!(h_down * w_down <= 384 * 384);

        // Small dimensions scale up to >= min_pixels while staying multiples of 32
        let (h_up, w_up) = smart_resize(16, 16, 32, 256 * 256, 1024 * 1024);
        assert_eq!(h_up % 32, 0);
        assert_eq!(w_up % 32, 0);
        assert!(h_up * w_up >= 256 * 256);

        // RGBA8 over white u8
        let rgba = vec![
            0u8, 0, 0, 0, // transparent black -> white
            0, 0, 0, 255, // opaque black -> black
        ];
        let rgb = rgba_to_rgb_over_white_u8(&rgba).unwrap();
        assert_eq!(rgb, vec![255, 255, 255, 0, 0, 0]);

        // RGBA8 to NCHW f32 and NCHW RGBA over white f32
        let nchw = rgba8_to_nchw_f32(&rgba, 2, 1).unwrap();
        let rgb_nchw = rgba_to_rgb_over_white_nchw_f32(&nchw, 1, 1, 2).unwrap();
        // Pixel 0 (alpha=0 -> a=-1 -> alpha=0) composites to +1.0 (white)
        // Pixel 1 (alpha=255 -> a=+1 -> alpha=1) composites to -1.0 (black)
        assert!((rgb_nchw[0] - 1.0).abs() < 1e-5);
        assert!((rgb_nchw[1] - (-1.0)).abs() < 1e-5);
    }
}

/// Shared caller-selected image fitting, independent of any model or backend.
pub mod fit;
