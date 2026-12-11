//! Native RGB8 implementation of the same-size path in upstream ideogram4/snapback.py.

use std::sync::OnceLock;

use gen_core::Image;

const THRESHOLD: f32 = 15.0;
const SIGMA: f64 = 8.0;
const FEATHER: usize = 60;
const DISTANCE_UNIT: u32 = 1 << 16;
// DIST_L2 with the 5×5 chamfer mask, encoded at 16 bits per pixel unit.
const DIAGONAL: u32 = 91_750; // round(1.4 * DISTANCE_UNIT)
const KNIGHT: u32 = 143_976; // round(2.1969 * DISTANCE_UNIT)
const DISTANCE_CAP: u32 = 62 * DISTANCE_UNIT;

/// Replace pixels in place. The caller has checked equal nonzero dimensions and RGB byte lengths.
pub(super) fn restore(output: &mut Image, reference: &Image) {
    let (width, height) = (output.width as usize, output.height as usize);
    let core = change_core(&output.pixels, &reference.pixels, width, height);
    if core.iter().all(|&changed| !changed) {
        output.pixels.copy_from_slice(&reference.pixels);
        return;
    }
    if core.iter().all(|&changed| changed) {
        return;
    }

    let stride = width + 4;
    let distance = chamfer_distance(&core, width, height);
    let shift = shade_shift(&output.pixels, &reference.pixels, width, &core, &distance);
    for (y, (out_row, ref_row)) in output
        .pixels
        .chunks_exact_mut(width * 3)
        .zip(reference.pixels.chunks_exact(width * 3))
        .enumerate()
    {
        for (x, (dst, src)) in out_row
            .chunks_exact_mut(3)
            .zip(ref_row.chunks_exact(3))
            .enumerate()
        {
            let d = distance[(y + 2) * stride + x + 2];
            if d >= FEATHER as u32 * DISTANCE_UNIT {
                dst.copy_from_slice(src);
                continue;
            }
            let percent = 1.0 - (d as f32 / DISTANCE_UNIT as f32) / FEATHER as f32;
            let alpha = percent * percent * (3.0 - 2.0 * percent);
            if let Some(shift) = shift {
                let lab = to_lab(dst);
                dst.copy_from_slice(&from_lab(std::array::from_fn(|i| lab[i] + shift[i])));
            }
            for (out, &original) in dst.iter_mut().zip(src) {
                *out = (f32::from(original) * (1.0 - alpha) + f32::from(*out) * alpha) as u8;
            }
        }
    }
}

fn difference<'a>(out: &'a [u8], reference: &'a [u8]) -> impl Iterator<Item = f32> + 'a {
    out.chunks_exact(3)
        .zip(reference.chunks_exact(3))
        .map(|(out, reference)| {
            let sum: u16 = out
                .iter()
                .zip(reference)
                .map(|(&a, &b)| u16::from(a.abs_diff(b)))
                .sum();
            f32::from(sum) / 3.0
        })
}

fn change_core(output: &[u8], reference: &[u8], width: usize, height: usize) -> Vec<bool> {
    // A Gaussian average cannot cross the threshold when every input is on the same side.
    // Keep a margin so floating-point convolution also cannot cross here.
    let (low, high) = difference(output, reference)
        .fold((255.0f32, 0.0f32), |(lo, hi), d| (lo.min(d), hi.max(d)));
    if high < THRESHOLD - 0.001 || low > THRESHOLD + 0.001 {
        return vec![high >= THRESHOLD; width * height];
    }
    let radius = (4.0 * SIGMA) as usize;
    let unnormalized: Vec<f64> = (0..=2 * radius)
        .map(|i| {
            let x = (i as f64 - radius as f64) / SIGMA;
            (-0.5 * x * x).exp()
        })
        .collect();
    let sum: f64 = unnormalized.iter().sum();
    let weights: Vec<f32> = unnormalized.into_iter().map(|w| (w / sum) as f32).collect();
    let mut horizontal = vec![0.0f32; width * height];
    let mut padded = vec![0.0f32; width + 2 * radius];
    let mut row = vec![0.0f32; width];
    for (y, filtered) in horizontal.chunks_exact_mut(width).enumerate() {
        let rgb = y * width * 3..(y + 1) * width * 3;
        for (d, sample) in row
            .iter_mut()
            .zip(difference(&output[rgb.clone()], &reference[rgb]))
        {
            *d = sample;
        }
        if width == 1 {
            filtered.copy_from_slice(&row);
            continue;
        }
        padded[radius..radius + width].copy_from_slice(&row);
        for i in 0..radius {
            padded[i] = row[reflect101(i as isize - radius as isize, width)];
            padded[width + radius + i] = row[reflect101((width + i) as isize, width)];
        }
        // Match OpenCV 5.1's float32 RowVec_32f on the FMA path. The accumulation order and
        // fused rounding matter because the next stage classifies exactly at a threshold.
        for (&weight, offset) in weights.iter().zip(0..) {
            for (a, &d) in filtered.iter_mut().zip(&padded[offset..offset + width]) {
                *a = d.mul_add(weight, *a);
            }
        }
    }
    // GaussianBlur skips the corresponding pass when one image dimension is one.
    if height == 1 {
        return horizontal.into_iter().map(|d| d >= THRESHOLD).collect();
    }
    let mut core = Vec::with_capacity(width * height);
    for (y, center) in horizontal.chunks_exact(width).enumerate() {
        for (a, &d) in row.iter_mut().zip(center) {
            *a = weights[radius] * d;
        }
        // OpenCV's SymmColumnVec_32f starts at the center, then folds symmetric pairs
        // from the nearest taps outward. Each pair is rounded before its fused multiply-add.
        for (offset, &weight) in weights[radius + 1..].iter().enumerate() {
            let offset = offset + 1;
            let above_y = reflect101(y as isize - offset as isize, height);
            let below_y = reflect101((y + offset) as isize, height);
            let above = &horizontal[above_y * width..][..width];
            let below = &horizontal[below_y * width..][..width];
            for ((a, &top), &bottom) in row.iter_mut().zip(above).zip(below) {
                *a = (top + bottom).mul_add(weight, *a);
            }
        }
        core.extend(row.iter().map(|&d| d >= THRESHOLD));
    }
    core
}

/// GaussianBlur uses BORDER_REFLECT_101, which skips the edge pixel while reflecting.
fn reflect101(position: isize, len: usize) -> usize {
    if len == 1 {
        return 0;
    }
    let last = len as isize - 1;
    let phase = position.rem_euclid(2 * last);
    phase.min(2 * last - phase) as usize
}

fn chamfer_distance(core: &[bool], width: usize, height: usize) -> Vec<u32> {
    // A two-pixel halo supplies a finite upper bound on out-of-image neighbors. Only distances
    // at most 62 are needed (feather plus the ellipse boundary check), so no larger values matter.
    let stride = width + 4;
    let mut distance = vec![DISTANCE_CAP; stride * (height + 4)];
    let neighbors = [
        (1, DISTANCE_UNIT),
        (stride - 2, KNIGHT),
        (stride - 1, DIAGONAL),
        (stride, DISTANCE_UNIT),
        (stride + 1, DIAGONAL),
        (stride + 2, KNIGHT),
        (2 * stride - 1, KNIGHT),
        (2 * stride + 1, KNIGHT),
    ];
    for y in 0..height {
        for x in 0..width {
            let i = (y + 2) * stride + x + 2;
            if core[y * width + x] {
                distance[i] = 0;
            } else {
                let mut d = DISTANCE_CAP;
                for (offset, cost) in neighbors {
                    d = d.min(distance[i - offset] + cost);
                }
                distance[i] = d;
            }
        }
    }
    for y in (0..height).rev() {
        for x in (0..width).rev() {
            let i = (y + 2) * stride + x + 2;
            let mut d = distance[i];
            if d > DISTANCE_UNIT {
                for (offset, cost) in neighbors {
                    d = d.min(distance[i + offset] + cost);
                }
                distance[i] = d;
            }
        }
    }
    distance
}

fn shade_shift(
    output: &[u8],
    reference: &[u8],
    width: usize,
    core: &[bool],
    distance: &[u32],
) -> Option<[f32; 3]> {
    let height = core.len() / width;
    let mut nearest_x = vec![(FEATHER + 1) as u8; core.len()];
    // Horizontal distance to the closest core in each row. This makes an exact ellipse query
    // independent of the ellipse's span in each row.
    for (mask, row) in core
        .chunks_exact(width)
        .zip(nearest_x.chunks_exact_mut(width))
    {
        let mut distance = FEATHER as u8;
        for (&changed, slot) in mask.iter().zip(row.iter_mut()) {
            distance = if changed {
                0
            } else {
                (distance + 1).min(FEATHER as u8 + 1)
            };
            *slot = distance;
        }
        distance = FEATHER as u8;
        for (&changed, slot) in mask.iter().zip(row.iter_mut()).rev() {
            distance = if changed {
                0
            } else {
                (distance + 1).min(FEATHER as u8 + 1)
            };
            *slot = (*slot).min(distance);
        }
    }
    let ellipse = (0..=FEATHER)
        .map(|dy| {
            ((FEATHER * FEATHER - dy * dy) as f64)
                .sqrt()
                .round_ties_even() as u8
        })
        .collect::<Vec<_>>();

    let mut count = 0;
    let mut sums = [[0.0f64; 3]; 2];
    for y in 0..height {
        for x in 0..width {
            let d = distance[(y + 2) * (width + 4) + x + 2];
            if d == 0 || d >= DISTANCE_CAP {
                continue;
            }
            // The chamfer metric lies within 2% of Euclidean distance. Ellipse row rounding
            // shifts its radius by at most 0.5 pixels; only query exact rows near the rim.
            let in_ring = d <= 58 * DISTANCE_UNIT
                || (y.saturating_sub(FEATHER)..=(y + FEATHER).min(height - 1))
                    .any(|row| nearest_x[row * width + x] <= ellipse[row.abs_diff(y)]);
            if in_ring {
                let i = (y * width + x) * 3;
                for (sum, pixels) in sums.iter_mut().zip([output, reference]) {
                    let lab = to_lab(&pixels[i..i + 3]);
                    for c in 0..3 {
                        sum[c] += f64::from(lab[c]);
                    }
                }
                count += 1;
            }
        }
    }
    (count > 50).then(|| {
        std::array::from_fn(|i| {
            (sums[1][i] / count as f64) as f32 - (sums[0][i] / count as f64) as f32
        })
    })
}

const WHITE: [f64; 3] = [0.950456, 1.0, 1.088754];
const RGB_TO_XYZ: [[f64; 3]; 3] = [
    [0.412453, 0.357580, 0.180423],
    [0.212671, 0.715160, 0.072169],
    [0.019334, 0.119193, 0.950227],
];
const XYZ_TO_RGB: [[f64; 3]; 3] = [
    [3.240479, -1.537150, -0.498535],
    [-0.969256, 1.875992, 0.041556],
    [0.055648, -0.204043, 1.057311],
];
const LAB_LATTICE: usize = 33;
const LAB_UNIT: i32 = 1 << 14;
const LAB_FRACTIONS: usize = 16;
const LAB_CELL: usize = LAB_UNIT as usize / (LAB_LATTICE - 1);
const LAB_WEIGHT: i32 = (LAB_FRACTIONS * LAB_FRACTIONS * LAB_FRACTIONS) as i32;

fn lattice_index(r: usize, g: usize, b: usize) -> usize {
    (r * LAB_LATTICE + g) * LAB_LATTICE + b
}

fn lab_lattice() -> &'static [[u16; 3]] {
    static LATTICE: OnceLock<Vec<[u16; 3]>> = OnceLock::new();
    LATTICE.get_or_init(|| {
        let linear: [f64; LAB_LATTICE] = std::array::from_fn(|i| {
            let s = i as f64 / (LAB_LATTICE - 1) as f64;
            if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            }
        });
        let lab_curve = |xyz: f64| {
            if xyz > 216.0 / 24389.0 {
                xyz.cbrt()
            } else {
                (841.0 / 108.0) * xyz + 4.0 / 29.0
            }
        };
        let mut lut = Vec::with_capacity(LAB_LATTICE.pow(3));
        for &r in &linear {
            for &g in &linear {
                for &b in &linear {
                    let [x, y, z] = std::array::from_fn(|c| {
                        let [cr, cg, cb] = RGB_TO_XYZ[c];
                        lab_curve((cr * r + cg * g + cb * b) / WHITE[c])
                    });
                    let l = (116.0 * y - 16.0) / 100.0;
                    let a = (500.0 * (x - y) + 128.0) / 256.0;
                    let b = (200.0 * (y - z) + 128.0) / 256.0;
                    lut.push([l, a, b].map(|v| (v * f64::from(LAB_UNIT)).round_ties_even() as u16));
                }
            }
        }
        lut
    })
}

fn to_lab(rgb: &[u8]) -> [f32; 3] {
    // OpenCV float RGB->Lab uses a 33-cubed RGB lookup lattice quantized to 14 bits.
    // Interpolate the eight enclosing colors with four fractional bits per coordinate.
    let coordinates = [rgb[0], rgb[1], rgb[2]].map(|v| {
        let fixed = (f32::from(v) * (LAB_UNIT as f32 / 255.0)).round_ties_even() as usize;
        let cell = fixed / LAB_CELL;
        let upper = (cell + 1).min(LAB_LATTICE - 1);
        let fraction = fixed % LAB_CELL / (LAB_CELL / LAB_FRACTIONS);
        [(cell, LAB_FRACTIONS - fraction), (upper, fraction)]
    });
    let mut sum = [0; 3];
    let lattice = lab_lattice();
    for (r, rw) in coordinates[0] {
        for (g, gw) in coordinates[1] {
            for (b, bw) in coordinates[2] {
                let weight = (rw * gw * bw) as i32;
                let color = lattice[lattice_index(r, g, b)];
                for i in 0..3 {
                    sum[i] += weight * i32::from(color[i]);
                }
            }
        }
    }
    let [l, a, b] = sum.map(|v| ((v + LAB_WEIGHT / 2) / LAB_WEIGHT) as f32 / LAB_UNIT as f32);
    [l * 100.0, a * 256.0 - 128.0, b * 256.0 - 128.0]
}

fn from_lab([l, a, b]: [f32; 3]) -> [u8; 3] {
    let fy = (f64::from(l) + 16.0) / 116.0;
    let lab_curve_inverse = |f: f64| {
        if f > 6.0 / 29.0 {
            f * f * f
        } else {
            (108.0 / 841.0) * (f - 4.0 / 29.0)
        }
    };
    let x = lab_curve_inverse(fy + f64::from(a) / 500.0) * WHITE[0];
    let y = lab_curve_inverse(fy);
    let z = lab_curve_inverse(fy - f64::from(b) / 200.0) * WHITE[2];
    XYZ_TO_RGB.map(|[cx, cy, cz]| {
        let linear = (cx * x + cy * y + cz * z).clamp(0.0, 1.0);
        let srgb = if linear <= 0.0031308 {
            linear * 12.92
        } else {
            1.055 * linear.powf(1.0 / 2.4) - 0.055
        };
        (srgb * 255.0).round_ties_even() as u8
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unchanged_pixels_are_byte_exact_and_core_and_feather_match_upstream() {
        let (width, height) = (192, 144);
        let mut pixels = Vec::new();
        let mut edited = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let rgb = [
                    (24 + (5 * x + y) % 100) as u8,
                    (60 + (2 * x + y) % 100) as u8,
                    (50 + (x + 3 * y) % 100) as u8,
                ];
                pixels.extend_from_slice(&rgb);
                if (18..90).contains(&y) && (20..77).contains(&x) {
                    edited.extend_from_slice(&[245, 30, 210]);
                } else {
                    edited.extend_from_slice(&[rgb[0] + 3, rgb[1] - 2, rgb[2] + 6]);
                }
            }
        }
        let reference = Image {
            width,
            height,
            pixels,
        };
        let mut output = Image {
            width,
            height,
            pixels: edited,
        };
        restore(&mut output, &reference);
        for y in 0..height {
            for x in 148..width {
                let i = ((y * width + x) * 3) as usize;
                assert_eq!(&output.pixels[i..i + 3], &reference.pixels[i..i + 3]);
            }
        }
        // Pinned Python Snapback + OpenCV 5.1.0. RGB blend is exact in the unchanged region;
        // allow one channel level for the Lab-to-RGB conversion in the edited region.
        for (x, y, expected) in [
            (0, 0, [24, 59, 50]),
            (21, 20, [243, 43, 204]),
            (55, 45, [243, 43, 204]),
            (95, 45, [43, 94, 80]),
            (115, 55, [52, 145, 130]),
            (135, 75, [74, 105, 110]),
        ] {
            let i = ((y * width + x) * 3) as usize;
            for (&actual, expected) in output.pixels[i..i + 3].iter().zip(expected) {
                assert!(
                    actual.abs_diff(expected) <= 1,
                    "({x}, {y}): {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn near_threshold_stripes_match_opencv_change_core_and_composite() {
        let (width, height) = (256, 256);
        let reference = Image {
            width,
            height,
            pixels: vec![110; (width * height * 3) as usize],
        };
        let mut output = reference.clone();
        for (pixel, rgb) in output.pixels.chunks_exact_mut(3).enumerate() {
            rgb[0] = [194, 116, 65][(pixel % width as usize) % 3];
        }
        let core = change_core(
            &output.pixels,
            &reference.pixels,
            width as usize,
            height as usize,
        );
        // In OpenCV 5.1.0 the interior of the third stripe in each repeating triplet
        // lands two float32 ULPs below the threshold, despite initially averaging 15.
        let expected: Vec<_> = (0..width)
            .map(|x| ((34..224).contains(&x) && x % 3 == 1) || (x >= 224 && x != 225))
            .collect();
        for row in core.chunks_exact(width as usize) {
            assert_eq!(row, expected);
        }
        restore(&mut output, &reference);
        for (x, expected) in [
            (49, [88, 107, 110]),
            (100, [88, 107, 110]),
            (101, [0, 106, 110]),
        ] {
            let start = x * 3;
            for (&actual, expected) in output.pixels[start..start + 3].iter().zip(expected) {
                assert!(
                    actual.abs_diff(expected) <= 1,
                    "x={x}: {actual} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn no_change_restores_and_complete_change_preserves_the_decode() {
        let reference = Image {
            width: 1,
            height: 1,
            pixels: vec![10, 100, 200],
        };
        let mut small_change = Image {
            pixels: vec![12, 104, 200],
            ..reference.clone()
        };
        restore(&mut small_change, &reference);
        assert_eq!(small_change, reference);

        let mut major_change = Image {
            pixels: vec![230, 30, 0],
            ..reference.clone()
        };
        let original = major_change.clone();
        restore(&mut major_change, &reference);
        assert_eq!(major_change, original);
    }
}
