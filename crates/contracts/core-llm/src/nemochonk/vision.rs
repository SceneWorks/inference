//! Nano image inputs, following mistral-common 2.0.0rc1's ImageEncoder.
//! The encoder convolves RGB planes in raster order. Its projector merges
//! adjacent patches *after* the tower, so prompt markers use a coarser grid.

use super::{IMAGE_SIZE, PATCH_SIZE, SPATIAL_MERGE_SIZE};
use crate::vision_preprocess::{PreprocessError, Result};

pub mod grid;

pub const IMAGE_TOKEN_ID: u32 = 10;
pub const IMAGE_BREAK_TOKEN_ID: u32 = 12;
pub const IMAGE_END_TOKEN_ID: u32 = 13;
const TOKEN_EDGE: usize = PATCH_SIZE * SPATIAL_MERGE_SIZE;
const MEAN: [f32; 3] = [
    0.48145466f64 as f32,
    0.4578275f64 as f32,
    0.40821073f64 as f32,
];
const STD: [f32; 3] = [
    0.26862954f64 as f32,
    0.26130258f64 as f32,
    0.27577711f64 as f32,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageGeometry {
    /// Resized pixel dimensions, each a multiple of the merged patch edge.
    pub width: usize,
    pub height: usize,
}

impl ImageGeometry {
    /// Unmerged vision tower grid (rows, columns).
    pub fn patch_grid(&self) -> (usize, usize) {
        (self.height / PATCH_SIZE, self.width / PATCH_SIZE)
    }

    /// Merged language grid (rows, columns), excluding row terminators.
    pub fn token_grid(&self) -> (usize, usize) {
        (self.height / TOKEN_EDGE, self.width / TOKEN_EDGE)
    }

    pub fn token_ids(&self) -> Vec<u32> {
        let (rows, columns) = self.token_grid();
        let mut tokens = Vec::with_capacity(rows * (columns + 1));
        for row in 0..rows {
            tokens.resize(tokens.len() + columns, IMAGE_TOKEN_ID);
            tokens.push(if row + 1 == rows {
                IMAGE_END_TOKEN_ID
            } else {
                IMAGE_BREAK_TOKEN_ID
            });
        }
        tokens
    }
}

/// Determine image markers before decoding pixels. The reference first rounds
/// the scaled sides to pixels (Python round), then rounds up to whole tokens.
pub fn geometry(width: usize, height: usize) -> Result<ImageGeometry> {
    if width == 0 || height == 0 {
        return Err(PreprocessError(
            "Nano image dimensions must be positive".into(),
        ));
    }
    let ratio = width.max(height) as f64 / IMAGE_SIZE as f64;
    let align = |side: usize| {
        let scaled = if ratio > 1.0 {
            ((side as f64 / ratio).round_ties_even() as usize).max(1)
        } else {
            side
        };
        scaled.div_ceil(TOKEN_EDGE) * TOKEN_EDGE
    };
    Ok(ImageGeometry {
        width: align(width),
        height: align(height),
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct PreparedImage {
    pub geometry: ImageGeometry,
    /// Contiguous [3, height, width] float32 RGB, before patch convolution.
    pub pixels_chw: Vec<f32>,
}

/// Validate raw RGB8 dimensions and length before expanding the prompt or allocating pixels.
pub fn validate_image(rgb: &[u8], width: usize, height: usize) -> Result<ImageGeometry> {
    let geometry = geometry(width, height)?;
    if width.checked_mul(height).and_then(|n| n.checked_mul(3)) != Some(rgb.len()) {
        return Err(PreprocessError(format!(
            "invalid Nano RGB buffer for {width}x{height}"
        )));
    }
    Ok(geometry)
}

/// Preprocess one decoded, interleaved RGB8 image. Keep fractional channel
/// values during resize. The shared PIL resamplers round to bytes at each pass.
pub fn prepare_image(rgb: &[u8], width: usize, height: usize) -> Result<PreparedImage> {
    let geometry = validate_image(rgb, width, height)?;
    let area = geometry.width * geometry.height;
    let mut pixels_chw = vec![0.0; 3 * area];
    if width == geometry.width && height == geometry.height {
        for (i, pixel) in rgb.as_chunks::<3>().0.iter().enumerate() {
            for channel in 0..3 {
                pixels_chw[channel * width * height + i] = pixel[channel] as f32;
            }
        }
    } else if width.is_multiple_of(geometry.width) && height.is_multiple_of(geometry.height) {
        resize_boxes(rgb, width, height, geometry, &mut pixels_chw);
    } else {
        resize_area(rgb, width, height, geometry, &mut pixels_chw);
    }
    for (channel, plane) in pixels_chw.chunks_exact_mut(area).enumerate() {
        for value in plane {
            *value = (*value / 255.0 - MEAN[channel]) / STD[channel];
        }
    }
    Ok(PreparedImage {
        geometry,
        pixels_chw,
    })
}

// OpenCV uses one box sum and reciprocal for integer decimation.
fn resize_boxes(rgb: &[u8], width: usize, height: usize, out: ImageGeometry, chw: &mut [f32]) {
    let dx = width / out.width;
    let dy = height / out.height;
    let scale = 1.0 / (dx * dy) as f32;
    for (y, rows) in rgb.chunks_exact(width * 3 * dy).enumerate() {
        for x in 0..out.width {
            let mut sum = [0f32; 3];
            for row in rows.chunks_exact(width * 3) {
                for pixel in &row.as_chunks::<3>().0[x * dx..(x + 1) * dx] {
                    for channel in 0..3 {
                        sum[channel] += pixel[channel] as f32;
                    }
                }
            }
            for channel in 0..3 {
                chw[channel * out.width * out.height + y * out.width + x] = sum[channel] * scale;
            }
        }
    }
}

// Match OpenCV INTER_AREA for f32 RGB. Shrinking both axes uses the
// overlapping pixel areas. If either axis grows, OpenCV instead uses
// two samples on *both* axes, even when the other axis shrinks.
fn weights(input: usize, output: usize, grow: bool) -> Vec<Vec<(usize, f32)>> {
    let inverse = output as f64 / input as f64;
    let scale = 1.0 / inverse;
    (0..output)
        .map(|i| {
            let start = i as f64 * scale;
            let first = start.floor() as usize;
            if grow {
                let offset = ((i + 1) as f64 - (first + 1) as f64 * inverse) as f32;
                let fraction = if first + 1 == input {
                    0.0
                } else {
                    offset.max(0.0).fract()
                };
                return vec![
                    (first, 1.0 - fraction),
                    ((first + 1).min(input - 1), fraction),
                ];
            }
            let end = start + scale;
            let span = scale.min(input as f64 - start);
            (first..(end.ceil() as usize).min(input))
                .filter_map(|j| {
                    let overlap = end.min((j + 1) as f64) - start.max(j as f64);
                    (overlap > 1e-3).then_some((j, (overlap.min(span) / span) as f32))
                })
                .collect()
        })
        .collect()
}

fn resize_area(rgb: &[u8], width: usize, height: usize, out: ImageGeometry, chw: &mut [f32]) {
    let grow = out.width > width || out.height > height;
    let mut horizontal = weights(width, out.width, grow);
    // OpenCV's arm64 growing pass vectorizes four f32 lanes at a time up
    // to the right border. The scalar remainder fuses the first tap.
    let mut scalar_start = 0;
    let mut vertical = weights(height, out.height, grow);
    if grow {
        let border = horizontal.partition_point(|column| column[0].0 + 1 < width);
        scalar_start = border * 3 / 4 * 4;
        for columns in &mut horizontal[scalar_start / 3..] {
            columns.reverse();
        }
        for rows in &mut vertical {
            rows.reverse();
        }
    }
    for (y, rows) in vertical.iter().enumerate() {
        for (x, columns) in horizontal.iter().enumerate() {
            let mut total = [0f32; 3];
            for &(sy, beta) in rows {
                let mut row = [0f32; 3];
                for &(sx, alpha) in columns {
                    let offset = (sy * width + sx) * 3;
                    for channel in 0..3 {
                        let pixel = rgb[offset + channel] as f32;
                        row[channel] = if grow && x * 3 + channel < scalar_start {
                            row[channel] + pixel * alpha
                        } else {
                            pixel.mul_add(alpha, row[channel])
                        };
                    }
                }
                for channel in 0..3 {
                    // The pinned arm64 reference fuses the first vertical
                    // tap when growing, or the scalar tail of a shrinking row.
                    let fused = if grow {
                        sy == rows[1].0
                    } else {
                        (out.width - x) * 3 - channel <= 4
                    };
                    total[channel] = if fused {
                        row[channel].mul_add(beta, total[channel])
                    } else {
                        total[channel] + row[channel] * beta
                    };
                }
            }
            for channel in 0..3 {
                chw[channel * out.width * out.height + y * out.width + x] = total[channel];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn marker_rows_cover_merged_patches_and_replace_the_last_break() {
        let grid = geometry(29, 57).unwrap();
        assert_eq!(grid.patch_grid(), (6, 4));
        assert_eq!(grid.token_grid(), (3, 2));
        assert_eq!(grid.token_ids(), [10, 10, 12, 10, 10, 12, 10, 10, 13]);
        assert_eq!(geometry(1, 1).unwrap().token_ids(), [10, 13]);
        let full = geometry(1540, 1540).unwrap();
        assert_eq!(full.patch_grid(), (110, 110));
        assert_eq!(full.token_ids().len(), 3080);
    }

    #[test]
    fn scale_rounds_to_pixels_before_rounding_up_to_merged_patches() {
        assert_eq!(geometry(3080, 57).unwrap().token_grid(), (1, 55));
        assert_eq!(geometry(58, 3080).unwrap().token_grid(), (55, 2));
        assert_eq!(geometry(1, 99999).unwrap().token_grid(), (55, 1));
        assert_eq!(geometry(1541, 1541).unwrap().token_grid(), (55, 55));
    }

    #[test]
    fn refuse_invalid_rgb_geometry_or_length_before_resize() {
        assert!(geometry(0, 1).is_err());
        assert!(geometry(1, 0).is_err());
        assert!(prepare_image(&[], usize::MAX, 2).is_err());
        assert!(prepare_image(&[0, 0], 1, 1).is_err());
        assert!(prepare_image(&[0, 0, 0, 0], 1, 1).is_err());
    }

    #[test]
    fn normalized_rgb_planes_match_mistral_common() {
        // The reference size is tuple(n * 28 for n in encoder._image_to_num_tokens(image)).
        // transform_image(Image.fromarray(arange(w*h*3, dtype=uint8).reshape(h,w,3)), size)
        // mistral-common 2.0.0rc1, OpenCV 5.1.0 arm64, SHA-256 of little-endian CHW f32.
        for (width, height, expected) in [
            (
                56,
                28,
                "b762652ab48b0c83ae6da3c7e53aa9d10b94229da89cbcbcc1e3456d512a45ef",
            ),
            (
                31,
                15,
                "9785d2c0d2b4074876f73d5c778875b179395529bb57985fa09c1dc83239ac67",
            ),
            (
                103,
                229,
                "dbb105f97c5cbbaf7bf00ca6b7084169b91fd73c5f358880f92bb97e1fa81edd",
            ),
            (
                1700,
                7,
                "9f8a849602c4e517f98c3165d2a7b831dbce585474f18787282d29f815719ced",
            ),
            (
                1541,
                29,
                "7b0013b9a56576374bc80fbccb91bff6aa508d18cfb9c07f6e43f5b85400e398",
            ),
            (
                1567,
                113,
                "d15f3c6d5172eb944151b17653a02d794167cbc06b38cd76355b9a4df87bb9a8",
            ),
            (
                3080,
                56,
                "36e1cd839f0ebc159fc3fcf1bdec9a2ddb27a0930ede359033eefb9e99c4455c",
            ),
        ] {
            let rgb: Vec<_> = (0..width * height * 3).map(|i| i as u8).collect();
            let image = prepare_image(&rgb, width, height).unwrap();
            let mut hash = Sha256::new();
            for value in image.pixels_chw {
                hash.update(value.to_le_bytes());
            }
            assert_eq!(
                format!("{:x}", hash.finalize()),
                expected,
                "{width}x{height}"
            );
        }
    }
}
