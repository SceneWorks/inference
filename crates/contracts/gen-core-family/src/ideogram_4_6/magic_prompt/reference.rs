//! Ordered Magic Prompt references use original dimensions for text and a thumbnail for vision.

use std::borrow::Cow;

use gen_core::{imageops, Image, Result};

pub const REFERENCE_MAX_SIDE_PX: u32 = 1024;
pub const REFERENCE_JPEG_QUALITY: u8 = 90;

/// Upstream returns small RGB inputs unchanged. Larger inputs take the Pillow-style
/// thumbnail and quality-90 round trip through the shared 4:2:0 JPEG pixel path.
pub fn prepare_reference(image: &Image) -> Result<Cow<'_, Image>> {
    super::super::validate_rgb(image, "Magic Prompt reference")?;
    let (width, height) = (image.width, image.height);
    if width.max(height) <= REFERENCE_MAX_SIDE_PX {
        return Ok(Cow::Borrowed(image));
    }
    let (out_w, out_h) = thumbnail_size(width, height);
    let pixels = imageops::resize_bicubic_rgb8_reducing_gap_2(
        &image.pixels,
        (width as usize, height as usize),
        (out_w as usize, out_h as usize),
    )?;
    Ok(Cow::Owned(Image {
        width: out_w,
        height: out_h,
        pixels: imageops::jpeg_round_trip_rgb8(&pixels, out_w, out_h, REFERENCE_JPEG_QUALITY)?,
    }))
}

fn thumbnail_size(width: u32, height: u32) -> (u32, u32) {
    let max_side = f64::from(REFERENCE_MAX_SIDE_PX);
    let aspect = f64::from(width) / f64::from(height);
    let round_aspect = |value: f64, error: &dyn Fn(f64) -> f64| {
        let low = value.floor();
        let high = value.ceil();
        let rounded = if error(low) <= error(high) { low } else { high };
        rounded.max(1.0) as u32
    };
    if aspect <= 1.0 {
        let width = round_aspect(max_side * aspect, &|x| (aspect - x / max_side).abs());
        (width, REFERENCE_MAX_SIDE_PX)
    } else {
        let height = round_aspect(max_side / aspect, &|y| {
            if y == 0.0 {
                0.0
            } else {
                (aspect - max_side / y).abs()
            }
        });
        (REFERENCE_MAX_SIDE_PX, height)
    }
}
