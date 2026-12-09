//! Ordered Magic Prompt references use original dimensions for text and a thumbnail for vision.

use std::borrow::Cow;

use gen_core::{Error, Image, Result};
use image::codecs::jpeg::JpegEncoder;
use image::{ExtendedColorType, ImageEncoder, ImageFormat};

pub const REFERENCE_MAX_SIDE_PX: u32 = 1024;
pub const REFERENCE_JPEG_QUALITY: u8 = 90;

/// Upstream returns small RGB inputs unchanged. Larger inputs take the Pillow-style
/// thumbnail and JPEG quality-90 round trip. The portable JPEG codec's sampling and
/// rounding can yield different RGB bytes from Pillow/libjpeg.
pub fn prepare_reference(image: &Image) -> Result<Cow<'_, Image>> {
    super::super::validate_rgb(image, "Magic Prompt reference")?;
    let (width, height) = (image.width, image.height);
    if width.max(height) <= REFERENCE_MAX_SIDE_PX {
        return Ok(Cow::Borrowed(image));
    }
    let (out_w, out_h) = thumbnail_size(width, height);
    let pixels = gen_core::imageops::resize_bicubic_rgb8_reducing_gap_2(
        &image.pixels,
        (width as usize, height as usize),
        (out_w as usize, out_h as usize),
    )?;
    let mut encoded = Vec::new();
    JpegEncoder::new_with_quality(&mut encoded, REFERENCE_JPEG_QUALITY)
        .write_image(&pixels, out_w, out_h, ExtendedColorType::Rgb8)
        .map_err(|error| Error::Msg(format!("Magic Prompt reference JPEG encode: {error}")))?;
    let decoded = image::load_from_memory_with_format(&encoded, ImageFormat::Jpeg)
        .map_err(|error| Error::Msg(format!("Magic Prompt reference JPEG decode: {error}")))?
        .into_rgb8();
    Ok(Cow::Owned(Image {
        width: decoded.width(),
        height: decoded.height(),
        pixels: decoded.into_raw(),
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
