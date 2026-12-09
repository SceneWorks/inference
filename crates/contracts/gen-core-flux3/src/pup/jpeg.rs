//! FLUX.3 upsampler JPEG compatibility entry point for its aligned reference geometry.

use gen_core::{Error, Result};

/// Apply the shared Pillow-style JPEG round trip to an RGB reference with 16-aligned sides.
pub fn round_trip(rgb: &[u8], width: u32, height: u32, quality: u8) -> Result<Vec<u8>> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || w % 16 != 0 || h % 16 != 0 {
        return Err(Error::Msg(format!(
            "flux3 upsampler: JPEG round trip needs sides that are multiples of 16, got {width}x{height}"
        )));
    }
    if gen_core::imageops::checked_image_buffer_len(w, h, 3) != Some(rgb.len()) {
        return Err(Error::Msg(format!(
            "flux3 upsampler: JPEG round trip buffer of {} bytes is not {width}x{height}x3",
            rgb.len()
        )));
    }
    gen_core::imageops::jpeg_round_trip_rgb8(rgb, width, height, quality)
}
