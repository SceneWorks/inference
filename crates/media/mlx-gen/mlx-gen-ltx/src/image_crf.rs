//! Image-conditioning CRF re-compression (sc-18759).
//!
//! Upstream re-compresses every I2V conditioning image at a checkpoint-generation-specific H.264
//! CRF before VAE encode, matching the compression the model was trained against
//! (`ImageConditioner.resolve_crf` + `media_io/decode.py::preprocess`/`encode_single_frame`,
//! reference `d1511477`). [`condition_image_for_checkpoint`] is the plumbing seam: it resolves the
//! CRF for a `model_version` via [`crate::params::resolve_generation_params`] exactly the way
//! upstream's `ImageConditioner.default_image_crf` does, then hands the image to an injected
//! `recompress` step before [`crate::pipeline::preprocess_conditioning_image`] prepares it for the
//! VAE. Injecting the recompressor is what makes the resolved CRF value provable by
//! instrumentation (a test spy) rather than only by reading the `LTX_2_5_PARAMS` constant.
//!
//! The production path uses the shared upstream-compatible libx264 implementation in
//! `gen_core_ltx::image_crf`, with a caller-owned executable and cancel flag.

use mlx_gen::{Error, Image, Result};

use crate::params::resolve_generation_params;
use crate::pipeline::preprocess_conditioning_image;

/// Recompress an I2V conditioning image at its resolved CRF, then prepare it for VAE encode.
///
/// * `model_version` — the loaded checkpoint's declared version (e.g. `"2.5.0"`); resolved through
///   [`resolve_generation_params`] when `requested_crf` is `None`.
/// * `requested_crf` — mirrors upstream's `ImageConditioningInput.crf`: `None` resolves to the
///   checkpoint generation's `default_image_crf`; `Some(0)` means "no recompression" (upstream's
///   `crf == 0` no-op); any other explicit value is honored as-is, overriding the checkpoint
///   default.
/// * `recompress` — the actual re-encode step, injected so production and tests can supply (or
///   spy on) it independently of the CRF-resolution logic above.
pub fn condition_image_for_checkpoint(
    image: &Image,
    target_width: u32,
    target_height: u32,
    model_version: &str,
    requested_crf: Option<u8>,
    recompress: &mut dyn FnMut(&Image, u8) -> Result<Image>,
) -> Result<mlx_rs::Array> {
    let crf = match requested_crf {
        Some(crf) => crf,
        None => resolve_generation_params(model_version)?.default_image_crf,
    };
    let recompressed;
    let image = if crf == 0 {
        image
    } else {
        recompressed = recompress(image, crf)?;
        &recompressed
    };
    preprocess_conditioning_image(image, target_width, target_height)
}

/// Production default: the shared libx264 CRF round trip on desktop.
pub fn default_image_recompress(image: &Image, crf: u8) -> Result<Image> {
    gen_core_ltx::image_crf::recompress(image, crf, None, &mlx_gen::gen_core::CancelFlag::default())
        .map_err(Error::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    mod cases {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../contracts/gen-core-ltx/tests/fixtures/image_crf/cases.rs"
        ));
    }

    #[test]
    #[ignore = "requires a libx264-capable FFmpeg executable"]
    fn codec_true_conditioning_matches_upstream_golden() {
        let program = mlx_gen::gen_core::LtxImageRecompression::Ffmpeg {
            program: cases::test_program(),
        };
        let cancel = mlx_gen::gen_core::CancelFlag::default();
        for case in cases::CASES {
            let image = Image {
                width: case.width,
                height: case.height,
                pixels: case.input.to_vec(),
            };
            let (width, height) = case.output_size();
            let tensor = condition_image_for_checkpoint(
                &image,
                width,
                height,
                case.version(),
                None,
                &mut |image, crf| {
                    gen_core_ltx::image_crf::recompress(image, crf, Some(&program), &cancel)
                        .map_err(Error::from)
                },
            )
            .unwrap();
            assert_eq!(tensor.shape(), &[1, 3, 1, height as i32, width as i32]);
            let flat = mlx_rs::ops::reshape(&tensor, &[-1]).unwrap();
            let actual = flat.as_slice::<f32>();
            let expected = case.expected_ncfhw();
            let deltas: Vec<f32> = actual
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs() * 127.5)
                .collect();
            let max = deltas.iter().copied().fold(0.0, f32::max);
            let mean = deltas.iter().sum::<f32>() / deltas.len() as f32;
            let (max_allowed, mean_allowed) = cases::tolerances();
            println!(
                "LTX_CRF_GOLDEN backend=mlx reference={} crf={} input={}x{} max_rgb={max:.5} mean_rgb={mean:.5}",
                case.reference_name, case.crf, case.width, case.height
            );
            assert!(max <= max_allowed + 0.0001 && mean <= mean_allowed + 0.0001);
        }
    }

    fn solid_image(w: u32, h: u32, rgb: [u8; 3]) -> Image {
        let mut pixels = Vec::with_capacity((w * h * 3) as usize);
        for _ in 0..(w * h) {
            pixels.extend_from_slice(&rgb);
        }
        Image {
            width: w,
            height: h,
            pixels,
        }
    }

    /// sc-18759 acceptance: "The image-conditioning CRF used for a 2.5 i2v render is 18, proven by
    /// instrumentation rather than by reading the constant." A spy `recompress` records the CRF it
    /// was actually invoked with; the assertion is against that recorded call, not against
    /// `LTX_2_5_PARAMS.default_image_crf` directly.
    #[test]
    fn resolved_crf_for_2_5_reaches_the_conditioner_via_instrumentation() {
        let image = solid_image(4, 4, [10, 20, 30]);
        let mut seen_crf: Option<u8> = None;
        let mut spy = |img: &Image, crf: u8| -> Result<Image> {
            seen_crf = Some(crf);
            Ok(img.clone())
        };
        let _ = condition_image_for_checkpoint(&image, 4, 4, "2.5.0", None, &mut spy).unwrap();
        assert_eq!(seen_crf, Some(18));
    }

    /// sc-18759 acceptance: "2.3 renders keep CRF 33." Same instrumentation, 2.3 checkpoint.
    #[test]
    fn resolved_crf_for_2_3_reaches_the_conditioner_via_instrumentation() {
        let image = solid_image(4, 4, [10, 20, 30]);
        let mut seen_crf: Option<u8> = None;
        let mut spy = |img: &Image, crf: u8| -> Result<Image> {
            seen_crf = Some(crf);
            Ok(img.clone())
        };
        let _ = condition_image_for_checkpoint(&image, 4, 4, "2.3.0", None, &mut spy).unwrap();
        assert_eq!(seen_crf, Some(33));
    }

    /// An explicit `Some(crf)` overrides the checkpoint default (matches upstream's
    /// `ImageConditioningInput.crf` semantics) — proven by the same instrumentation.
    #[test]
    fn explicit_crf_override_reaches_the_conditioner_and_skips_resolution() {
        let image = solid_image(4, 4, [10, 20, 30]);
        let mut seen_crf: Option<u8> = None;
        let mut spy = |img: &Image, crf: u8| -> Result<Image> {
            seen_crf = Some(crf);
            Ok(img.clone())
        };
        // A bogus model_version would error if resolution were reached at all -- proves the
        // explicit override short-circuits resolve_generation_params.
        let _ = condition_image_for_checkpoint(&image, 4, 4, "9.9.9", Some(40), &mut spy).unwrap();
        assert_eq!(seen_crf, Some(40));
    }

    /// `crf == 0` is "no recompression" (upstream's no-op) — the spy must NOT be called.
    #[test]
    fn zero_crf_skips_recompression_entirely() {
        let image = solid_image(4, 4, [10, 20, 30]);
        let mut called = false;
        let mut spy = |img: &Image, _crf: u8| -> Result<Image> {
            called = true;
            Ok(img.clone())
        };
        let _ = condition_image_for_checkpoint(&image, 4, 4, "2.5.0", Some(0), &mut spy).unwrap();
        assert!(!called, "crf=0 must skip the recompress hook entirely");
    }

    /// An unrecognized model_version with no explicit crf override propagates
    /// `resolve_generation_params`'s error rather than silently defaulting.
    #[test]
    fn unresolvable_version_without_override_errors() {
        let image = solid_image(4, 4, [10, 20, 30]);
        let mut spy = |img: &Image, _crf: u8| -> Result<Image> { Ok(img.clone()) };
        assert!(condition_image_for_checkpoint(&image, 4, 4, "2.6.0", None, &mut spy).is_err());
    }

    /// The production recompressor actually degrades pixels (real recompression, not a no-op
    /// pass-through) and round-trips to a same-sized RGB8 buffer.
    #[test]
    fn explicit_legacy_jpeg_recompression_is_lossy() {
        // A gradient (not a flat color) so JPEG's DCT quantization has something to degrade.
        let w = 16;
        let h = 16;
        let mut pixels = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                pixels.extend_from_slice(&[(x * 16) as u8, (y * 16) as u8, 128]);
            }
        }
        let image = Image {
            width: w,
            height: h,
            pixels,
        };
        let low_quality = gen_core_ltx::image_crf::recompress(
            &image,
            51,
            Some(&mlx_gen::gen_core::LtxImageRecompression::LegacyJpeg),
            &mlx_gen::gen_core::CancelFlag::default(),
        )
        .unwrap();
        assert_eq!(low_quality.width, w);
        assert_eq!(low_quality.height, h);
        assert_eq!(low_quality.pixels.len(), image.pixels.len());
        assert_ne!(
            low_quality.pixels, image.pixels,
            "CRF 51 (worst quality) must actually change pixels"
        );
    }
}
