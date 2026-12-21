//! Image-conditioning CRF re-compression (sc-18759) — the candle sibling of
//! `mlx_gen_ltx::image_crf`. See that crate's module docs for the full upstream reference and the
//! shared H.264 codec implementation; this wrapper retains Candle tensor placement.

use candle_gen::candle_core::{Device, Error, Result, Tensor};
use candle_gen::gen_core::Image;

use crate::conditioning::preprocess_conditioning_image;
use crate::params::resolve_generation_params;

/// Recompress an I2V conditioning image at its resolved CRF, then prepare it for VAE encode. See
/// `mlx_gen_ltx::image_crf::condition_image_for_checkpoint` for the full parameter contract (this
/// is its candle twin, threading a `Device` through to [`preprocess_conditioning_image`]).
pub fn condition_image_for_checkpoint<E: From<Error>>(
    image: &Image,
    target_width: u32,
    target_height: u32,
    model_version: &str,
    requested_crf: Option<u8>,
    device: &Device,
    recompress: &mut dyn FnMut(&Image, u8) -> std::result::Result<Image, E>,
) -> std::result::Result<Tensor, E> {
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
    Ok(preprocess_conditioning_image(
        image,
        target_width,
        target_height,
        device,
    )?)
}

/// Production default: the shared libx264 CRF round trip on desktop.
pub fn default_image_recompress(image: &Image, crf: u8) -> Result<Image> {
    gen_core_ltx::image_crf::recompress(
        image,
        crf,
        None,
        &candle_gen::gen_core::CancelFlag::default(),
    )
    .map_err(|error| Error::Msg(error.to_string()))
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
        let program = candle_gen::gen_core::LtxImageRecompression::Ffmpeg {
            program: cases::test_program(),
        };
        let cancel = candle_gen::gen_core::CancelFlag::default();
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
                &Device::Cpu,
                &mut |image, crf| -> Result<Image> {
                    gen_core_ltx::image_crf::recompress(image, crf, Some(&program), &cancel)
                        .map_err(|error| Error::Msg(error.to_string()))
                },
            )
            .unwrap();
            assert_eq!(tensor.dims(), &[1, 3, 1, height as usize, width as usize]);
            let actual = tensor.flatten_all().unwrap().to_vec1::<f32>().unwrap();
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
                "LTX_CRF_GOLDEN backend=candle reference={} crf={} input={}x{} max_rgb={max:.5} mean_rgb={mean:.5}",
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
    /// was actually invoked with.
    #[test]
    fn resolved_crf_for_2_5_reaches_the_conditioner_via_instrumentation() {
        let device = Device::Cpu;
        let image = solid_image(4, 4, [10, 20, 30]);
        let mut seen_crf: Option<u8> = None;
        let mut spy = |img: &Image, crf: u8| -> Result<Image> {
            seen_crf = Some(crf);
            Ok(img.clone())
        };
        let _ =
            condition_image_for_checkpoint(&image, 4, 4, "2.5.0", None, &device, &mut spy).unwrap();
        assert_eq!(seen_crf, Some(18));
    }

    /// sc-18759 acceptance: "2.3 renders keep CRF 33."
    #[test]
    fn resolved_crf_for_2_3_reaches_the_conditioner_via_instrumentation() {
        let device = Device::Cpu;
        let image = solid_image(4, 4, [10, 20, 30]);
        let mut seen_crf: Option<u8> = None;
        let mut spy = |img: &Image, crf: u8| -> Result<Image> {
            seen_crf = Some(crf);
            Ok(img.clone())
        };
        let _ =
            condition_image_for_checkpoint(&image, 4, 4, "2.3.0", None, &device, &mut spy).unwrap();
        assert_eq!(seen_crf, Some(33));
    }

    /// An explicit `Some(crf)` overrides the checkpoint default (matches upstream's
    /// `ImageConditioningInput.crf` semantics) — proven by the same instrumentation.
    #[test]
    fn explicit_crf_override_reaches_the_conditioner_and_skips_resolution() {
        let device = Device::Cpu;
        let image = solid_image(4, 4, [10, 20, 30]);
        let mut seen_crf: Option<u8> = None;
        let mut spy = |img: &Image, crf: u8| -> Result<Image> {
            seen_crf = Some(crf);
            Ok(img.clone())
        };
        // A bogus model_version would error if resolution were reached at all -- proves the
        // explicit override short-circuits resolve_generation_params.
        let _ = condition_image_for_checkpoint(&image, 4, 4, "9.9.9", Some(40), &device, &mut spy)
            .unwrap();
        assert_eq!(seen_crf, Some(40));
    }

    /// `crf == 0` is "no recompression" -- the spy must NOT be called.
    #[test]
    fn zero_crf_skips_recompression_entirely() {
        let device = Device::Cpu;
        let image = solid_image(4, 4, [10, 20, 30]);
        let mut called = false;
        let mut spy = |img: &Image, _crf: u8| -> Result<Image> {
            called = true;
            Ok(img.clone())
        };
        let _ = condition_image_for_checkpoint(&image, 4, 4, "2.5.0", Some(0), &device, &mut spy)
            .unwrap();
        assert!(!called, "crf=0 must skip the recompress hook entirely");
    }

    /// An unrecognized model_version with no explicit crf override propagates
    /// `resolve_generation_params`'s error rather than silently defaulting.
    #[test]
    fn unresolvable_version_without_override_errors() {
        let device = Device::Cpu;
        let image = solid_image(4, 4, [10, 20, 30]);
        let mut spy = |img: &Image, _crf: u8| -> Result<Image> { Ok(img.clone()) };
        assert!(
            condition_image_for_checkpoint(&image, 4, 4, "2.6.0", None, &device, &mut spy).is_err()
        );
    }

    /// The explicit legacy JPEG fallback still performs lossy recompression.
    #[test]
    fn explicit_legacy_jpeg_recompression_is_lossy() {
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
            Some(&candle_gen::gen_core::LtxImageRecompression::LegacyJpeg),
            &candle_gen::gen_core::CancelFlag::default(),
        )
        .unwrap();
        assert_eq!(low_quality.width, w);
        assert_eq!(low_quality.height, h);
        assert_ne!(
            low_quality.pixels, image.pixels,
            "CRF 51 (worst quality) must actually change pixels"
        );
    }
}
