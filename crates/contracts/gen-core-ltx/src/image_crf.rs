//! LTX v1.2.0 image conditioning codec, shared by the MLX and Candle providers.
//!
//! The pinned upstream `media_io/decode.py` (d151147788a9284cca791edc6ce898007e727fe6)
//! encodes a single RGB frame at 1 fps using libx264, CRF and veryfast, cropping odd dimensions
//! down and converting to yuv420p. Decoding back to RGB24 is part of the conditioning path.
//! Execute the caller-owned FFmpeg as a separate process, just as SceneWorks does for media I/O.

use gen_core::{CancelFlag, Error, Image, LtxImageRecompression, Result};
use std::path::Path;

/// Recompress through the selected codec. Desktop callers may supply the same bundled FFmpeg
/// executable used by the media worker; native callers default to a libx264-enabled ffmpeg on PATH.
/// The iOS platform adapter explicitly uses the legacy codec because external processes are
/// unavailable there. A missing or broken desktop FFmpeg is an error rather than a silent swap.
pub fn recompress(
    image: &Image,
    crf: u8,
    selection: Option<&LtxImageRecompression>,
    cancel: &CancelFlag,
) -> Result<Image> {
    cancel.check_or(|| Error::Canceled)?;
    let expected = gen_core::imageops::checked_image_buffer_len(
        image.width as usize,
        image.height as usize,
        3,
    )
    .ok_or_else(|| Error::Msg("ltx: invalid conditioning image geometry".into()))?;
    if image.width == 0 || image.height == 0 || image.pixels.len() != expected {
        return Err(Error::Msg("ltx: invalid RGB conditioning image".into()));
    }
    if crf > 51 {
        return Err(Error::Unsupported(format!(
            "ltx: image CRF {crf} is outside 0..=51"
        )));
    }
    if crf == 0 || image.width < 2 || image.height < 2 {
        return Ok(image.clone());
    }
    match selection {
        Some(LtxImageRecompression::LegacyJpeg) => legacy_jpeg(image, crf),
        Some(LtxImageRecompression::Ffmpeg { program }) => h264(image, crf, program, cancel),
        None => {
            #[cfg(target_os = "ios")]
            {
                legacy_jpeg(image, crf)
            }
            #[cfg(not(target_os = "ios"))]
            {
                h264(image, crf, Path::new("ffmpeg"), cancel)
            }
        }
    }
}

#[cfg(target_os = "ios")]
fn h264(_image: &Image, _crf: u8, _program: &Path, _cancel: &CancelFlag) -> Result<Image> {
    Err(Error::Unsupported(
        "ltx: external image codec execution is unavailable on iOS".into(),
    ))
}

#[cfg(not(target_os = "ios"))]
fn h264(image: &Image, crf: u8, program: &Path, cancel: &CancelFlag) -> Result<Image> {
    use std::io::Write;
    use std::process::Command;

    let width = image.width / 2 * 2;
    let height = image.height / 2 * 2;
    let stride = image.width as usize * 3;
    let cropped_stride = width as usize * 3;
    let expected = cropped_stride * height as usize;
    let directory =
        tempfile::tempdir().map_err(|e| Error::Msg(format!("ltx: codec scratch: {e}")))?;
    let input = directory.path().join("input.rgb");
    let video = directory.path().join("encoded.mp4");
    let output = directory.path().join("decoded.rgb");
    let mut writer = std::io::BufWriter::new(std::fs::File::create(&input)?);
    for row in image.pixels.chunks_exact(stride).take(height as usize) {
        cancel.check_or(|| Error::Canceled)?;
        writer.write_all(&row[..cropped_stride])?;
    }
    writer.flush()?;
    drop(writer);
    let mut encode = Command::new(program);
    encode
        .args([
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
        ])
        .arg(format!("{width}x{height}"))
        .args(["-framerate", "1", "-i"])
        .arg(input)
        .args([
            "-frames:v",
            "1",
            // PyAV VideoFrame.reformat defaults to bilinear chroma resampling. The
            // FFmpeg CLI defaults to bicubic; the difference affects even a same-size frame.
            "-vf",
            "scale=iw:ih:flags=bilinear,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
        ])
        .arg(crf.to_string())
        .args(["-pix_fmt", "yuv420p", "-f", "mp4"])
        .arg(&video);
    run_codec(encode, cancel, "encode", directory.path())?;
    let mut decode = Command::new(program);
    decode
        .args(["-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-i"])
        .arg(video)
        .args([
            "-frames:v",
            "1",
            "-vf",
            "scale=iw:ih:flags=bilinear,format=rgb24",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
        ])
        .arg(&output);
    run_codec(decode, cancel, "decode", directory.path())?;
    let file = std::fs::File::open(output)?;
    if file.metadata()?.len() != expected as u64 {
        return Err(Error::Msg(format!(
            "ltx: expected {expected} bytes from CRF decoder"
        )));
    }
    use std::io::Read;
    let mut pixels = Vec::with_capacity(expected);
    file.take(expected as u64 + 1).read_to_end(&mut pixels)?;
    if pixels.len() != expected {
        return Err(Error::Msg("ltx: incomplete CRF decoder frame".into()));
    }
    Ok(Image {
        width,
        height,
        pixels,
    })
}

#[cfg(not(target_os = "ios"))]
fn run_codec(
    mut command: std::process::Command,
    cancel: &CancelFlag,
    phase: &str,
    root: &Path,
) -> Result<()> {
    use std::io::Read;
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    const TIMEOUT: Duration = Duration::from_secs(120);
    cancel.check_or(|| Error::Canceled)?;
    let stderr_path = root.join(format!("{phase}.stderr"));
    let stderr = std::fs::File::create(&stderr_path)?;
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x08000000;
        command.creation_flags(CREATE_NO_WINDOW);
    }
    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(stderr)
        .spawn()
        .map_err(|e| Error::Msg(format!("ltx: cannot start FFmpeg {phase}: {e}")))?;
    let started = Instant::now();
    loop {
        let cancelled = cancel.is_cancelled();
        if cancelled || started.elapsed() > TIMEOUT {
            let _ = child.kill();
            let _ = child.wait();
            return Err(if cancelled {
                Error::Canceled
            } else {
                Error::Msg(format!("ltx: FFmpeg {phase} timed out"))
            });
        }
        match child.try_wait() {
            Ok(Some(status)) if status.success() => return Ok(()),
            Ok(Some(status)) => {
                let mut diagnostic = Vec::new();
                std::fs::File::open(stderr_path)?
                    .take(8192)
                    .read_to_end(&mut diagnostic)?;
                return Err(Error::Msg(format!(
                    "ltx: FFmpeg {phase} failed ({status}): {}",
                    String::from_utf8_lossy(&diagnostic)
                )));
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(10)),
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(Error::Msg(format!(
                    "ltx: FFmpeg {phase} wait failed: {error}"
                )));
            }
        }
    }
}

fn legacy_jpeg(image: &Image, crf: u8) -> Result<Image> {
    use image::codecs::jpeg::JpegEncoder;
    use image::{ExtendedColorType, ImageEncoder};
    let quality = (100u32.saturating_sub(u32::from(crf) * 2)).clamp(1, 100) as u8;
    let mut buffer = Vec::new();
    JpegEncoder::new_with_quality(&mut buffer, quality)
        .write_image(
            &image.pixels,
            image.width,
            image.height,
            ExtendedColorType::Rgb8,
        )
        .map_err(|e| Error::Msg(format!("ltx: legacy JPEG encode: {e}")))?;
    let pixels = image::load_from_memory_with_format(&buffer, image::ImageFormat::Jpeg)
        .map_err(|e| Error::Msg(format!("ltx: legacy JPEG decode: {e}")))?
        .into_rgb8()
        .into_raw();
    Ok(Image {
        width: image.width,
        height: image.height,
        pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(width: u32, height: u32) -> Image {
        Image {
            width,
            height,
            pixels: vec![105; (width * height * 3) as usize],
        }
    }

    #[test]
    fn zero_crf_and_small_input_are_identity_without_codec() {
        let missing = LtxImageRecompression::Ffmpeg {
            program: "not-a-codec".into(),
        };
        let flag = CancelFlag::default();
        for (image, crf) in [(source(5, 3), 0), (source(1, 7), 18)] {
            let got = recompress(&image, crf, Some(&missing), &flag).unwrap();
            assert_eq!(
                (got.width, got.height, got.pixels),
                (image.width, image.height, image.pixels)
            );
        }
        assert!(matches!(
            recompress(&source(5, 3), 52, Some(&missing), &flag),
            Err(Error::Unsupported(_))
        ));
        let bad = Image {
            width: 4,
            height: 4,
            pixels: vec![],
        };
        assert!(recompress(&bad, 18, Some(&missing), &flag).is_err());
        flag.cancel();
        assert!(matches!(
            recompress(&source(5, 3), 18, Some(&missing), &flag),
            Err(Error::Canceled)
        ));
    }

    #[test]
    #[cfg(not(target_os = "ios"))]
    fn missing_codec_is_an_explicit_failure() {
        let missing = LtxImageRecompression::Ffmpeg {
            program: "nonexistent-ltx-ffmpeg-codec".into(),
        };
        assert!(recompress(&source(4, 4), 18, Some(&missing), &CancelFlag::default()).is_err());
    }
}
