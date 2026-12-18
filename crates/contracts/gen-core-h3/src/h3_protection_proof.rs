//! Compact media evidence for the explicit H3 protection comparison.

use gen_core::{AudioTrack, Error, Image, Result};
use image::{imageops, RgbImage};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

const GRID: usize = 16;
const SAMPLES: usize = GRID * GRID;
const BINS: usize = 64;

fn invalid(message: &str) -> Error {
    Error::Msg(message.into())
}

fn rgb(frame: &Image) -> Result<RgbImage> {
    RgbImage::from_raw(frame.width, frame.height, frame.pixels.clone())
        .filter(|img| img.width() != 0 && img.height() != 0)
        .ok_or_else(|| invalid("H3 proof evidence requires nonempty RGB8 frames"))
}

fn frame_sample(frame: &Image, geometry: (u32, u32)) -> Result<[[u8; 3]; SAMPLES]> {
    let (width, height) = (frame.width as usize, frame.height as usize);
    if (frame.width, frame.height) != geometry
        || width == 0
        || height == 0
        || width
            .checked_mul(height)
            .and_then(|size| size.checked_mul(3))
            != Some(frame.pixels.len())
    {
        return Err(invalid("H3 proof evidence frame geometry differs"));
    }
    Ok(std::array::from_fn(|index| {
        let x = (2 * (index % GRID) + 1) * width / (2 * GRID);
        let y = (2 * (index / GRID) + 1) * height / (2 * GRID);
        let offset = (y * width + x) * 3;
        frame.pixels[offset..offset + 3].try_into().unwrap()
    }))
}

fn luma([r, g, b]: [u8; 3]) -> f64 {
    let weighted = 2126 * u32::from(r) + 7152 * u32::from(g) + 722 * u32::from(b);
    f64::from(weighted) / 2_550_000.0
}

fn histogram(sample: &[[u8; 3]; SAMPLES]) -> [u32; BINS] {
    let mut bins = [0; BINS];
    for &[r, g, b] in sample {
        let bin = ((r >> 6) << 4) | ((g >> 6) << 2) | (b >> 6);
        bins[usize::from(bin)] += 1;
    }
    bins
}

fn luma_distance(a: &[[u8; 3]; SAMPLES], b: &[[u8; 3]; SAMPLES]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&a, &b)| (luma(a) - luma(b)).abs())
        .sum::<f64>()
        / SAMPLES as f64
}

fn audio_shape(audio: &AudioTrack) -> Result<usize> {
    let channels = usize::from(audio.channels);
    if channels == 0
        || audio.sample_rate == 0
        || audio.samples.is_empty()
        || !audio.samples.len().is_multiple_of(channels)
        || !audio.samples.iter().all(|sample| sample.is_finite())
    {
        return Err(invalid(
            "H3 proof evidence requires finite complete audio frames",
        ));
    }
    Ok(audio.samples.len() / channels)
}

/// Measure scene appearance, edge detail, motion, seam and audio on fixed spatial samples.
/// Metrics are descriptive proxies from the native media and can be compared across matched
/// takes. Seam compares the actual last retained parent frame and first retained child frame.
pub fn summarize_take(
    frames: &[Image],
    audio: Option<&AudioTrack>,
    scene_origin: &Image,
    seam: Option<(&Image, usize)>,
) -> Result<Value> {
    if frames.len() < 2 {
        return Err(invalid("H3 proof evidence requires at least two frames"));
    }
    let geometry = (scene_origin.width, scene_origin.height);
    let origin = histogram(&frame_sample(scene_origin, geometry)?);
    let mut previous = frame_sample(&frames[0], geometry)?;
    let mut motion = 0.0;
    let mut moving_pairs = 0;
    let mut drift = 0.0;
    let mut final_drift = 0.0;
    let mut exposure = 0.0;
    let mut chroma = 0.0;
    let mut edges = 0.0;
    for (index, frame) in frames.iter().enumerate() {
        let current = frame_sample(frame, geometry)?;
        if index != 0 {
            let distance = luma_distance(&previous, &current);
            motion += distance;
            moving_pairs += usize::from(distance > 0.0);
        }
        final_drift = histogram(&current)
            .iter()
            .zip(origin)
            .map(|(&actual, reference)| f64::from(actual.abs_diff(reference)))
            .sum::<f64>()
            / (2.0 * SAMPLES as f64);
        drift += final_drift;
        for (i, &[r, g, b]) in current.iter().enumerate() {
            let luminance = luma([r, g, b]);
            exposure += luminance;
            chroma += f64::from(r.max(g).max(b) - r.min(g).min(b)) / 255.0;
            if i % GRID != 0 {
                edges += (luminance - luma(current[i - 1])).abs();
            }
            if i >= GRID {
                edges += (luminance - luma(current[i - GRID])).abs();
            }
        }
        previous = current;
    }
    let total = frames.len() as f64;
    let seam = seam
        .map(|(parent, index)| {
            let child = frames
                .get(index)
                .ok_or_else(|| invalid("H3 proof seam index is outside the child window"))?;
            let a = frame_sample(parent, geometry)?;
            let b = frame_sample(child, geometry)?;
            Ok::<_, Error>(luma_distance(&a, &b))
        })
        .transpose()?;
    let audio = audio
        .map(|track| {
            let samples_per_channel = audio_shape(track)?;
            let peak = track
                .samples
                .iter()
                .map(|sample| sample.abs())
                .fold(0.0, f32::max);
            let rms = (track
                .samples
                .iter()
                .map(|&sample| f64::from(sample).powi(2))
                .sum::<f64>()
                / track.samples.len() as f64)
                .sqrt();
            Ok::<_, Error>(json!({
                "sample_rate": track.sample_rate,
                "channels": track.channels,
                "samples_per_channel": samples_per_channel,
                "peak_abs": peak,
                "rms": rms,
            }))
        })
        .transpose()?;
    Ok(json!({
        "frame_count": frames.len(),
        "mean_luma": exposure / (total * SAMPLES as f64),
        "mean_chroma": chroma / (total * SAMPLES as f64),
        "mean_spatial_luma_delta": edges / (total * (2 * GRID * (GRID - 1)) as f64),
        "mean_origin_histogram_distance": drift / total,
        "final_origin_histogram_distance": final_drift,
        "mean_adjacent_luma_delta": motion / (total - 1.0),
        "moving_pairs": moving_pairs,
        "seam_luma_delta": seam,
        "audio": audio,
    }))
}

/// Render four previews per take in receipt order, kept small enough for the proof artifact cap.
pub fn write_contact_sheet(path: &Path, rows: &[Vec<Image>]) -> Result<()> {
    write_preview_rows(path, rows, 10)
}

/// Write the bounded four-preview rows for the three-window continuous proof.
pub fn write_window_contact_sheet(path: &Path, rows: &[Vec<Image>]) -> Result<()> {
    write_preview_rows(path, rows, 3)
}

fn write_preview_rows(path: &Path, rows: &[Vec<Image>], expected: u32) -> Result<()> {
    const WIDTH: u32 = 192;
    const HEIGHT: u32 = 112;
    if rows.len() != expected as usize || rows.iter().any(|row| row.len() != 4) {
        return Err(invalid(
            "H3 proof contact sheet has the wrong preview count",
        ));
    }
    let mut sheet = RgbImage::new(4 * WIDTH, expected * HEIGHT);
    for (y, row) in rows.iter().enumerate() {
        for (x, frame) in row.iter().enumerate() {
            let preview =
                imageops::resize(&rgb(frame)?, WIDTH, HEIGHT, imageops::FilterType::Triangle);
            imageops::replace(
                &mut sheet,
                &preview,
                x as i64 * i64::from(WIDTH),
                y as i64 * i64::from(HEIGHT),
            );
        }
    }
    sheet
        .save(path)
        .map_err(|error| Error::Msg(format!("write H3 contact sheet: {error}")))
}

/// Preserve the exact native float PCM in a standard IEEE-float WAV, including its sample count.
pub fn write_float_wav(path: &Path, audio: &AudioTrack) -> Result<()> {
    let frames = u32::try_from(audio_shape(audio)?)
        .map_err(|_| invalid("H3 proof WAV has too many sample frames"))?;
    let mut file = BufWriter::new(File::create(path)?);
    write_wav_header(&mut file, frames, audio.sample_rate, audio.channels)?;
    for sample in &audio.samples {
        file.write_all(&sample.to_le_bytes())?;
    }
    file.flush()?;
    Ok(())
}

fn write_wav_header(
    file: &mut impl Write,
    frames: u32,
    sample_rate: u32,
    channels: u16,
) -> Result<()> {
    let block_align = channels
        .checked_mul(4)
        .ok_or_else(|| invalid("H3 proof WAV block alignment overflows"))?;
    let byte_rate = sample_rate
        .checked_mul(u32::from(block_align))
        .ok_or_else(|| invalid("H3 proof WAV byte rate overflows"))?;
    let data_size = frames
        .checked_mul(u32::from(block_align))
        .filter(|&size| size <= u32::MAX - 50)
        .ok_or_else(|| invalid("H3 proof WAV size overflows"))?;
    file.write_all(b"RIFF")?;
    file.write_all(&(50 + data_size).to_le_bytes())?;
    file.write_all(b"WAVEfmt ")?;
    file.write_all(&18u32.to_le_bytes())?;
    file.write_all(&3u16.to_le_bytes())?;
    file.write_all(&channels.to_le_bytes())?;
    file.write_all(&sample_rate.to_le_bytes())?;
    file.write_all(&byte_rate.to_le_bytes())?;
    file.write_all(&block_align.to_le_bytes())?;
    file.write_all(&32u16.to_le_bytes())?;
    file.write_all(&0u16.to_le_bytes())?;
    file.write_all(b"fact")?;
    file.write_all(&4u32.to_le_bytes())?;
    file.write_all(&frames.to_le_bytes())?;
    file.write_all(b"data")?;
    file.write_all(&data_size.to_le_bytes())?;
    Ok(())
}

/// Hash, measure and write a native continuous soundtrack in bounded interleaved PCM chunks.
pub struct WindowAudioWriter {
    file: BufWriter<File>,
    digest: Sha256,
    frames: u32,
    written: u32,
    peak: f32,
    squares: f64,
}

impl WindowAudioWriter {
    pub fn new(path: &Path, frames: u32) -> Result<Self> {
        if frames == 0 {
            return Err(invalid(
                "H3 continuous proof requires a positive PCM duration",
            ));
        }
        let mut file = BufWriter::new(File::create(path)?);
        write_wav_header(&mut file, frames, 32_000, 2)?;
        Ok(Self {
            file,
            digest: Sha256::new(),
            frames,
            written: 0,
            peak: 0.0,
            squares: 0.0,
        })
    }

    /// Accept complete interleaved stereo frames in timeline order.
    pub fn write(&mut self, samples: &[f32]) -> Result<()> {
        let incoming = u32::try_from(samples.len() / 2)
            .map_err(|_| invalid("H3 continuous proof PCM chunk is too large"))?;
        let end = self
            .written
            .checked_add(incoming)
            .filter(|&end| end <= self.frames)
            .ok_or_else(|| invalid("H3 continuous proof PCM exceeds its timeline"))?;
        if !samples.len().is_multiple_of(2) || !samples.iter().all(|sample| sample.is_finite()) {
            return Err(invalid(
                "H3 continuous proof PCM must contain finite stereo frames",
            ));
        }
        for sample in samples {
            let bytes = sample.to_le_bytes();
            self.file.write_all(&bytes)?;
            self.digest.update(bytes);
            self.peak = self.peak.max(sample.abs());
            self.squares += f64::from(*sample).powi(2);
        }
        self.written = end;
        Ok(())
    }

    pub fn finish(mut self) -> Result<Value> {
        if self.written != self.frames || self.peak == 0.0 {
            return Err(invalid("H3 continuous proof PCM is incomplete or silent"));
        }
        self.file.flush()?;
        Ok(json!({
            "sample_rate": 32_000, "channels": 2, "samples_per_channel": self.frames,
            "pcm_sha256": format!("{:x}", self.digest.finalize()),
            "peak_abs": self.peak,
            "rms": (self.squares / (2.0 * f64::from(self.frames))).sqrt(),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn synthetic_plates_measure_motion_seam_and_appearance_in_expected_units() {
        let plate = |value| Image {
            width: 16,
            height: 16,
            pixels: vec![value; 16 * 16 * 3],
        };
        let black = plate(0);
        let white = plate(255);
        let metrics = summarize_take(
            &[black.clone(), white.clone()],
            None,
            &black,
            Some((&black, 1)),
        )
        .unwrap();
        assert!((metrics["mean_luma"].as_f64().unwrap() - 0.5).abs() < 1e-12);
        assert_eq!(metrics["mean_adjacent_luma_delta"], 1.0);
        assert_eq!(metrics["seam_luma_delta"], 1.0);
        assert_eq!(metrics["mean_origin_histogram_distance"], 0.5);
        assert_eq!(metrics["moving_pairs"], 1);
        assert_eq!(metrics["mean_spatial_luma_delta"], 0.0);
        assert!(summarize_take(&[black.clone(), white], None, &black, Some((&black, 2))).is_err());
    }

    #[test]
    fn wav_preserves_pcm_bytes_and_declares_sample_frames() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("sample.wav");
        let audio = AudioTrack {
            channels: 2,
            sample_rate: 32_000,
            samples: vec![0.25, -0.125, 0.5, -0.75],
            stems: Vec::new(),
        };
        write_float_wav(&path, &audio).unwrap();
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(&bytes[4..8], &((bytes.len() - 8) as u32).to_le_bytes());
        assert_eq!(&bytes[38..42], b"fact");
        assert_eq!(&bytes[46..50], &2u32.to_le_bytes());
        assert_eq!(&bytes[50..54], b"data");
        assert_eq!(
            &bytes[58..],
            audio
                .samples
                .iter()
                .flat_map(|sample| sample.to_le_bytes())
                .collect::<Vec<_>>()
        );
    }
}
