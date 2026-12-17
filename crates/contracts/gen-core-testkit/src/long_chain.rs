//! Bounded media and matched request schedule for native carry acceptance proofs.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use gen_core::{AudioTrack, Error, Image, Result};
use image::{imageops, RgbImage};
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm {
    Parent,
    Control,
    Protected,
    FullAblation,
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Self::Parent => "parent",
            Self::Control => "control",
            Self::Protected => "protected",
            Self::FullAblation => "full_ablation",
        }
    }
}

pub struct Link<'a> {
    pub id: String,
    pub arm: Arm,
    pub index: usize,
    pub seed: u64,
    pub prompt: &'a str,
    pub reset: bool,
}

#[derive(Clone, Copy)]
pub struct Fixture {
    pub family: &'static str,
    pub backend: &'static str,
    pub width: u32,
    pub height: u32,
    pub frames: usize,
    pub overlap: usize,
    pub regenerate: usize,
    pub audio_hold: usize,
    pub sample_rate: u32,
    pub steps: &'static [usize],
    pub seed: u64,
    pub parent_prompt: &'static str,
    pub subject: &'static str,
    pub takes_env: &'static str,
    pub full_ablation: bool,
}

pub trait Take {
    fn record(&self) -> &Value;
    fn previews(&self, predecessor: Option<&Self>) -> [&Image; 4];
    fn audio(&self) -> &AudioTrack;
    fn retire(&self) {}
}

/// Write the positive decoded-guide evidence without adding a row to either latent arm.
pub fn write_preview_row(path: &Path, frames: [&Image; 4]) {
    let mut sheet = RgbImage::new(768, 112);
    paint_row(&mut sheet, 0, frames);
    sheet.save(path).unwrap();
}

const BEATS: [&str; 9] = [
    "Keep moving right and make the recurring sound. Turn to look over one shoulder as the camera follows.",
    "Turn forward and approach the doorway. Keep the audible cue going as the camera pulls back.",
    "Move behind a narrow column, briefly disappearing, and reappear still moving. Keep the audible cue steady.",
    "Walk into blue side light while the camera moves to a lower angle. Pause the audible cue and then resume it.",
    "Pass through the backlit doorway into warm sunlight. Keep the subject and the recurring sound recognizable.",
    "Move back toward the camera against a busier background. Keep the sound audible over the background noise.",
    "Stop, turn toward the camera, and resume moving in the opposite direction. The same sound follows the movement.",
    "Move through a shadow toward a bright window. Hold the directional change as the camera tracks laterally.",
    "Move to the right again while the camera pushes in, with the same audible cue in close perspective.",
];

pub fn take_count(fixture: Fixture) -> usize {
    let expected = if fixture.backend == "mlx-metal" {
        20
    } else {
        4
    };
    let supplied = std::env::var(fixture.takes_env).expect("stage the registered take count");
    assert_eq!(supplied.parse::<usize>().unwrap(), expected);
    expected
}

pub fn run<T: Take>(
    out: &Path,
    fixture: Fixture,
    mut render: impl FnMut(&Link<'_>, Option<&T>, Option<&T>) -> T,
) -> (T, Value) {
    let count = take_count(fixture);
    let reset_index = if count == 20 { 10 } else { count - 1 };
    let mut sheet = RgbImage::new(
        768,
        (1 + 2 * (count - 1) + usize::from(fixture.full_ablation)) as u32 * 112,
    );
    let parent_link = Link {
        id: "parent".into(),
        arm: Arm::Parent,
        index: 0,
        seed: fixture.seed,
        prompt: fixture.parent_prompt,
        reset: false,
    };
    let parent = render(&parent_link, None, None);
    let mut takes = vec![verify_take(
        &mut sheet,
        0,
        fixture,
        &parent_link,
        &parent,
        None,
    )];
    let mut arms = [vec![takes[0].clone()], vec![takes[0].clone()]];
    let mut predecessors = [None, None];
    let mut subjects = Vec::with_capacity(BEATS.len() + 1);
    for beat in BEATS {
        subjects.push(format!("{} {beat}", fixture.subject));
    }
    let reset_prompt = format!("{} Cut to a different location: an open courtyard under white daylight. The subject changes direction and makes the same recurring sound again.", fixture.subject);
    for index in 1..count {
        let reset = index == reset_index;
        let text = if reset {
            reset_prompt.as_str()
        } else {
            &subjects[(index - 1) % subjects.len()]
        };
        for (branch, arm) in [Arm::Control, Arm::Protected].into_iter().enumerate() {
            let previous = predecessors[branch].as_ref().unwrap_or(&parent);
            let link = Link {
                id: format!("{}-{index:02}", arm.name()),
                arm,
                index,
                seed: fixture.seed + index as u64,
                prompt: text,
                reset,
            };
            let take = render(&link, Some(previous), Some(&parent));
            takes.push(verify_take(
                &mut sheet,
                takes.len(),
                fixture,
                &link,
                &take,
                Some(previous),
            ));
            arms[branch].push(takes.last().expect("current take").clone());
            if index == count - 1 {
                write_wav(&out.join(format!("{}.wav", arm.name())), take.audio());
            }
            if let Some(previous) = predecessors[branch].replace(take) {
                previous.retire();
            }
        }
        if !reset {
            let (control, protected) = takes[takes.len() - 2..].split_at(1);
            assert_ne!(
                control[0]["unheld_video_digest"],
                protected[0]["unheld_video_digest"]
            );
        }
    }
    for take in predecessors.iter().flatten() {
        take.retire();
    }
    let full_ablation = fixture.full_ablation.then(|| {
        let arm = Arm::FullAblation;
        let link = Link {
            id: arm.name().into(),
            arm,
            index: 1,
            seed: fixture.seed + 1,
            prompt: &subjects[0],
            reset: false,
        };
        let take = render(&link, Some(&parent), Some(&parent));
        let observed = verify_take(
            &mut sheet,
            takes.len(),
            fixture,
            &link,
            &take,
            Some(&parent),
        );
        take.retire();
        observed
    });
    sheet.save(out.join("contact_sheet.png")).unwrap();
    let mut receipt = json!({
        "schema_version": 1, "family": fixture.family, "backend": fixture.backend,
        "width": fixture.width, "height": fixture.height, "frames": fixture.frames, "fps": 24,
        "overlap_frames": fixture.overlap, "regenerate_frames": fixture.regenerate,
        "audio_hold_frames": fixture.audio_hold, "sample_rate": fixture.sample_rate,
        "stage_steps": fixture.steps, "control": arms[0], "protected": arms[1],
        "decoded_guide": null,
    });
    if let Some(ablation) = full_ablation {
        receipt["full_ablation"] = ablation;
    }
    (parent, receipt)
}

fn verify_take<T: Take>(
    sheet: &mut RgbImage,
    row: usize,
    fixture: Fixture,
    link: &Link<'_>,
    take: &T,
    source: Option<&T>,
) -> Value {
    let native = take.record();
    let mut record = native.clone();
    assert_eq!(native["seed"], link.seed);
    assert_eq!(native["prompt"], link.prompt);
    let start = link.index * (fixture.frames - fixture.overlap);
    assert_eq!(native["start_frame"], start);
    let parent = source.map(|parent| &parent.record()["state_digest"]);
    assert_eq!(
        native["parent_digest"],
        parent.cloned().unwrap_or(Value::Null)
    );
    if let Some(previous) = source {
        assert_eq!(
            native["scene_digest"] != previous.record()["scene_digest"],
            link.reset
        );
    }
    let audio = take.audio();
    assert_eq!(
        (audio.sample_rate, audio.channels),
        (fixture.sample_rate, 2)
    );
    let boundary = |frame: usize| (frame * audio.sample_rate as usize + 12) / 24;
    assert_eq!(
        audio.samples.len(),
        2 * (boundary(start + fixture.frames) - boundary(start))
    );
    assert!(audio.samples.iter().all(|value| value.is_finite()));
    let rms = (audio
        .samples
        .iter()
        .map(|&sample| f64::from(sample).powi(2))
        .sum::<f64>()
        / audio.samples.len() as f64)
        .sqrt();
    assert!(rms > 0.0);
    paint_row(sheet, row, take.previews(source));
    record["id"] = json!(link.id);
    record["arm"] = json!(link.arm.name());
    record["index"] = json!(link.index);
    record["scene_reset_verified"] = json!(link.reset);
    let peak = audio
        .samples
        .iter()
        .map(|sample| sample.abs())
        .fold(0.0, f32::max);
    let digest = hash_rows(&audio.samples);
    record["metrics"]["audio"] = json!({
        "sample_rate": audio.sample_rate, "channels": audio.channels,
        "samples_per_channel": audio.samples.len()/2, "rms": rms,
        "peak_abs": peak, "pcm_sha256": digest,
    });
    record
}

fn paint_row(sheet: &mut RgbImage, row: usize, frames: [&Image; 4]) {
    for (col, frame) in frames.into_iter().enumerate() {
        let image = RgbImage::from_raw(frame.width, frame.height, frame.pixels.clone()).unwrap();
        let image = imageops::resize(&image, 192, 112, imageops::FilterType::Triangle);
        imageops::replace(sheet, &image, (col * 192) as i64, (row * 112) as i64);
    }
}

pub fn hash_rows(rows: &[f32]) -> String {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    for value in rows {
        hash.update(value.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

fn write_wav(path: &Path, audio: &AudioTrack) {
    let data = u32::try_from(audio.samples.len() * 4).unwrap();
    let mut file = BufWriter::new(File::create(path).unwrap());
    file.write_all(b"RIFF").unwrap();
    file.write_all(&(data + 36).to_le_bytes()).unwrap();
    file.write_all(b"WAVEfmt ").unwrap();
    file.write_all(&16u32.to_le_bytes()).unwrap();
    file.write_all(&3u16.to_le_bytes()).unwrap();
    file.write_all(&audio.channels.to_le_bytes()).unwrap();
    file.write_all(&audio.sample_rate.to_le_bytes()).unwrap();
    let align = audio.channels * 4;
    file.write_all(&(audio.sample_rate * u32::from(align)).to_le_bytes())
        .unwrap();
    file.write_all(&align.to_le_bytes()).unwrap();
    file.write_all(&32u16.to_le_bytes()).unwrap();
    file.write_all(b"data").unwrap();
    file.write_all(&data.to_le_bytes()).unwrap();
    for sample in &audio.samples {
        file.write_all(&sample.to_le_bytes()).unwrap();
    }
    file.flush().unwrap();
}

const GRID: usize = 16;
const SAMPLES: usize = GRID * GRID;
const BINS: usize = 64;

fn invalid(message: &str) -> Error {
    Error::Msg(message.into())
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
        return Err(invalid("long-chain evidence frame geometry differs"));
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

/// Measure scene appearance, edge detail, motion, seam and audio on fixed spatial samples.
/// Metrics are descriptive proxies from the native media and can be compared across matched
/// takes. Seam compares the actual last retained parent frame and first retained child frame.
pub fn video_metrics(
    frames: &[Image],
    scene_origin: &Image,
    seam: Option<(&Image, usize)>,
) -> Result<Value> {
    if frames.len() < 2 {
        return Err(invalid("long-chain evidence requires at least two frames"));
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
                .ok_or_else(|| invalid("long-chain seam index is outside the child window"))?;
            let a = frame_sample(parent, geometry)?;
            let b = frame_sample(child, geometry)?;
            Ok::<_, Error>(luma_distance(&a, &b))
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

    }))
}
