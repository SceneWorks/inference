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
    fn previews<'a>(&'a self, predecessor: Option<&'a Self>) -> [&'a Image; 4];
    fn audio(&self) -> &AudioTrack;
    fn retire(&self) {}
}

/// Write the positive decoded-guide evidence without adding a row to either latent arm.
pub fn write_preview_row(path: &Path, frames: [&Image; 4]) {
    let mut sheet = RgbImage::new(768, 112);
    paint_row(&mut sheet, 0, frames);
    sheet.save(path).unwrap();
}

#[derive(Clone, Copy)]
pub enum MetricOrigin<'a> {
    Existing(&'a Image),
    Current(usize),
}

impl<'a> MetricOrigin<'a> {
    pub fn frame<'frames>(self, frames: &'frames [Image]) -> &'frames Image
    where
        'a: 'frames,
    {
        match self {
            Self::Existing(frame) => frame,
            Self::Current(index) => &frames[index],
        }
    }
}

impl<'a> From<Option<&'a Image>> for MetricOrigin<'a> {
    fn from(frame: Option<&'a Image>) -> Self {
        frame.map_or(Self::Current(0), Self::Existing)
    }
}

pub fn metric_origin_digest(frame: &Image) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(&frame.pixels))
}

/// Hash every decoded RGB8 byte, in frame order and before any preview resizing.
pub fn hash_rgb_frames(frames: &[Image]) -> String {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    for frame in frames {
        hash.update(&frame.pixels);
    }
    format!("{:x}", hash.finalize())
}

struct ReferenceFrame {
    frame: Image,
    take: usize,
    local_frame: usize,
}

impl ReferenceFrame {
    fn verify(&self, record: &mut Value) {
        assert_eq!(
            record["metric_origin_digest"],
            metric_origin_digest(&self.frame)
        );
        record["metric_origin_index"] = json!(self.take);
        record["metric_origin_frame"] = json!(self.local_frame);
    }
}

const PROMPT_FIXTURE: &str = include_str!("long_chain_prompts.json");

pub fn private_scratch(out: &Path, configured: &Path) -> tempfile::TempDir {
    let output = std::fs::canonicalize(out).expect("proof output directory");
    assert_eq!(output.file_name(), Some(std::ffi::OsStr::new("generated")));
    let case = output.parent().expect("isolated proof work directory");
    let scratch = std::fs::canonicalize(configured).expect("private carry scratch directory");
    assert_eq!(
        scratch,
        case.join("chain-scratch"),
        "carry scratch must belong to the isolated proof case"
    );
    tempfile::tempdir_in(scratch).expect("create bounded private carry storage")
}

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
    render: impl FnMut(&Link<'_>, Option<&T>, MetricOrigin<'_>) -> T,
) -> (T, Value) {
    run_counted(out, fixture, take_count(fixture), None, render)
}

/// Render a fresh parent and one complete native arm without importing any predecessor.
pub fn run_stage<T: Take>(
    out: &Path,
    fixture: Fixture,
    stage: Arm,
    render: impl FnMut(&Link<'_>, Option<&T>, MetricOrigin<'_>) -> T,
) -> (T, Value) {
    run_counted(out, fixture, take_count(fixture), Some(stage), render)
}

fn run_counted<T: Take>(
    out: &Path,
    fixture: Fixture,
    count: usize,
    stage: Option<Arm>,
    mut render: impl FnMut(&Link<'_>, Option<&T>, MetricOrigin<'_>) -> T,
) -> (T, Value) {
    let active_arms: &[Arm] = match stage {
        None => &[Arm::Control, Arm::Protected],
        Some(Arm::Control) => &[Arm::Control],
        Some(Arm::Protected) => &[Arm::Protected],
        _ => panic!("a long-chain stage must select a continuation arm"),
    };
    let include_ablation = fixture.full_ablation && stage != Some(Arm::Protected);
    let reset_index = if count == 20 { 10 } else { count - 1 };
    let mut sheet = RgbImage::new(
        768,
        (1 + active_arms.len() * (count - 1) + usize::from(include_ablation)) as u32 * 112,
    );
    let parent_link = Link {
        id: "parent".into(),
        arm: Arm::Parent,
        index: 0,
        seed: fixture.seed,
        prompt: fixture.parent_prompt,
        reset: false,
    };
    let parent = render(&parent_link, None, MetricOrigin::Current(0));
    let starting_frame = parent.previews(None)[0];
    let original = || ReferenceFrame {
        frame: starting_frame.clone(),
        take: 0,
        local_frame: 0,
    };
    let mut references = [original(), original()];
    let mut root = verify_take(&mut sheet, 0, fixture, &parent_link, &parent, None);
    references[0].verify(&mut root);
    let half_segment = (fixture.sample_rate / 4) as usize * 2;
    let first_segment = &parent.audio().samples[..half_segment * 2];
    root["metrics"]["audio"]["join_pcm_sha256"] = json!(hash_rows(first_segment));
    let empty_review = || {
        let mut samples = Vec::with_capacity(count * half_segment * 2);
        samples.extend_from_slice(first_segment);
        samples
    };
    let mut review = [empty_review(), empty_review()];
    let mut arms = [vec![root.clone()], vec![root]];
    let mut row = 1;
    let mut predecessors = [None, None];
    let prompts: Value =
        serde_json::from_str(PROMPT_FIXTURE).expect("canonical long-chain prompts");
    assert_eq!(prompts["parent"][fixture.family], fixture.parent_prompt);
    assert_eq!(prompts["subject"][fixture.family], fixture.subject);
    let subjects = prompts["beats"]
        .as_array()
        .expect("continuation beats")
        .iter()
        .map(|beat| format!("{} {}", fixture.subject, beat.as_str().unwrap()))
        .collect::<Vec<_>>();
    let reset_prompt = format!(
        "{} {}",
        fixture.subject,
        prompts["reset_beat"].as_str().unwrap()
    );
    let first_unheld_frame = fixture.overlap - fixture.regenerate;
    for index in 1..count {
        let reset = index == reset_index;
        let text = if reset {
            reset_prompt.as_str()
        } else {
            &subjects[(index - 1) % subjects.len()]
        };
        for (branch, &arm) in active_arms.iter().enumerate() {
            let previous = predecessors[branch].as_ref().unwrap_or(&parent);
            let link = Link {
                id: format!("{}-{index:02}", arm.name()),
                arm,
                index,
                seed: fixture.seed + index as u64,
                prompt: text,
                reset,
            };
            let reference = &mut references[branch];
            let metric_origin = if reset {
                MetricOrigin::Current(first_unheld_frame)
            } else {
                MetricOrigin::Existing(&reference.frame)
            };
            let take = render(&link, Some(previous), metric_origin);
            let mut observed = verify_take(&mut sheet, row, fixture, &link, &take, Some(previous));
            if reset {
                let fresh = take.previews(Some(previous))[1];
                assert_ne!(
                    metric_origin_digest(fresh),
                    metric_origin_digest(&reference.frame)
                );
                *reference = ReferenceFrame {
                    frame: fresh.clone(),
                    take: index,
                    local_frame: first_unheld_frame,
                };
            }
            reference.verify(&mut observed);
            row += 1;
            let start = index * (fixture.frames - fixture.overlap);
            let predecessor_start = start - (fixture.frames - fixture.overlap);
            let absolute_cut = observed["join_cut_sample"].as_u64().unwrap() as usize;
            let prev_cut =
                (absolute_cut - pcm_boundary(predecessor_start, fixture.sample_rate)) * 2;
            let child_cut = (absolute_cut - pcm_boundary(start, fixture.sample_rate)) * 2;
            let segment_start = review[branch].len();
            review[branch]
                .extend_from_slice(&previous.audio().samples[prev_cut - half_segment..prev_cut]);
            review[branch]
                .extend_from_slice(&take.audio().samples[child_cut..child_cut + half_segment]);
            observed["metrics"]["audio"]["join_pcm_sha256"] =
                json!(hash_rows(&review[branch][segment_start..]));
            arms[branch].push(observed);
            if index == count - 1 {
                let filename = stage.map_or(arm.name(), |_| "stage");
                write_wav(&out.join(format!("{filename}.wav")), take.audio());
            }
            if let Some(previous) = predecessors[branch].replace(take) {
                previous.retire();
            }
        }
        if !reset && stage.is_none() {
            assert_ne!(
                arms[0][index]["unheld_video_digest"],
                arms[1][index]["unheld_video_digest"]
            );
        }
    }
    for take in predecessors.iter().flatten() {
        take.retire();
    }
    let full_ablation = include_ablation.then(|| {
        let arm = Arm::FullAblation;
        let link = Link {
            id: arm.name().into(),
            arm,
            index: 1,
            seed: fixture.seed + 1,
            prompt: &subjects[0],
            reset: false,
        };
        let take = render(&link, Some(&parent), MetricOrigin::Existing(starting_frame));
        let mut observed = verify_take(&mut sheet, row, fixture, &link, &take, Some(&parent));
        original().verify(&mut observed);
        take.retire();
        observed
    });
    sheet.save(out.join("contact_sheet.png")).unwrap();
    let join_audio = active_arms
        .iter()
        .zip(review)
        .map(|(arm, samples)| {
            let filename = stage.map_or(arm.name(), |_| "stage");
            let path = out.join(format!("{filename}_joins.wav"));
            write_float_wav(&path, fixture.sample_rate, 2, &samples);
            (
                arm.name().to_owned(),
                pcm_metrics(fixture.sample_rate, 2, &samples),
            )
        })
        .collect::<serde_json::Map<String, Value>>();
    let mut receipt = json!({
        "schema_version": 1, "family": fixture.family, "backend": fixture.backend,
        "width": fixture.width, "height": fixture.height, "frames": fixture.frames, "fps": 24,
        "overlap_frames": fixture.overlap, "regenerate_frames": fixture.regenerate,
        "audio_hold_frames": fixture.audio_hold, "sample_rate": fixture.sample_rate,
        "stage_steps": fixture.steps,
        "decoded_guide": null, "join_audio": join_audio,
    });
    for (arm, records) in active_arms.iter().zip(arms) {
        receipt[arm.name()] = json!(records);
    }
    if let Some(arm) = stage {
        receipt["stage"] = json!(arm.name());
        receipt["parent_pcm_sha256"] = json!(hash_rows(&parent.audio().samples));
    }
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
    assert_eq!(
        audio.samples.len(),
        2 * (pcm_boundary(start + fixture.frames, audio.sample_rate)
            - pcm_boundary(start, audio.sample_rate))
    );
    paint_row(sheet, row, take.previews(source));
    record["id"] = json!(link.id);
    record["arm"] = json!(link.arm.name());
    record["index"] = json!(link.index);
    record["scene_reset_verified"] = json!(link.reset);
    record["join_cut_sample"] =
        json!(source.map(|_| pcm_boundary(start + fixture.audio_hold, audio.sample_rate)));
    record["metrics"]["audio"] = pcm_metrics(audio.sample_rate, audio.channels, &audio.samples);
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

fn pcm_boundary(frame: usize, rate: u32) -> usize {
    (frame * rate as usize + 12) / 24
}

fn pcm_metrics(sample_rate: u32, channels: u16, samples: &[f32]) -> Value {
    assert!(samples.iter().all(|sample| sample.is_finite()));
    let rms = (samples
        .iter()
        .map(|&sample| f64::from(sample).powi(2))
        .sum::<f64>()
        / samples.len() as f64)
        .sqrt();
    let peak = samples
        .iter()
        .map(|sample| sample.abs())
        .fold(0.0, f32::max);
    assert!(rms > 0.0);
    json!({ "sample_rate": sample_rate, "channels": channels,
        "samples_per_channel": samples.len()/usize::from(channels), "rms": rms,
        "peak_abs": peak, "pcm_sha256": hash_rows(samples) })
}

fn write_wav(path: &Path, audio: &AudioTrack) {
    write_float_wav(path, audio.sample_rate, audio.channels, &audio.samples);
}

fn write_float_wav(path: &Path, sample_rate: u32, channels: u16, samples: &[f32]) {
    let data = u32::try_from(samples.len() * 4).unwrap();
    let mut file = BufWriter::new(File::create(path).unwrap());
    file.write_all(b"RIFF").unwrap();
    file.write_all(&(data + 50).to_le_bytes()).unwrap();
    file.write_all(b"WAVEfmt ").unwrap();
    file.write_all(&18u32.to_le_bytes()).unwrap();
    file.write_all(&3u16.to_le_bytes()).unwrap();
    file.write_all(&channels.to_le_bytes()).unwrap();
    file.write_all(&sample_rate.to_le_bytes()).unwrap();
    let align = channels * 4;
    file.write_all(&(sample_rate * u32::from(align)).to_le_bytes())
        .unwrap();
    file.write_all(&align.to_le_bytes()).unwrap();
    file.write_all(&32u16.to_le_bytes()).unwrap();
    file.write_all(&0u16.to_le_bytes()).unwrap();
    file.write_all(b"fact").unwrap();
    file.write_all(&4u32.to_le_bytes()).unwrap();
    let frames = u32::try_from(samples.len() / usize::from(channels)).unwrap();
    file.write_all(&frames.to_le_bytes()).unwrap();
    file.write_all(b"data").unwrap();
    file.write_all(&data.to_le_bytes()).unwrap();
    for sample in samples {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_chain_wav_keeps_the_proof_header_and_stereo_float_bits() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("preview.wav");
        let samples = [0.125f32, -0.5, 0.75, -0.25];
        write_float_wav(&path, 32_000, 2, &samples);
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(&bytes[..4], b"RIFF");
        assert_eq!(&bytes[4..8], &66u32.to_le_bytes());
        assert_eq!(&bytes[16..20], &18u32.to_le_bytes());
        assert_eq!(&bytes[38..50], b"fact\x04\0\0\0\x02\0\0\0");
        assert_eq!(&bytes[50..58], b"data\x10\0\0\0");
        assert_eq!(
            &bytes[58..],
            &samples
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        );
        assert_eq!(pcm_boundary(85, 32_000), 113_333);
        assert_eq!(pcm_boundary(85 + 13, 32_000), 130_667);
    }

    #[test]
    fn long_chain_rgb_digest_covers_all_frames_in_order() {
        use sha2::{Digest, Sha256};
        let frames = [
            Image {
                width: 1,
                height: 1,
                pixels: vec![1, 2, 3],
            },
            Image {
                width: 1,
                height: 1,
                pixels: vec![4, 5, 6],
            },
        ];
        assert_eq!(
            hash_rgb_frames(&frames),
            format!("{:x}", Sha256::digest([1, 2, 3, 4, 5, 6]))
        );
        assert_ne!(hash_rgb_frames(&frames), hash_rgb_frames(&frames[..1]));
        assert_ne!(
            hash_rgb_frames(&frames),
            hash_rgb_frames(&[frames[1].clone(), frames[0].clone()])
        );
    }

    #[test]
    fn long_chain_metrics_keep_each_arms_new_origin_after_reset() {
        struct MockTake {
            frames: Vec<Image>,
            audio: AudioTrack,
            evidence: Value,
        }
        impl Take for MockTake {
            fn record(&self) -> &Value {
                &self.evidence
            }

            fn previews<'a>(&'a self, prior: Option<&'a Self>) -> [&'a Image; 4] {
                [
                    prior.map_or(&self.frames[0], |take| &take.frames[19]),
                    &self.frames[6],
                    &self.frames[12],
                    &self.frames[23],
                ]
            }

            fn audio(&self) -> &AudioTrack {
                &self.audio
            }
        }
        let directory = tempfile::tempdir().unwrap();
        let fixture = Fixture {
            family: "h3", backend: "mlx-metal", width: 1, height: 1,
            frames: 24, overlap: 10, regenerate: 4, audio_hold: 6,
            sample_rate: 24, steps: &[4], seed: 7545,
            parent_prompt: "A person in a red coat walks toward the right as the camera tracks them. Natural indoor light. They speak calmly.",
            subject: "A person in a red coat keeps speaking calmly while moving.",
            takes_env: "H3_LONG_CHAIN_TAKES", full_ablation: true,
        };
        let frame = |value| Image {
            width: 1,
            height: 1,
            pixels: vec![value; 3],
        };
        let render = |link: &Link<'_>, prior: Option<&MockTake>, reference: MetricOrigin<'_>| {
            let scene = if link.index < 10 {
                2
            } else if link.arm == Arm::Control {
                90
            } else {
                170
            };
            let mut frames = vec![frame(scene); fixture.frames];
            if link.reset {
                frames[..6].fill(frame(2));
            }
            let metric_origin = reference.frame(&frames);
            let evidence = json!({
                "seed": link.seed, "prompt": link.prompt,
                "start_frame": link.index * (fixture.frames - fixture.overlap),
                "state_digest": link.id, "parent_digest": prior.map(|take| &take.evidence["state_digest"]),
                "scene_digest": scene, "unheld_video_digest": link.id,
                "metric_origin_digest": metric_origin_digest(metric_origin),
                "metrics": video_metrics(&frames, metric_origin, None).unwrap(),
            });
            let sample = match link.arm {
                Arm::Parent => 0.1,
                Arm::Control => 0.2,
                Arm::Protected => 0.4,
                Arm::FullAblation => 0.6,
            } + link.index as f32 * 0.01;
            let audio = AudioTrack {
                samples: vec![sample; 2 * fixture.frames],
                sample_rate: fixture.sample_rate,
                channels: 2,
                stems: Vec::new(),
            };
            MockTake {
                frames,
                audio,
                evidence,
            }
        };
        let (_, receipt) = run_counted(directory.path(), fixture, 20, None, render);
        for (arm, reset_color) in [("control", 90), ("protected", 170)] {
            let records = receipt[arm].as_array().unwrap();
            assert_eq!(records[9]["metric_origin_index"], 0);
            assert_eq!(
                records[9]["metric_origin_digest"],
                metric_origin_digest(&frame(2))
            );
            for take in &records[10..] {
                assert_eq!(take["metric_origin_index"], 10);
                assert_eq!(take["metric_origin_frame"], 6);
                assert_eq!(
                    take["metric_origin_digest"],
                    metric_origin_digest(&frame(reset_color))
                );
                assert_eq!(take["metrics"]["final_origin_histogram_distance"], 0.0);
            }
        }
        let ablation = &receipt["full_ablation"];
        assert_eq!(ablation["metric_origin_index"], 0);
        assert_eq!(ablation["metric_origin_frame"], 0);
        assert_eq!(
            ablation["metric_origin_digest"],
            metric_origin_digest(&frame(2))
        );

        // The staged runners must reproduce their own complete prefix, including the reset,
        // and publish only their own media. A control stage also owns the full ablation.
        let full_sheet = image::open(directory.path().join("contact_sheet.png"))
            .unwrap()
            .to_rgb8();
        for stage in [Arm::Control, Arm::Protected] {
            let directory_stage = tempfile::tempdir().unwrap();
            let out = directory_stage.path();
            let mut rendered = Vec::new();
            let (_, staged) = run_counted(out, fixture, 20, Some(stage), |link, prior, origin| {
                rendered.push(link.arm);
                render(link, prior, origin)
            });
            let arm = stage.name();
            let absent = if stage == Arm::Control {
                "protected"
            } else {
                "control"
            };
            assert_eq!(staged["stage"], arm);
            assert_eq!(staged[arm], receipt[arm]);
            assert_eq!(staged["join_audio"][arm], receipt["join_audio"][arm]);
            assert_eq!(
                staged["parent_pcm_sha256"],
                staged[arm][0]["metrics"]["audio"]["pcm_sha256"]
            );
            assert!(staged.get(absent).is_none());
            assert!(staged["join_audio"].get(absent).is_none());
            assert_eq!(rendered[0], Arm::Parent);
            assert_eq!(&rendered[1..20], &[stage; 19]);
            let include_ablation = stage == Arm::Control;
            if include_ablation {
                assert_eq!(staged["full_ablation"], receipt["full_ablation"]);
                assert_eq!(rendered[20], Arm::FullAblation);
            } else {
                assert!(staged.get("full_ablation").is_none());
            }
            assert_eq!(rendered.len(), 20 + usize::from(include_ablation));
            let stage_sheet = image::open(out.join("contact_sheet.png"))
                .unwrap()
                .to_rgb8();
            assert_eq!(
                stage_sheet.dimensions(),
                (768, (20 + u32::from(include_ablation)) * 112)
            );
            let row_bytes = 768 * 112 * 3;
            let full_rows = full_sheet
                .as_raw()
                .chunks_exact(row_bytes)
                .collect::<Vec<_>>();
            let stage_rows = stage_sheet
                .as_raw()
                .chunks_exact(row_bytes)
                .collect::<Vec<_>>();
            assert_eq!(stage_rows[0], full_rows[0]);
            for (index, row) in stage_rows.iter().enumerate().take(20).skip(1) {
                let full_row = 2 * index - usize::from(stage == Arm::Control);
                assert_eq!(*row, full_rows[full_row]);
            }
            if include_ablation {
                assert_eq!(stage_rows[20], full_rows[39]);
            }
            for suffix in [".wav", "_joins.wav"] {
                assert_eq!(
                    std::fs::read(out.join(format!("stage{suffix}"))).unwrap(),
                    std::fs::read(directory.path().join(format!("{arm}{suffix}"))).unwrap()
                );
            }
            let mut outputs = std::fs::read_dir(out)
                .unwrap()
                .map(|entry| entry.unwrap().file_name().into_string().unwrap())
                .collect::<Vec<_>>();
            outputs.sort();
            assert_eq!(
                outputs,
                ["contact_sheet.png", "stage.wav", "stage_joins.wav"]
            );
        }
    }
}
