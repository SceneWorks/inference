//! Shared evidence collection for both explicitly registered native window proofs.
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use gen_core::video_windows::{
    VideoWindowBlend, VideoWindowChunk, VideoWindowCleanOrigin, VideoWindowConditioningObservation,
    VideoWindowEvaluation, VideoWindowEvaluationPhase, VideoWindowFusion, VideoWindowOverride,
    VideoWindowRequest, VideoWindowRun, VideoWindowSink, VideoWindowStatus,
};
use gen_core::{Error, GenerationRequest, Generator, Image, Progress, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::ltx_windows::LtxWindowPlan;

const WIDTH: u32 = 256;
const HEIGHT: u32 = 192;
const FRAMES: usize = 1027;
const FPS: u32 = 24;
const RATE: u32 = 48_000;
const PCM: u32 = FRAMES as u32 * (RATE / FPS);
const WINDOW: usize = 361;
const OVERLAP: usize = 25;
const HANDOFF: usize = 2;
const SNAPSHOT: usize = 5;
const BYTE_LIMIT: u64 = 2 * 1024 * 1024 * 1024;
const CHECKPOINTS: &str = "ltx-checkpoints-v1";
const CORRUPT_SLOT: &str = "1-blended-0-7.bin";
const PROMPTS: [&str; 3] = [
    "A medium tracking shot of a person in a yellow jacket walking through a bright greenhouse. Their footsteps and soft spoken words are audible.",
    "The same person in the yellow jacket pauses and turns left to point out a row of plants. The camera pans with the gesture; the person continues speaking softly.",
    "The person in the yellow jacket walks toward the far greenhouse door as the camera follows. Their quiet speech and footsteps continue among the plants.",
];

fn hex(bytes: [u8; 32]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn wav_writer(path: &Path, sample_frames: u32) -> Result<BufWriter<File>> {
    let data_bytes = sample_frames * 8;
    let mut file = BufWriter::new(File::create(path)?);
    file.write_all(b"RIFF")?;
    file.write_all(&(data_bytes + 50).to_le_bytes())?;
    file.write_all(b"WAVEfmt ")?;
    file.write_all(&18u32.to_le_bytes())?;
    file.write_all(&3u16.to_le_bytes())?;
    file.write_all(&2u16.to_le_bytes())?;
    file.write_all(&RATE.to_le_bytes())?;
    file.write_all(&(RATE * 8).to_le_bytes())?;
    file.write_all(&8u16.to_le_bytes())?;
    file.write_all(&32u16.to_le_bytes())?;
    file.write_all(&0u16.to_le_bytes())?;
    file.write_all(b"fact")?;
    file.write_all(&4u32.to_le_bytes())?;
    file.write_all(&sample_frames.to_le_bytes())?;
    file.write_all(b"data")?;
    file.write_all(&data_bytes.to_le_bytes())?;
    Ok(file)
}

fn copy_checkpoint(from: &Path, to: &Path) -> Result<([u8; 32], u64)> {
    let dest = to.join(CHECKPOINTS);
    fs::create_dir_all(&dest)?;
    let mut paths = fs::read_dir(from.join(CHECKPOINTS))?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    paths.retain(|path| path.extension().is_some_and(|ext| ext == "bin"));
    paths.sort_unstable();
    let mut digest = Sha256::new();
    let mut bytes = 0;
    for path in paths {
        let filename = path
            .file_name()
            .and_then(|name| name.to_str())
            .expect("native checkpoint filename");
        assert!(path.symlink_metadata()?.is_file());
        let copied = dest.join(filename);
        let size = fs::copy(&path, &copied)?;
        bytes += size;
        digest.update((filename.len() as u64).to_le_bytes());
        digest.update(filename.as_bytes());
        digest.update(size.to_le_bytes());
        let mut file = BufReader::new(File::open(&copied)?);
        let mut block = [0u8; 16 * 1024];
        loop {
            let read = file.read(&mut block)?;
            if read == 0 {
                break;
            }
            digest.update(&block[..read]);
        }
    }
    assert!(dest.join(CORRUPT_SLOT).is_file());
    assert!(bytes > 0 && bytes <= BYTE_LIMIT);
    Ok((digest.finalize().into(), bytes))
}

struct Capture {
    wav: Option<BufWriter<File>>,
    audio_hash: Sha256,
    video_hash: Sha256,
    peak: f32,
    energy: f64,
    rgb_preview: Option<Vec<Vec<Image>>>,
    checkpoint_dirs: Option<(PathBuf, PathBuf)>,
    checkpoint: Option<([u8; 32], u64)>,
    output: Option<Value>,
    origin: Option<([u8; 32], [u8; 32])>,
    conditioning: [bool; 3],
    early: Vec<[usize; 2]>,
    late: Vec<[usize; 2]>,
    scene: Vec<[usize; 2]>,
    context: Vec<[usize; 2]>,
    fronts: Vec<[usize; 2]>,
    motion: Vec<[usize; 4]>,
    fusion: Vec<[usize; 4]>,
    chunks: Vec<[u64; 5]>,
    weight_error: f64,
}

impl Capture {
    fn new(path: &Path, checkpoint_dirs: Option<(PathBuf, PathBuf)>) -> Self {
        Self {
            wav: Some(wav_writer(path, PCM).unwrap()),
            audio_hash: Sha256::new(),
            video_hash: Sha256::new(),
            peak: 0.0,
            energy: 0.0,
            rgb_preview: checkpoint_dirs.is_some().then(Vec::new),
            checkpoint_dirs,
            checkpoint: None,
            output: None,
            origin: None,
            conditioning: [false; 3],
            early: Vec::new(),
            late: Vec::new(),
            scene: Vec::new(),
            context: Vec::new(),
            fronts: Vec::new(),
            motion: Vec::new(),
            fusion: Vec::new(),
            chunks: Vec::new(),
            weight_error: 0.0,
        }
    }

    fn receipt(&self, elapsed_seconds: f64) -> Value {
        let (bootstrap, decode) = self.origin.expect("verified clean origin");
        json!({
            "early_evaluations": self.early, "scene_evaluations": self.scene,
            "context_evaluations": self.context, "late_evaluations": self.late,
            "scene_front_applications": self.fronts, "clean_av_context": self.motion,
            "fusions": self.fusion, "max_weight_sum_error": self.weight_error,
            "chunks": self.chunks,
            "max_buffered_frames": self.chunks.iter().map(|chunk| chunk[2] - chunk[1]).max().unwrap(),
            "clean_origin": {"bootstrap_sha256": hex(bootstrap), "decode_input_sha256": hex(decode)},
            "elapsed_seconds": elapsed_seconds, "output": self.output,
        })
    }
}

impl VideoWindowSink for Capture {
    fn push(&mut self, chunk: VideoWindowChunk<'_>) -> Result<()> {
        assert!(self.output.is_none() && !chunk.frames.is_empty());
        assert_eq!(chunk.window, self.chunks.len());
        assert_eq!((chunk.sample_rate, chunk.channels), (RATE, 2));
        assert_eq!(chunk.audio.len() % 2, 0);
        let frame_end = chunk.frame_start + chunk.frames.len() as u64;
        let sample_end = chunk.sample_start + (chunk.audio.len() / 2) as u64;
        self.chunks.push([
            chunk.window as u64,
            chunk.frame_start,
            frame_end,
            chunk.sample_start,
            sample_end,
        ]);
        for frame in chunk.frames {
            assert_eq!((frame.width, frame.height), (WIDTH, HEIGHT));
            assert_eq!(frame.pixels.len(), (WIDTH * HEIGHT * 3) as usize);
            self.video_hash.update(&frame.pixels);
        }
        let mut channel_energy = [0.0; 2];
        for values in chunk.audio.chunks(16 * 1024) {
            let mut bytes = Vec::with_capacity(std::mem::size_of_val(values));
            for (index, &value) in values.iter().enumerate() {
                assert!(value.is_finite());
                let squared = f64::from(value).powi(2);
                self.peak = self.peak.max(value.abs());
                self.energy += squared;
                channel_energy[index % 2] += squared;
                bytes.extend_from_slice(&value.to_le_bytes());
            }
            self.audio_hash.update(&bytes);
            self.wav.as_mut().unwrap().write_all(&bytes)?;
        }
        assert!(channel_energy.into_iter().all(|energy| energy > 0.0));
        let last = chunk.frames.len() - 1;
        let selected = [0, last / 3, last * 2 / 3, last].map(|index| &chunk.frames[index]);
        assert!(selected
            .windows(2)
            .any(|pair| pair[0].pixels != pair[1].pixels));
        assert!(selected.iter().any(|frame| frame
            .pixels
            .chunks_exact(3)
            .any(|pixel| pixel != &frame.pixels[..3])));
        if let Some(rows) = self.rgb_preview.as_mut() {
            rows.push(selected.into_iter().cloned().collect());
        }
        Ok(())
    }

    fn evaluation(&mut self, event: VideoWindowEvaluation) -> Result<()> {
        let pair = [event.window, event.step];
        if event.scene_front_applied {
            self.fronts.push(pair);
        }
        if event.clean_motion_video_planes != 0 || event.clean_motion_audio_latents != 0 {
            assert_eq!(event.phase, VideoWindowEvaluationPhase::Early);
            self.motion.push([
                event.window,
                event.step,
                event.clean_motion_video_planes,
                event.clean_motion_audio_latents,
            ]);
        }
        match event.phase {
            VideoWindowEvaluationPhase::Early => self.early.push(pair),
            VideoWindowEvaluationPhase::Blend => self.late.push(pair),
            VideoWindowEvaluationPhase::Scene => self.scene.push(pair),
            VideoWindowEvaluationPhase::Context => self.context.push(pair),
            other => panic!("unexpected native phase {other:?} in complete proof"),
        }
        Ok(())
    }

    fn conditioning(
        &mut self,
        window: usize,
        actual: VideoWindowConditioningObservation,
    ) -> Result<()> {
        assert_eq!(
            (
                actual.checkpoint.as_str(),
                actual.task.as_str(),
                actual.count
            ),
            ("distilled", "t2va", 0)
        );
        self.conditioning[window] = true;
        Ok(())
    }

    fn fusion(&mut self, event: VideoWindowFusion) -> Result<()> {
        assert!(event.max_weight_sum_error.is_finite());
        self.weight_error = self.weight_error.max(event.max_weight_sum_error);
        self.fusion.push([
            event.window,
            event.step,
            event.video_overlap_rows,
            event.audio_overlap_rows,
        ]);
        Ok(())
    }

    fn clean_origin(&mut self, origin: VideoWindowCleanOrigin) -> Result<()> {
        assert_ne!(origin.bootstrap_sha256, [0; 32]);
        assert_eq!(origin.bootstrap_sha256, origin.decode_input_sha256);
        assert!(self
            .origin
            .replace((origin.bootstrap_sha256, origin.decode_input_sha256))
            .is_none());
        Ok(())
    }

    fn checkpoint(&mut self, run: &VideoWindowRun) -> Result<()> {
        assert!(self.output.is_none());
        if run.blend_steps == SNAPSHOT && self.checkpoint.is_none() {
            if let Some((source, dest)) = &self.checkpoint_dirs {
                self.checkpoint = Some(copy_checkpoint(source, dest)?);
            }
        }
        Ok(())
    }

    fn complete(&mut self, run: &VideoWindowRun) -> Result<()> {
        assert!(self.output.is_none());
        assert_eq!(self.conditioning, [true; 3]);
        assert!(self.origin.is_some());
        assert_eq!(run.status, VideoWindowStatus::Complete);
        assert_eq!(
            (run.frames, run.sample_frames),
            (FRAMES as u64, u64::from(PCM))
        );
        assert_eq!(
            self.chunks,
            [
                [0, 0, 348, 0, 696000],
                [1, 348, 684, 696000, 1368000],
                [2, 684, 1027, 1368000, 2054000],
            ]
        );
        self.wav.take().unwrap().flush()?;
        self.output = Some(json!({
            "frames": run.frames, "video_sha256": hex(self.video_hash.clone().finalize().into()),
            "audio": {"sample_rate": RATE, "channels": 2, "samples_per_channel": run.sample_frames,
                "pcm_sha256": hex(self.audio_hash.clone().finalize().into()), "peak_abs": self.peak,
                "rms": (self.energy / (2.0 * f64::from(PCM))).sqrt()},
        }));
        Ok(())
    }
}

#[derive(Default)]
struct NoPublish(Option<gen_core::CancelFlag>);

impl VideoWindowSink for NoPublish {
    fn push(&mut self, _: VideoWindowChunk<'_>) -> Result<()> {
        panic!("unverified or paused checkpoint emitted terminal media")
    }
    fn complete(&mut self, _: &VideoWindowRun) -> Result<()> {
        panic!("unverified or paused checkpoint published")
    }
    fn evaluation(&mut self, _: VideoWindowEvaluation) -> Result<()> {
        panic!("checkpoint verification started learned work")
    }
    fn checkpoint(&mut self, _: &VideoWindowRun) -> Result<()> {
        if let Some(flag) = &self.0 {
            flag.cancel();
        }
        Ok(())
    }
}

fn assert_events(capture: &Capture, resumed: bool) {
    fn exact<const N: usize>(actual: &[[usize; N]], mut expected: Vec<[usize; N]>) {
        let mut actual = actual.to_vec();
        actual.sort_unstable();
        expected.sort_unstable();
        assert_eq!(actual, expected);
    }
    let early = if resumed {
        &[8, 9][..]
    } else {
        &[0, 1, 8, 9][..]
    };
    let late = if resumed {
        &[7, 10][..]
    } else {
        &[2, 3, 4, 5, 6, 7, 10][..]
    };
    let local = if resumed { &[10][..] } else { late };
    exact(
        &capture.early,
        (0..3)
            .flat_map(|window| early.iter().map(move |&step| [window, step]))
            .collect(),
    );
    exact(
        &capture.late,
        (0..3)
            .flat_map(|window| late.iter().map(move |&step| [window, step]))
            .collect(),
    );
    exact(
        &capture.scene,
        local.iter().map(|&step| [0, step]).collect(),
    );
    exact(
        &capture.context,
        local.iter().map(|&step| [1, step]).collect(),
    );
    exact(
        &capture.fronts,
        (1..3)
            .flat_map(|window| early.iter().chain(late).map(move |&step| [window, step]))
            .collect(),
    );
    exact(
        &capture.motion,
        (1..3)
            .flat_map(|window| early.iter().map(move |&step| [window, step, 4, 26]))
            .collect(),
    );
    exact(
        &capture.fusion,
        (0..3)
            .flat_map(|window| {
                late.iter().map(move |&step| {
                    [
                        window,
                        step,
                        if window == 1 { 8 } else { 4 },
                        if window == 1 { 52 } else { 26 },
                    ]
                })
            })
            .collect(),
    );
    assert!(capture.weight_error <= 1e-6);
}

fn sheet(previews: &[Vec<Image>]) -> Image {
    const CELL_W: usize = 192;
    const CELL_H: usize = 112;
    let width = CELL_W * 4;
    let height = CELL_H * 3;
    assert_eq!(previews.len(), 3);
    let mut image = Image {
        width: width as u32,
        height: height as u32,
        pixels: vec![0; width * height * 3],
    };
    for (row, frames) in previews.iter().enumerate() {
        assert_eq!(frames.len(), 4);
        for (column, frame) in frames.iter().enumerate() {
            let rgb = gen_core::imageops::resize_bicubic_u8(
                &frame.pixels,
                HEIGHT as usize,
                WIDTH as usize,
                CELL_H,
                CELL_W,
            )
            .unwrap();
            for y in 0..CELL_H {
                let destination = ((row * CELL_H + y) * width + column * CELL_W) * 3;
                let source = y * CELL_W * 3;
                for (out, &pixel) in image.pixels[destination..destination + CELL_W * 3]
                    .iter_mut()
                    .zip(&rgb[source..source + CELL_W * 3])
                {
                    *out = pixel.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
    image
}

fn corrupt(path: &Path) {
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    file.seek(SeekFrom::End(-1)).unwrap();
    let mut byte = [0u8];
    file.read_exact(&mut byte).unwrap();
    file.seek(SeekFrom::End(-1)).unwrap();
    file.write_all(&[byte[0] ^ 1]).unwrap();
    file.sync_all().unwrap();
}

fn run_arm(
    generator: &dyn Generator,
    request: &GenerationRequest,
    job: &VideoWindowRequest,
    sink: &mut Capture,
    expected_steps: std::ops::RangeInclusive<u32>,
) -> (VideoWindowRun, f64) {
    let mut progress = Vec::new();
    let started = Instant::now();
    let run = generator
        .generate_video_windows(request, job, sink, &mut |event| {
            if let Progress::Step { current, total } = event {
                assert_eq!(total, 33);
                progress.push(current);
            }
        })
        .unwrap();
    assert_eq!(run.blend_steps, 7);
    assert_eq!(progress, expected_steps.collect::<Vec<_>>());
    (run, started.elapsed().as_secs_f64())
}

fn verify_paused(
    consumer: &dyn Generator,
    request: &GenerationRequest,
    resume: &VideoWindowRequest,
) -> VideoWindowRequest {
    let mut paused = resume.clone();
    paused.pause_after_blend_step = Some(SNAPSHOT);
    let unstarted = &mut |_| panic!("strict checkpoint verification started native work");
    let verified = consumer
        .generate_video_windows(request, &paused, &mut NoPublish::default(), unstarted)
        .unwrap();
    assert_eq!(verified.status, VideoWindowStatus::Paused);
    assert_eq!(verified.blend_steps, SNAPSHOT);
    assert!(verified.reused_checkpoints > 0);
    assert_eq!(verified.written_checkpoints, 0);
    let mut changed = paused.clone();
    changed.windows[0].prompt = Some("An unrelated setting and subject.".into());
    assert!(consumer
        .generate_video_windows(request, &changed, &mut NoPublish::default(), unstarted)
        .is_err());

    let mut canceled = request.clone();
    canceled.cancel = gen_core::CancelFlag::new();
    assert!(matches!(
        consumer.generate_video_windows(
            &canceled,
            &paused,
            &mut NoPublish(Some(canceled.cancel.clone())),
            unstarted
        ),
        Err(Error::Canceled)
    ));
    paused
}

/// Check the native provider selected by a guarded LTX-2.3 window proof.
pub fn assert_windows_provider(backend: &str, generator: &dyn Generator) {
    let (expected_id, expected_backend) = match backend {
        "candle-cuda" => ("ltx_2_3_distilled", "candle"),
        "mlx-metal" => ("ltx_2_3", "mlx"),
        _ => panic!("unknown LTX-2.3 window proof backend {backend}"),
    };
    let descriptor = generator.descriptor();
    assert_eq!(
        (descriptor.id, descriptor.backend),
        (expected_id, expected_backend)
    );
    assert!(generator.supports_video_windows());
}

/// Run the matched proof using the native registered case's provider and PNG writer.
pub fn verify_windows(
    mut factory: impl FnMut() -> Box<dyn Generator>,
    backend: &str,
    output: &Path,
    save_png: impl FnOnce(&Path, Image),
) {
    assert_eq!(
        std::env::var("MODEL_INFERENCE_CASE_FQN").as_deref(),
        Ok("ltx23_windows_real::ltx23_native_windows_real")
    );
    fs::create_dir_all(output).unwrap();
    let work = tempfile::Builder::new()
        .prefix("ltx23-windows-proof-")
        .tempdir_in(output)
        .unwrap();
    let request = GenerationRequest {
        prompt: PROMPTS[0].into(),
        width: WIDTH,
        height: HEIGHT,
        fps: Some(FPS),
        steps: Some(crate::LTX_NATIVE_DISTILLED_STEPS),
        ..Default::default()
    };
    let job = VideoWindowRequest {
        total_frames: FRAMES,
        window_frames: WINDOW,
        overlap_frames: OVERLAP,
        handoff_step: HANDOFF,
        blend: VideoWindowBlend::Linear,
        blend_strength: 1.0,
        seed: 7537,
        windows: vec![
            VideoWindowOverride {
                window: 0,
                prompt: None,
                seed: Some(7537),
            },
            VideoWindowOverride {
                window: 1,
                prompt: Some(PROMPTS[1].into()),
                seed: Some(7538),
            },
            VideoWindowOverride {
                window: 2,
                prompt: Some(PROMPTS[2].into()),
                seed: Some(7539),
            },
        ],
        workspace: work.path().join("uninterrupted"),
        checkpoint_byte_limit: Some(BYTE_LIMIT),
        pause_after_window: None,
        pause_after_blend_step: None,
        require_resume_after_blend_step: None,
        preview_on_pause: false,
    };
    let plan = LtxWindowPlan::new(&request, &job).unwrap();
    assert_eq!(plan.windows().len(), 3);
    let mut resume = job.clone();
    resume.workspace = work.path().join("resumed");
    resume.require_resume_after_blend_step = Some(SNAPSHOT);

    let expected_wav = work.path().join("uninterrupted.wav");
    let mut uninterrupted = Capture::new(
        &expected_wav,
        Some((job.workspace.clone(), resume.workspace.clone())),
    );
    let producer = factory();
    assert_windows_provider(backend, producer.as_ref());
    let (run, elapsed) = run_arm(
        producer.as_ref(),
        &request,
        &job,
        &mut uninterrupted,
        1..=33,
    );
    assert!(run.written_checkpoints > 0);
    assert_events(&uninterrupted, false);
    let (checkpoint_hash, checkpoint_bytes) = uninterrupted
        .checkpoint
        .take()
        .expect("copied strict resume checkpoint");
    drop(producer);

    let consumer = factory();
    assert_windows_provider(backend, consumer.as_ref());
    let paused = verify_paused(consumer.as_ref(), &request, &resume);
    let mut resumed = Capture::new(&work.path().join("resumed.wav"), None);
    let (run, resumed_elapsed) =
        run_arm(consumer.as_ref(), &request, &resume, &mut resumed, 22..=33);
    assert!(run.reused_checkpoints > 0 && run.written_checkpoints > 0);
    assert_events(&resumed, true);
    assert_eq!(uninterrupted.origin, resumed.origin);
    assert_eq!(uninterrupted.output, resumed.output);

    corrupt(&resume.workspace.join(CHECKPOINTS).join(CORRUPT_SLOT));
    assert!(consumer
        .generate_video_windows(&request, &paused, &mut NoPublish::default(), &mut |_| {
            panic!("corrupt checkpoint reached native work")
        })
        .is_err());

    let windows: Vec<_> = plan.windows().iter().map(|window| json!({
        "start_frame": window.start_frame, "physical_frames": window.frames,
        "valid_frames": window.frames.min(FRAMES - window.start_frame as usize),
        "seed": window.seed, "prompt": window.prompt.as_ref(), "audio_start_latent": window.audio_latents.start,
    })).collect();
    let receipt = json!({
        "schema_version":1, "family":"ltx_2_3", "backend":backend, "width":WIDTH,
        "height":HEIGHT, "fps":FPS, "frames":FRAMES, "overlap_frames":OVERLAP,
        "handoff_step":HANDOFF, "stage_steps":[8,3], "scene_strength":0.25,
        "conditioning":{"checkpoint":"distilled","task":"t2va","inputs":[]}, "windows":windows,
        "checkpoint":{
            "completed_late_sweeps":SNAPSHOT, "sha256":hex(checkpoint_hash), "bytes":checkpoint_bytes,
            "byte_limit":BYTE_LIMIT, "resume_verified":true, "changed_input_rejected":true,
            "corruption_rejected":true, "partial_output_refused":true,
        },
        "uninterrupted": uninterrupted.receipt(elapsed), "resumed": resumed.receipt(resumed_elapsed),
    });
    assert_eq!(
        fs::metadata(&expected_wav).unwrap().len(),
        58 + 8 * u64::from(PCM)
    );
    save_png(
        &output.join("ltx23_windows_contact_sheet.png"),
        sheet(&uninterrupted.rgb_preview.take().unwrap()),
    );
    fs::rename(expected_wav, output.join("ltx23_windows_continuous.wav")).unwrap();
    fs::write(
        output.join("ltx23_windows_receipt.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
    work.close().unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_proof_wav_has_the_58_byte_float_stereo_header() {
        let output = tempfile::tempdir().unwrap();
        let path = output.path().join("test.wav");
        let pcm: Vec<_> = [0.25f32, -0.5, 0.0, -0.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut writer = wav_writer(&path, 2).unwrap();
        writer.write_all(&pcm).unwrap();
        writer.flush().unwrap();
        drop(writer);

        let bytes = fs::read(path).unwrap();
        let u16_at = |offset| u16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap());
        let u32_at = |offset| u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(u32_at(4) as usize, bytes.len() - 8);
        assert_eq!(&bytes[8..16], b"WAVEfmt ");
        assert_eq!(u32_at(16), 18);
        assert_eq!((u16_at(20), u16_at(22)), (3, 2));
        assert_eq!((u32_at(24), u32_at(28)), (48_000, 384_000));
        assert_eq!((u16_at(32), u16_at(34), u16_at(36)), (8, 32, 0));
        assert_eq!(&bytes[38..42], b"fact");
        assert_eq!((u32_at(42), u32_at(46)), (4, 2));
        assert_eq!(&bytes[50..54], b"data");
        assert_eq!(u32_at(54) as usize, pcm.len());
        assert_eq!(&bytes[58..], pcm);
    }
}
