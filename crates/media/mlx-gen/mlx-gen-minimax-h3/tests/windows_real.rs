//! Explicit real-weight proof for synchronized native H3 window sampling on Metal.

#![cfg(feature = "model-inference-proof")]

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use gen_core_h3::h3_protection_proof::{write_window_contact_sheet, WindowAudioWriter};
use gen_core_h3::h3_windows::H3WindowPlan;
use mlx_gen::gen_core::h3_protection::{H3Protection, H3SceneAnchor, H3SceneFrame};
use mlx_gen::gen_core::video_windows::{
    VideoWindowBlend, VideoWindowChunk, VideoWindowCleanOrigin, VideoWindowConditioningObservation,
    VideoWindowEvaluation, VideoWindowEvaluationPhase, VideoWindowFusion, VideoWindowOverride,
    VideoWindowRequest, VideoWindowRun, VideoWindowSink, VideoWindowStatus,
};
use mlx_gen::gen_core::{
    Error, GenerationMemory, GenerationRequest, H3Checkpoint, Result, TransformerComponent,
};
use mlx_gen::media::Image;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::continuity_real::{base_proof_spec, hex, required_path, HEIGHT, STEPS, WIDTH};

const TIMELINE: usize = 482;
const WINDOW: usize = 192;
const OVERLAP: usize = 39;
const HANDOFF: usize = 2;
const PCM_FRAMES: u32 = 642_667;
const PROMPTS: [&str; 3] = [
    "A person in a red coat walks toward a window, speaking calmly as the camera tracks beside them.",
    "The same person in the red coat turns to glance over one shoulder while walking and speaking. The camera follows the turn.",
    "The person in the red coat looks forward and walks toward the window, still speaking. The camera follows them along the hallway.",
];

struct CheckpointEvidence {
    digest: String,
    bytes: u64,
    scene_digest: String,
}

#[derive(Default)]
struct Events {
    early: Vec<[usize; 2]>,
    late: Vec<[usize; 2]>,
    scene: Vec<[usize; 2]>,
    context: Vec<[usize; 2]>,
    front_target: Vec<[usize; 2]>,
    clean_av_context: Vec<[usize; 4]>,
    scene_front: Vec<[usize; 2]>,
    fusions: Vec<[usize; 2]>,
    excluded_front_planes: Vec<[usize; 3]>,
    max_weight_error: f64,
}

impl Events {
    fn evaluation(&mut self, evaluation: VideoWindowEvaluation) {
        let pair = [evaluation.window, evaluation.step];
        if evaluation.scene_front_applied {
            assert_eq!(evaluation.phase, VideoWindowEvaluationPhase::Blend);
            self.scene_front.push(pair);
        }
        if evaluation.clean_motion_video_planes > 0 || evaluation.clean_motion_audio_latents > 0 {
            assert_eq!(evaluation.phase, VideoWindowEvaluationPhase::Early);
            assert!(evaluation.window > 0);
            self.clean_av_context.push([
                evaluation.window,
                evaluation.step,
                evaluation.clean_motion_video_planes,
                evaluation.clean_motion_audio_latents,
            ]);
        }
        match evaluation.phase {
            VideoWindowEvaluationPhase::Early => self.early.push(pair),
            VideoWindowEvaluationPhase::Blend => self.late.push(pair),
            VideoWindowEvaluationPhase::Scene => self.scene.push(pair),
            VideoWindowEvaluationPhase::Context => self.context.push(pair),
            VideoWindowEvaluationPhase::FrontTarget => self.front_target.push(pair),
            VideoWindowEvaluationPhase::Preview => panic!("unexpected preview evaluation"),
        }
    }

    fn fusion(&mut self, observed: VideoWindowFusion) {
        assert!(observed.video_overlap_rows > 0);
        assert!(observed.audio_overlap_rows > 0);
        // The shared sweep updates the outgoing copy in window zero as well. The receipt
        // records the two incoming overlap boundaries, and validates both modalities above.
        if observed.window > 0 {
            self.fusions.push([observed.window, observed.step]);
        }
        self.excluded_front_planes.push([
            observed.window,
            observed.step,
            observed.excluded_front_video_planes,
        ]);
        self.max_weight_error = self.max_weight_error.max(observed.max_weight_sum_error);
    }

    fn verify(&mut self, resumed: bool) {
        let early: Vec<_> = (0..3)
            .flat_map(|window| (0..HANDOFF).map(move |step| [window, step]))
            .collect();
        let late: Vec<_> = (0..3)
            .flat_map(|window| {
                ((HANDOFF + usize::from(resumed))..4).map(move |step| [window, step])
            })
            .collect();
        let fusion: Vec<_> = late
            .iter()
            .copied()
            .filter(|[window, _]| *window > 0)
            .collect();
        let excluded: Vec<_> = late
            .iter()
            .map(|&[window, step]| [window, step, [1, 2, 1][window]])
            .collect();
        let clean_av: Vec<_> = if resumed {
            Vec::new()
        } else {
            (1..3)
                .flat_map(|window| (0..HANDOFF).map(move |step| [window, step, 12, 65]))
                .collect()
        };
        self.early.sort_unstable();
        self.late.sort_unstable();
        self.fusions.sort_unstable();
        self.scene_front.sort_unstable();
        self.excluded_front_planes.sort_unstable();
        self.clean_av_context.sort_unstable();
        assert_eq!(self.early, if resumed { Vec::new() } else { early });
        assert_eq!(self.late, late);
        assert_eq!(self.scene_front, late);
        assert_eq!(self.fusions, fusion);
        assert_eq!(self.excluded_front_planes, excluded);
        assert_eq!(self.clean_av_context, clean_av);
        assert_eq!(
            self.context,
            if resumed {
                Vec::new()
            } else {
                vec![[1, 2], [1, 3]]
            }
        );
        assert!(self.front_target.is_empty());
        assert_eq!(
            self.scene,
            if resumed {
                Vec::new()
            } else {
                vec![[0, 2], [0, 3]]
            }
        );
        assert!(self.max_weight_error.is_finite() && self.max_weight_error <= 1e-6);
    }
}

struct VerificationSink {
    cancel_on_checkpoint: Option<mlx_gen::CancelFlag>,
}

impl VideoWindowSink for VerificationSink {
    fn push(&mut self, _: VideoWindowChunk<'_>) -> Result<()> {
        panic!("verification or cancellation emitted terminal media")
    }

    fn preview(&mut self, _: VideoWindowChunk<'_>) -> Result<()> {
        panic!("verification or cancellation unexpectedly decoded a preview")
    }

    fn evaluation(&mut self, _: VideoWindowEvaluation) -> Result<()> {
        panic!("verification or cancellation reran a model evaluation")
    }

    fn checkpoint(&mut self, _: &VideoWindowRun) -> Result<()> {
        if let Some(cancel) = &self.cancel_on_checkpoint {
            cancel.cancel();
        }
        Ok(())
    }

    fn complete(&mut self, _: &VideoWindowRun) -> Result<()> {
        panic!("verification or cancellation published terminal media")
    }
}

struct MediaSink<'a> {
    audio: Option<WindowAudioWriter>,
    video: Sha256,
    next_frame: u64,
    next_sample: u64,
    window_count: usize,
    previews: Vec<Vec<Image>>,
    replay: Option<(&'a Path, &'a Path)>,
    checkpoint: Option<CheckpointEvidence>,
    events: Events,
    output: Option<Value>,
    native_peak: u64,
    clean_origin: Option<VideoWindowCleanOrigin>,
    native_conditioning: [Option<VideoWindowConditioningObservation>; 3],
}

impl<'a> MediaSink<'a> {
    fn new(audio: &Path, replay: Option<(&'a Path, &'a Path)>) -> Self {
        Self {
            audio: Some(WindowAudioWriter::new(audio, PCM_FRAMES).unwrap()),
            video: Sha256::new(),
            next_frame: 0,
            next_sample: 0,
            window_count: 0,
            previews: Vec::new(),
            replay,
            checkpoint: None,
            events: Events::default(),
            output: None,
            native_peak: 0,
            clean_origin: None,
            native_conditioning: Default::default(),
        }
    }

    fn receipt(&mut self, started: Instant, resumed: bool) -> Value {
        assert!(self.native_conditioning.iter().all(Option::is_some));
        self.events.verify(resumed);
        let origin = self
            .clean_origin
            .as_ref()
            .expect("the decoder observed the clean scene origin");
        json!({
            "early_evaluations": self.events.early,
            "late_evaluations": self.events.late,
            "fusions": self.events.fusions,
            "scene_evaluations": self.events.scene,
            "context_evaluations": self.events.context,
            "front_target_evaluations": self.events.front_target,
            "clean_av_context": self.events.clean_av_context,
            "excluded_front_video_planes": self.events.excluded_front_planes,
            "clean_origin": {
                "bootstrap_sha256": hex(origin.bootstrap_sha256),
                "decode_input_sha256": hex(origin.decode_input_sha256),
            },
            "scene_front_applications": self.events.scene_front,
            "max_weight_sum_error": self.events.max_weight_error,
            "elapsed_seconds": started.elapsed().as_secs_f64(),
            "allocator_peak_bytes_cumulative": self.native_peak,
            "output": self.output.as_ref().expect("the native stream was committed"),
        })
    }
}

impl VideoWindowSink for MediaSink<'_> {
    fn push(&mut self, chunk: VideoWindowChunk<'_>) -> Result<()> {
        assert_eq!(chunk.window, self.window_count);
        assert_eq!(chunk.frame_start, self.next_frame);
        assert_eq!(chunk.sample_start, self.next_sample);
        assert_eq!(chunk.sample_rate, 32_000);
        assert_eq!(chunk.channels, 2);
        assert_eq!(chunk.audio.len() % 2, 0);
        assert!(chunk.frames.len() <= WINDOW && !chunk.frames.is_empty());
        assert!(chunk
            .frames
            .windows(2)
            .any(|pair| pair[0].pixels != pair[1].pixels));
        for frame in chunk.frames {
            assert_eq!((frame.width, frame.height), (WIDTH, HEIGHT));
            assert_eq!(frame.pixels.len(), (WIDTH * HEIGHT * 3) as usize);
            self.video.update(&frame.pixels);
        }
        let len = chunk.frames.len();
        if self.replay.is_some() {
            self.previews.push(
                [0, len / 3, 2 * len / 3, len - 1]
                    .map(|index| chunk.frames[index].clone())
                    .to_vec(),
            );
        }
        self.audio
            .as_mut()
            .expect("open PCM stream")
            .write(chunk.audio)?;
        self.next_frame += len as u64;
        self.next_sample += (chunk.audio.len() / 2) as u64;
        self.window_count += 1;
        Ok(())
    }

    fn evaluation(&mut self, evaluation: VideoWindowEvaluation) -> Result<()> {
        self.events.evaluation(evaluation);
        self.native_peak = self
            .native_peak
            .max(mlx_rs::memory::get_peak_memory() as u64);
        Ok(())
    }

    fn conditioning(
        &mut self,
        window: usize,
        actual: VideoWindowConditioningObservation,
    ) -> Result<()> {
        assert_eq!(actual.checkpoint, "base");
        assert_eq!(actual.task, "t2va");
        assert_eq!(actual.count, 0);
        self.native_conditioning[window] = Some(actual);
        Ok(())
    }

    fn fusion(&mut self, observed: VideoWindowFusion) -> Result<()> {
        self.events.fusion(observed);
        Ok(())
    }

    fn clean_origin(&mut self, observed: VideoWindowCleanOrigin) -> Result<()> {
        assert_ne!(observed.bootstrap_sha256, [0; 32]);
        assert_eq!(observed.bootstrap_sha256, observed.decode_input_sha256);
        assert!(self.clean_origin.replace(observed).is_none());
        Ok(())
    }

    fn checkpoint(&mut self, run: &VideoWindowRun) -> Result<()> {
        if let (Some((from, to)), None) = (self.replay, self.checkpoint.as_ref()) {
            if run.blend_steps == 1 {
                self.checkpoint = Some(snapshot(from, to)?);
            }
        }
        Ok(())
    }

    fn complete(&mut self, run: &VideoWindowRun) -> Result<()> {
        assert_eq!(run.status, VideoWindowStatus::Complete);
        assert_eq!(run.window_count, 3);
        assert_eq!(run.blend_steps, 2);
        assert_eq!(self.window_count, 3);
        assert_eq!(self.next_frame, TIMELINE as u64);
        assert_eq!(self.next_sample, u64::from(PCM_FRAMES));
        assert_eq!(run.frames, self.next_frame);
        assert_eq!(run.sample_frames, self.next_sample);
        assert!(
            self.output.is_none(),
            "terminal publication occurs exactly once"
        );
        self.output = Some(json!({
            "frames": self.next_frame,
            "video_sha256": format!("{:x}", self.video.clone().finalize()),
            "audio": self.audio.take().expect("one PCM stream").finish()?,
        }));
        Ok(())
    }
}

fn snapshot(from: &Path, to: &Path) -> Result<CheckpointEvidence> {
    let from = from.join("h3-checkpoints-v1");
    let to = to.join("h3-checkpoints-v1");
    fs::create_dir_all(&to)?;
    let mut files = fs::read_dir(&from)?.collect::<std::io::Result<Vec<_>>>()?;
    files.sort_by_key(|file| file.file_name());
    let mut digest = Sha256::new();
    let mut bytes = 0;
    let mut buffer = vec![0; 64 * 1024];
    for file in files {
        let name = file.file_name();
        let name = name.to_str().expect("native checkpoint slot name");
        if !name.ends_with(".bin") {
            continue;
        }
        assert!(file.file_type()?.is_file());
        let size = file.metadata()?.len();
        digest.update((name.len() as u64).to_le_bytes());
        digest.update(name.as_bytes());
        digest.update(size.to_le_bytes());
        let mut source = File::open(file.path())?;
        let mut copy = File::create(to.join(name))?;
        loop {
            let count = source.read(&mut buffer)?;
            if count == 0 {
                break;
            }
            digest.update(&buffer[..count]);
            copy.write_all(&buffer[..count])?;
            bytes += count as u64;
        }
        copy.sync_all()?;
    }
    assert!(bytes > 0);
    let scene_digest = scene_digest(&to)?;
    Ok(CheckpointEvidence {
        scene_digest,
        digest: format!("{:x}", digest.finalize()),
        bytes,
    })
}

fn scene_digest(checkpoint_root: &Path) -> Result<String> {
    let scene = fs::read(checkpoint_root.join("scene.bin"))?;
    assert!(!scene.is_empty());
    Ok(format!("{:x}", Sha256::digest(&scene)))
}

fn verify_wav(path: &Path, expected: &Value) -> Result<()> {
    let mut file = File::open(path)?;
    let mut header = [0u8; 58];
    file.read_exact(&mut header)?;
    assert_eq!(&header[..4], b"RIFF");
    assert_eq!(&header[8..12], b"WAVE");
    assert_eq!(u16::from_le_bytes(header[20..22].try_into().unwrap()), 3);
    assert_eq!(u16::from_le_bytes(header[22..24].try_into().unwrap()), 2);
    assert_eq!(
        u32::from_le_bytes(header[24..28].try_into().unwrap()),
        32_000
    );
    assert_eq!(&header[50..54], b"data");
    assert_eq!(
        u32::from_le_bytes(header[54..58].try_into().unwrap()),
        PCM_FRAMES * 8
    );
    assert_eq!(file.metadata()?.len(), 58 + u64::from(PCM_FRAMES) * 8);
    let mut digest = Sha256::new();
    let mut peak = 0.0_f32;
    let mut squares = 0.0_f64;
    let mut buffer = [0; 8192];
    let mut bytes = PCM_FRAMES as usize * 8;
    while bytes > 0 {
        let count = bytes.min(buffer.len());
        file.read_exact(&mut buffer[..count])?;
        digest.update(&buffer[..count]);
        for sample in buffer[..count].chunks_exact(4) {
            let value = f32::from_le_bytes(sample.try_into().unwrap());
            assert!(value.is_finite());
            peak = peak.max(value.abs());
            squares += f64::from(value).powi(2);
        }
        bytes -= count;
    }
    assert_eq!(expected["pcm_sha256"], format!("{:x}", digest.finalize()));
    assert_eq!(expected["peak_abs"].as_f64().unwrap() as f32, peak);
    let rms = (squares / f64::from(PCM_FRAMES * 2)).sqrt();
    assert!((expected["rms"].as_f64().unwrap() - rms).abs() <= 1e-12);
    Ok(())
}

fn matched_request() -> GenerationRequest {
    let mut req = GenerationRequest {
        prompt: PROMPTS[0].into(),
        width: WIDTH,
        height: HEIGHT,
        frames: Some(WINDOW as u32),
        steps: Some(STEPS),
        memory: Some(GenerationMemory {
            stage_residency: true,
            stream_transformer_blocks: true,
            transformer_window_size: Some(
                mlx_gen_minimax_h3::memory_strategy::TRANSFORMER_WINDOW_SIZE,
            ),
            transformer_window_component: Some(TransformerComponent::Both),
            ..Default::default()
        }),
        ..Default::default()
    };
    req.extensions.h3_mut().checkpoint = Some(H3Checkpoint::Base);
    req.extensions.h3_mut().protection = Some(Box::new(H3Protection {
        front: Some(H3SceneAnchor {
            frame: H3SceneFrame::Origin,
            start_step: HANDOFF,
        }),
        ..Default::default()
    }));
    req
}

fn native_job(path: PathBuf) -> VideoWindowRequest {
    VideoWindowRequest {
        total_frames: TIMELINE,
        window_frames: WINDOW,
        overlap_frames: OVERLAP,
        handoff_step: HANDOFF,
        blend: VideoWindowBlend::Linear,
        blend_strength: 1.0,
        seed: 7534,
        windows: PROMPTS
            .iter()
            .enumerate()
            .skip(1)
            .map(|(window, prompt)| VideoWindowOverride {
                window,
                prompt: Some((*prompt).into()),
                seed: None,
            })
            .collect(),
        workspace: path,
        checkpoint_byte_limit: None,
        pause_after_window: None,
        pause_after_blend_step: None,
        preview_on_pause: false,
        require_resume_after_blend_step: None,
    }
}

fn flip_last_byte(path: &Path) -> std::io::Result<()> {
    let mut file = OpenOptions::new().read(true).write(true).open(path)?;
    file.seek(SeekFrom::End(-1))?;
    let mut byte = [0];
    file.read_exact(&mut byte)?;
    byte[0] ^= 1;
    file.seek(SeekFrom::End(-1))?;
    file.write_all(&byte)?;
    file.sync_all()
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_native_windows_real() {
    let output = required_path("MODEL_PROOF_OUTPUT_DIR");
    fs::create_dir_all(&output).unwrap();
    let scratch = tempfile::Builder::new()
        .prefix("native-window-proof-")
        .tempdir_in(&output)
        .unwrap();
    let spec = base_proof_spec(&output);
    let generator =
        mlx_gen_minimax_h3::model::load_base(&spec).expect("load authenticated Q8 MiniMax-H3");
    assert!(matches!(
        mlx_rs::Stream::task_local_or_default()
            .get_device()
            .unwrap()
            .get_type()
            .unwrap(),
        mlx_rs::DeviceType::Gpu
    ));
    crate::model_inference_device::record_model_inference_device();

    let req = matched_request();
    let baseline_job = native_job(scratch.path().join("uninterrupted"));
    let mut replay_job = native_job(scratch.path().join("replay"));
    let plan = H3WindowPlan::new(&req, &baseline_job).unwrap();
    let windows: Vec<_> = plan
        .windows()
        .iter()
        .map(|window| {
            json!({
                "start_frame": window.start_frame, "physical_frames": window.frames,
                "valid_frames": (TIMELINE as u64 - window.start_frame).min(window.frames as u64),
                "seed": window.seed, "prompt": window.prompt.as_ref(),
            })
        })
        .collect();
    assert_eq!(windows.len(), 3);
    for (window, start) in windows.iter().zip([0, 153, 306]) {
        assert_eq!(window["start_frame"], start);
        assert_eq!(window["physical_frames"], WINDOW);
    }
    assert_eq!(windows[2]["valid_frames"], 176);

    let baseline_audio = scratch.path().join("uninterrupted.wav");
    let mut baseline = MediaSink::new(
        &baseline_audio,
        Some((&baseline_job.workspace, &replay_job.workspace)),
    );
    let started = Instant::now();
    let complete = generator
        .generate_video_windows(&req, &baseline_job, &mut baseline, &mut |_| {})
        .expect("continuous native baseline");
    assert_eq!(complete.status, VideoWindowStatus::Complete);
    let baseline_receipt = baseline.receipt(started, false);
    let checkpoint = baseline
        .checkpoint
        .take()
        .expect("snapshot at the first fused step");
    verify_wav(&baseline_audio, &baseline_receipt["output"]["audio"]).unwrap();

    drop(generator);
    let generator =
        mlx_gen_minimax_h3::model::load_base(&spec).expect("open an independent replay provider");
    let mut verify = VerificationSink {
        cancel_on_checkpoint: None,
    };
    replay_job.require_resume_after_blend_step = Some(1);
    replay_job.pause_after_blend_step = Some(1);
    let staged = generator
        .generate_video_windows(&req, &replay_job, &mut verify, &mut |_| {})
        .expect("strictly verify the first fused checkpoint without publishing media");
    assert_eq!(staged.status, VideoWindowStatus::Paused);
    assert_eq!(staged.blend_steps, 1);

    let mut edited = replay_job.clone();
    edited.windows[0]
        .prompt
        .as_mut()
        .unwrap()
        .push_str(" The station lights turn blue.");
    let changed = generator
        .generate_video_windows(&req, &edited, &mut verify, &mut |_| {})
        .expect_err("changed inputs must fail strict recovery");
    assert!(
        changed.to_string().contains("required recovery checkpoint"),
        "{changed}"
    );
    let changed_slot = replay_job
        .workspace
        .join("h3-checkpoints-v1")
        .join("blended-1-3.bin");
    flip_last_byte(&changed_slot).unwrap();
    let corrupt = generator
        .generate_video_windows(&req, &replay_job, &mut verify, &mut |_| {})
        .expect_err("corrupted native checkpoint must fail strict recovery");
    assert!(
        corrupt.to_string().contains("required recovery checkpoint"),
        "{corrupt}"
    );
    flip_last_byte(&changed_slot).unwrap();

    let mut cancel_req = req.clone();
    cancel_req.cancel = Default::default();
    verify.cancel_on_checkpoint = Some(cancel_req.cancel.clone());
    assert!(matches!(
        generator.generate_video_windows(&cancel_req, &replay_job, &mut verify, &mut |_| {}),
        Err(Error::Canceled)
    ));

    replay_job.pause_after_blend_step = None;
    let replay_audio = scratch.path().join("replayed.wav");
    let mut resumed = MediaSink::new(&replay_audio, None);
    let started = Instant::now();
    let completed = generator
        .generate_video_windows(&req, &replay_job, &mut resumed, &mut |_| {})
        .expect("resume independent native consumer from the verified first fusion");
    assert_eq!(completed.status, VideoWindowStatus::Complete);
    assert!(completed.reused_checkpoints > 0);
    let resumed_receipt = resumed.receipt(started, true);
    assert_eq!(baseline.output, resumed.output);
    assert_eq!(baseline.clean_origin, resumed.clean_origin);
    assert_eq!(
        checkpoint.scene_digest,
        scene_digest(&replay_job.workspace.join("h3-checkpoints-v1")).unwrap(),
    );
    verify_wav(&replay_audio, &resumed_receipt["output"]["audio"]).unwrap();

    write_window_contact_sheet(
        &output.join("windows_contact_sheet.png"),
        &baseline.previews,
    )
    .unwrap();
    fs::rename(&baseline_audio, output.join("continuous.wav")).unwrap();
    let actual = baseline.native_conditioning[0]
        .as_ref()
        .expect("native Base conditioning");
    let receipt = json!({
        "schema_version": 1, "backend": "mlx", "width": WIDTH, "height": HEIGHT, "fps": 24,
        "frames": TIMELINE, "steps": STEPS, "early_steps": HANDOFF, "overlap_frames": OVERLAP,
        "windows": windows,
        "conditioning": {"checkpoint": actual.checkpoint, "task": actual.task, "inputs": []},
        "scene_protection": { "front_frame": "origin", "start_step": HANDOFF },
        "checkpoint": {
            "completed_late_steps": 1, "sha256": checkpoint.digest, "bytes": checkpoint.bytes,
            "scene_sha256": checkpoint.scene_digest,
            "resume_verified": true, "corruption_rejected": true,
            "changed_input_rejected": true, "partial_output_refused": true,
        },
        "uninterrupted": baseline_receipt, "resumed": resumed_receipt,
    });
    fs::write(
        output.join("windows_receipt.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
    spec.source_inventory()
        .expect("pinned Q8 proof inputs")
        .verify_unchanged()
        .unwrap();
    scratch.close().unwrap();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED windows_real::h3_native_windows_real");
}
