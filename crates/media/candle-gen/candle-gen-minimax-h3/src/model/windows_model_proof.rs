//! Real-weight CUDA proof of a bounded continuous H3 timeline and verified recovery.

use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use gen_core::h3_continuity::clock_boundary;
use gen_core::h3_protection::{H3Protection, H3SceneAnchor, H3SceneFrame};
use gen_core::video_windows::{
    VideoWindowBlend, VideoWindowChunk, VideoWindowCleanOrigin, VideoWindowConditioningObservation,
    VideoWindowEvaluation, VideoWindowEvaluationPhase, VideoWindowFusion, VideoWindowOverride,
    VideoWindowRequest, VideoWindowRun, VideoWindowSink, VideoWindowStatus,
};
use gen_core::{GenerationMemory, H3Checkpoint, LoadShape, TransformerComponent};
use gen_core_h3::h3_protection_proof::{write_window_contact_sheet, WindowAudioWriter};
use gen_core_h3::h3_windows::H3WindowPlan;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::*;

const WIDTH: u32 = 384;
const HEIGHT: u32 = 224;
const FRAMES: u32 = 482;
const PCM_FRAMES: u32 = 642_667;
const STEPS: u32 = 4;
const EARLY: usize = 2;
const FRONT_STEP: usize = 2;
const WINDOW: usize = 192;
const OVERLAP: usize = 39;
const CHECKPOINTS: &str = "h3-checkpoints-v1";

fn required_path(key: &str) -> PathBuf {
    std::env::var_os(key)
        .unwrap_or_else(|| panic!("{key} is required"))
        .into()
}

fn copy_checkpoint(from: &Path, to: &Path) -> gen_core::Result<(String, u64, PathBuf)> {
    fs::create_dir_all(to.join(CHECKPOINTS))?;
    let mut files = fs::read_dir(from.join(CHECKPOINTS))?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    files.retain(|path| path.extension().is_some_and(|ext| ext == "bin"));
    files.sort_unstable();
    assert!(files
        .iter()
        .any(|p| p.file_name().is_some_and(|file| file == "scene.bin")));
    let mut digest = Sha256::new();
    let mut checkpoint_bytes = 0;
    let mut blend = None;
    for path in files {
        assert!(path.symlink_metadata()?.is_file());
        let name = path.file_name().unwrap().to_str().unwrap();
        let copy = to.join(CHECKPOINTS).join(name);
        let bytes = fs::copy(&path, &copy)?;
        checkpoint_bytes += bytes;
        digest.update((name.len() as u64).to_le_bytes());
        digest.update(name.as_bytes());
        digest.update(bytes.to_le_bytes());
        hash_bytes(File::open(&copy)?, &mut digest)?;
        if name.starts_with("blended-") && blend.is_none() {
            blend = Some(copy);
        }
    }
    Ok((
        format!("{:x}", digest.finalize()),
        checkpoint_bytes,
        blend.expect("first late sweep"),
    ))
}

fn hash_bytes(mut input: impl Read, digest: &mut Sha256) -> std::io::Result<()> {
    let mut data = [0u8; 8192];
    loop {
        let size = input.read(&mut data)?;
        if size == 0 {
            return Ok(());
        }
        digest.update(&data[..size]);
    }
}

struct ProofSink {
    video: Sha256,
    audio: Option<WindowAudioWriter>,
    frames: u64,
    sample_frames: u64,
    previews: Option<Vec<Vec<Image>>>,
    copied: Option<(String, u64, PathBuf)>,
    snapshot: Option<(PathBuf, PathBuf)>,
    early: Vec<[usize; 2]>,
    late: Vec<[usize; 2]>,
    scene: Vec<[usize; 2]>,
    scene_front: Vec<[usize; 2]>,
    context: Vec<[usize; 2]>,
    front_target: Vec<[usize; 2]>,
    clean_av_context: Vec<[usize; 4]>,
    excluded_front_video_planes: Vec<[usize; 3]>,
    clean_origin: Option<([u8; 32], [u8; 32])>,
    fusions: Vec<[usize; 2]>,
    max_weight_error: f64,
    published: Option<Value>,
    window: usize,
    conditioned: [bool; 3],
}

impl ProofSink {
    fn start(path: &Path, snapshot: Option<(PathBuf, PathBuf)>) -> Self {
        let previews = snapshot.is_some().then(Vec::new);
        Self {
            video: Sha256::new(),
            audio: Some(WindowAudioWriter::new(path, PCM_FRAMES).unwrap()),
            frames: 0,
            sample_frames: 0,
            previews,
            copied: None,
            snapshot,
            early: Vec::new(),
            late: Vec::new(),
            scene: Vec::new(),
            scene_front: Vec::new(),
            context: Vec::new(),
            front_target: Vec::new(),
            clean_av_context: Vec::new(),
            excluded_front_video_planes: Vec::new(),
            clean_origin: None,
            fusions: Vec::new(),
            max_weight_error: 0.0,
            published: None,
            window: 0,
            conditioned: [false; 3],
        }
    }

    fn receipt(&self, elapsed_seconds: f64) -> Value {
        let (bootstrap, decode_input) = self.clean_origin.expect("verified first plane");
        let hex = |digest| format!("{:x}", sha2::digest::Output::<Sha256>::from(digest));
        json!({
            "early_evaluations": self.early, "late_evaluations": self.late,
            "scene_evaluations": self.scene, "scene_front_applications": self.scene_front,
            "context_evaluations": self.context, "front_target_evaluations": self.front_target,
            "clean_av_context": self.clean_av_context,
            "excluded_front_video_planes": self.excluded_front_video_planes,
            "clean_origin": {
                "bootstrap_sha256": hex(bootstrap), "decode_input_sha256": hex(decode_input),
            },
            "fusions": self.fusions, "max_weight_sum_error": self.max_weight_error,
            "elapsed_seconds": elapsed_seconds, "output": self.published,
        })
    }
}

impl VideoWindowSink for ProofSink {
    fn push(&mut self, chunk: VideoWindowChunk<'_>) -> gen_core::Result<()> {
        assert!(self.published.is_none());
        assert_eq!(chunk.window, self.window);
        assert_eq!(chunk.frame_start, self.frames);
        assert_eq!(chunk.sample_start, self.sample_frames);
        assert_eq!((chunk.sample_rate, chunk.channels), (32_000, 2));
        assert!(!chunk.frames.is_empty() && chunk.frames.len() <= WINDOW);
        for frame in chunk.frames {
            assert_eq!((frame.width, frame.height), (WIDTH, HEIGHT));
            assert_eq!(frame.pixels.len(), (WIDTH * HEIGHT * 3) as usize);
            self.video.update(&frame.pixels);
        }
        self.audio
            .as_mut()
            .expect("open staged PCM")
            .write(chunk.audio)?;
        if let Some(rows) = self.previews.as_mut() {
            let end = chunk.frames.len() - 1;
            rows.push(
                [0, end / 4, end / 2, end]
                    .map(|index| chunk.frames[index].clone())
                    .to_vec(),
            );
        }
        self.frames += chunk.frames.len() as u64;
        self.sample_frames += (chunk.audio.len() / 2) as u64;
        assert_eq!(
            self.sample_frames,
            clock_boundary(self.frames, chunk.sample_rate)?
        );
        self.window += 1;
        Ok(())
    }

    fn checkpoint(&mut self, run: &VideoWindowRun) -> gen_core::Result<()> {
        assert!(self.published.is_none());
        if run.blend_steps == 1 && self.copied.is_none() {
            if let Some((source, dest)) = &self.snapshot {
                self.copied = Some(copy_checkpoint(source, dest)?);
            }
        }
        Ok(())
    }

    fn evaluation(&mut self, evaluation: VideoWindowEvaluation) -> gen_core::Result<()> {
        let entry = [evaluation.window, evaluation.step];
        if evaluation.scene_front_applied {
            assert_eq!(evaluation.phase, VideoWindowEvaluationPhase::Blend);
            self.scene_front.push(entry);
        }
        let video = evaluation.clean_motion_video_planes;
        let audio = evaluation.clean_motion_audio_latents;
        if video != 0 || audio != 0 {
            assert_eq!(evaluation.phase, VideoWindowEvaluationPhase::Early);
            assert!(video > 0 && audio > 0);
            self.clean_av_context
                .push([evaluation.window, evaluation.step, video, audio]);
        }
        match evaluation.phase {
            VideoWindowEvaluationPhase::Early => self.early.push(entry),
            VideoWindowEvaluationPhase::Blend => self.late.push(entry),
            VideoWindowEvaluationPhase::Scene => self.scene.push(entry),
            VideoWindowEvaluationPhase::Context => self.context.push(entry),
            VideoWindowEvaluationPhase::FrontTarget => self.front_target.push(entry),
            VideoWindowEvaluationPhase::Preview => {
                panic!("terminal render must not prepare a staged preview")
            }
        }
        Ok(())
    }

    fn conditioning(
        &mut self,
        window: usize,
        actual: VideoWindowConditioningObservation,
    ) -> gen_core::Result<()> {
        assert_eq!(actual.checkpoint, "base");
        assert_eq!(actual.task, "t2va");
        assert_eq!(actual.count, 0);
        self.conditioned[window] = true;
        Ok(())
    }

    fn fusion(&mut self, observed: VideoWindowFusion) -> gen_core::Result<()> {
        assert!(observed.max_weight_sum_error.is_finite());
        self.max_weight_error = self.max_weight_error.max(observed.max_weight_sum_error);
        if observed.window != 0 {
            assert!(observed.video_overlap_rows > 0 && observed.audio_overlap_rows > 0);
            self.fusions.push([observed.window, observed.step]);
        }
        if observed.excluded_front_video_planes != 0 {
            self.excluded_front_video_planes.push([
                observed.window,
                observed.step,
                observed.excluded_front_video_planes,
            ]);
        }
        Ok(())
    }

    fn clean_origin(&mut self, origin: VideoWindowCleanOrigin) -> gen_core::Result<()> {
        assert!(self.published.is_none());
        assert_eq!(origin.bootstrap_sha256, origin.decode_input_sha256);
        assert!(self.clean_origin.is_none());
        self.clean_origin = Some((origin.bootstrap_sha256, origin.decode_input_sha256));
        Ok(())
    }

    fn complete(&mut self, run: &VideoWindowRun) -> gen_core::Result<()> {
        assert_eq!(run.status, VideoWindowStatus::Complete);
        assert_eq!(run.window_count, 3);
        assert_eq!(run.frames, u64::from(FRAMES));
        assert_eq!(run.sample_frames, u64::from(PCM_FRAMES));
        assert_eq!(self.frames, run.frames);
        assert_eq!(self.sample_frames, run.sample_frames);
        assert_eq!(self.window, 3);
        assert_eq!(self.conditioned, [true; 3]);
        let audio = self
            .audio
            .take()
            .expect("exactly one publication")
            .finish()?;
        self.published = Some(json!({
            "frames": self.frames,
            "video_sha256": format!("{:x}", self.video.clone().finalize()),
            "audio": audio,
        }));
        Ok(())
    }
}

#[derive(Default)]
struct NoPublication {
    cancel_at_checkpoint: Option<gen_core::CancelFlag>,
}

impl VideoWindowSink for NoPublication {
    fn push(&mut self, _: VideoWindowChunk<'_>) -> gen_core::Result<()> {
        panic!("paused or rejected windows emitted terminal media")
    }

    fn evaluation(&mut self, _: VideoWindowEvaluation) -> gen_core::Result<()> {
        panic!("checkpoint verification reached native evaluation")
    }

    fn clean_origin(&mut self, _: VideoWindowCleanOrigin) -> gen_core::Result<()> {
        panic!("checkpoint verification reached final decode")
    }

    fn checkpoint(&mut self, _: &VideoWindowRun) -> gen_core::Result<()> {
        if let Some(cancel) = &self.cancel_at_checkpoint {
            cancel.cancel();
        }
        Ok(())
    }

    fn complete(&mut self, _: &VideoWindowRun) -> gen_core::Result<()> {
        panic!("paused or rejected windows published terminal output")
    }
}

fn verify_staged_recovery(
    generator: &MiniMaxH3,
    request: &GenerationRequest,
    resume: &VideoWindowRequest,
) {
    let mut verify = resume.clone();
    verify.pause_after_blend_step = Some(1);
    let unstarted = &mut |_| panic!("checkpoint verification started native work");
    let paused = generator
        .generate_video_windows(request, &verify, &mut NoPublication::default(), unstarted)
        .unwrap();
    assert_eq!(paused.status, VideoWindowStatus::Paused);
    assert_eq!(paused.blend_steps, 1);
    assert!(paused.reused_checkpoints > 0);
    assert_eq!(paused.written_checkpoints, 0);

    let mut changed = verify.clone();
    changed.windows[0].prompt = Some("A different cast enters an unrelated scene.".into());
    assert!(generator
        .generate_video_windows(request, &changed, &mut NoPublication::default(), unstarted)
        .is_err());

    let mut canceled = request.clone();
    canceled.cancel = gen_core::CancelFlag::new();
    let mut stopping = NoPublication {
        cancel_at_checkpoint: Some(canceled.cancel.clone()),
    };
    assert!(matches!(
        generator.generate_video_windows(&canceled, &verify, &mut stopping, unstarted),
        Err(gen_core::Error::Canceled),
    ));
}

fn corrupt_checksum(path: &Path) {
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .unwrap();
    file.seek(SeekFrom::End(-1)).unwrap();
    let mut value = [0];
    file.read_exact(&mut value).unwrap();
    file.seek(SeekFrom::End(-1)).unwrap();
    file.write_all(&[value[0] ^ 1]).unwrap();
    file.sync_all().unwrap();
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn h3_candle_windows_real() {
    let output = required_path("MODEL_PROOF_OUTPUT_DIR");
    fs::create_dir_all(&output).unwrap();
    let work = tempfile::Builder::new()
        .prefix("windows-scratch-")
        .tempdir_in(&output)
        .unwrap();
    let mut spec = LoadSpec::new(WeightsSource::Dir(required_path("MINIMAX_H3_SNAPSHOT")))
        .with_component(
            crate::tier::DIT_COMPONENT,
            WeightsSource::Dir(required_path("MINIMAX_H3_REFMOD_DIT")),
        )
        .with_component(
            crate::tier::TEXT_ENCODER_COMPONENT,
            WeightsSource::Dir(required_path("MINIMAX_H3_REFMOD_TE")),
        )
        .with_quant(Quant::Q8);
    spec.precision = Precision::Bf16;
    spec.load_shape = LoadShape::DeferredMaterialization;
    gen_core_h3::h3_proof_inputs::authenticate_q8(&mut spec, &output).unwrap();
    let generator = MiniMaxH3::load(&spec).expect("authenticated Q8 MiniMax-H3");
    assert!(matches!(
        generator.device().location(),
        candle_gen::candle_core::DeviceLocation::Cuda { gpu_id: 0 }
    ));

    let mut request = GenerationRequest {
        prompt: "A person in a red coat walks toward a window, speaking calmly as the camera tracks beside them.".into(),
        width: WIDTH,
        height: HEIGHT,
        steps: Some(STEPS),
        memory: Some(GenerationMemory {
            stage_residency: true,
            stream_transformer_blocks: true,
            transformer_window_size: Some(1),
            transformer_window_component: Some(TransformerComponent::Both),
            ..Default::default()
        }),
        ..Default::default()
    };
    let h3 = request.extensions.h3_mut();
    h3.checkpoint = Some(H3Checkpoint::Base);
    h3.protection = Some(Box::new(H3Protection {
        front: Some(H3SceneAnchor {
            frame: H3SceneFrame::Origin,
            start_step: FRONT_STEP,
        }),
        ..Default::default()
    }));
    let job = VideoWindowRequest {
        total_frames: FRAMES as usize,
        window_frames: WINDOW,
        overlap_frames: OVERLAP,
        handoff_step: EARLY,
        blend: VideoWindowBlend::Linear,
        blend_strength: 1.0,
        seed: 7534,
        windows: vec![
            VideoWindowOverride {
                window: 1,
                prompt: Some("The same person in the red coat turns to glance over one shoulder while walking and speaking. The camera follows the turn.".into()),
                seed: None,
            },
            VideoWindowOverride {
                window: 2,
                prompt: Some("The person in the red coat looks forward and walks toward the window, still speaking. The camera follows them along the hallway.".into()),
                seed: None,
            },
        ],
        workspace: work.path().join("uninterrupted"),
        checkpoint_byte_limit: None,
        pause_after_window: None,
        pause_after_blend_step: None,
        require_resume_after_blend_step: None,
        preview_on_pause: false,
    };
    let plan = H3WindowPlan::new(&request, &job).unwrap();
    for window in plan.windows() {
        let physical = super::windows::physical_request(&request, &plan, window).unwrap();
        assert!(
            physical.conditioning.is_empty(),
            "proof inputs must remain text only"
        );
        let (task, references, resolution) =
            generator.resolve_task_with_resolution(&physical).unwrap();
        assert_eq!(task, MiniMaxH3Task::T2va);
        assert!(references.is_none() && !resolution.is_composed());
        assert_eq!(resolution.checkpoint, H3Checkpoint::Base);
    }
    let mut resume = job.clone();
    resume.workspace = work.path().join("resume");
    resume.require_resume_after_blend_step = Some(1);

    let uninterrupted_audio = work.path().join("uninterrupted.wav");
    let mut uninterrupted = ProofSink::start(
        &uninterrupted_audio,
        Some((job.workspace.clone(), resume.workspace.clone())),
    );
    let mut uninterrupted_progress = Vec::new();
    let started = Instant::now();
    let completed = generator
        .generate_video_windows(&request, &job, &mut uninterrupted, &mut |event| {
            if let Progress::Step { current, total } = event {
                assert_eq!(total, 12);
                uninterrupted_progress.push(current);
            }
        })
        .unwrap();
    let uninterrupted_seconds = started.elapsed().as_secs_f64();
    assert_eq!(uninterrupted_progress, (1..=12).collect::<Vec<_>>());
    assert_eq!(completed.status, VideoWindowStatus::Complete);
    assert_eq!(
        uninterrupted.early,
        [[0, 0], [0, 1], [1, 0], [1, 1], [2, 0], [2, 1]]
    );
    assert_eq!(
        uninterrupted.late,
        [[0, 2], [1, 2], [2, 2], [0, 3], [1, 3], [2, 3]]
    );
    assert_eq!(uninterrupted.scene, [[0, 2], [0, 3]]);
    assert_eq!(uninterrupted.scene_front, uninterrupted.late);
    assert_eq!(uninterrupted.context, [[1, 2], [1, 3]]);
    assert!(uninterrupted.front_target.is_empty());
    assert_eq!(
        uninterrupted.clean_av_context,
        [
            [1, 0, 12, 65],
            [1, 1, 12, 65],
            [2, 0, 12, 65],
            [2, 1, 12, 65],
        ]
    );
    assert_eq!(
        uninterrupted.excluded_front_video_planes,
        [
            [0, 2, 1],
            [1, 2, 2],
            [2, 2, 1],
            [0, 3, 1],
            [1, 3, 2],
            [2, 3, 1],
        ]
    );
    assert!(uninterrupted.clean_origin.is_some());
    assert_eq!(uninterrupted.fusions, [[1, 2], [2, 2], [1, 3], [2, 3]]);
    assert!(uninterrupted.max_weight_error <= 1e-6);
    let (checkpoint_hash, checkpoint_bytes, damaged_slot) = uninterrupted
        .copied
        .take()
        .expect("durable first late sweep");
    assert!(checkpoint_bytes > 0);

    let consumer = MiniMaxH3::load(&spec).expect("independent reader with identical weights");
    verify_staged_recovery(&consumer, &request, &resume);
    let mut resumed = ProofSink::start(&work.path().join("resumed.wav"), None);
    let mut resumed_progress = Vec::new();
    let started = Instant::now();
    let completed = consumer
        .generate_video_windows(&request, &resume, &mut resumed, &mut |event| {
            if let Progress::Step { current, total } = event {
                assert_eq!(total, 12);
                resumed_progress.push(current);
            }
        })
        .unwrap();
    let resumed_seconds = started.elapsed().as_secs_f64();
    assert_eq!(resumed_progress, [10, 11, 12]);
    assert_eq!(completed.status, VideoWindowStatus::Complete);
    assert!(completed.reused_checkpoints > 0);
    assert!(resumed.early.is_empty());
    assert_eq!(resumed.late, [[0, 3], [1, 3], [2, 3]]);
    assert!(resumed.scene.is_empty());
    assert_eq!(resumed.scene_front, resumed.late);
    assert!(resumed.context.is_empty());
    assert!(resumed.front_target.is_empty());
    assert!(resumed.clean_av_context.is_empty());
    assert_eq!(
        resumed.excluded_front_video_planes,
        [[0, 3, 1], [1, 3, 2], [2, 3, 1]],
    );
    assert_eq!(uninterrupted.clean_origin, resumed.clean_origin);
    assert_eq!(resumed.fusions, [[1, 3], [2, 3]]);
    assert!(resumed.max_weight_error <= 1e-6);
    assert_eq!(uninterrupted.published, resumed.published);

    corrupt_checksum(&damaged_slot);
    let mut verify = resume.clone();
    verify.pause_after_blend_step = Some(1);
    assert!(consumer
        .generate_video_windows(
            &request,
            &verify,
            &mut NoPublication::default(),
            &mut |_| { panic!("corrupt checkpoint reached native work") }
        )
        .is_err());

    let mut wav = File::open(&uninterrupted_audio).unwrap();
    assert_eq!(
        wav.metadata().unwrap().len(),
        58 + 8 * u64::from(PCM_FRAMES)
    );
    wav.seek(SeekFrom::Start(58)).unwrap();
    let mut pcm = Sha256::new();
    hash_bytes(wav, &mut pcm).unwrap();
    assert_eq!(
        uninterrupted.published.as_ref().unwrap()["audio"]["pcm_sha256"],
        format!("{:x}", pcm.finalize())
    );
    write_window_contact_sheet(
        &output.join("windows_contact_sheet.png"),
        &uninterrupted.previews.take().unwrap(),
    )
    .unwrap();
    let windows: Vec<_> = plan
        .windows()
        .iter()
        .map(|window| {
            json!({
                "start_frame": window.start_frame, "physical_frames": window.frames,
                "valid_frames": window.frames.min(FRAMES as usize - window.start_frame as usize),
                "seed": window.seed, "prompt": window.prompt.as_ref(),
            })
        })
        .collect();
    let receipt = json!({
        "schema_version": 1, "backend": "candle-cuda",
        "width": WIDTH, "height": HEIGHT, "fps": 24, "frames": FRAMES,
        "steps": STEPS, "early_steps": EARLY, "overlap_frames": OVERLAP,
        "windows": windows,
        "conditioning": {"checkpoint":"base","task":"t2va","inputs":[]},
        "scene_protection": {"front_frame": "origin", "start_step": FRONT_STEP},
        "checkpoint": {
            "completed_late_steps": 1, "sha256": checkpoint_hash, "bytes": checkpoint_bytes,
            "resume_verified": true, "corruption_rejected": true,
            "changed_input_rejected": true, "partial_output_refused": true,
        },
        "uninterrupted": uninterrupted.receipt(uninterrupted_seconds),
        "resumed": resumed.receipt(resumed_seconds),
    });
    spec.source_inventory()
        .expect("pinned proof sources")
        .verify_unchanged()
        .unwrap();
    fs::rename(uninterrupted_audio, output.join("continuous.wav")).unwrap();
    fs::write(
        output.join("windows_receipt.json"),
        serde_json::to_vec_pretty(&receipt).unwrap(),
    )
    .unwrap();
    work.close().unwrap();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED model::windows_model_proof::h3_candle_windows_real");
}
