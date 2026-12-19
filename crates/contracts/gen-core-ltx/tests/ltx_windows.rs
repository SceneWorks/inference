//! Portable scheduler tests. The backend manipulates scalar markers and never executes a model.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;

use gen_core::ltx_continuity::LtxCarryStage;
use gen_core::video_windows::{
    VideoWindowBlend, VideoWindowChunk, VideoWindowCleanOrigin, VideoWindowEvaluation,
    VideoWindowEvaluationPhase, VideoWindowFusion, VideoWindowOverride, VideoWindowRequest,
    VideoWindowRun, VideoWindowSink, VideoWindowStatus,
};
use gen_core::{AudioTrack, CancelFlag, Conditioning, GenerationRequest, Image, Result};
use gen_core_ltx::ltx_windows::{
    run_windows, LtxWindow, LtxWindowBackend, LtxWindowDecoded, LtxWindowLatents, LtxWindowPlan,
    LtxWindowScene, LtxWindowStep,
};
use sha2::{Digest, Sha256};

const CHECKPOINT: [u8; 32] = [42; 32];

const GUIDE_FRAME_BYTES: usize = 512 * 512 * 3;
struct GuideAllocationCounter;

thread_local! {
    static LARGE_ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

unsafe impl GlobalAlloc for GuideAllocationCounter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= GUIDE_FRAME_BYTES {
            let _ = LARGE_ALLOCATIONS.try_with(|count| {
                if let Some(n) = count.get() {
                    count.set(Some(n + 1));
                }
            });
        }
        // SAFETY: this forwards the caller's allocation layout unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: `pointer` and `layout` came from the system allocator above.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: GuideAllocationCounter = GuideAllocationCounter;

fn count_large_allocations<T>(run: impl FnOnce() -> T) -> (T, usize) {
    LARGE_ALLOCATIONS.with(|count| {
        assert!(count.replace(Some(0)).is_none());
        let output = run();
        (output, count.replace(None).unwrap())
    })
}

fn request() -> GenerationRequest {
    GenerationRequest {
        prompt: "Continue moving.".into(),
        width: 64,
        height: 64,
        fps: Some(24),
        ..Default::default()
    }
}

fn job(path: &Path) -> VideoWindowRequest {
    VideoWindowRequest {
        total_frames: 31,
        window_frames: 17,
        overlap_frames: 9,
        handoff_step: 2,
        blend: VideoWindowBlend::Cosine,
        blend_strength: 1.0,
        seed: 7537,
        windows: vec![VideoWindowOverride {
            window: 1,
            prompt: Some("Turn toward the light.".into()),
            seed: Some(71),
        }],
        workspace: path.to_owned(),
        checkpoint_byte_limit: None,
        pause_after_window: None,
        pause_after_blend_step: None,
        require_resume_after_blend_step: None,
        preview_on_pause: false,
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct ActiveWork {
    model_values: usize,
    context_values: usize,
    scene_values: usize,
    upscale_values: usize,
    decode_values: usize,
    decoded_frames: usize,
    decoded_pcm_values: usize,
}

#[derive(Default)]
struct Markers {
    peak: ActiveWork,
    decode_calls: usize,
    calls: usize,
    scene: bool,
    motion: (usize, usize),
    forbid_calls: bool,
    forbid_source_access: bool,
    workspace_bytes: u64,
    indexed_pcm: bool,
}

impl LtxWindowBackend for Markers {
    fn begin(&mut self, _workspace: &Path) -> Result<()> {
        assert!(
            !self.forbid_source_access,
            "admission opened provider staging"
        );
        Ok(())
    }

    fn extra_workspace_bytes(&self) -> Result<u64> {
        Ok(self.workspace_bytes)
    }

    fn verify_unchanged(&self) -> Result<()> {
        assert!(
            !self.forbid_source_access,
            "admission reached source verification"
        );
        Ok(())
    }

    fn predict(
        &mut self,
        window: &LtxWindow,
        step: &LtxWindowStep,
        latents: &LtxWindowLatents,
        motion: Option<&LtxWindowLatents>,
        scene: Option<&LtxWindowScene>,
    ) -> Result<LtxWindowLatents> {
        assert!(!self.forbid_calls, "verified resume reached the backend");
        self.calls += 1;
        self.peak.model_values = self
            .peak
            .model_values
            .max(latents.video.len() + latents.audio.len());
        if let Some(motion) = motion {
            self.peak.context_values = self
                .peak
                .context_values
                .max(motion.video.len() + motion.audio.len());
        }
        if let Some(scene) = scene {
            self.peak.scene_values = self.peak.scene_values.max(scene.video.len());
        }
        let width = if step.stage == LtxCarryStage::Stage1 {
            128
        } else {
            512
        };
        assert_eq!(latents.video.len(), window.video_latents.len() * width);
        assert_eq!(latents.audio.len(), window.audio_latents.len() * 128);
        self.scene = scene.is_some();
        self.motion = motion.map_or((0, 0), |values| {
            (values.video.len() / width, values.audio.len() / 128)
        });
        assert_eq!(
            self.motion,
            (step.held_video_latents, step.held_audio_latents)
        );
        let marker = window.index as f32 * 0.05
            + step.sigma * 0.01
            + if window.prompt.contains("Replacement") {
                0.4
            } else {
                0.0
            };
        let mut result = latents.clone();
        for value in result.video.iter_mut().chain(&mut result.audio) {
            *value = *value * 0.25 + marker;
        }
        if let Some(scene) = scene {
            assert_eq!(scene.video.len(), width);
            assert!(scene.target_row >= step.held_video_latents);
            assert_eq!(scene.strength, 0.25);
            let row = scene.target_row * width;
            for (sample, &scene_value) in
                result.video[row..row + width].iter_mut().zip(&scene.video)
            {
                *sample = *sample * (1.0 - scene.strength) + scene_value * scene.strength;
            }
        }
        Ok(result)
    }

    fn upscale_video(&mut self, window: &LtxWindow, clean_video: &[f32]) -> Result<Vec<f32>> {
        assert!(
            !self.forbid_calls,
            "verified resume replayed spatial upsampling"
        );
        assert_eq!(clean_video.len(), window.video_latents.len() * 128);
        self.peak.upscale_values = self.peak.upscale_values.max(clean_video.len());
        Ok(clean_video.iter().flat_map(|&marker| [marker; 4]).collect())
    }

    fn decode(
        &mut self,
        window: &LtxWindow,
        latents: &LtxWindowLatents,
    ) -> Result<LtxWindowDecoded> {
        assert!(!self.forbid_calls, "paused attempt decoded committed media");
        self.decode_calls += 1;
        self.peak.decode_values = self
            .peak
            .decode_values
            .max(latents.video.len() + latents.audio.len());
        self.peak.decoded_frames = self.peak.decoded_frames.max(window.frames);
        assert_eq!(latents.video.len(), window.video_latents.len() * 512);
        let frames = (0..window.frames)
            .map(|frame| {
                let index = frame.div_ceil(8).min(window.video_latents.len() - 1);
                let marker = (latents.video[index * 512] * 32.0 + 128.0) as u8;
                Image {
                    width: 64,
                    height: 64,
                    pixels: vec![marker; 64 * 64 * 3],
                }
            })
            .collect();
        let raw_samples = window.audio_latents.len() * 1920 - 1440;
        self.peak.decoded_pcm_values = self.peak.decoded_pcm_values.max(raw_samples * 2);
        let audio_samples = (0..raw_samples)
            .flat_map(|sample| {
                if self.indexed_pcm {
                    let marker = (window.audio_latents.start * 1920 + sample + 1) as f32;
                    [marker, -marker]
                } else {
                    let row = (sample / 1920).min(window.audio_latents.len() - 1) * 128;
                    [latents.audio[row], latents.audio[row + 1]]
                }
            })
            .collect();
        Ok(LtxWindowDecoded {
            frames,
            audio: Some(AudioTrack {
                samples: audio_samples,
                sample_rate: 48_000,
                channels: 2,
                ..Default::default()
            }),
        })
    }

    fn applied_clean_motion(&self) -> (usize, usize) {
        self.motion
    }

    fn applied_scene_front(&self, _step: &LtxWindowStep) -> bool {
        self.scene
    }
}

#[derive(Default)]
struct Capture {
    peak_chunk_frames: usize,
    peak_chunk_pcm_values: usize,
    frames: usize,
    samples: usize,
    video: Sha256,
    audio: Sha256,
    evaluations: Vec<VideoWindowEvaluation>,
    fusion: Vec<VideoWindowFusion>,
    origin: Option<VideoWindowCleanOrigin>,
    complete: bool,
    previews: usize,
    captured_pcm: Option<Vec<f32>>,
}

impl Capture {
    fn digest(self) -> ([u8; 32], [u8; 32]) {
        (self.video.finalize().into(), self.audio.finalize().into())
    }
}

impl VideoWindowSink for Capture {
    fn push(&mut self, chunk: VideoWindowChunk<'_>) -> Result<()> {
        assert!(!self.complete);
        assert_eq!(chunk.frame_start, self.frames as u64);
        assert_eq!(chunk.sample_start, self.samples as u64);
        assert_eq!((chunk.sample_rate, chunk.channels), (48_000, 2));
        self.peak_chunk_frames = self.peak_chunk_frames.max(chunk.frames.len());
        self.peak_chunk_pcm_values = self.peak_chunk_pcm_values.max(chunk.audio.len());
        self.frames += chunk.frames.len();
        self.samples += chunk.audio.len() / 2;
        if let Some(pcm) = self.captured_pcm.as_mut() {
            pcm.extend_from_slice(chunk.audio);
        }
        for frame in chunk.frames {
            self.video.update(&frame.pixels);
        }
        for value in chunk.audio {
            self.audio.update(value.to_bits().to_le_bytes());
        }
        Ok(())
    }

    fn preview(&mut self, chunk: VideoWindowChunk<'_>) -> Result<()> {
        assert_eq!(chunk.frames.len(), 17);
        self.previews += 1;
        Ok(())
    }

    fn evaluation(&mut self, event: VideoWindowEvaluation) -> Result<()> {
        self.evaluations.push(event);
        Ok(())
    }

    fn fusion(&mut self, event: VideoWindowFusion) -> Result<()> {
        assert!(event.video_overlap_rows > 0 && event.audio_overlap_rows > 0);
        assert!(event.max_weight_sum_error < 1e-12);
        self.fusion.push(event);
        Ok(())
    }

    fn clean_origin(&mut self, origin: VideoWindowCleanOrigin) -> Result<()> {
        assert_eq!(origin.bootstrap_sha256, origin.decode_input_sha256);
        assert!(self.origin.replace(origin).is_none());
        Ok(())
    }

    fn complete(&mut self, report: &VideoWindowRun) -> Result<()> {
        assert_eq!(report.frames, self.frames as u64);
        assert_eq!(report.sample_frames, self.samples as u64);
        assert_eq!(report.status, VideoWindowStatus::Complete);
        self.complete = true;
        Ok(())
    }
}

fn run(
    request: &GenerationRequest,
    job: &VideoWindowRequest,
    backend: &mut Markers,
    sink: &mut Capture,
) -> Result<VideoWindowRun> {
    let mut plan = LtxWindowPlan::new(request, job)?;
    plan.check_workspace(job, backend.extra_workspace_bytes()?)?;
    plan.bind_conditioning(request)?;
    run_windows(
        &plan,
        job,
        CHECKPOINT,
        backend,
        sink,
        &CancelFlag::default(),
    )
}

#[test]
fn continuous_windows_refuse_active_nag_and_accept_neutral_nag() {
    let workspace = tempfile::tempdir().unwrap();
    let job = job(workspace.path());
    let mut req = request();
    req.features.nag = Some(gen_core::NagConfig {
        negative_prompt: "blurry".into(),
        ..Default::default()
    });
    let error = LtxWindowPlan::new(&req, &job).unwrap_err();
    assert!(
        matches!(error, gen_core::Error::Unsupported(message) if message.contains("disable NAG"))
    );
    req.features.nag.as_mut().unwrap().phi = 0.0;
    assert!(LtxWindowPlan::new(&req, &job).is_ok());
}

#[test]
fn absolute_geometry_resolves_partial_final_and_authored_frame() {
    let folder = tempfile::tempdir().unwrap();
    let mut request = request();
    request.conditioning.push(Conditioning::Keyframe {
        image: Image::default(),
        frame_idx: -1,
        strength: 0.3,
    });
    let plan = LtxWindowPlan::new(&request, &job(folder.path())).unwrap();
    let windows = plan.windows();
    assert_eq!(
        windows
            .iter()
            .map(|w| w.output_frames.clone())
            .collect::<Vec<_>>(),
        [0..12, 12..20, 20..31]
    );
    assert_eq!(
        windows
            .iter()
            .map(|w| w.video_latents.clone())
            .collect::<Vec<_>>(),
        [0..3, 1..4, 2..5]
    );
    assert_eq!(
        windows
            .iter()
            .map(|w| w.audio_latents.clone())
            .collect::<Vec<_>>(),
        [0..18, 8..26, 17..34]
    );
    assert_eq!(windows[2].output_audio_samples().unwrap(), 40_000..62_000);
    assert_eq!(windows[1].prompt.as_ref(), "Turn toward the light.");
    assert_eq!(windows[1].seed, 71);
    let middle = plan.conditioning_for(&request, &windows[1]).unwrap();
    assert!(matches!(
        &middle.conditioning[..],
        [Conditioning::Keyframe { frame_idx: 2, .. }]
    ));
    let final_window = plan.conditioning_for(&request, &windows[2]).unwrap();
    assert!(final_window.conditioning.is_empty());
    assert_eq!(plan.scene_anchor_row(&windows[1]), None);
    assert_eq!(plan.scene_anchor_row(&windows[2]), Some(2));
    assert!(plan.memory_allowance().unwrap().checkpoint_bytes > 0);
}

#[test]
fn fixed_physical_window_keeps_scheduler_work_bounded_as_ltx_duration_grows() {
    let render = |count: usize| {
        let directory = tempfile::tempdir().unwrap();
        let mut job = job(directory.path());
        job.window_frames = 129;
        job.overlap_frames = 33;
        job.total_frames =
            job.window_frames + (count - 1) * (job.window_frames - job.overlap_frames);
        let req = guide_request();
        let mut plan = LtxWindowPlan::new(&req, &job).unwrap();
        assert_eq!(plan.windows().len(), count);
        assert!(plan
            .windows()
            .iter()
            .all(|window| window.frames == job.window_frames));
        assert_eq!(
            plan.conditioning_for(&req, &plan.windows()[0])
                .unwrap()
                .conditioning
                .len(),
            1
        );
        let allowance = plan.memory_allowance().unwrap();
        job.checkpoint_byte_limit = Some(allowance.checkpoint_bytes);
        plan.check_workspace(&job, 0).unwrap();
        plan.bind_conditioning(&req).unwrap();
        let mut backend = Markers::default();
        let mut evidence = Capture::default();
        let report = run_windows(
            &plan,
            &job,
            CHECKPOINT,
            &mut backend,
            &mut evidence,
            &CancelFlag::default(),
        )
        .unwrap();
        assert_eq!(report.status, VideoWindowStatus::Complete);
        assert!(evidence.complete);
        assert_eq!(backend.decode_calls, count);
        assert_eq!(report.frames, job.total_frames as u64);
        assert_eq!(report.sample_frames, report.frames * 2_000);
        assert_eq!(backend.peak.decoded_frames, job.window_frames);
        assert_eq!(
            allowance.output_bytes,
            report.frames * 64 * 64 * 3 + report.sample_frames * 2 * 4
        );
        let checkpoint_bytes = std::fs::read_dir(directory.path().join("ltx-checkpoints-v1"))
            .unwrap()
            .map(|entry| entry.unwrap().metadata().unwrap().len())
            .sum::<u64>();
        assert!(checkpoint_bytes <= allowance.checkpoint_bytes);
        (
            allowance,
            backend.peak,
            (evidence.peak_chunk_frames, evidence.peak_chunk_pcm_values),
            checkpoint_bytes,
            report.written_checkpoints,
        )
    };
    // Both cases have whole 129-frame windows at a 96-frame stride, keeping the native audio
    // clock phase and the spatial upsampler's input shape fixed. 1089 frames exceed the clip cap.
    let (short, short_peak, short_chunk, short_disk, short_slots) = render(2);
    let (long, long_peak, long_chunk, long_disk, long_slots) = render(11);
    assert!(
        short_peak.context_values > 0
            && short_peak.scene_values > 0
            && short_peak.upscale_values > 0
    );
    assert_eq!(long_peak, short_peak);
    assert_eq!(long_chunk, short_chunk);
    assert_eq!(long.device_bytes, short.device_bytes);
    // Four checkpoint indices coexist during Stage2 fusion, in addition to the immutable plan.
    // Their per-window metadata must be reserved explicitly even though the active tensors agree.
    let minimum_metadata = std::mem::size_of::<LtxWindow>()
        + 4 * std::mem::size_of::<gen_core::window_checkpoint::WindowCheckpoint>();
    let host_growth = long.host_bytes - short.host_bytes;
    assert!(host_growth >= (9 * minimum_metadata) as u64);
    assert!(
        host_growth < short.device_bytes,
        "host growth should be small plan metadata, not more windows of active tensors"
    );
    assert!(
        long.checkpoint_bytes > short.checkpoint_bytes
            && long_disk > short_disk
            && long_slots > short_slots
    );
    assert!(long.output_bytes > short.output_bytes);
}

#[test]
fn continuous_pcm_keeps_absolute_sample_indices_across_owned_window_cuts() {
    let workspace = tempfile::tempdir().unwrap();
    let mut job = job(workspace.path());
    job.total_frames = 145;
    job.window_frames = 65;
    job.overlap_frames = 25;
    let mut backend = Markers {
        indexed_pcm: true,
        ..Default::default()
    };
    let mut capture = Capture {
        captured_pcm: Some(Vec::new()),
        ..Default::default()
    };
    let request = request();
    let plan = LtxWindowPlan::new(&request, &job).unwrap();
    assert_eq!(
        plan.windows()
            .iter()
            .map(|window| window.audio_latents.start)
            .collect::<Vec<_>>(),
        [0, 42, 83]
    );
    assert_eq!(
        plan.windows()
            .iter()
            .map(|window| window.output_frames.start)
            .collect::<Vec<_>>(),
        [0, 52, 92]
    );
    let report = run(&request, &job, &mut backend, &mut capture).unwrap();
    assert_eq!(report.sample_frames, 290_000);
    let pcm = capture.captured_pcm.unwrap();
    assert_eq!(pcm.len(), 290_000 * 2);
    // Check every sample through both cuts (104000 and 184000), up to the
    // final window's causal endpoint fade of 48 samples. The final decoded
    // clip starts at 159360 and contains 129120 samples/channel.
    for (index, channels) in pcm.chunks_exact(2).take(288_432).enumerate() {
        let marker = (index + 1) as f32;
        assert_eq!(channels, [marker, -marker]);
    }
    assert_eq!(pcm[288_432 * 2], 288_433.0);
    assert!(pcm[(288_480 - 1) * 2..].iter().all(|&value| value == 0.0));
}

#[test]
fn checkpoint_resume_matches_three_window_uninterrupted_output() {
    let first = tempfile::tempdir().unwrap();
    let resumed = tempfile::tempdir().unwrap();
    let request = request();
    let mut uninterrupted = Capture::default();
    let mut native = Markers::default();
    let report = run(
        &request,
        &job(first.path()),
        &mut native,
        &mut uninterrupted,
    )
    .unwrap();
    assert_eq!((report.early_windows, report.blend_steps), (3, 7));
    assert_eq!((report.frames, report.sample_frames), (31, 62_000));
    assert_eq!((report.auxiliary_evaluations, native.calls), (14, 47));
    assert_eq!(uninterrupted.evaluations.len(), 47);
    assert_eq!(uninterrupted.fusion.len(), 21);
    assert!(uninterrupted.origin.is_some());
    assert_eq!(
        uninterrupted
            .evaluations
            .iter()
            .filter(|event| event.phase == VideoWindowEvaluationPhase::Scene)
            .count(),
        7
    );
    assert!(uninterrupted.complete);

    let mut job = job(resumed.path());
    job.pause_after_blend_step = Some(5);
    let mut paused = Capture::default();
    let result = run(&request, &job, &mut Markers::default(), &mut paused).unwrap();
    assert_eq!(
        (result.status, result.blend_steps),
        (VideoWindowStatus::Paused, 5)
    );
    assert_eq!(paused.frames, 0);

    job.require_resume_after_blend_step = Some(5);
    let mut verifying = Markers {
        forbid_calls: true,
        ..Default::default()
    };
    let verified = run(&request, &job, &mut verifying, &mut Capture::default()).unwrap();
    assert_eq!(verified.written_checkpoints, 0);
    assert!(verified.reused_checkpoints > 0);
    assert_eq!(verifying.calls, 0);

    job.pause_after_blend_step = None;
    let mut continuation = Capture::default();
    let resumed_report = run(&request, &job, &mut Markers::default(), &mut continuation).unwrap();
    assert_eq!(resumed_report.status, VideoWindowStatus::Complete);
    assert_eq!(continuation.evaluations.len(), 14);
    assert_eq!(continuation.fusion.len(), 6);
    assert_eq!(uninterrupted.digest(), continuation.digest());

    let latest = resumed.path().join("ltx-checkpoints-v1/1-blended-0-7.bin");
    let mut contents = std::fs::read(&latest).unwrap();
    *contents.last_mut().unwrap() ^= 1;
    std::fs::write(latest, contents).unwrap();
    job.pause_after_blend_step = Some(5);
    let rejected = run(&request, &job, &mut verifying, &mut Capture::default()).unwrap_err();
    assert!(rejected
        .to_string()
        .contains("verified resume requires compatible checkpoint"));
}

#[test]
fn early_preview_publishes_only_preview_and_cancel_prevents_any_work() {
    let folder = tempfile::tempdir().unwrap();
    let request = request();
    let mut job = job(folder.path());
    job.pause_after_window = Some(0);
    job.preview_on_pause = true;
    let mut preview = Capture::default();
    let report = run(&request, &job, &mut Markers::default(), &mut preview).unwrap();
    assert_eq!(report.status, VideoWindowStatus::Paused);
    assert_eq!((preview.previews, preview.frames), (1, 0));
    assert!(!preview.complete);

    let plan = LtxWindowPlan::new(&request, &job).unwrap();
    let cancel = CancelFlag::default();
    cancel.cancel();
    let result = run_windows(
        &plan,
        &job,
        CHECKPOINT,
        &mut Markers {
            forbid_calls: true,
            ..Default::default()
        },
        &mut Capture::default(),
        &cancel,
    );
    assert!(matches!(result, Err(gen_core::Error::Canceled)));
}

#[test]
fn edit_after_pause_reuses_unaffected_early_dependencies_and_rejects_strict_replay() {
    let folder = tempfile::tempdir().unwrap();
    let request = request();
    let mut job = job(folder.path());
    job.pause_after_blend_step = Some(5);
    run(
        &request,
        &job,
        &mut Markers::default(),
        &mut Capture::default(),
    )
    .unwrap();
    job.windows[0].prompt = Some("Replacement action for the middle window.".into());
    job.require_resume_after_blend_step = Some(5);
    let mut forbidden = Markers {
        forbid_calls: true,
        ..Default::default()
    };
    let mismatch = run(&request, &job, &mut forbidden, &mut Capture::default()).unwrap_err();
    assert!(mismatch.to_string().contains("checkpoint 1-early-1-0.bin"));
    assert_eq!(forbidden.calls, 0);

    job.require_resume_after_blend_step = None;
    job.pause_after_blend_step = None;
    let mut capture = Capture::default();
    let report = run(&request, &job, &mut Markers::default(), &mut capture).unwrap();
    assert_eq!(report.status, VideoWindowStatus::Complete);
    assert!(report.reused_checkpoints > 0);
    assert!(!capture.evaluations.iter().any(|event| event.window == 0
        && event.step < 8
        && event.phase == VideoWindowEvaluationPhase::Early));
    assert!(capture.evaluations.iter().any(|event| event.window == 1
        && event.step < 8
        && event.phase == VideoWindowEvaluationPhase::Early));

    let fresh = tempfile::tempdir().unwrap();
    job.workspace = fresh.path().to_owned();
    let mut fresh_capture = Capture::default();
    run(&request, &job, &mut Markers::default(), &mut fresh_capture).unwrap();
    assert_eq!(capture.digest(), fresh_capture.digest());
}

#[test]
fn admission_refuses_insufficient_storage_and_invalid_window_configuration() {
    let folder = tempfile::tempdir().unwrap();
    let mut request = request();
    let mut job = job(folder.path());
    request.extensions.ltx_mut().temporal_upsample_rounds = Some(0);
    request.sampler = Some(gen_core::SolverId::from_name("rectified-flow"));
    let plan = LtxWindowPlan::new(&request, &job).unwrap();
    assert_eq!(
        plan.conditioning_for(&request, &plan.windows()[0])
            .unwrap()
            .sampler,
        Some(gen_core::SolverId::Euler)
    );
    job.checkpoint_byte_limit = Some(plan.memory_allowance().unwrap().checkpoint_bytes - 1);
    let mut forbidden = Markers {
        forbid_calls: true,
        ..Default::default()
    };
    let refused = run_windows(
        &plan,
        &job,
        CHECKPOINT,
        &mut forbidden,
        &mut Capture::default(),
        &CancelFlag::default(),
    )
    .unwrap_err();
    assert!(refused.to_string().contains("exceed the storage reserve"));
    assert_eq!(forbidden.calls, 0);

    job.overlap_frames = 8;
    assert!(LtxWindowPlan::new(&request, &job).is_err());
}

fn guide_request() -> GenerationRequest {
    let mut req = request();
    req.conditioning.push(Conditioning::VideoClip {
        frames: vec![
            Image {
                width: 64,
                height: 64,
                pixels: vec![9; 64 * 64 * 3]
            };
            9
        ],
        frame_idx: 0,
        strength: 0.75,
    });
    req
}

#[test]
fn physical_requests_only_allocate_for_their_attached_large_guide() {
    let directory = tempfile::tempdir().unwrap();
    let job = job(directory.path());
    let mut req = guide_request();
    req.steps = Some(8);
    req.strength = Some(0.8);
    req.video_mode = Some(gen_core::VideoMode::NoAudio);
    req.sampler = Some("rectified-flow".into());
    req.memory = Some(gen_core::GenerationMemory {
        stage_residency: true,
        ..Default::default()
    });
    let Conditioning::VideoClip { frames, .. } = &mut req.conditioning[0] else {
        unreachable!("fixture uses a guide clip");
    };
    for frame in frames.iter_mut() {
        *frame = Image {
            width: 512,
            height: 512,
            pixels: vec![9; GUIDE_FRAME_BYTES],
        };
    }
    let guide_frames = frames.len();
    let plan = LtxWindowPlan::new(&req, &job).unwrap();
    let (attached, allocated) =
        count_large_allocations(|| plan.conditioning_for(&req, &plan.windows()[0]));
    // Exactly one copy of each frame in the matched guide. This also verifies the counter sees
    // native Vec allocations of the decoded payload size.
    assert_eq!(allocated, guide_frames);
    let attached = attached.unwrap();
    assert!(
        matches!(&attached.conditioning[..], [Conditioning::VideoClip { frames, frame_idx: 0, .. }]
        if frames.len() == guide_frames && frames[0].pixels.len() == GUIDE_FRAME_BYTES)
    );

    for window in &plan.windows()[1..] {
        let (local, allocated) = count_large_allocations(|| plan.conditioning_for(&req, window));
        assert_eq!(allocated, 0);
        let local = local.unwrap();
        assert!(local.conditioning.is_empty());
        assert_eq!(local.steps, req.steps);
        assert_eq!(local.strength, req.strength);
        assert_eq!(local.video_mode, req.video_mode);
        assert_eq!(local.memory, req.memory);
        assert_eq!(local.prompt, window.prompt.as_ref());
        assert_eq!(local.frames, Some(window.frames as u32));
        assert_eq!(local.seed, Some(window.seed));
        assert_eq!(local.fps, Some(24));
        assert_eq!(local.sampler, Some(gen_core::SolverId::Euler));
    }
    req.cancel.cancel();
    assert!(attached.cancel.is_cancelled());
}

#[test]
fn cheap_workspace_denial_precedes_source_verification_and_conditioning_binding() {
    let folder = tempfile::tempdir().unwrap();
    let req = guide_request();
    let mut job = job(folder.path());
    let plan = LtxWindowPlan::new(&req, &job).unwrap();
    let shared_bytes = plan.memory_allowance().unwrap().checkpoint_bytes;
    let extra = 4096;
    job.checkpoint_byte_limit = Some(shared_bytes + extra - 1);
    assert!(plan.check_workspace(&job, 0).is_ok());
    assert!(plan
        .check_workspace(&job, extra)
        .unwrap_err()
        .to_string()
        .contains("storage reserve"));

    let mut backend = Markers {
        forbid_calls: true,
        forbid_source_access: true,
        workspace_bytes: extra,
        ..Default::default()
    };
    let cancel = CancelFlag::default();
    let mut sink = Capture::default();
    let denied =
        run_windows(&plan, &job, CHECKPOINT, &mut backend, &mut sink, &cancel).unwrap_err();
    assert!(denied.to_string().contains("storage reserve"));
    assert!(std::fs::read_dir(folder.path()).unwrap().next().is_none());

    job.checkpoint_byte_limit = Some(shared_bytes + extra);
    plan.check_workspace(&job, extra).unwrap();
    let unbound =
        run_windows(&plan, &job, CHECKPOINT, &mut backend, &mut sink, &cancel).unwrap_err();
    assert!(unbound
        .to_string()
        .contains("bind conditioning after workspace admission"));
    assert!(std::fs::read_dir(folder.path()).unwrap().next().is_none());
}

#[test]
fn strict_checkpoint_rejects_changed_device_binding_or_guide_bytes() {
    let folder = tempfile::tempdir().unwrap();
    let mut req = guide_request();
    let mut job = job(folder.path());
    job.pause_after_blend_step = Some(1);
    let mut plan = LtxWindowPlan::new(&req, &job).unwrap();
    plan.check_workspace(&job, 0).unwrap();
    plan.bind_conditioning(&req).unwrap();
    let token = CancelFlag::default();
    let baseline = run_windows(
        &plan,
        &job,
        CHECKPOINT,
        &mut Markers::default(),
        &mut Capture::default(),
        &token,
    )
    .unwrap();
    assert_eq!(baseline.blend_steps, 1);
    job.require_resume_after_blend_step = Some(1);
    let mut cached = Markers {
        forbid_calls: true,
        ..Default::default()
    };
    let same_device = run_windows(
        &plan,
        &job,
        CHECKPOINT,
        &mut cached,
        &mut Capture::default(),
        &token,
    )
    .unwrap();
    assert!(same_device.reused_checkpoints > 0);
    assert_eq!(same_device.written_checkpoints, 0);

    let other_device_binding = [43; 32];
    let wrong_device = run_windows(
        &plan,
        &job,
        other_device_binding,
        &mut cached,
        &mut Capture::default(),
        &token,
    )
    .unwrap_err();
    assert!(wrong_device
        .to_string()
        .contains("checkpoint 1-early-0-0.bin"));
    if let Conditioning::VideoClip { frames, .. } = &mut req.conditioning[0] {
        frames[0].pixels[0] ^= 1;
    } else {
        unreachable!("guide fixture uses a video clip");
    }
    let mut changed = LtxWindowPlan::new(&req, &job).unwrap();
    changed.check_workspace(&job, 0).unwrap();
    changed.bind_conditioning(&req).unwrap();
    let wrong_guide = run_windows(
        &changed,
        &job,
        CHECKPOINT,
        &mut cached,
        &mut Capture::default(),
        &token,
    )
    .unwrap_err();
    assert!(wrong_guide
        .to_string()
        .contains("checkpoint 1-early-0-0.bin"));
    assert_eq!(cached.calls, 0);
}
