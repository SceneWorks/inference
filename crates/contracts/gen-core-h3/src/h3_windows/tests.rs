use std::path::Path;

use gen_core::video_windows::{
    VideoWindowChunk, VideoWindowCleanOrigin, VideoWindowEvaluation, VideoWindowFusion,
    VideoWindowOverride, VideoWindowRun, VideoWindowSink, VideoWindowStatus,
};
use gen_core::CancelFlag;

use super::*;

fn job(workspace: &Path) -> VideoWindowRequest {
    VideoWindowRequest {
        total_frames: 482,
        window_frames: 192,
        overlap_frames: 39,
        handoff_step: 2,
        blend: VideoWindowBlend::Cosine,
        blend_strength: 1.0,
        seed: 7534,
        windows: Vec::new(),
        workspace: workspace.to_owned(),
        checkpoint_byte_limit: None,
        pause_after_window: None,
        pause_after_blend_step: None,
        require_resume_after_blend_step: None,
        preview_on_pause: false,
    }
}

fn request() -> GenerationRequest {
    GenerationRequest {
        width: 32,
        height: 32,
        prompt: "Walk towards the bridge".into(),
        steps: Some(4),
        ..Default::default()
    }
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
    let error = H3WindowPlan::new(&req, &job).unwrap_err();
    assert!(
        matches!(error, gen_core::Error::Unsupported(message) if message.contains("disable NAG"))
    );
    req.features.nag.as_mut().unwrap().phi = 0.0;
    assert!(H3WindowPlan::new(&req, &job).is_ok());
}

#[test]
fn native_window_rows_cover_482_frames_and_exact_pcm() {
    let path = tempfile::tempdir().unwrap();
    let job = job(path.path());
    let plan = H3WindowPlan::new(&request(), &job).unwrap();
    let windows = plan.windows();
    assert_eq!(windows.len(), 3);
    assert_eq!(
        windows
            .iter()
            .map(|w| (w.start_frame, w.frames, w.output_frames.clone()))
            .collect::<Vec<_>>(),
        [(0, 192, 0..172), (153, 192, 172..325), (306, 192, 325..482)]
    );
    assert_eq!(windows[1].video_latents, 45..102);
    assert_eq!(windows[1].audio_latents, 255..575);
    assert_eq!(plan.incoming_overlap(&windows[1]), (12, 65));
    assert_eq!(sample_span(0, plan.total_frames(), 32000).unwrap(), 642667);
    assert_eq!(
        (
            windows[1].video_time_offset(),
            windows[1].audio_time_offset()
        ),
        (255., 255.)
    );
    let allowance = plan.memory_allowance(Mock.shape(&windows[0])).unwrap();
    assert!(allowance.checkpoint_bytes > 50_000);
    assert_eq!(allowance.output_bytes, 482 * 32 * 32 * 3 + 642_667 * 2 * 4);
}

#[test]
fn all_overlapping_owners_have_normalized_weights_and_noise() {
    let path = tempfile::tempdir().unwrap();
    let mut job = job(path.path());
    job.total_frames = 199;
    job.window_frames = 124;
    job.overlap_frames = 107; // 17-frame stride, a variable phase on the 40 Hz clock.
    let plan = H3WindowPlan::new(&request(), &job).unwrap();
    let windows = plan.windows();
    let next = &windows[1];
    assert_eq!(next.audio_latents, 28..235);
    assert_eq!(next.video_latents, 5..42);
    assert_eq!(next.native_audio_samples(32000).unwrap(), 165333);
    assert_eq!(windows[2].native_audio_samples(32000).unwrap(), 165334);
    assert!(plan.owners(16..17, false).len() > 2);
    for row in 0..7 {
        assert_eq!(
            next.video_latent_time(row).unwrap(),
            windows[0].video_latent_time(5 + row).unwrap()
        );
        assert_eq!(
            next.audio_latent_time(row).unwrap(),
            windows[0].audio_latent_time(28 + row).unwrap()
        );
    }
    assert_eq!(next.video_latent_time(0).unwrap(), 85.0 / 3.0);
    assert_eq!(next.video_latent_time(1).unwrap(), 30.0);
    let noise = |w: &H3Window| plan.initial_latents(w, Mock.shape(w)).unwrap();
    let first = noise(&windows[0]);
    let other = noise(next);
    assert_eq!(first.video[5..37], other.video[..32]);
    assert_eq!(first.audio[28..207], other.audio[..179]);

    let wide = H3CarryGeometry {
        video_features: 8,
        ..Mock.shape(&windows[0])
    };
    let draws = plan.initial_latents(&windows[0], wide).unwrap().video;
    let cell = |row: usize, feature: usize| draws[row * 8 + feature];
    assert_ne!(cell(2, 5), cell(5, 2));
    assert_ne!(cell(1, 1), cell(2, 2));
    let shared = plan
        .initial_latents(
            next,
            H3CarryGeometry {
                frames: next.frames,
                ..wide
            },
        )
        .unwrap();
    assert_eq!(draws[5 * 8..37 * 8], shared.video[..32 * 8]);

    let target = &windows[1];
    let row = target.video_latents.start;
    let owners = plan.owners(row..row + 1, false);
    assert_eq!(owners.len(), 2);
    let total = owners
        .clone()
        .map(|i| plan.weight(i, row, false))
        .sum::<f64>();
    let mut uniform = job.clone();
    uniform.blend_strength = 0.0;
    let neutral = H3WindowPlan::new(&request(), &uniform).unwrap();
    assert_ne!(
        plan.weight(1, row, false) / total,
        neutral.weight(1, row, false) / 2.0
    );
}

#[test]
fn fractional_window_pcm_uses_absolute_latent_origins() {
    let path = tempfile::tempdir().unwrap();
    let mut job = job(path.path());
    job.total_frames = 199;
    job.window_frames = 124;
    job.overlap_frames = 107;
    let plan = H3WindowPlan::new(&request(), &job).unwrap();
    for (window, nominal, origin) in [
        (&plan.windows()[0], 0, 0),
        (&plan.windows()[1], 22_667, 22_400),
        (&plan.windows()[2], 45_333, 45_600),
    ] {
        assert_eq!(
            sample_span(0, window.start_frame, AUDIO_RATE).unwrap(),
            nominal
        );
        assert_eq!(window.decoder_audio_origin(AUDIO_RATE).unwrap(), origin);
        // Model decoders emit the local row count, independent of the window's phase. Fit
        // through the absolute endpoint (which can require more than half a latent tick).
        let native_samples = window.audio_latents.len() * 800;
        let pcm = AudioTrack {
            samples: (origin..origin + native_samples as u64)
                .map(|sample| sample as f32)
                .collect(),
            channels: 1,
            sample_rate: AUDIO_RATE,
            ..Default::default()
        };
        let target = window.decoder_audio_samples(AUDIO_RATE).unwrap();
        assert!(crate::h3_audio_pcm::fit_decoder_audio_tail(
            pcm.clone(),
            window.frames,
            usize::MAX,
            0.0
        )
        .is_err());
        let pcm = crate::h3_audio_pcm::fit_decoder_audio_tail(pcm, window.frames, target, 0.0)
            .unwrap()
            .samples;
        assert_eq!(pcm.len(), target);
        if origin > nominal {
            assert_eq!(native_samples - target, 533);
        }
        let look = crate::h3_audio_pcm::aligned_pcm(&pcm, 1, origin, 60_000..60_004).unwrap();
        assert_eq!(&*look, &[60_000.0, 60_001.0, 60_002.0, 60_003.0]);
        let prefix =
            crate::h3_audio_pcm::aligned_pcm(&pcm, 1, origin, nominal..nominal + 268).unwrap();
        if origin > nominal {
            assert!(prefix[..267].iter().all(|value| *value == 0.0));
            assert_eq!(prefix[267], origin as f32);
        } else {
            assert_eq!(prefix[0], nominal as f32);
        }
    }
}

struct Mock;

impl Mock {
    fn shape(&self, window: &H3Window) -> H3CarryGeometry {
        H3CarryGeometry {
            width: 32,
            height: 32,
            frames: window.frames,
            video_rows_per_latent: 1,
            video_features: 1,
            audio_channels: 2,
            audio_features: 1,
        }
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
struct ActiveWork {
    model_values: usize,
    context_values: usize,
    scene_values: usize,
    decode_values: usize,
    decoded_frames: usize,
    decoded_pcm_values: usize,
}

#[derive(Default)]
struct Backend {
    resource_only: bool,
    peak: ActiveWork,
    decode_calls: usize,
    starts: usize,
    evaluations: Vec<(usize, usize, H3WindowPhase, H3WindowLatents)>,
    anchor_delay: Option<usize>,
    applied_front: Option<usize>,
    actual_motion: (usize, usize),
    motion: Vec<(usize, usize, H3WindowLatents)>,
    decoded: Vec<H3WindowLatents>,
    poison_front: bool,
}

impl H3WindowBackend for Backend {
    fn begin(&mut self, _workspace: &Path) -> Result<()> {
        self.starts += 1;
        Ok(())
    }

    fn geometry(&self, window: &H3Window) -> Result<H3CarryGeometry> {
        Ok(Mock.shape(window))
    }

    fn predict(
        &mut self,
        window: &H3Window,
        step: &H3WindowStep,
        latents: &H3WindowLatents,
        scene: Option<&H3WindowScene>,
        clean_motion: Option<&H3WindowLatents>,
    ) -> Result<H3WindowLatents> {
        let applied = step.phase != H3WindowPhase::FrontTarget
            && scene.is_some()
            && self.anchor_delay.is_some_and(|delay| step.index >= delay);
        self.applied_front = applied.then_some(step.index);
        self.actual_motion = (0, 0);
        self.peak.model_values = self
            .peak
            .model_values
            .max(latents.video.len() + latents.audio.len());
        if let Some(scene) = scene {
            self.peak.scene_values = self
                .peak
                .scene_values
                .max(scene.origin.len() + scene.tail.len());
        }
        if let Some(clean_motion) = clean_motion {
            assert_eq!(step.phase, H3WindowPhase::Early);
            assert_eq!(clean_motion.video.len(), step.held_video_latents);
            assert_eq!(clean_motion.audio.len(), 2 * step.held_audio_latents);
            self.actual_motion = (step.held_video_latents, step.held_audio_latents);
            self.peak.context_values = self
                .peak
                .context_values
                .max(clean_motion.video.len() + clean_motion.audio.len());
            if !self.resource_only {
                self.motion
                    .push((window.index, step.index, clean_motion.clone()));
            }
        }
        if !self.resource_only {
            self.evaluations
                .push((window.index, step.index, step.phase, latents.clone()));
        }
        let per_prompt = if window.prompt.contains("turns") {
            0.125
        } else {
            0.0
        };
        let project = |values: &[f32], scale| {
            values
                .iter()
                .map(|v| v * scale + window.index as f32 * 0.3 + per_prompt)
                .collect()
        };
        let mut video: Vec<f32> = project(&latents.video, 0.23);
        if self.poison_front && applied {
            video[0] = f32::NAN;
        }
        Ok(H3WindowLatents {
            video,
            audio: project(&latents.audio, 0.09),
        })
    }

    fn applied_clean_motion(&self) -> (usize, usize) {
        self.actual_motion
    }

    fn applied_scene_front(&self, step: usize) -> bool {
        self.applied_front == Some(step)
    }

    fn decode(&mut self, window: &H3Window, latents: &H3WindowLatents) -> Result<H3WindowDecoded> {
        self.decode_calls += 1;
        self.peak.decode_values = self
            .peak
            .decode_values
            .max(latents.video.len() + latents.audio.len());
        self.peak.decoded_frames = self.peak.decoded_frames.max(window.frames);
        if !self.resource_only {
            self.decoded.push(latents.clone());
        }
        let color = (latents.video[0] * 24.0 + 96.0).round() as u8;
        let frames = vec![
            Image {
                width: 32,
                height: 32,
                pixels: vec![color; 32 * 32 * 3]
            };
            window.frames
        ];
        let sample_frames = window.decoder_audio_samples(32000)?;
        self.peak.decoded_pcm_values = self.peak.decoded_pcm_values.max(sample_frames * 2);
        let samples = (0..sample_frames)
            .flat_map(|i| {
                let index = i * window.audio_latents.len() / sample_frames;
                [
                    latents.audio[index],
                    latents.audio[index + window.audio_latents.len()],
                ]
            })
            .collect();
        Ok(H3WindowDecoded {
            frames,
            audio: AudioTrack {
                samples,
                sample_rate: 32000,
                channels: 2,
                stems: Vec::new(),
            },
        })
    }
}

#[derive(Default)]
struct Evidence {
    peak_chunk_frames: usize,
    peak_chunk_pcm_values: usize,
    frames: u64,
    samples: u64,
    digest: Sha256,
    complete: usize,
    previews: usize,
    fusions: Vec<VideoWindowFusion>,
    clean_origins: Vec<VideoWindowCleanOrigin>,
    events: Vec<VideoWindowEvaluation>,
    cancel: Option<CancelFlag>,
}

impl VideoWindowSink for Evidence {
    fn push(&mut self, chunk: VideoWindowChunk<'_>) -> Result<()> {
        assert_eq!(chunk.frame_start, self.frames);
        assert_eq!(chunk.sample_start, self.samples);
        self.peak_chunk_frames = self.peak_chunk_frames.max(chunk.frames.len());
        self.peak_chunk_pcm_values = self.peak_chunk_pcm_values.max(chunk.audio.len());
        self.frames += chunk.frames.len() as u64;
        self.samples += (chunk.audio.len() / usize::from(chunk.channels)) as u64;
        for image in chunk.frames {
            self.digest.update(&image.pixels);
        }
        for value in chunk.audio {
            self.digest.update(value.to_le_bytes());
        }
        Ok(())
    }

    fn preview(&mut self, chunk: VideoWindowChunk<'_>) -> Result<()> {
        assert!(!chunk.frames.is_empty() && !chunk.audio.is_empty());
        self.previews += 1;
        Ok(())
    }

    fn evaluation(&mut self, event: VideoWindowEvaluation) -> Result<()> {
        self.events.push(event);
        if let Some(cancel) = &self.cancel {
            cancel.cancel();
        }
        Ok(())
    }

    fn clean_origin(&mut self, observed: VideoWindowCleanOrigin) -> Result<()> {
        self.clean_origins.push(observed);
        Ok(())
    }

    fn fusion(&mut self, observed: VideoWindowFusion) -> Result<()> {
        self.fusions.push(observed);
        Ok(())
    }

    fn complete(&mut self, report: &VideoWindowRun) -> Result<()> {
        assert_eq!(
            (self.frames, self.samples),
            (report.frames, report.sample_frames)
        );
        self.complete += 1;
        Ok(())
    }
}

fn execute(
    req: &GenerationRequest,
    job: &VideoWindowRequest,
    backend: &mut Backend,
    evidence: &mut Evidence,
) -> Result<VideoWindowRun> {
    let plan = H3WindowPlan::new(req, job)?;
    run_windows(&plan, job, [7; 32], backend, evidence, &req.cancel)
}

#[test]
fn fixed_physical_window_keeps_scheduler_work_bounded_as_h3_duration_grows() {
    use gen_core::h3_protection::{H3SceneAnchor, H3SceneFrame};

    let render = |count: usize| {
        let directory = tempfile::tempdir().unwrap();
        let mut job = job(directory.path());
        job.total_frames =
            job.window_frames + (count - 1) * (job.window_frames - job.overlap_frames);
        let mut req = request();
        req.extensions.h3_mut().protection = Some(Box::new(H3Protection {
            front: Some(H3SceneAnchor {
                frame: H3SceneFrame::Origin,
                start_step: 2,
            }),
            ..Default::default()
        }));
        let plan = H3WindowPlan::new(&req, &job).unwrap();
        assert_eq!(plan.windows().len(), count);
        assert!(plan
            .windows()
            .iter()
            .all(|window| window.frames == job.window_frames));
        let allowance = plan
            .memory_allowance(Mock.shape(&plan.windows()[0]))
            .unwrap();
        job.checkpoint_byte_limit = Some(allowance.checkpoint_bytes);
        let mut backend = Backend {
            resource_only: true,
            anchor_delay: Some(2),
            ..Default::default()
        };
        let mut evidence = Evidence::default();
        let report = run_windows(
            &plan,
            &job,
            [7; 32],
            &mut backend,
            &mut evidence,
            &req.cancel,
        )
        .unwrap();
        assert_eq!(report.status, VideoWindowStatus::Complete);
        assert_eq!(backend.decode_calls, count);
        assert_eq!(evidence.complete, 1);
        assert_eq!(report.frames, job.total_frames as u64);
        assert_eq!(backend.peak.decoded_frames, job.window_frames);
        assert_eq!(
            report.sample_frames,
            sample_span(0, job.total_frames as u64, 32_000).unwrap()
        );
        assert_eq!(
            allowance.output_bytes,
            report.frames * 32 * 32 * 3 + report.sample_frames * 2 * 4
        );
        let checkpoint_bytes = std::fs::read_dir(directory.path().join("h3-checkpoints-v1"))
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
    // Both cases use whole 192-frame physical windows with the same 153-frame stride.
    // That stride preserves phase on the native audio clock. The latter timeline exceeds 481 frames.
    let (short, short_peak, short_chunk, short_disk, short_slots) = render(2);
    let (long, long_peak, long_chunk, long_disk, long_slots) = render(5);
    assert!(short_peak.context_values > 0 && short_peak.scene_values > 0);
    assert_eq!(long_peak, short_peak);
    assert_eq!(long_chunk, short_chunk);
    assert_eq!(long.device_bytes, short.device_bytes);
    let per_window_metadata = std::mem::size_of::<H3Window>()
        + std::mem::size_of::<H3CarryGeometry>()
        + 2 * std::mem::size_of::<[usize; 2]>()
        + std::mem::size_of::<[u8; 32]>()
        + 3 * std::mem::size_of::<store::Checkpoint>();
    assert_eq!(
        long.host_bytes - short.host_bytes,
        (3 * per_window_metadata) as u64
    );
    assert!(
        long.checkpoint_bytes > short.checkpoint_bytes
            && long_disk > short_disk
            && long_slots > short_slots
    );
    assert!(
        long.output_bytes > short.output_bytes
            && long.auxiliary_evaluations > short.auxiliary_evaluations
    );
}

#[test]
fn joined_late_sweep_shares_state_and_resumes_bitwise() {
    let baseline = tempfile::tempdir().unwrap();
    let staged = tempfile::tempdir().unwrap();
    let req = request();
    let mut backend = Backend::default();
    let mut normal = Evidence::default();
    let complete = execute(&req, &job(baseline.path()), &mut backend, &mut normal).unwrap();
    assert_eq!(complete.status, VideoWindowStatus::Complete);
    assert_eq!(
        (normal.frames, normal.samples, normal.events.len()),
        (482, 642667, 16)
    );
    assert_eq!(normal.fusions.len(), 6);
    assert!(normal
        .fusions
        .iter()
        .all(|evidence| evidence.max_weight_sum_error < 1e-12));
    let eval = |window, step| {
        &backend
            .evaluations
            .iter()
            .find(|(w, s, phase, _)| *w == window && *s == step && *phase == H3WindowPhase::Blend)
            .unwrap()
            .3
    };
    assert_eq!(eval(0, 2).video[45..57], eval(1, 2).video[..12]);
    assert_eq!(eval(0, 3).video[45..57], eval(1, 3).video[..12]);
    assert_eq!(eval(0, 3).audio[255..320], eval(1, 3).audio[..65]);

    let plan = H3WindowPlan::new(&req, &job(baseline.path())).unwrap();
    let input = eval(0, 2).video[45];
    let left = plan.weight(0, 45, false);
    let right = plan.weight(1, 45, false);
    let velocity =
        (left * f64::from(input * 0.23) + right * f64::from(input * 0.23 + 0.3)) / (left + right);
    let (sigma, ratio) = plan.schedule().video().euler_coefficients(2).unwrap();
    let expected = ratio * input + (1.0 - ratio) * (input + sigma * velocity as f32);
    assert!((eval(0, 3).video[45] - expected).abs() < 1e-6);

    let mut staged_job = job(staged.path());
    staged_job.pause_after_blend_step = Some(1);
    let mut first = Evidence::default();
    let paused = execute(&req, &staged_job, &mut Backend::default(), &mut first).unwrap();
    assert_eq!(
        (
            paused.status,
            first.events.len(),
            first.frames,
            first.complete
        ),
        (VideoWindowStatus::Paused, 13, 0, 0)
    );

    staged_job.pause_after_blend_step = None;
    staged_job.require_resume_after_blend_step = Some(1);
    let mut replay = Evidence::default();
    let resumed = execute(&req, &staged_job, &mut Backend::default(), &mut replay).unwrap();
    assert_eq!(resumed.status, VideoWindowStatus::Complete);
    assert_eq!(replay.events.len(), 3);
    assert!(replay
        .events
        .iter()
        .all(|event| event.phase == H3WindowPhase::Blend && event.step == 3));
    assert_eq!(normal.digest.finalize(), replay.digest.finalize());
}

#[test]
fn edit_and_corruption_fail_strict_recovery_then_recompute_dependencies() {
    let staged = tempfile::tempdir().unwrap();
    let req = request();
    let mut job = job(staged.path());
    job.pause_after_blend_step = Some(1);
    execute(
        &req,
        &job,
        &mut Backend::default(),
        &mut Evidence::default(),
    )
    .unwrap();

    job.require_resume_after_blend_step = Some(1);
    job.windows = vec![VideoWindowOverride {
        window: 2,
        prompt: Some("She turns".into()),
        seed: None,
    }];
    let mut refused = Evidence::default();
    let error = execute(&req, &job, &mut Backend::default(), &mut refused).unwrap_err();
    assert!(error.to_string().contains("required recovery checkpoint"));
    assert!(refused.events.is_empty());
    job.require_resume_after_blend_step = None;
    let mut repaired = Evidence::default();
    execute(&req, &job, &mut Backend::default(), &mut repaired).unwrap();
    assert_eq!(
        repaired
            .events
            .iter()
            .filter(|event| event.phase == H3WindowPhase::Early)
            .map(|event| event.window)
            .collect::<Vec<_>>(),
        [2, 2]
    );
    assert_eq!(
        repaired
            .events
            .iter()
            .filter(|event| event.phase == H3WindowPhase::Blend)
            .map(|event| event.window)
            .collect::<Vec<_>>(),
        [2]
    );

    let path = job.workspace.join("h3-checkpoints-v1/prediction-0-2.bin");
    let mut bytes = std::fs::read(&path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(path, bytes).unwrap();
    job.require_resume_after_blend_step = Some(1);
    let mut corrupted = Evidence::default();
    assert!(execute(&req, &job, &mut Backend::default(), &mut corrupted)
        .unwrap_err()
        .to_string()
        .contains("required recovery checkpoint"));
    assert!(corrupted.events.is_empty());
}

#[test]
fn strict_resume_refuses_a_different_checkpoint_identity_before_backend_staging() {
    let workspace = tempfile::tempdir().unwrap();
    let req = request();
    let mut job = job(workspace.path());
    job.pause_after_blend_step = Some(1);
    let mut writer = Backend::default();
    execute(&req, &job, &mut writer, &mut Evidence::default()).unwrap();
    assert_eq!(writer.starts, 1);

    job.pause_after_blend_step = None;
    job.require_resume_after_blend_step = Some(1);
    let plan = H3WindowPlan::new(&req, &job).unwrap();
    let mut backend = Backend::default();
    let mut evidence = Evidence::default();
    let error = run_windows(
        &plan,
        &job,
        [8; 32],
        &mut backend,
        &mut evidence,
        &req.cancel,
    )
    .unwrap_err();
    assert!(error.to_string().contains("required recovery checkpoint"));
    assert!(evidence.events.is_empty());
    assert_eq!(backend.starts, 0);
}

#[test]
fn corrupt_clean_motion_is_refused_before_strict_native_replay() {
    let workspace = tempfile::tempdir().unwrap();
    let req = request();
    let mut job = job(workspace.path());
    job.pause_after_blend_step = Some(1);
    execute(
        &req,
        &job,
        &mut Backend::default(),
        &mut Evidence::default(),
    )
    .unwrap();
    let context = workspace.path().join("h3-checkpoints-v1/context-0.bin");
    let mut bytes = std::fs::read(&context).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(context, bytes).unwrap();
    job.pause_after_blend_step = None;
    job.require_resume_after_blend_step = Some(1);
    let mut evidence = Evidence::default();
    let error = execute(&req, &job, &mut Backend::default(), &mut evidence).unwrap_err();
    assert!(error.to_string().contains("Context(0)"));
    assert!(evidence.events.is_empty());
}

#[test]
fn changing_the_blend_control_reuses_early_and_first_late_predictions() {
    let staged = tempfile::tempdir().unwrap();
    let req = request();
    let mut job = job(staged.path());
    job.pause_after_blend_step = Some(1);
    execute(
        &req,
        &job,
        &mut Backend::default(),
        &mut Evidence::default(),
    )
    .unwrap();
    job.blend_strength = 0.25;
    job.require_resume_after_blend_step = Some(1);
    let mut refused = Evidence::default();
    assert!(execute(&req, &job, &mut Backend::default(), &mut refused).is_err());
    assert!(refused.events.is_empty());
    job.require_resume_after_blend_step = None;
    let mut recomputed = Evidence::default();
    execute(&req, &job, &mut Backend::default(), &mut recomputed).unwrap();
    assert!(recomputed.events.is_empty());
    assert_eq!(recomputed.fusions.len(), 3);
}

#[test]
fn preview_and_cancellation_do_not_publish_final_media() {
    let staged = tempfile::tempdir().unwrap();
    let mut job = job(staged.path());
    let req = request();
    job.pause_after_window = Some(1);
    job.preview_on_pause = true;
    let mut preview = Evidence::default();
    let paused = execute(&req, &job, &mut Backend::default(), &mut preview).unwrap();
    assert_eq!(
        (paused.status, paused.early_windows),
        (VideoWindowStatus::Paused, 2)
    );
    assert_eq!(
        (preview.previews, preview.frames, preview.complete),
        (1, 0, 0)
    );
    assert_eq!(
        preview
            .events
            .iter()
            .filter(|e| e.phase == H3WindowPhase::Preview)
            .count(),
        2
    );

    job.pause_after_window = None;
    job.preview_on_pause = false;
    let mut canceled = Evidence {
        cancel: Some(req.cancel.clone()),
        ..Default::default()
    };
    assert!(matches!(
        execute(&req, &job, &mut Backend::default(), &mut canceled),
        Err(Error::Canceled)
    ));
    assert_eq!(
        (canceled.events.len(), canceled.frames, canceled.complete),
        (1, 0, 0)
    );
}

#[test]
fn inherited_scene_bootstraps_once_and_reaches_all_blended_windows() {
    use gen_core::h3_protection::{H3Protection, H3SceneAnchor, H3SceneFrame};

    let workspace = tempfile::tempdir().unwrap();
    let mut req = request();
    req.extensions.h3_mut().protection = Some(Box::new(H3Protection {
        front: Some(H3SceneAnchor {
            frame: H3SceneFrame::Origin,
            start_step: 2,
        }),
        ..Default::default()
    }));
    let mut job = job(workspace.path());
    job.pause_after_blend_step = Some(1);
    let mut first = Evidence::default();
    let mut backend = Backend {
        anchor_delay: Some(2),
        poison_front: true,
        ..Default::default()
    };
    let staged = execute(&req, &job, &mut backend, &mut first).unwrap();
    assert_eq!(staged.auxiliary_evaluations, 4);
    let bootstrap = first
        .events
        .iter()
        .filter(|event| event.phase == H3WindowPhase::Scene)
        .map(|event| (event.window, event.step, event.scene_front_applied))
        .collect::<Vec<_>>();
    assert_eq!(bootstrap, [(0, 2, false), (0, 3, false)]);
    let active = first
        .events
        .iter()
        .filter(|event| event.scene_front_applied)
        .map(|event| (event.window, event.step))
        .collect::<Vec<_>>();
    assert_eq!(active, [(0, 2), (1, 2), (2, 2)]);

    assert_eq!(
        first
            .events
            .iter()
            .filter(|event| event.clean_motion_video_planes > 0)
            .map(|event| (
                event.window,
                event.step,
                event.clean_motion_video_planes,
                event.clean_motion_audio_latents
            ))
            .collect::<Vec<_>>(),
        [
            (1, 0, 12, 65),
            (1, 1, 12, 65),
            (2, 0, 12, 65),
            (2, 1, 12, 65)
        ]
    );
    assert_eq!(
        first
            .fusions
            .iter()
            .map(|observed| observed.excluded_front_video_planes)
            .collect::<Vec<_>>(),
        [1, 2, 1]
    );
    let plan = H3WindowPlan::new(&req, &job).unwrap();
    let find = |window, index, phase| -> &H3WindowLatents {
        &backend
            .evaluations
            .iter()
            .find(|(w, i, p, _)| (*w, *i, *p) == (window, index, phase))
            .unwrap()
            .3
    };
    let scene = find(0, 3, H3WindowPhase::Scene);
    let (video_sigma, video_ratio) = plan.schedule().video().euler_coefficients(3).unwrap();
    let denoise_video = |value: f32| {
        video_ratio * value + (1.0 - video_ratio) * (value + video_sigma * (value * 0.23))
    };
    let origin = denoise_video(scene.video[0]);
    let clean_video = scene.video[45..57]
        .iter()
        .copied()
        .map(denoise_video)
        .collect::<Vec<_>>();
    let (audio_sigma, audio_ratio) = plan.schedule().audio().euler_coefficients(3).unwrap();
    let clean_audio = scene.audio[255..320]
        .iter()
        .chain(&scene.audio[575..640])
        .map(|&value| {
            audio_ratio * value + (1.0 - audio_ratio) * (value + audio_sigma * (value * 0.09))
        })
        .collect::<Vec<_>>();
    assert_eq!(backend.motion[0].2.video, clean_video);
    assert_eq!(backend.motion[0].2.audio, clean_audio);
    assert_ne!(find(1, 0, H3WindowPhase::Early).video[..12], clean_video);
    assert_eq!(
        find(0, 2, H3WindowPhase::Blend).video[45..57],
        find(1, 2, H3WindowPhase::Blend).video[..12]
    );

    job.pause_after_blend_step = None;
    job.require_resume_after_blend_step = Some(1);
    let mut replay = Evidence::default();
    let resumed = execute(&req, &job, &mut backend, &mut replay).unwrap();
    assert_eq!(resumed.auxiliary_evaluations, 0);
    assert_eq!(backend.decoded[0].video[0].to_bits(), origin.to_bits());
    let observed = replay.clean_origins[0];
    assert_eq!(observed.bootstrap_sha256, observed.decode_input_sha256);
    assert_eq!(
        backend.decoded[0].video[45..57],
        backend.decoded[1].video[..12]
    );
    assert_eq!(
        backend.decoded[1].video[45..57],
        backend.decoded[2].video[..12]
    );
    assert_eq!(
        replay
            .fusions
            .iter()
            .map(|observed| observed.excluded_front_video_planes)
            .collect::<Vec<_>>(),
        [1, 2, 1]
    );
    assert_eq!(
        replay
            .events
            .iter()
            .map(|event| (event.window, event.step, event.scene_front_applied))
            .collect::<Vec<_>>(),
        [(0, 3, true), (1, 3, true), (2, 3, true)]
    );
}

#[test]
fn native_attachments_follow_the_logical_timeline() {
    use crate::h3_plan::{H3BudgetDomainKey, H3EnvelopeSpec, H3RenderPlan};

    let workspace = tempfile::tempdir().unwrap();
    let job = job(workspace.path());
    let image = Image {
        width: 32,
        height: 32,
        pixels: vec![160; 32 * 32 * 3],
    };
    let mut req = request();
    req.conditioning = vec![
        Conditioning::Reference {
            image: image.clone(),
            strength: None,
        },
        Conditioning::GuideClip {
            frames: vec![image.clone(); 5],
            audio: Some(AudioTrack {
                samples: vec![0.0; 6_666 * 2],
                channels: 2,
                sample_rate: AUDIO_RATE,
                stems: Vec::new(),
            }),
            frame_idx: 160,
            trim_overlap: false,
        },
        Conditioning::Keyframe {
            frame_idx: -1,
            strength: 1.0,
            image: image.clone(),
        },
    ];
    let plan = H3WindowPlan::new(&req, &job).unwrap();
    let [first, second, last] = plan.windows() else {
        panic!("expected three physical windows");
    };
    for (window, position) in [(first, 160), (second, 7)] {
        assert!(matches!(
            plan.conditioning_for(&req, window).unwrap().as_slice(),
            [Conditioning::Reference { .. }, Conditioning::GuideClip { frame_idx, audio: Some(_), .. }]
                if *frame_idx == position
        ));
    }
    assert_eq!(
        first.condition_video_time(160).unwrap(),
        second.condition_video_time(7).unwrap()
    );
    assert_eq!(
        first.condition_audio_time(160).unwrap(),
        second.condition_audio_time(7).unwrap()
    );
    assert_eq!(first.condition_audio_time(160).unwrap(), 800.0 / 3.0);
    let final_inputs = plan.conditioning_for(&req, last).unwrap();
    assert!(matches!(
        final_inputs.as_slice(),
        [
            Conditioning::Reference { .. },
            Conditioning::Keyframe { frame_idx: 175, .. }
        ]
    ));
    assert_eq!(last.start_frame + 175, plan.total_frames() - 1);
    let final_req = GenerationRequest {
        conditioning: final_inputs,
        ..request()
    };
    let (width, height) = plan.canvas();
    let domain = H3BudgetDomainKey::DeviceVram;
    let envelope = H3EnvelopeSpec::m5_24gib();
    assert!(H3RenderPlan::from_window_video_request_with_geometry(
        &final_req,
        width,
        height,
        last.frames as u32,
        domain,
        envelope.clone()
    )
    .is_ok());
    assert!(H3RenderPlan::from_video_request_with_geometry(
        &final_req,
        width,
        height,
        last.frames as u32,
        domain,
        envelope
    )
    .is_err());

    req.conditioning[1] = Conditioning::GuideClip {
        frames: Vec::new(),
        audio: Some(AudioTrack {
            samples: vec![0.0; 1_200 * 2],
            channels: 2,
            sample_rate: AUDIO_RATE,
            stems: Vec::new(),
        }),
        frame_idx: 191,
        trim_overlap: false,
    };
    let end_guide = H3WindowPlan::new(&req, &job).unwrap();
    assert!(matches!(
        end_guide.conditioning_for(&req, first).unwrap().as_slice(),
        [Conditioning::Reference { .. }]
    ));
    assert!(matches!(
        end_guide.conditioning_for(&req, second).unwrap().as_slice(),
        [
            Conditioning::Reference { .. },
            Conditioning::GuideClip { frame_idx: 38, .. }
        ]
    ));

    req.conditioning[1] = Conditioning::GuideClip {
        frames: vec![image; 124],
        audio: None,
        frame_idx: 130,
        trim_overlap: false,
    };
    assert!(H3WindowPlan::new(&req, &job)
        .unwrap_err()
        .to_string()
        .contains("no physical H3 window covers the complete attached conditioning span"));
}

#[test]
fn checkpoint_layout_edits_prune_slots_and_keep_verified_prefix() {
    let workspace = tempfile::tempdir().unwrap();
    let req = request();
    let mut job = job(workspace.path());
    let run = |job: &VideoWindowRequest| {
        let mut evidence = Evidence::default();
        execute(&req, job, &mut Backend::default(), &mut evidence).unwrap();
        evidence
    };
    run(&job);
    let store = workspace.path().join("h3-checkpoints-v1");
    let reusable = store.join("early-0-1.bin");
    let original = std::fs::read(&reusable).unwrap();
    let note = store.join("user-note");
    std::fs::write(&note, b"keep").unwrap();
    let obsolete = [
        "early-2-0.bin",
        "prediction-2-2.bin",
        "blended-2-3.bin",
        "context-1.bin",
    ];
    assert!(obsolete.iter().all(|name| store.join(name).exists()));

    let cap = |job: &VideoWindowRequest| {
        let plan = H3WindowPlan::new(&req, job).unwrap();
        plan.memory_allowance(Mock.shape(&plan.windows()[0]))
            .unwrap()
            .checkpoint_bytes
    };
    job.total_frames = 209;
    job.checkpoint_byte_limit = Some(cap(&job));
    let reduced = run(&job);
    assert_eq!(reduced.frames, 209);
    assert!(obsolete.iter().all(|name| !store.join(name).exists()));
    assert_eq!(std::fs::read(&reusable).unwrap(), original);
    assert!(reduced
        .events
        .iter()
        .all(|event| event.phase != H3WindowPhase::Early || event.window != 0));

    job.handoff_step = 1;
    job.checkpoint_byte_limit = Some(cap(&job));
    let earlier = run(&job);
    assert_eq!(earlier.frames, 209);
    assert!(!store.join("early-0-2.bin").exists());
    assert_eq!(std::fs::read(reusable).unwrap(), original);
    assert_eq!(std::fs::read(note).unwrap(), b"keep");
    assert!(earlier
        .events
        .iter()
        .all(|event| event.phase != H3WindowPhase::Early || event.window != 0));
}

#[test]
fn no_preview_early_pause_finishes_before_inherited_scene_bootstrap() {
    use gen_core::h3_protection::{H3SceneAnchor, H3SceneFrame};

    let workspace = tempfile::tempdir().unwrap();
    let mut req = request();
    req.extensions.h3_mut().protection = Some(Box::new(H3Protection {
        front: Some(H3SceneAnchor {
            frame: H3SceneFrame::Origin,
            start_step: 2,
        }),
        ..Default::default()
    }));
    let mut job = job(workspace.path());
    job.pause_after_window = Some(0);
    let mut stopped = Evidence::default();
    let paused = execute(&req, &job, &mut Backend::default(), &mut stopped).unwrap();
    assert_eq!(
        (paused.status, paused.early_windows),
        (VideoWindowStatus::Paused, 1)
    );
    assert_eq!(
        (stopped.previews, stopped.frames, stopped.complete),
        (0, 0, 0)
    );
    assert_eq!(
        stopped
            .events
            .iter()
            .map(|e| (e.window, e.step, e.phase))
            .collect::<Vec<_>>(),
        [(0, 0, H3WindowPhase::Early), (0, 1, H3WindowPhase::Early)]
    );
    assert!(!workspace
        .path()
        .join("h3-checkpoints-v1/scene.bin")
        .exists());

    job.pause_after_window = None;
    let mut resumed = Evidence::default();
    let mut backend = Backend {
        anchor_delay: Some(2),
        ..Default::default()
    };
    let report = execute(&req, &job, &mut backend, &mut resumed).unwrap();
    assert_eq!(report.status, VideoWindowStatus::Complete);
    assert_eq!(
        resumed
            .events
            .iter()
            .filter(|e| e.window == 0 && e.phase != H3WindowPhase::Blend)
            .map(|e| (e.step, e.phase))
            .collect::<Vec<_>>(),
        [(2, H3WindowPhase::Scene), (3, H3WindowPhase::Scene)]
    );
}

#[test]
fn scene_edits_require_an_effective_operation() {
    use gen_core::h3_continuity::{H3CarryBuffers, H3CarryMetadata, H3CarrySampling, H3CarryState};
    use gen_core::h3_protection::H3SceneSource;

    let workspace = tempfile::tempdir().unwrap();
    let mut req = request();
    let job = job(workspace.path());
    let plan = H3WindowPlan::new(&req, &job).unwrap();
    let metadata = H3CarryMetadata {
        geometry: Mock.shape(&plan.windows()[0]),
        checkpoint: plan.checkpoint(),
        weights: [7; 32],
        start_frame: 0,
        tail_frames: 5,
        head_frames: None,
        parent: None,
        end_anchor: None,
        invocation: [0; 32],
        sampling: H3CarrySampling {
            seed: 0,
            steps: 4,
            guidance: 1.0,
            shift: 1.0,
        },
        scene: None,
    };
    let values = metadata.value_counts().unwrap();
    let state = H3CarryState::new(
        metadata,
        H3CarryBuffers {
            origin: Arc::new(vec![1.0; values[0]]),
            video_tail: vec![1.0; values[1]],
            audio_tail: Some(vec![1.0; values[2]]),
            video_head: None,
            audio_head: None,
            scene_tail: None,
        },
    )
    .unwrap();
    for (scene, message) in [
        (
            H3SceneSource::Replace(state),
            "requires a front or trailing anchor",
        ),
        (
            H3SceneSource::Reset,
            "requires an explicit cut or new capture",
        ),
    ] {
        req.extensions.h3_mut().protection = Some(Box::new(H3Protection {
            scene,
            ..Default::default()
        }));
        assert!(H3WindowPlan::new(&req, &job)
            .unwrap_err()
            .to_string()
            .contains(message));
    }
}

#[test]
fn external_front_and_inherited_tail_keep_a_genuine_first_target() {
    use gen_core::h3_continuity::{H3CarryBuffers, H3CarryMetadata, H3CarrySampling, H3CarryState};
    use gen_core::h3_protection::{H3SceneAnchor, H3SceneFrame, H3SceneSource};

    let neutral_workspace = tempfile::tempdir().unwrap();
    let mut baseline_job = job(neutral_workspace.path());
    baseline_job.total_frames = 192;
    let mut neutral = Backend::default();
    execute(
        &request(),
        &baseline_job,
        &mut neutral,
        &mut Evidence::default(),
    )
    .unwrap();
    let plan = H3WindowPlan::new(&request(), &baseline_job).unwrap();
    let metadata = H3CarryMetadata {
        geometry: Mock.shape(&plan.windows()[0]),
        checkpoint: plan.checkpoint(),
        weights: [7; 32],
        start_frame: 0,
        tail_frames: 5,
        head_frames: None,
        parent: None,
        end_anchor: None,
        invocation: [0; 32],
        sampling: H3CarrySampling {
            seed: 0,
            steps: 4,
            guidance: 1.0,
            shift: 1.0,
        },
        scene: None,
    };
    let counts = metadata.value_counts().unwrap();
    let source = H3CarryState::new(
        metadata,
        H3CarryBuffers {
            origin: Arc::new(vec![700.0; counts[0]]),
            video_tail: vec![800.0; counts[1]],
            audio_tail: Some(vec![1.0; counts[2]]),
            video_head: None,
            audio_head: None,
            scene_tail: None,
        },
    )
    .unwrap();
    for (scene, frame, first_active, auxiliary_evaluations) in [
        (H3SceneSource::Replace(source), H3SceneFrame::Origin, 1, 3),
        (H3SceneSource::Inherit, H3SceneFrame::Tail, 2, 4),
    ] {
        let workspace = tempfile::tempdir().unwrap();
        let mut job = job(workspace.path());
        job.total_frames = baseline_job.total_frames;
        let mut req = request();
        req.extensions.h3_mut().protection = Some(Box::new(H3Protection {
            scene,
            front: Some(H3SceneAnchor {
                frame,
                start_step: 1,
            }),
            ..Default::default()
        }));
        let mut backend = Backend {
            anchor_delay: Some(1),
            poison_front: true,
            ..Default::default()
        };
        let mut evidence = Evidence::default();
        let report = execute(&req, &job, &mut backend, &mut evidence).unwrap();
        assert_eq!(report.auxiliary_evaluations, auxiliary_evaluations);
        assert_eq!(
            backend.decoded[0].video[0].to_bits(),
            neutral.decoded[0].video[0].to_bits()
        );
        assert!(evidence.clean_origins.is_empty());
        assert_eq!(
            evidence
                .events
                .iter()
                .filter(|event| event.scene_front_applied)
                .map(|event| event.step)
                .collect::<Vec<_>>(),
            (first_active..4).collect::<Vec<_>>()
        );
        assert_eq!(
            evidence
                .events
                .iter()
                .filter(|event| event.phase == H3WindowPhase::FrontTarget)
                .map(|event| event.step)
                .collect::<Vec<_>>(),
            (first_active..4).collect::<Vec<_>>()
        );
    }
}

#[test]
fn temporary_front_excludes_only_one_video_owner_and_preserves_all_audio_owners() {
    use gen_core::h3_protection::{H3SceneAnchor, H3SceneFrame};

    let workspace = tempfile::tempdir().unwrap();
    let mut job = job(workspace.path());
    job.total_frames = 158;
    job.window_frames = 124;
    job.overlap_frames = 107;
    let mut req = request();
    req.extensions.h3_mut().protection = Some(Box::new(H3Protection {
        front: Some(H3SceneAnchor {
            frame: H3SceneFrame::Origin,
            start_step: 2,
        }),
        ..Default::default()
    }));
    let plan = H3WindowPlan::new(&req, &job).unwrap();
    let mut backend = Backend {
        anchor_delay: Some(2),
        poison_front: true,
        ..Default::default()
    };
    execute(&req, &job, &mut backend, &mut Evidence::default()).unwrap();
    let eval = |window, step| -> &H3WindowLatents {
        &backend
            .evaluations
            .iter()
            .find(|(w, s, p, _)| (*w, *s, *p) == (window, step, H3WindowPhase::Blend))
            .unwrap()
            .3
    };
    for audio in [false, true] {
        let span = |window: usize| {
            let physical = &plan.windows()[window];
            if audio {
                physical.audio_latents.clone()
            } else {
                physical.video_latents.clone()
            }
        };
        let row = span(2).start;
        let sample = |window, step| {
            let inputs = eval(window, step);
            let values = if audio { &inputs.audio } else { &inputs.video };
            values[row - span(window).start]
        };
        let owners = if audio { 3 } else { 2 };
        let at_handoff = sample(0, 2);
        let weight = |owner| plan.weight(owner, row, audio);
        let total = (0..owners).map(weight).sum::<f64>();
        let scale = if audio { 0.09 } else { 0.23 };
        let expected_velocity = (0..owners)
            .map(|owner| weight(owner) * f64::from(at_handoff * scale + owner as f32 * 0.3))
            .sum::<f64>()
            / total;
        let schedule = if audio {
            plan.schedule().audio()
        } else {
            plan.schedule().video()
        };
        let (sigma, ratio) = schedule.euler_coefficients(2).unwrap();
        let expected =
            ratio * at_handoff + (1.0 - ratio) * (at_handoff + sigma * expected_velocity as f32);
        assert!((sample(0, 3) - expected).abs() < 1e-6);
        for owner in 1..3 {
            assert_eq!(sample(owner, 2).to_bits(), at_handoff.to_bits());
            assert_eq!(sample(owner, 3).to_bits(), sample(0, 3).to_bits());
        }
    }
}
