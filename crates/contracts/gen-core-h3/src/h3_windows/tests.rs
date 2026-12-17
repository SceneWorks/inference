use std::path::Path;

use gen_core::video_windows::{
    VideoWindowChunk, VideoWindowEvaluation, VideoWindowFusion, VideoWindowOverride,
    VideoWindowRun, VideoWindowSink, VideoWindowStatus,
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
        let pcm = (origin..origin + window.decoder_audio_samples(AUDIO_RATE).unwrap() as u64)
            .map(|sample| sample as f32)
            .collect::<Vec<_>>();
        let look = super::runtime::aligned_pcm(&pcm, 1, origin, 60_000..60_004).unwrap();
        assert_eq!(&*look, &[60_000.0, 60_001.0, 60_002.0, 60_003.0]);
        let prefix = super::runtime::aligned_pcm(&pcm, 1, origin, nominal..nominal + 268).unwrap();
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

#[derive(Default)]
struct Backend {
    evaluations: Vec<(usize, usize, H3WindowPhase, H3WindowLatents)>,
    anchor_delay: Option<usize>,
    applied_front: Option<usize>,
}

impl H3WindowBackend for Backend {
    fn geometry(&self, window: &H3Window) -> Result<H3CarryGeometry> {
        Ok(Mock.shape(window))
    }

    fn predict(
        &mut self,
        window: &H3Window,
        step: &H3WindowStep,
        latents: &H3WindowLatents,
        scene: Option<&H3WindowScene>,
    ) -> Result<H3WindowLatents> {
        let applied = scene.is_some() && self.anchor_delay.is_some_and(|delay| step.index >= delay);
        self.applied_front = applied.then_some(step.index);
        self.evaluations
            .push((window.index, step.index, step.phase, latents.clone()));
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
        Ok(H3WindowLatents {
            video: project(&latents.video, 0.23),
            audio: project(&latents.audio, 0.09),
        })
    }

    fn applied_scene_front(&self, step: usize) -> bool {
        self.applied_front == Some(step)
    }

    fn decode(&mut self, window: &H3Window, latents: &H3WindowLatents) -> Result<H3WindowDecoded> {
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
    frames: u64,
    samples: u64,
    digest: Sha256,
    complete: usize,
    previews: usize,
    fusions: Vec<VideoWindowFusion>,
    events: Vec<VideoWindowEvaluation>,
    cancel: Option<CancelFlag>,
}

impl VideoWindowSink for Evidence {
    fn push(&mut self, chunk: VideoWindowChunk<'_>) -> Result<()> {
        assert_eq!(chunk.frame_start, self.frames);
        assert_eq!(chunk.sample_start, self.samples);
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
        (482, 642667, 12)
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
        (VideoWindowStatus::Paused, 9, 0, 0)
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
        ..Default::default()
    };
    execute(&req, &job, &mut backend, &mut first).unwrap();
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

    job.pause_after_blend_step = None;
    job.require_resume_after_blend_step = Some(1);
    let mut replay = Evidence::default();
    execute(&req, &job, &mut backend, &mut replay).unwrap();
    assert_eq!(
        replay
            .events
            .iter()
            .map(|event| (event.window, event.step, event.scene_front_applied))
            .collect::<Vec<_>>(),
        [(0, 3, true), (1, 3, true), (2, 3, true)]
    );
}
