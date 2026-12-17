use gen_core::video_windows::{
    VideoWindowChunk, VideoWindowCleanOrigin, VideoWindowEvaluation,
    VideoWindowEvaluationPhase as Phase, VideoWindowFusion, VideoWindowRequest, VideoWindowRun,
    VideoWindowSink, VideoWindowStatus,
};
use gen_core::window_checkpoint::{WindowCheckpoint, WindowCheckpointStore};
use gen_core::window_fusion::{raw_overlap_weight, WindowAccumulator};
use gen_core::CancelFlag;

use super::*;

pub fn run_windows(
    plan: &LtxWindowPlan,
    job: &VideoWindowRequest,
    checkpoint_identity: [u8; 32],
    backend: &mut dyn LtxWindowBackend,
    sink: &mut dyn VideoWindowSink,
    cancel: &CancelFlag,
) -> Result<VideoWindowRun> {
    check(cancel)?;
    if plan.job_identity != job_identity(job) {
        return Err(invalid(
            "window execution settings differ from the validated plan",
        ));
    }
    let late = 11 - plan.handoff.into_iter().sum::<usize>();
    validate_pause(job, plan.windows.len(), late)?;
    let reserve = plan.memory_allowance()?.checkpoint_bytes;
    let extra = backend.extra_workspace_bytes()?;
    if job
        .checkpoint_byte_limit
        .is_some_and(|limit| limit < reserve.saturating_add(extra))
    {
        return Err(invalid(
            "checkpoint and provider staging exceed the storage reserve",
        ));
    }
    backend.verify_unchanged()?;
    let store = WindowCheckpointStore::open(
        &job.workspace,
        "ltx-checkpoints-v1",
        *b"LTXWIND\x01",
        |name| Slot::parse(name).map(|slot| slot.counts(plan)),
        job.checkpoint_byte_limit.map(|limit| limit - extra),
        job.require_resume_after_blend_step.is_some(),
    )?;
    backend.begin(store.workspace())?;
    let base = digest(&[
        b"ltx-23-window-trajectory-v1",
        &checkpoint_identity,
        &plan.input_identity,
    ]);
    let run = VideoWindowRun {
        status: VideoWindowStatus::Paused,
        window_count: plan.windows.len(),
        early_windows: 0,
        blend_steps: 0,
        reused_checkpoints: 0,
        written_checkpoints: 0,
        auxiliary_evaluations: 0,
        frames: plan.total_frames,
        sample_frames: if plan.audio_enabled {
            pcm_boundary(plan.total_frames, plan.fps, AUDIO_RATE)?
        } else {
            0
        },
    };
    Runner {
        plan,
        job,
        backend,
        sink,
        cancel,
        store,
        base,
        run,
        require_reuse: job.require_resume_after_blend_step.is_some(),
    }
    .execute()
}

#[derive(Clone, Copy)]
enum SlotKind {
    Early,
    Prediction,
    Blended,
    Context,
}

#[derive(Clone, Copy)]
struct Slot {
    stage: LtxCarryStage,
    kind: SlotKind,
    window: usize,
    step: usize,
}

impl Slot {
    fn name(self) -> String {
        let kind = match self.kind {
            SlotKind::Early => "early",
            SlotKind::Prediction => "prediction",
            SlotKind::Blended => "blended",
            SlotKind::Context => "context",
        };
        format!(
            "{}-{kind}-{}-{}.bin",
            stage_index(self.stage) + 1,
            self.window,
            self.step
        )
    }

    fn parse(name: &str) -> Option<Self> {
        let mut fields = name.strip_suffix(".bin")?.split('-');
        let stage = match fields.next()? {
            "1" => LtxCarryStage::Stage1,
            "2" => LtxCarryStage::Stage2,
            _ => return None,
        };
        let kind = match fields.next()? {
            "early" => SlotKind::Early,
            "prediction" => SlotKind::Prediction,
            "blended" => SlotKind::Blended,
            "context" => SlotKind::Context,
            _ => return None,
        };
        let slot = Self {
            stage,
            kind,
            window: fields.next()?.parse().ok()?,
            step: fields.next()?.parse().ok()?,
        };
        (fields.next().is_none() && slot.name() == name).then_some(slot)
    }

    fn counts(self, plan: &LtxWindowPlan) -> Option<[usize; 2]> {
        let window = plan.windows.get(self.window)?;
        let early = plan.handoff(self.stage);
        let steps = sigmas(self.stage).len() - 1;
        match self.kind {
            SlotKind::Early if self.step <= early => plan.counts(window, self.stage).ok(),
            SlotKind::Prediction if (early..steps).contains(&self.step) => {
                plan.counts(window, self.stage).ok()
            }
            SlotKind::Blended if (early + 1..=steps).contains(&self.step) => {
                plan.counts(window, self.stage).ok()
            }
            SlotKind::Context if self.step == 0 => plan
                .context_counts(window, plan.windows.get(self.window + 1)?, self.stage)
                .ok(),
            _ => None,
        }
    }
}

struct Runner<'a> {
    plan: &'a LtxWindowPlan,
    job: &'a VideoWindowRequest,
    backend: &'a mut dyn LtxWindowBackend,
    sink: &'a mut dyn VideoWindowSink,
    cancel: &'a CancelFlag,
    store: WindowCheckpointStore,
    base: [u8; 32],
    run: VideoWindowRun,
    require_reuse: bool,
}

struct StageOutput {
    clean: Vec<WindowCheckpoint>,
    scene: Option<Vec<f32>>,
}

impl Runner<'_> {
    fn execute(mut self) -> Result<VideoWindowRun> {
        let Some(base) = self.run_stage(LtxCarryStage::Stage1, None)? else {
            return Ok(self.run);
        };
        let Some(refined) = self.run_stage(LtxCarryStage::Stage2, Some(&base.clean))? else {
            return Ok(self.run);
        };
        for (window, checkpoint) in self.plan.windows.iter().zip(&refined.clean) {
            let mut values = self.load(checkpoint)?;
            if window.index == 0 {
                if let Some(origin) = &refined.scene {
                    values.video[..origin.len()].copy_from_slice(origin);
                    self.sink.clean_origin(VideoWindowCleanOrigin {
                        bootstrap_sha256: value_digest(origin),
                        decode_input_sha256: value_digest(&values.video[..origin.len()]),
                    })?;
                }
            }
            self.emit(window, &values, false)?;
        }
        self.backend.verify_unchanged()?;
        check(self.cancel)?;
        self.run.status = VideoWindowStatus::Complete;
        self.sink.complete(&self.run)?;
        Ok(self.run)
    }

    fn run_stage(
        &mut self,
        stage: LtxCarryStage,
        base: Option<&[WindowCheckpoint]>,
    ) -> Result<Option<StageOutput>> {
        let mut prior = Vec::new();
        let mut motion = None;
        let mut scene = None;
        let mut scene_binding = [0; 32];
        let mut current = Vec::with_capacity(self.plan.windows.len());
        let early = self.plan.handoff(stage);
        for window in &self.plan.windows {
            check(self.cancel)?;
            let root = base.map(|checkpoints| &checkpoints[window.index]);
            prior = self.early_window(
                window,
                stage,
                root,
                &prior,
                motion.as_ref(),
                scene.as_deref(),
                scene_binding,
            )?;
            let handoff = prior.last().expect("handoff has at least one slot").clone();
            current.push(handoff.clone());
            if stage == LtxCarryStage::Stage1 {
                self.run.early_windows += 1;
                self.sink.checkpoint(&self.run)?;
                check(self.cancel)?;
                if self.job.pause_after_window == Some(window.index) {
                    if self.job.preview_on_pause {
                        self.preview(window, &handoff)?;
                    }
                    return Ok(None);
                }
            }
            motion = None;
            if let Some(next) = self.plan.windows.get(window.index + 1) {
                let context = self.context(window, next, stage, &handoff)?;
                if window.index == 0 {
                    let values = self.load(&context)?;
                    let width = self.plan.geometry(window).video_plane_values(stage)?;
                    scene = Some(values.video[..width].to_vec());
                    scene_binding = context.binding();
                }
                motion = Some(context);
            }
        }

        for index in early..sigmas(stage).len() - 1 {
            let predictions =
                self.predict_sweep(stage, index, &current, scene.as_deref(), scene_binding)?;
            current = self.blend_sweep(stage, index, &current, &predictions)?;
            self.run.blend_steps += 1;
            if self.job.require_resume_after_blend_step == Some(self.run.blend_steps) {
                self.require_reuse = false;
            }
            self.sink.checkpoint(&self.run)?;
            check(self.cancel)?;
            if self.job.pause_after_blend_step == Some(self.run.blend_steps) {
                return Ok(None);
            }
        }
        Ok(Some(StageOutput {
            clean: current,
            scene,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn early_window(
        &mut self,
        window: &LtxWindow,
        stage: LtxCarryStage,
        base: Option<&WindowCheckpoint>,
        prior: &[WindowCheckpoint],
        motion: Option<&WindowCheckpoint>,
        scene: Option<&[f32]>,
        scene_binding: [u8; 32],
    ) -> Result<Vec<WindowCheckpoint>> {
        let counts = self.plan.counts(window, stage)?;
        let window_key = self.window_key(window, stage);
        let base_key = base.map_or([0; 32], WindowCheckpoint::binding);
        let key = digest(&[b"initial", &window_key, &base_key, &binding(prior.first())]);
        let slot = |step| Slot {
            stage,
            kind: SlotKind::Early,
            window: window.index,
            step,
        };
        let initial = match self.reuse(slot(0), key, counts)? {
            Some(checkpoint) => checkpoint,
            None => {
                let mut values = match base {
                    Some(base) => {
                        let clean = self.load(base)?;
                        self.refine(window, clean)?
                    }
                    None => self.initial(window, stage)?,
                };
                self.copy_prior(window, stage, prior.first(), &mut values)?;
                self.write(slot(0), key, counts, &values)?
            }
        };
        let mut chain = vec![initial];
        let motion_key = binding(motion);
        for index in 0..self.plan.handoff(stage) {
            check(self.cancel)?;
            let previous_next = prior.get(index + 1);
            let source = &chain[index];
            let current_slot = slot(index + 1);
            let key = digest(&[
                b"early",
                &window_key,
                &source.binding(),
                &binding(previous_next),
                &motion_key,
                &scene_binding,
            ]);
            let checkpoint = match self.reuse(current_slot, key, counts)? {
                Some(checkpoint) => checkpoint,
                None => {
                    let mut current = self.load(source)?;
                    let clean_motion = motion
                        .map(|p| self.load(p))
                        .transpose()?
                        .map(|mut values| {
                            if window.index == 1 {
                                let width = self.plan.geometry(window).video_plane_values(stage)?;
                                values.video.drain(..width);
                            }
                            Ok::<_, Error>(values)
                        })
                        .transpose()?;
                    let prediction = self.predict(
                        window,
                        stage,
                        index,
                        Phase::Early,
                        &current,
                        clean_motion.as_ref(),
                        scene,
                    )?;
                    advance(
                        &mut current,
                        &prediction,
                        sigmas(stage)[index],
                        sigmas(stage)[index + 1],
                    )?;
                    self.copy_prior(window, stage, previous_next, &mut current)?;
                    self.write(current_slot, key, counts, &current)?
                }
            };
            chain.push(checkpoint);
        }
        Ok(chain)
    }

    fn context(
        &mut self,
        window: &LtxWindow,
        next: &LtxWindow,
        stage: LtxCarryStage,
        handoff: &WindowCheckpoint,
    ) -> Result<WindowCheckpoint> {
        let slot = Slot {
            stage,
            kind: SlotKind::Context,
            window: window.index,
            step: 0,
        };
        let counts = self.plan.context_counts(window, next, stage)?;
        let key = digest(&[
            b"clean-context",
            &handoff.binding(),
            &(next.start_frame).to_le_bytes(),
        ]);
        if let Some(checkpoint) = self.reuse(slot, key, counts)? {
            return Ok(checkpoint);
        }
        let phase = if window.index == 0 {
            Phase::Scene
        } else {
            Phase::Context
        };
        let values = self.load(handoff)?;
        let values = self.finish_local(window, stage, self.plan.handoff(stage), phase, values)?;
        let width = self.plan.geometry(window).video_plane_values(stage)?;
        let ranges = [&window.video_latents, &window.audio_latents];
        let targets = [&next.video_latents, &next.audio_latents];
        let slice = |stream: usize, width: usize| {
            let shared = intersection(ranges[stream], targets[stream]);
            (shared.start - ranges[stream].start) * width
                ..(shared.start - ranges[stream].start + shared.len()) * width
        };
        let mut video = Vec::with_capacity(counts[0]);
        if window.index == 0 {
            video.extend_from_slice(&values.video[..width]);
        }
        video.extend_from_slice(&values.video[slice(0, width)]);
        let audio = values.audio[slice(1, LtxCarryGeometry::AUDIO_ROW_VALUES)].to_vec();
        self.write(slot, key, counts, &LtxWindowLatents { video, audio })
    }

    fn finish_local(
        &mut self,
        window: &LtxWindow,
        stage: LtxCarryStage,
        start: usize,
        phase: Phase,
        mut values: LtxWindowLatents,
    ) -> Result<LtxWindowLatents> {
        let schedule = sigmas(stage);
        for index in start..schedule.len() - 1 {
            let prediction = self.predict(window, stage, index, phase, &values, None, None)?;
            advance(
                &mut values,
                &prediction,
                schedule[index],
                schedule[index + 1],
            )?;
        }
        Ok(values)
    }

    fn preview(&mut self, window: &LtxWindow, handoff: &WindowCheckpoint) -> Result<()> {
        let base = LtxCarryStage::Stage1;
        let refine = LtxCarryStage::Stage2;
        let values = self.load(handoff)?;
        let values = self.finish_local(
            window,
            base,
            self.plan.handoff(base),
            Phase::Preview,
            values,
        )?;
        let values = self.refine(window, values)?;
        let values = self.finish_local(window, refine, 0, Phase::Preview, values)?;
        self.emit(window, &values, true)
    }

    fn predict_sweep(
        &mut self,
        stage: LtxCarryStage,
        index: usize,
        current: &[WindowCheckpoint],
        scene: Option<&[f32]>,
        scene_binding: [u8; 32],
    ) -> Result<Vec<WindowCheckpoint>> {
        let mut predictions = Vec::with_capacity(current.len());
        for (window, checkpoint) in self.plan.windows.iter().zip(current) {
            let counts = self.plan.counts(window, stage)?;
            let slot = Slot {
                stage,
                kind: SlotKind::Prediction,
                window: window.index,
                step: index,
            };
            let key = digest(&[
                b"predict",
                &self.window_key(window, stage),
                &(index as u64).to_le_bytes(),
                &checkpoint.binding(),
                &scene_binding,
            ]);
            let saved = match self.reuse(slot, key, counts)? {
                Some(saved) => saved,
                None => {
                    let values = self.load(checkpoint)?;
                    let prediction =
                        self.predict(window, stage, index, Phase::Blend, &values, None, scene)?;
                    self.write(slot, key, counts, &prediction)?
                }
            };
            predictions.push(saved);
        }
        Ok(predictions)
    }

    fn blend_sweep(
        &mut self,
        stage: LtxCarryStage,
        index: usize,
        current: &[WindowCheckpoint],
        predictions: &[WindowCheckpoint],
    ) -> Result<Vec<WindowCheckpoint>> {
        let mut next = Vec::with_capacity(current.len());
        for (window, checkpoint) in self.plan.windows.iter().zip(current) {
            check(self.cancel)?;
            let relevant = self
                .owners(window, false)
                .start
                .min(self.owners(window, true).start)
                ..self
                    .owners(window, false)
                    .end
                    .max(self.owners(window, true).end);
            let mut hash = Sha256::new();
            hash.update(digest(&[
                b"blend",
                &checkpoint.binding(),
                &(index as u64).to_le_bytes(),
                &[self.plan.blend as u8],
                &self.plan.blend_strength.to_bits().to_le_bytes(),
            ]));
            for neighbor in relevant.clone() {
                hash.update(predictions[neighbor].binding());
            }
            let key = hash.finalize().into();
            let slot = Slot {
                stage,
                kind: SlotKind::Blended,
                window: window.index,
                step: index + 1,
            };
            let counts = self.plan.counts(window, stage)?;
            let cached = match self.reuse(slot, key, counts)? {
                Some(cached) => cached,
                None => {
                    let (prediction, observation) =
                        self.fuse(window, stage, index, relevant, predictions)?;
                    let mut values = self.load(checkpoint)?;
                    advance(
                        &mut values,
                        &prediction,
                        sigmas(stage)[index],
                        sigmas(stage)[index + 1],
                    )?;
                    let completed = self.write(slot, key, counts, &values)?;
                    self.sink.fusion(observation)?;
                    completed
                }
            };
            next.push(cached);
        }
        Ok(next)
    }

    fn fuse(
        &self,
        window: &LtxWindow,
        stage: LtxCarryStage,
        index: usize,
        owners: Range<usize>,
        predictions: &[WindowCheckpoint],
    ) -> Result<(LtxWindowLatents, VideoWindowFusion)> {
        let video_width = self.plan.geometry(window).video_plane_values(stage)?;
        let mut video = WindowAccumulator::new(window.video_latents.clone(), video_width, 1)?;
        let mut audio = WindowAccumulator::new(
            window.audio_latents.clone(),
            LtxCarryGeometry::AUDIO_ROW_VALUES,
            1,
        )?;
        for owner in owners.clone() {
            check(self.cancel)?;
            let source = &self.plan.windows[owner];
            let values = self.load(&predictions[owner])?;
            video.add(&source.video_latents, &values.video, |row| {
                self.weight(owner, row, false)
            });
            audio.add(&source.audio_latents, &values.audio, |row| {
                self.weight(owner, row, true)
            });
        }
        let weights = |row: usize, mass: f64, audio: bool| {
            owners
                .clone()
                .filter(|&owner| span(&self.plan.windows[owner], audio).contains(&row))
                .map(|owner| self.weight(owner, row, audio) / mass)
                .sum()
        };
        let (video, video_overlap_rows, video_error) =
            video.normalized(|row, mass| weights(row, mass, false))?;
        let (audio, audio_overlap_rows, audio_error) =
            audio.normalized(|row, mass| weights(row, mass, true))?;
        Ok((
            LtxWindowLatents { video, audio },
            VideoWindowFusion {
                window: window.index,
                step: global_step(stage, index),
                video_overlap_rows,
                audio_overlap_rows,
                excluded_front_video_planes: 0,
                max_weight_sum_error: video_error.max(audio_error),
            },
        ))
    }

    fn owners(&self, target: &LtxWindow, audio: bool) -> Range<usize> {
        let range = span(target, audio);
        let first = self
            .plan
            .windows
            .partition_point(|window| span(window, audio).end <= range.start);
        let last = self
            .plan
            .windows
            .partition_point(|window| span(window, audio).start < range.end);
        first..last
    }

    fn weight(&self, owner: usize, row: usize, audio: bool) -> f64 {
        let windows = &self.plan.windows;
        let current = span(&windows[owner], audio);
        let left = owner.checked_sub(1).map_or(0, |index| {
            intersection(span(&windows[index], audio), current).len()
        });
        let right = windows
            .get(owner + 1)
            .map_or(0, |window| intersection(span(window, audio), current).len());
        raw_overlap_weight(
            row,
            current,
            left,
            right,
            self.plan.blend,
            self.plan.blend_strength,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn predict(
        &mut self,
        window: &LtxWindow,
        stage: LtxCarryStage,
        index: usize,
        phase: Phase,
        values: &LtxWindowLatents,
        clean_motion: Option<&LtxWindowLatents>,
        scene: Option<&[f32]>,
    ) -> Result<LtxWindowLatents> {
        check(self.cancel)?;
        let schedule = sigmas(stage);
        let plane = self.plan.geometry(window).video_plane_values(stage)?;
        let (held_video_latents, held_audio_latents) = clean_motion.map_or((0, 0), |values| {
            (
                values.video.len() / plane,
                values.audio.len() / LtxCarryGeometry::AUDIO_ROW_VALUES,
            )
        });
        let scene = scene
            .zip(self.plan.scene_rows[window.index])
            .map(|(video, target_row)| LtxWindowScene {
                video: video.to_vec(),
                target_row,
                strength: SCENE_STRENGTH,
            });
        let step = LtxWindowStep {
            stage,
            index,
            phase,
            sigma: schedule[index],
            next_sigma: schedule[index + 1],
            held_video_latents,
            held_audio_latents,
        };
        let prediction =
            self.backend
                .predict(window, &step, values, clean_motion, scene.as_ref())?;
        check(self.cancel)?;
        self.backend.verify_unchanged()?;
        if prediction.counts() != values.counts()
            || prediction
                .video
                .iter()
                .chain(&prediction.audio)
                .any(|v| !v.is_finite())
        {
            return Err(invalid(
                "backend prediction differs from finite native packed geometry",
            ));
        }
        let actual_motion = self.backend.applied_clean_motion();
        let actual_scene = self.backend.applied_scene_front(&step);
        if actual_motion != (held_video_latents, held_audio_latents)
            || actual_scene != scene.is_some()
        {
            return Err(invalid(
                "backend did not apply the resolved clean motion and scene conditions",
            ));
        }
        if !matches!(phase, Phase::Early | Phase::Blend) {
            self.run.auxiliary_evaluations += 1;
        }
        self.sink.evaluation(VideoWindowEvaluation {
            window: window.index,
            step: global_step(stage, index),
            phase,
            scene_front_applied: actual_scene,
            clean_motion_video_planes: actual_motion.0,
            clean_motion_audio_latents: actual_motion.1,
        })?;
        if let Some(observation) = self.backend.conditioning_observation(window) {
            self.sink.conditioning(window.index, &observation)?;
        }
        Ok(prediction)
    }

    fn initial(&self, window: &LtxWindow, stage: LtxCarryStage) -> Result<LtxWindowLatents> {
        let counts = self.plan.counts(window, stage)?;
        let widths = [
            self.plan.geometry(window).video_plane_values(stage)?,
            LtxCarryGeometry::AUDIO_ROW_VALUES,
        ];
        let generate = |stream: usize, start: usize| {
            let base = mix(window.seed ^ (((stage_index(stage) * 2 + stream) as u64) << 60));
            (0..counts[stream])
                .map(|i| {
                    normal(
                        mix(base ^ (start as u64 + i as u64 / widths[stream] as u64))
                            .wrapping_add(i as u64 % widths[stream] as u64),
                    )
                })
                .collect()
        };
        Ok(LtxWindowLatents {
            video: generate(0, window.video_latents.start),
            audio: generate(1, window.audio_latents.start),
        })
    }

    fn refine(&mut self, window: &LtxWindow, clean: LtxWindowLatents) -> Result<LtxWindowLatents> {
        check(self.cancel)?;
        let video = self.backend.upscale_video(window, &clean.video)?;
        self.backend.verify_unchanged()?;
        check(self.cancel)?;
        let stage = LtxCarryStage::Stage2;
        let mut noise = self.initial(window, stage)?;
        if [video.len(), clean.audio.len()] != noise.counts() {
            return Err(invalid(
                "spatial upsampling returned a non-native stage-two shape",
            ));
        }
        let sigma = sigmas(stage)[0];
        for (noise, clean) in noise
            .video
            .iter_mut()
            .zip(video)
            .chain(noise.audio.iter_mut().zip(clean.audio))
        {
            *noise = *noise * sigma + clean * (1.0 - sigma);
            if !noise.is_finite() {
                return Err(invalid("stage-two re-noise produced a nonfinite value"));
            }
        }
        Ok(noise)
    }

    fn copy_prior(
        &self,
        window: &LtxWindow,
        stage: LtxCarryStage,
        previous: Option<&WindowCheckpoint>,
        values: &mut LtxWindowLatents,
    ) -> Result<()> {
        let Some(previous) = previous else {
            return Ok(());
        };
        let source = &self.plan.windows[window.index - 1];
        let prior = self.load(previous)?;
        copy_rows(
            &source.video_latents,
            &window.video_latents,
            self.plan.geometry(window).video_plane_values(stage)?,
            &prior.video,
            &mut values.video,
        );
        copy_rows(
            &source.audio_latents,
            &window.audio_latents,
            LtxCarryGeometry::AUDIO_ROW_VALUES,
            &prior.audio,
            &mut values.audio,
        );
        Ok(())
    }

    fn emit(&mut self, window: &LtxWindow, values: &LtxWindowLatents, preview: bool) -> Result<()> {
        check(self.cancel)?;
        let LtxWindowDecoded { frames, mut audio } = self.backend.decode(window, values)?;
        check(self.cancel)?;
        self.backend.verify_unchanged()?;
        if frames.len() != window.frames
            || frames.iter().any(|frame| {
                frame.width != self.plan.width
                    || frame.height != self.plan.height
                    || frame.pixels.len()
                        != self.plan.width as usize * self.plan.height as usize * 3
            })
        {
            return Err(invalid(
                "decoded video is outside the physical window contract",
            ));
        }
        if audio.is_some() != self.plan.audio_enabled {
            return Err(invalid("native window did not honor its audio output mode"));
        }
        let owned = if preview {
            window.start_frame
                ..(window.start_frame + window.frames as u64).min(self.plan.total_frames)
        } else {
            window.output_frames.clone()
        };
        let frame_range = checked_index(owned.start - window.start_frame)?
            ..checked_index(owned.end - window.start_frame)?;
        let samples = pcm_boundary(owned.start, self.plan.fps, AUDIO_RATE)?
            ..pcm_boundary(owned.end, self.plan.fps, AUDIO_RATE)?;
        let mut pcm = &[][..];
        if let Some(track) = &mut audio {
            if track.sample_rate != AUDIO_RATE
                || track.samples.iter().any(|value| !value.is_finite())
            {
                return Err(invalid("native audio must be finite stereo at 48 kHz"));
            }
            let frame_origin = pcm_boundary(window.start_frame, self.plan.fps, AUDIO_RATE)?;
            let end = pcm_boundary(
                window.start_frame + window.frames as u64,
                self.plan.fps,
                AUDIO_RATE,
            )?;
            let latent_origin = window.audio_latents.start as u64 * u64::from(AUDIO_RATE / 25);
            let decoded_count = end
                .checked_sub(latent_origin)
                .ok_or_else(|| invalid("audio decoder origin is outside the physical window"))?;
            crate::ltx_continuity::fit_pcm(track, decoded_count)?;
            if latent_origin < frame_origin {
                let drop = checked_index((frame_origin - latent_origin) * 2)?;
                track.samples.drain(..drop);
            } else if latent_origin > frame_origin {
                let prefix = checked_index((latent_origin - frame_origin) * 2)?;
                let have = track.samples.len();
                track.samples.resize(have + prefix, 0.0);
                track.samples.copy_within(0..have, prefix);
                track.samples[..prefix].fill(0.0);
            }
            let left = checked_index((samples.start - frame_origin) * 2)?;
            let right = checked_index((samples.end - frame_origin) * 2)?;
            pcm = &track.samples[left..right];
        }
        let chunk = VideoWindowChunk {
            window: window.index,
            frame_start: owned.start,
            frames: &frames[frame_range],
            sample_start: if self.plan.audio_enabled {
                samples.start
            } else {
                0
            },
            audio: pcm,
            sample_rate: if self.plan.audio_enabled {
                AUDIO_RATE
            } else {
                0
            },
            channels: if self.plan.audio_enabled { 2 } else { 0 },
        };
        if preview {
            self.sink.preview(chunk)
        } else {
            self.sink.push(chunk)
        }
    }

    fn window_key(&self, window: &LtxWindow, stage: LtxCarryStage) -> [u8; 32] {
        digest(&[
            &self.base,
            &self.plan.keys[window.index],
            &[stage_index(stage) as u8],
            &(self.plan.handoff(stage) as u64).to_le_bytes(),
        ])
    }

    fn reuse(
        &mut self,
        slot: Slot,
        key: [u8; 32],
        counts: [usize; 2],
    ) -> Result<Option<WindowCheckpoint>> {
        check(self.cancel)?;
        let name = slot.name();
        let checkpoint = self.store.lookup(&name, key, counts)?;
        if checkpoint.is_some() {
            self.run.reused_checkpoints += 1;
        } else if self.require_reuse {
            return Err(invalid(&format!(
                "verified resume requires compatible checkpoint {name}"
            )));
        }
        Ok(checkpoint)
    }

    fn load(&self, checkpoint: &WindowCheckpoint) -> Result<LtxWindowLatents> {
        check(self.cancel)?;
        let [video, audio] = self.store.load(checkpoint)?;
        Ok(LtxWindowLatents { video, audio })
    }

    fn write(
        &mut self,
        slot: Slot,
        key: [u8; 32],
        counts: [usize; 2],
        values: &LtxWindowLatents,
    ) -> Result<WindowCheckpoint> {
        check(self.cancel)?;
        let checkpoint =
            self.store
                .write(&slot.name(), key, counts, [&values.video, &values.audio])?;
        self.run.written_checkpoints += 1;
        Ok(checkpoint)
    }
}

fn binding(checkpoint: Option<&WindowCheckpoint>) -> [u8; 32] {
    checkpoint.map_or([0; 32], WindowCheckpoint::binding)
}
fn span(window: &LtxWindow, audio: bool) -> &Range<usize> {
    if audio {
        &window.audio_latents
    } else {
        &window.video_latents
    }
}
fn global_step(stage: LtxCarryStage, index: usize) -> usize {
    stage_index(stage) * LTX_NATIVE_DISTILLED_STEPS as usize + index
}

fn advance(
    values: &mut LtxWindowLatents,
    prediction: &LtxWindowLatents,
    sigma: f32,
    next: f32,
) -> Result<()> {
    for (value, &clean) in values
        .video
        .iter_mut()
        .zip(&prediction.video)
        .chain(values.audio.iter_mut().zip(&prediction.audio))
    {
        *value = if next == 0.0 {
            clean
        } else {
            clean + next * (*value - clean) / sigma
        };
        if !value.is_finite() {
            return Err(invalid("Euler transition produced a nonfinite value"));
        }
    }
    Ok(())
}

fn copy_rows(
    source: &Range<usize>,
    target: &Range<usize>,
    width: usize,
    values: &[f32],
    out: &mut [f32],
) {
    let overlap = intersection(source, target);
    if !overlap.is_empty() {
        let from = (overlap.start - source.start) * width;
        let to = (overlap.start - target.start) * width;
        let count = overlap.len() * width;
        out[to..to + count].copy_from_slice(&values[from..from + count]);
    }
}

fn value_digest(values: &[f32]) -> [u8; 32] {
    let mut hash = Sha256::new();
    for value in values {
        hash.update(value.to_le_bytes());
    }
    hash.finalize().into()
}

fn normal(key: u64) -> f32 {
    let unit = |key| ((mix(key) >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    let a = unit(key);
    let b = unit(key ^ 0x9e37_79b9_7f4a_7c15);
    ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
}

fn check(cancel: &CancelFlag) -> Result<()> {
    if cancel.is_cancelled() {
        Err(Error::Canceled)
    } else {
        Ok(())
    }
}
