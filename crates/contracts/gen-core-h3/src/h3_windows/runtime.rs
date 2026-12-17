use std::borrow::Cow;

use gen_core::h3_protection::{H3SceneFrame, H3SceneSource};
use gen_core::video_windows::{
    VideoWindowChunk, VideoWindowCleanOrigin, VideoWindowEvaluation, VideoWindowFusion,
    VideoWindowRequest, VideoWindowRun, VideoWindowSink, VideoWindowStatus,
};
use gen_core::{CancelFlag, Error, Result};
use sha2::{Digest, Sha256};

use super::store::{Checkpoint, Slot, Store, StoreLayout};
use super::{
    digest, intersection, invalid, sample_span, units, H3CarryGeometry, H3Window, H3WindowBackend,
    H3WindowLatents, H3WindowPhase, H3WindowPlan, H3WindowScene, AUDIO_RATE,
};

/// Run a synchronized out-of-core H3 timeline. The provider owns one active native
/// evaluation or decoder. This driver owns overlap, the Euler trajectory and checkpoints.
pub fn run_windows(
    plan: &H3WindowPlan,
    job: &VideoWindowRequest,
    checkpoint_identity: [u8; 32],
    backend: &mut dyn H3WindowBackend,
    sink: &mut dyn VideoWindowSink,
    cancel: &CancelFlag,
) -> Result<VideoWindowRun> {
    check_cancel(cancel)?;
    if plan.job_digest != super::job_digest(job) {
        return Err(invalid(
            "window execution parameters differ from the validated plan",
        ));
    }
    plan.validate_pause(job)?;
    let geometry = plan
        .windows
        .iter()
        .map(|window| {
            let geometry = backend.geometry(window)?;
            if geometry.frames != window.frames {
                return Err(invalid(
                    "backend packed geometry disagrees with its physical window",
                ));
            }
            crate::h3_memory::validate_request_geometry(
                geometry.width,
                geometry.height,
                geometry.frames as u64,
                1,
            )?;
            Ok(geometry)
        })
        .collect::<Result<Vec<_>>>()?;
    let native = geometry[0];
    for shape in &geometry {
        if (H3CarryGeometry {
            frames: native.frames,
            ..*shape
        }) != native
        {
            return Err(invalid(
                "physical windows have incompatible packed video or audio geometry",
            ));
        }
    }
    let allowance = plan.memory_allowance(native)?;
    let extra_workspace = backend.extra_workspace_bytes()?;
    let checkpoint_bytes = allowance
        .checkpoint_bytes
        .checked_add(extra_workspace)
        .ok_or_else(|| invalid("combined checkpoint estimate overflows"))?;
    if job
        .checkpoint_byte_limit
        .is_some_and(|limit| limit < checkpoint_bytes)
    {
        return Err(invalid(
            "checkpoint estimate exceeds the job's storage reserve",
        ));
    }
    backend.verify_unchanged()?;
    let initial_scene = selected_scene(
        plan,
        native,
        backend
            .carry_weights_identity()
            .unwrap_or(checkpoint_identity),
    )?;
    let widths = plan
        .windows
        .iter()
        .zip(&geometry)
        .map(|(window, &shape)| counts(window, shape))
        .collect::<Result<Vec<_>>>()?;
    let context_counts = plan
        .windows
        .iter()
        .skip(1)
        .map(|successor| plan.motion_counts(successor, native))
        .collect::<Result<Vec<_>>>()?;
    let layout = StoreLayout {
        counts: &widths,
        handoff: plan.handoff_step,
        evaluations: plan.schedule.num_evals(),
        context_counts: &context_counts,
        scene_values: if needs_bootstrap_scene(plan) && initial_scene.is_none() {
            Some(units(native)?[0] * 2)
        } else {
            None
        },
    };
    let store = Store::open(
        &job.workspace,
        &layout,
        job.checkpoint_byte_limit
            .map(|limit| limit - extra_workspace),
        job.require_resume_after_blend_step.is_some(),
    )?;
    backend.begin(store.workspace())?;
    let geometry_bytes =
        serde_json::to_vec(&native).map_err(|error| invalid(&error.to_string()))?;
    let schedule = format!("{:?}", plan.schedule);
    let base = digest(&[
        b"h3-window-trajectory-v3",
        &checkpoint_identity,
        &plan.input_digest,
        &geometry_bytes,
        schedule.as_bytes(),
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
        sample_frames: sample_span(0, plan.total_frames, AUDIO_RATE)?,
    };
    Runner {
        plan,
        job,
        native,
        geometry,
        base,
        store,
        backend,
        sink,
        cancel,
        run,
        scene: initial_scene,
        require_reuse: job.require_resume_after_blend_step.is_some(),
    }
    .execute()
}

struct Runner<'a> {
    plan: &'a H3WindowPlan,
    job: &'a VideoWindowRequest,
    native: H3CarryGeometry,
    geometry: Vec<H3CarryGeometry>,
    base: [u8; 32],
    store: Store,
    backend: &'a mut dyn H3WindowBackend,
    sink: &'a mut dyn VideoWindowSink,
    cancel: &'a CancelFlag,
    run: VideoWindowRun,
    scene: Option<(H3WindowScene, [u8; 32])>,
    require_reuse: bool,
}

impl Runner<'_> {
    fn execute(mut self) -> Result<VideoWindowRun> {
        let mut handoffs = Vec::with_capacity(self.plan.windows.len());
        let mut previous = Vec::new();
        let mut previous_motion = None;
        for window in &self.plan.windows {
            let early = self.early_window(window, &previous, previous_motion)?;
            let handoff = *early
                .last()
                .expect("early trajectory includes initial state");
            handoffs.push(handoff);
            previous = early;
            self.run.early_windows += 1;
            self.sink.checkpoint(&self.run)?;
            check_cancel(self.cancel)?;
            let pause = self.job.pause_after_window == Some(window.index);
            if pause && !self.job.preview_on_pause {
                return Ok(self.run);
            }
            previous_motion = self.prepare_clean_context(window, handoff, pause)?;
            if pause {
                return Ok(self.run);
            }
        }

        let mut current = handoffs;
        for index in self.plan.handoff_step..self.plan.schedule.num_evals() {
            // No snapshot from this evaluation is advanced until every velocity is sealed
            // from the same prior sweep. Checkpoint slots enforce distinct generations.
            let predictions = self.predict_sweep(index, &current)?;
            current = self.blend_sweep(index, &current, &predictions)?;
            self.run.blend_steps += 1;
            if self.job.require_resume_after_blend_step == Some(self.run.blend_steps) {
                self.require_reuse = false;
            }
            self.sink.checkpoint(&self.run)?;
            check_cancel(self.cancel)?;
            if self.job.pause_after_blend_step == Some(self.run.blend_steps) {
                return Ok(self.run);
            }
        }
        for (window, state) in self.plan.windows.iter().zip(current) {
            let latents = self.store.load(state)?;
            self.emit(window, &latents, false)?;
        }
        self.backend.verify_unchanged()?;
        check_cancel(self.cancel)?;
        self.run.status = VideoWindowStatus::Complete;
        self.sink.complete(&self.run)?;
        Ok(self.run)
    }

    fn early_window(
        &mut self,
        window: &H3Window,
        previous: &[Checkpoint],
        motion: Option<Checkpoint>,
    ) -> Result<Vec<Checkpoint>> {
        let native = self.geometry[window.index];
        let counts = counts(window, native)?;
        let window_key = self.window_key(window);
        let mut chain = Vec::with_capacity(self.plan.handoff_step + 1);
        let index = 0;
        let slot = Slot::Early(window.index, index);
        let none = [0; 32];
        let prev_zero = previous.first().map_or(none, Checkpoint::binding);
        let key = digest(&[&window_key, b"initial", &prev_zero]);
        let initial = match self.reuse(slot, key, counts)? {
            Some(initial) => initial,
            None => {
                let mut latents = self.plan.initial_latents(window, native)?;
                self.restore_previous(window, previous.first().copied(), &mut latents)?;
                self.write(slot, key, counts, &latents)?
            }
        };
        chain.push(initial);
        let motion_key = motion.as_ref().map_or(none, Checkpoint::binding);
        let mut clean_motion = None;
        for index in 0..self.plan.handoff_step {
            check_cancel(self.cancel)?;
            let source = chain[index];
            let scene_key = self
                .scene
                .as_ref()
                .map_or(none, |(_, fingerprint)| *fingerprint);
            let previous_next = previous.get(index + 1).copied();
            let previous_key = previous_next.as_ref().map_or(none, Checkpoint::binding);
            let slot = Slot::Early(window.index, index + 1);
            let key = digest(&[
                b"early",
                &window_key,
                &index.to_le_bytes(),
                &source.binding(),
                &previous_key,
                &scene_key,
                &motion_key,
            ]);
            let next = match self.reuse(slot, key, counts)? {
                Some(next) => next,
                None => {
                    let mut latents = self.store.load(source)?;
                    let step = self.plan.step(window, index, H3WindowPhase::Early);
                    if clean_motion.is_none() {
                        clean_motion = motion.map(|slot| self.store.load(slot)).transpose()?;
                    }
                    let predicted = self.predict(window, &step, &latents, clean_motion.as_ref())?;
                    self.advance(index, &mut latents, &predicted)?;
                    self.restore_previous(window, previous_next, &mut latents)?;
                    self.write(slot, key, counts, &latents)?
                }
            };
            chain.push(next);
        }
        Ok(chain)
    }

    fn restore_previous(
        &self,
        window: &H3Window,
        previous: Option<Checkpoint>,
        latents: &mut H3WindowLatents,
    ) -> Result<()> {
        if let Some(previous) = previous {
            let source = self.store.load(previous)?;
            let prior = &self.plan.windows[window.index - 1];
            let width = units(self.native)?[0];
            copy_overlap(
                &prior.video_latents,
                &window.video_latents,
                1,
                width,
                &source.video,
                &mut latents.video,
            );
            copy_overlap(
                &prior.audio_latents,
                &window.audio_latents,
                self.native.audio_channels,
                self.native.audio_features,
                &source.audio,
                &mut latents.audio,
            );
        }
        Ok(())
    }

    fn prepare_clean_context(
        &mut self,
        window: &H3Window,
        handoff: Checkpoint,
        preview: bool,
    ) -> Result<Option<Checkpoint>> {
        let bootstrap =
            window.index == 0 && needs_bootstrap_scene(self.plan) && self.scene.is_none();
        let [video_width, _] = units(self.native)?;
        let scene_slot = Slot::Scene;
        let scene_counts = [video_width * 2, 0];
        let scene_key = digest(&[b"clean-scene-v2", &self.base, &handoff.binding()]);
        let scene = if bootstrap {
            self.reuse(scene_slot, scene_key, scene_counts)?
        } else {
            None
        };
        let successor = self.plan.windows.get(window.index + 1);
        let context_slot = Slot::Context(window.index);
        let context = successor
            .map(|successor| -> Result<_> {
                let counts = self.plan.motion_counts(successor, self.native)?;
                let key = digest(&[
                    b"clean-motion-v1",
                    &handoff.binding(),
                    &successor.video_latents.start.to_le_bytes(),
                    &successor.audio_latents.start.to_le_bytes(),
                ]);
                Ok((key, counts, self.reuse(context_slot, key, counts)?))
            })
            .transpose()?;
        let clean = if preview
            || (bootstrap && scene.is_none())
            || context.is_some_and(|(_, _, slot)| slot.is_none())
        {
            let phase = if preview {
                H3WindowPhase::Preview
            } else if bootstrap {
                H3WindowPhase::Scene
            } else {
                H3WindowPhase::Context
            };
            Some(self.finish_local(window, handoff, phase)?)
        } else {
            None
        };
        if bootstrap {
            let checkpoint = if let Some(checkpoint) = scene {
                checkpoint
            } else {
                let clean = clean.as_ref().expect("clean scene was prepared");
                let tail = &clean.video[clean.video.len() - video_width..];
                let rows = H3WindowLatents {
                    video: [&clean.video[..video_width], tail].concat(),
                    audio: Vec::new(),
                };
                self.write(scene_slot, scene_key, scene_counts, &rows)?
            };
            let mut state = self.store.load(checkpoint)?;
            let tail = state.video.split_off(video_width);
            self.scene = Some((
                H3WindowScene {
                    origin: state.video,
                    tail,
                },
                checkpoint.binding(),
            ));
        }
        let motion = if let Some((key, counts, cached)) = context {
            Some(if let Some(checkpoint) = cached {
                checkpoint
            } else {
                let next = successor.expect("clean context has a successor");
                let clean = clean.as_ref().expect("clean motion was prepared");
                let video_span = intersection(&window.video_latents, &next.video_latents);
                let audio_span = intersection(&window.audio_latents, &next.audio_latents);
                let mut rows = H3WindowLatents {
                    video: vec![0.0; counts[0]],
                    audio: vec![0.0; counts[1]],
                };
                copy_overlap(
                    &window.video_latents,
                    &video_span,
                    1,
                    video_width,
                    &clean.video,
                    &mut rows.video,
                );
                copy_overlap(
                    &window.audio_latents,
                    &audio_span,
                    self.native.audio_channels,
                    self.native.audio_features,
                    &clean.audio,
                    &mut rows.audio,
                );
                self.write(context_slot, key, counts, &rows)?
            })
        } else {
            None
        };
        if preview {
            self.emit(window, clean.as_ref().expect("preview was prepared"), true)?;
        }
        Ok(motion)
    }

    fn finish_local(
        &mut self,
        window: &H3Window,
        handoff: Checkpoint,
        phase: H3WindowPhase,
    ) -> Result<H3WindowLatents> {
        let mut latents = self.store.load(handoff)?;
        for index in self.plan.handoff_step..self.plan.schedule.num_evals() {
            check_cancel(self.cancel)?;
            let step = self.plan.step(window, index, phase);
            let predicted = self.predict(window, &step, &latents, None)?;
            self.advance(index, &mut latents, &predicted)?;
        }
        Ok(latents)
    }

    fn predict_sweep(&mut self, index: usize, current: &[Checkpoint]) -> Result<Vec<Checkpoint>> {
        let mut predictions = Vec::with_capacity(current.len());
        let scene_key = self
            .scene
            .as_ref()
            .map_or([0; 32], |(_, fingerprint)| *fingerprint);
        for (window, state) in self.plan.windows.iter().zip(current) {
            check_cancel(self.cancel)?;
            let slot = Slot::Prediction(window.index, index);
            let key = digest(&[
                b"velocity",
                &self.window_key(window),
                &index.to_le_bytes(),
                &state.binding(),
                &scene_key,
            ]);
            let prediction = match self.reuse(slot, key, state.counts)? {
                Some(prediction) => prediction,
                None => {
                    let latents = self.store.load(*state)?;
                    let step = self.plan.step(window, index, H3WindowPhase::Blend);
                    let velocity = self.predict(window, &step, &latents, None)?;
                    self.write(slot, key, state.counts, &velocity)?
                }
            };
            predictions.push(prediction);
        }
        Ok(predictions)
    }

    fn blend_sweep(
        &mut self,
        index: usize,
        current: &[Checkpoint],
        predictions: &[Checkpoint],
    ) -> Result<Vec<Checkpoint>> {
        let mut next = Vec::with_capacity(current.len());
        for (window, state) in self.plan.windows.iter().zip(current) {
            check_cancel(self.cancel)?;
            let video = self.plan.owners(window.video_latents.clone(), false);
            let audio = self.plan.owners(window.audio_latents.clone(), true);
            let relevant = video.start.min(audio.start)..video.end.max(audio.end);
            let mut neighbors = Vec::with_capacity(relevant.len() * 32);
            for neighbor in relevant.clone() {
                neighbors.extend_from_slice(&predictions[neighbor].binding());
                // Edge ramps may change when a later input extends the last window.
                neighbors.extend_from_slice(&self.plan.weight_digest(neighbor));
            }
            let slot = Slot::Blended(window.index, index + 1);
            let key = digest(&[
                b"synchronized-blend",
                &state.binding(),
                &neighbors,
                &index.to_le_bytes(),
                &[self.plan.blend as u8],
                &self.plan.blend_strength.to_le_bytes(),
            ]);
            let checkpoint = match self.reuse(slot, key, state.counts)? {
                Some(checkpoint) => checkpoint,
                None => {
                    let mut latents = self.store.load(*state)?;
                    let (velocity, observed) =
                        self.fused_velocity(window, index, predictions, relevant)?;
                    self.advance(index, &mut latents, &velocity)?;
                    if let Some(origin) = self.clean_first_origin(window, index) {
                        latents.video[..origin.len()].copy_from_slice(origin);
                    }
                    let saved = self.write(slot, key, state.counts, &latents)?;
                    self.sink.fusion(observed)?;
                    saved
                }
            };
            next.push(checkpoint);
        }
        Ok(next)
    }

    fn fused_velocity(
        &self,
        target: &H3Window,
        index: usize,
        predictions: &[Checkpoint],
        relevant: Range<usize>,
    ) -> Result<(H3WindowLatents, VideoWindowFusion)> {
        let [video_width, _] = units(self.native)?;
        let mut video = Accumulator::new(target.video_latents.clone(), video_width, 1)?;
        let mut audio = Accumulator::new(
            target.audio_latents.clone(),
            self.native.audio_features,
            self.native.audio_channels,
        )?;
        let video_weight = |owner: usize, row: usize| {
            if self.front_excluded(owner, row, index) {
                0.0
            } else {
                self.plan.weight(owner, row, false)
            }
        };
        let mut excluded = 0;
        for neighbor in relevant {
            check_cancel(self.cancel)?;
            let window = &self.plan.windows[neighbor];
            let values = self.store.load(predictions[neighbor])?;
            let first = window.video_latents.start;
            excluded += usize::from(
                target.video_latents.contains(&first)
                    && self.front_excluded(neighbor, first, index),
            );
            video.add(&window.video_latents, &values.video, |row| {
                video_weight(neighbor, row)
            });
            audio.add(&window.audio_latents, &values.audio, |row| {
                self.plan.weight(neighbor, row, true)
            });
        }
        let (video, video_overlap_rows, video_error) =
            video.normalized(self.plan, false, video_weight)?;
        let (audio, audio_overlap_rows, audio_error) =
            audio.normalized(self.plan, true, |owner, row| {
                self.plan.weight(owner, row, true)
            })?;
        Ok((
            H3WindowLatents { video, audio },
            VideoWindowFusion {
                window: target.index,
                step: index,
                video_overlap_rows,
                audio_overlap_rows,
                excluded_front_video_planes: excluded,
                max_weight_sum_error: video_error.max(audio_error),
            },
        ))
    }

    fn front_excluded(&self, owner: usize, row: usize, step: usize) -> bool {
        owner != 0
            && row == self.plan.windows[owner].video_latents.start
            && self.scene.is_some()
            && self.plan.front_active(step)
    }

    fn clean_first_origin(&self, window: &H3Window, step: usize) -> Option<&[f32]> {
        if window.index == 0 && self.plan.pins_first_scene_origin() && self.plan.front_active(step)
        {
            self.scene
                .as_ref()
                .map(|(scene, _)| scene.origin.as_slice())
        } else {
            None
        }
    }

    fn predict(
        &mut self,
        window: &H3Window,
        step: &super::H3WindowStep,
        latents: &H3WindowLatents,
        clean_motion: Option<&H3WindowLatents>,
    ) -> Result<H3WindowLatents> {
        let trajectory = matches!(step.phase, H3WindowPhase::Early | H3WindowPhase::Blend);
        let front = trajectory && self.scene.is_some() && self.plan.front_active(step.index);
        let mut velocity = self.native_predict(window, step, latents, clean_motion, front)?;
        if front {
            let width = units(self.native)?[0];
            let first = velocity
                .video
                .get_mut(..width)
                .ok_or_else(|| invalid("native front velocity has incompatible video rows"))?;
            if window.index == 0 && self.clean_first_origin(window, step.index).is_none() {
                // The clean substitute still conditions every other row. A second evaluation
                // obtains the genuine first row for a temporary Tail or external front source.
                let repair = self
                    .plan
                    .step(window, step.index, H3WindowPhase::FrontTarget);
                let genuine = self.native_predict(window, &repair, latents, None, false)?;
                first.copy_from_slice(genuine.video.get(..width).ok_or_else(|| {
                    invalid("native front correction has incompatible video rows")
                })?);
            } else {
                // Either the immutable source is pinned, or a genuine overlapping owner
                // supplies this row. Never persist an untrustworthy clean-class velocity.
                first.fill(0.0);
            }
        }
        Ok(velocity)
    }

    fn native_predict(
        &mut self,
        window: &H3Window,
        step: &super::H3WindowStep,
        latents: &H3WindowLatents,
        clean_motion: Option<&H3WindowLatents>,
        front: bool,
    ) -> Result<H3WindowLatents> {
        let scene = if matches!(
            step.phase,
            H3WindowPhase::Early | H3WindowPhase::Blend | H3WindowPhase::FrontTarget
        ) {
            self.scene.as_ref().map(|(scene, _)| scene)
        } else {
            None
        };
        let velocity = self
            .backend
            .predict(window, step, latents, scene, clean_motion)?;
        self.backend.verify_unchanged()?;
        let applied_front = self.backend.applied_scene_front(step.index);
        let applied_motion = self.backend.applied_clean_motion();
        let expected_motion = if clean_motion.is_some() {
            (step.held_video_latents, step.held_audio_latents)
        } else {
            (0, 0)
        };
        if applied_front != front || applied_motion != expected_motion {
            return Err(invalid(
                "native model view did not apply the planned scene or clean AV motion",
            ));
        }
        if !matches!(step.phase, H3WindowPhase::Early | H3WindowPhase::Blend) {
            self.run.auxiliary_evaluations += 1;
        }
        if let Some(actual) = self.backend.conditioning_observation() {
            self.sink.conditioning(window.index, actual)?;
        }
        self.sink.evaluation(VideoWindowEvaluation {
            window: window.index,
            step: step.index,
            phase: step.phase,
            scene_front_applied: applied_front,
            clean_motion_video_planes: applied_motion.0,
            clean_motion_audio_latents: applied_motion.1,
        })?;
        check_cancel(self.cancel)?;
        Ok(velocity)
    }

    fn advance(
        &self,
        index: usize,
        state: &mut H3WindowLatents,
        velocity: &H3WindowLatents,
    ) -> Result<()> {
        let video = self.plan.schedule.video().euler_coefficients(index)?;
        let audio = self.plan.schedule.audio().euler_coefficients(index)?;
        euler(&mut state.video, &velocity.video, video)?;
        euler(&mut state.audio, &velocity.audio, audio)
    }

    fn emit(&mut self, window: &H3Window, state: &H3WindowLatents, preview: bool) -> Result<()> {
        check_cancel(self.cancel)?;
        let last_step = self.plan.schedule.num_evals() - 1;
        let first = if preview {
            None
        } else {
            self.clean_first_origin(window, last_step)
                .map(|origin| {
                    let actual = &state.video[..origin.len()];
                    let hash = |plane: &[f32]| {
                        let mut hash = Sha256::new();
                        for value in plane {
                            hash.update(value.to_le_bytes());
                        }
                        <[u8; 32]>::from(hash.finalize())
                    };
                    let bootstrap_sha256 = hash(origin);
                    let decode_input_sha256 = hash(actual);
                    if bootstrap_sha256 != decode_input_sha256 {
                        return Err(invalid(
                            "first decoded video plane differs from the inherited clean origin",
                        ));
                    }
                    Ok(VideoWindowCleanOrigin {
                        bootstrap_sha256,
                        decode_input_sha256,
                    })
                })
                .transpose()?
        };
        let decoded = self.backend.decode(window, state)?;
        check_cancel(self.cancel)?;
        if let Some(observed) = first {
            self.sink.clean_origin(observed)?;
        }
        if decoded.frames.len() != window.frames
            || decoded.frames.iter().any(|frame| {
                frame.width != self.native.width
                    || frame.height != self.native.height
                    || frame.pixels.len() != frame.width as usize * frame.height as usize * 3
            })
        {
            return Err(invalid(
                "native decoder returned incompatible physical frames",
            ));
        }
        let audio = decoded.audio;
        let channels = self.native.audio_channels;
        let physical = window.decoder_audio_samples(AUDIO_RATE)?;
        if audio.sample_rate != AUDIO_RATE
            || usize::from(audio.channels) != channels
            || audio.samples.len() != physical * channels
            || audio.samples.iter().any(|value| !value.is_finite())
        {
            return Err(invalid("native decoder returned incompatible physical PCM"));
        }
        let retain = if preview {
            window.start_frame
                ..(window.start_frame + window.frames as u64).min(self.plan.total_frames)
        } else {
            window.output_frames.clone()
        };
        let first = usize::try_from(retain.start - window.start_frame)
            .map_err(|_| invalid("first retained video frame overflows"))?;
        let last = usize::try_from(retain.end - window.start_frame)
            .map_err(|_| invalid("last retained video frame overflows"))?;
        let sample_start = sample_span(0, retain.start, AUDIO_RATE)?;
        let sample_end = sample_span(0, retain.end, AUDIO_RATE)?;
        let aligned = aligned_pcm(
            &audio.samples,
            channels,
            window.decoder_audio_origin(AUDIO_RATE)?,
            sample_start..sample_end,
        )?;
        let chunk = VideoWindowChunk {
            window: window.index,
            frame_start: retain.start,
            frames: &decoded.frames[first..last],
            sample_start,
            audio: &aligned,
            sample_rate: AUDIO_RATE,
            channels: audio.channels,
        };
        if preview {
            self.sink.preview(chunk)?
        } else {
            self.sink.push(chunk)?
        }
        Ok(())
    }

    fn window_key(&self, window: &H3Window) -> [u8; 32] {
        // Native media is rebased at the first window's model-view clock even when a later
        // prompt has a different token count. A first prompt edit is an input to all windows.
        digest(&[
            &self.base,
            &window.index.to_le_bytes(),
            &window.start_frame.to_le_bytes(),
            &window.frames.to_le_bytes(),
            &window.seed.to_le_bytes(),
            window.prompt.as_bytes(),
            &self.plan.attachment_keys[window.index],
            &self.plan.attachment_keys[0],
            self.plan.windows[0].prompt.as_bytes(),
        ])
    }

    fn reuse(
        &mut self,
        slot: Slot,
        key: [u8; 32],
        counts: [usize; 2],
    ) -> Result<Option<Checkpoint>> {
        let existing = self.store.lookup(slot, key, counts)?;
        if self.require_reuse && existing.is_none() {
            return Err(invalid(&format!(
                "required recovery checkpoint is missing, corrupt or incompatible: {slot:?}"
            )));
        }
        self.run.reused_checkpoints += usize::from(existing.is_some());
        Ok(existing)
    }

    fn write(
        &mut self,
        slot: Slot,
        key: [u8; 32],
        counts: [usize; 2],
        latents: &H3WindowLatents,
    ) -> Result<Checkpoint> {
        check_cancel(self.cancel)?;
        let checkpoint = self.store.write(slot, key, counts, latents)?;
        self.run.written_checkpoints += 1;
        Ok(checkpoint)
    }
}

use std::ops::Range;

impl H3WindowPlan {
    fn weight_digest(&self, index: usize) -> [u8; 32] {
        let first = index.saturating_sub(1);
        let end = (index + 2).min(self.windows.len());
        let mut shape = Vec::with_capacity(3 * 4 * 8);
        for window in &self.windows[first..end] {
            for bound in [
                window.video_latents.start,
                window.video_latents.end,
                window.audio_latents.start,
                window.audio_latents.end,
            ] {
                shape.extend_from_slice(&(bound as u64).to_le_bytes());
            }
        }
        digest(&[&shape])
    }
}

struct Accumulator {
    span: Range<usize>,
    width: usize,
    channels: usize,
    sums: Vec<f64>,
    masses: Vec<f64>,
    owners: Vec<usize>,
}

impl Accumulator {
    fn new(span: Range<usize>, width: usize, channels: usize) -> Result<Self> {
        let count = span
            .len()
            .checked_mul(width)
            .and_then(|values| values.checked_mul(channels))
            .ok_or_else(|| invalid("fusion window allocation overflows"))?;
        let len = span.len();
        Ok(Self {
            span,
            width,
            channels,
            sums: vec![0.0; count],
            masses: vec![0.0; len],
            owners: vec![0; len],
        })
    }

    fn add(&mut self, source_span: &Range<usize>, input: &[f32], weight: impl Fn(usize) -> f64) {
        if self.channels == 0 {
            return;
        }
        for global in intersection(source_span, &self.span) {
            let local = global - self.span.start;
            let source = global - source_span.start;
            let mass = weight(global);
            if mass == 0.0 {
                continue;
            }
            self.masses[local] += mass;
            self.owners[local] += 1;
            for channel in 0..self.channels {
                let output_base = (channel * self.span.len() + local) * self.width;
                let source_base = (channel * source_span.len() + source) * self.width;
                for channel_value in 0..self.width {
                    self.sums[output_base + channel_value] +=
                        f64::from(input[source_base + channel_value]) * mass;
                }
            }
        }
    }

    fn normalized(
        self,
        plan: &H3WindowPlan,
        audio: bool,
        weight: impl Fn(usize, usize) -> f64,
    ) -> Result<(Vec<f32>, usize, f64)> {
        if self.channels == 0 {
            return Ok((Vec::new(), 0, 0.0));
        }
        let mut max_error = 0.0f64;
        let mut shared = 0;
        for (local, &mass) in self.masses.iter().enumerate() {
            if !mass.is_finite() || mass <= 0.0 {
                return Err(invalid("overlap fusion left a global latent row uncovered"));
            }
            if self.owners[local] > 1 {
                shared += 1;
                let row = self.span.start + local;
                let sum = plan
                    .owners(row..row + 1, audio)
                    .map(|owner| weight(owner, row) / mass)
                    .sum::<f64>();
                max_error = max_error.max((1.0 - sum).abs());
            }
        }
        let values = self
            .sums
            .into_iter()
            .enumerate()
            .map(|(index, value)| {
                (value / self.masses[(index / self.width) % self.span.len()]) as f32
            })
            .collect();
        Ok((values, shared, max_error))
    }
}

fn copy_overlap(
    source_span: &Range<usize>,
    target_span: &Range<usize>,
    channels: usize,
    width: usize,
    source: &[f32],
    target: &mut [f32],
) {
    let shared = intersection(source_span, target_span);
    if shared.is_empty() {
        return;
    }
    for channel in 0..channels {
        let first = (channel * source_span.len() + shared.start - source_span.start) * width;
        let dest = (channel * target_span.len() + shared.start - target_span.start) * width;
        let count = shared.len() * width;
        target[dest..dest + count].copy_from_slice(&source[first..first + count]);
    }
}

fn euler(values: &mut [f32], velocity: &[f32], (sigma, ratio): (f32, f32)) -> Result<()> {
    if values.len() != velocity.len() {
        return Err(invalid(
            "native velocity shape differs from the current latent window",
        ));
    }
    // Identical two-term Euler expression, timestep round-trip, and data-ward velocity
    // convention as the native H3 drivers use for an ordinary clip.
    for (value, &rate) in values.iter_mut().zip(velocity) {
        let clean = *value + sigma * rate;
        *value = ratio * *value + (1.0 - ratio) * clean;
        if !value.is_finite() {
            return Err(invalid(
                "native velocity produced a nonfinite fused trajectory",
            ));
        }
    }
    Ok(())
}

pub(super) fn aligned_pcm(
    samples: &[f32],
    channels: usize,
    origin: u64,
    absolute: Range<u64>,
) -> Result<Cow<'_, [f32]>> {
    let values = |frames: u64| {
        usize::try_from(frames)
            .ok()
            .and_then(|frames| frames.checked_mul(channels))
            .ok_or_else(|| invalid("absolute PCM interval exceeds local limits"))
    };
    let desired = absolute
        .end
        .checked_sub(absolute.start)
        .ok_or_else(|| invalid("absolute PCM interval is reversed"))?;
    let start = values(absolute.start.saturating_sub(origin))?;
    let end = values(absolute.end.saturating_sub(origin))?;
    let present = samples
        .get(start..end)
        .ok_or_else(|| invalid("decoded PCM falls short of the absolute window end"))?;
    let missing = values(desired)? - present.len();
    if missing == 0 {
        Ok(Cow::Borrowed(present))
    } else {
        let mut aligned = Vec::with_capacity(missing + present.len());
        aligned.resize(missing, 0.0);
        aligned.extend_from_slice(present);
        Ok(Cow::Owned(aligned))
    }
}

fn counts(window: &H3Window, geometry: H3CarryGeometry) -> Result<[usize; 2]> {
    let [video, audio] = units(geometry)?;
    Ok([
        window
            .video_latents
            .len()
            .checked_mul(video)
            .ok_or_else(|| invalid("video checkpoint length overflows"))?,
        window
            .audio_latents
            .len()
            .checked_mul(audio)
            .ok_or_else(|| invalid("audio checkpoint length overflows"))?,
    ])
}

fn needs_bootstrap_scene(plan: &H3WindowPlan) -> bool {
    plan.protection
        .as_ref()
        .is_some_and(|p| p.front.is_some() || p.trailing.is_some())
}

fn selected_scene(
    plan: &H3WindowPlan,
    native: H3CarryGeometry,
    weights: [u8; 32],
) -> Result<Option<(H3WindowScene, [u8; 32])>> {
    let Some(protection) = plan.protection.as_ref() else {
        return Ok(None);
    };
    let H3SceneSource::Replace(state) = &protection.scene else {
        return Ok(None);
    };
    let source = state.metadata().geometry;
    if (
        source.width,
        source.height,
        source.video_rows_per_latent,
        source.video_features,
    ) != (
        native.width,
        native.height,
        native.video_rows_per_latent,
        native.video_features,
    ) || state.metadata().weights != weights
        || state.metadata().checkpoint != plan.checkpoint
    {
        return Err(invalid(
            "selected scene uses incompatible native geometry or weights",
        ));
    }
    let tail = match state.scene_tail() {
        Some(rows) => rows,
        None if state.metadata().scene.is_none() && state.metadata().parent.is_none() => {
            state.last_video_plane()
        }
        None if [protection.front, protection.trailing]
            .into_iter()
            .flatten()
            .any(|anchor| anchor.frame == H3SceneFrame::Tail) =>
        {
            return Err(invalid("selected scene is missing its original tail"));
        }
        None => state.scene_origin(),
    };
    Ok(Some((
        H3WindowScene {
            origin: state.scene_origin().to_vec(),
            tail: tail.to_vec(),
        },
        state.digest(),
    )))
}

fn check_cancel(cancel: &CancelFlag) -> Result<()> {
    if cancel.is_cancelled() {
        Err(Error::Canceled)
    } else {
        Ok(())
    }
}
