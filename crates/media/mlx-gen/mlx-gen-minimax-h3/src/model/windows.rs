//! Native MLX conditioning, prediction and decode for the shared H3 timeline sampler.

use std::collections::BTreeMap;
use std::path::PathBuf;

use gen_core_h3::h3_continuity::{seal_weights_with_sources, H3CarryWeightSeal};
use gen_core_h3::h3_task::H3TaskResolution;
use gen_core_h3::h3_windows::{
    run_windows, H3Window, H3WindowBackend, H3WindowDecoded, H3WindowLatents, H3WindowPhase,
    H3WindowPlan, H3WindowScene, H3WindowStep,
};
use mlx_gen::gen_core::h3_continuity::H3CarryGeometry;
use mlx_gen::gen_core::video_windows::{VideoWindowRequest, VideoWindowRun, VideoWindowSink};
use mlx_gen::gen_core::{Error as GenError, Result as GenResult};
use mlx_rs::{Array, Dtype};
use sha2::{Digest, Sha256};

use super::generate::{PreparedVideoConditioning, VideoLayout};
use super::*;
use crate::denoise::PackedLayout;
use crate::dit::adaln::TimestepSchedule;
use crate::drivers::{predict_joint_step, MlxH3AvState};
use crate::pipeline::{
    fit_audio_to_sample_count, prepend_condition_audio_rows, unpack_generated_latents,
};

impl MiniMaxH3 {
    pub(super) fn generate_windows(
        &self,
        req: &GenerationRequest,
        job: &VideoWindowRequest,
        sink: &mut dyn VideoWindowSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> GenResult<VideoWindowRun> {
        let plan = H3WindowPlan::new(req, job)?;
        let first = &plan.windows()[0];
        let mut native_req = req.clone();
        native_req.prompt = first.prompt.to_string();
        native_req.frames = Some(first.frames as u32);
        native_req.duration = None;
        // The ordinary clip gate validates model inputs without expecting a linked carry state.
        // Here protection is validated by the continuous plan, which establishes its own scene.
        let protection = native_req
            .extensions
            .h3
            .as_mut()
            .and_then(|h3| h3.protection.take());
        validate_request(&self.descriptor.capabilities, &native_req)?;
        let last = plan
            .windows()
            .last()
            .expect("the plan has at least one window");
        if last.frames != first.frames {
            native_req.frames = Some(last.frames as u32);
            validate_request(&self.descriptor.capabilities, &native_req)?;
            native_req.frames = Some(first.frames as u32);
        }
        if let Some(protection) = protection {
            native_req.extensions.h3_mut().protection = Some(protection);
        }
        let geometry = request_geometry(&native_req)?;
        let (task, resolution) = MiniMaxH3Task::resolve_request(&native_req)?;

        let transformer_window = self.requested_transformer_window(&native_req)?;
        let cfg = self.task_dit_config(task)?;
        let packed = carry_geometry(&geometry, &cfg)?;
        if native_req
            .extensions
            .h3
            .as_ref()
            .and_then(|h3| h3.protection.as_ref())
            .and_then(|p| p.attention.as_ref())
            .filter(|a| a.balance != 1.0)
            .is_some_and(|a| {
                a.blocks
                    .iter()
                    .any(|&block| block >= cfg.num_layers as usize)
            })
        {
            return Err(GenError::Unsupported(format!(
                "{MODEL_ID}: selective scene attention names a block outside the selected checkpoint's {} layers",
                cfg.num_layers,
            )));
        }
        if req.cancel.is_cancelled() {
            return Err(GenError::Canceled);
        }
        crate::continuity::check_live_headroom(plan.memory_allowance(packed)?.combined_bytes())?;
        let selected = self.task_dit_dir(task);
        let seal = seal_weights_with_sources(&self.load_spec, &[("selected_dit", &selected)])?;
        let memory = native_req.memory.unwrap_or_default();
        // The saved solver state belongs to the effective backend, dtype, checkpoint partition
        // and memory route. Conditioning and sigma schedule are identified by the shared plan.
        let mut identity = Sha256::new();
        identity.update(b"sceneworks-h3-windows-mlx-v1");
        identity.update(seal.digest());
        identity.update(format!(
            "{:?}:{:?}:{memory:?}:{transformer_window:?}",
            task, self.dtype
        ));

        let schedule = plan.schedule().clone();
        let adaln = crate::denoise::adaln_schedule(&schedule)?;
        let mut backend = WindowBackend {
            provider: self,
            req: native_req,
            plan: &plan,
            seal: &seal,
            task,
            resolution,
            patch: cfg.patch_size,
            transformer_window,
            packed,
            schedule,
            adaln,
            workspace: job.workspace.clone(),
            scratch: None,
            staged: BTreeMap::new(),
            model: None,
            active: None,
            origin: None,
            decoding: false,
            on_progress,
        };
        run_windows(
            &plan,
            job,
            identity.finalize().into(),
            &mut backend,
            sink,
            &req.cancel,
        )
    }
}

struct ActiveConditioning {
    index: usize,
    layout: PackedLayout,
    video: Option<Array>,
    audio: Option<Array>,
    curve: Option<crate::step_curve::StepCurveRows>,
}

struct WindowBackend<'a> {
    provider: &'a MiniMaxH3,
    req: GenerationRequest,
    plan: &'a H3WindowPlan,
    seal: &'a H3CarryWeightSeal,
    task: MiniMaxH3Task,
    resolution: H3TaskResolution,
    patch: [i32; 3],
    transformer_window: Option<u32>,
    packed: H3CarryGeometry,
    schedule: JointSchedule,
    adaln: TimestepSchedule,
    workspace: PathBuf,
    scratch: Option<tempfile::TempDir>,
    staged: BTreeMap<usize, VideoLayout>,
    model: Option<JointDit>,
    active: Option<ActiveConditioning>,
    origin: Option<f64>,
    decoding: bool,
    on_progress: &'a mut dyn FnMut(Progress),
}

impl WindowBackend<'_> {
    fn scratch_file(&self, index: usize) -> PathBuf {
        self.scratch
            .as_ref()
            .expect("conditioning stage has a private directory")
            .path()
            .join(format!("conditioning-{index}.safetensors"))
    }

    fn prepare_conditioning(&mut self, window: &H3Window) -> Result<()> {
        if self.staged.contains_key(&window.index) {
            return Ok(());
        }
        // Conditioning and the DiT use the same residency boundary as ordinary generation.
        release((self.active.take(), self.model.take()));
        if self.scratch.is_none() {
            let dir = tempfile::Builder::new()
                .prefix("mlx-conditioning-")
                .tempdir_in(&self.workspace)?;
            self.scratch = Some(dir);
        }
        self.req.prompt.clear();
        self.req.prompt.push_str(&window.prompt);
        self.req.seed = Some(window.seed);
        self.req.frames = Some(window.frames as u32);
        let geometry = self.native_geometry(window)?;
        let prepared = if self.resolution.is_composed() {
            let references = request_references(&self.req)?;
            self.provider.prepare_composed_conditioning(
                &self.req,
                &self.resolution,
                references.as_ref(),
                &geometry,
                self.patch,
                self.transformer_window,
                self.on_progress,
            )?
        } else {
            self.provider.prepare_plain_conditioning(
                &self.req,
                &geometry,
                self.patch,
                self.transformer_window,
                self.on_progress,
            )?
        };
        if window.index == 0 {
            self.origin = Some(prepared.layout.pack(&geometry, self.patch)?.media_origin());
        }
        let entries = [
            ("context", Some(&prepared.context)),
            ("video", prepared.video.as_ref()),
            ("audio", prepared.audio.as_ref()),
            ("blurred", prepared.blurred_video.as_ref()),
        ];
        let entries: Vec<_> = entries
            .into_iter()
            .filter_map(|(name, value)| value.map(|v| (name, v)))
            .collect();
        mlx_gen::exec_policy::materialize_all(entries.iter().map(|(_, value)| *value))?;
        Array::save_safetensors(entries, None, self.scratch_file(window.index))?;
        self.staged.insert(window.index, prepared.layout);
        Ok(())
    }

    fn bind(&mut self, window: &H3Window) -> Result<()> {
        if self
            .active
            .as_ref()
            .is_some_and(|active| active.index == window.index)
        {
            return Ok(());
        }
        drop(self.active.take());
        if self.origin.is_none() && window.index != 0 {
            let first = self.plan.windows()[0].clone();
            self.prepare_conditioning(&first)?;
        }
        self.prepare_conditioning(window)?;
        self.req.frames = Some(window.frames as u32);
        self.req.prompt.clear();
        self.req.prompt.push_str(&window.prompt);
        self.req.seed = Some(window.seed);
        let geometry = self.native_geometry(window)?;
        let mut layout = self.staged[&window.index].pack(&geometry, self.patch)?;
        layout.place_window_targets(
            self.origin.expect("window zero established the clock"),
            window.start_frame,
            window.audio_latents.start,
        )?;
        let mut inputs = Array::load_safetensors(self.scratch_file(window.index))?;
        let context = inputs
            .remove("context")
            .ok_or_else(|| Error::Msg("minimax-h3 windows: staged context is missing".into()))?;
        let video = inputs.remove("video");
        let audio = inputs.remove("audio");
        let curve = match (
            gen_core_h3::h3_refmod::request_step_curve(&self.req),
            video.as_ref(),
            inputs.remove("blurred"),
        ) {
            (Some(curve), Some(pristine), Some(blurred)) => Some(
                crate::step_curve::StepCurveRows::new(pristine.clone(), blurred, curve)?,
            ),
            _ => None,
        };
        match self.model.as_mut() {
            Some(model) => model.bind_window(layout.clone(), &context)?,
            None => {
                (self.on_progress)(Progress::Loading(mlx_gen::gen_core::LoadPhase::Renderer));
                let model = match self.transformer_window {
                    None => JointDit::new(
                        self.provider.load_task_dit(self.task)?,
                        layout.clone(),
                        &context,
                        self.adaln.clone(),
                        AdaLnResidency::PrecomputeAndEvict,
                    )?,
                    Some(window) => JointDit::new_windowed(
                        self.provider.load_task_dit_deferred(self.task)?,
                        layout.clone(),
                        &context,
                        self.adaln.clone(),
                        AdaLnResidency::PrecomputeAndEvict,
                        window as usize,
                        self.req.cancel.clone(),
                    )?,
                };
                self.model = Some(model);
            }
        }
        self.active = Some(ActiveConditioning {
            index: window.index,
            layout,
            video,
            audio,
            curve,
        });
        Ok(())
    }

    fn native_geometry(&self, window: &H3Window) -> Result<RequestGeometry> {
        resolve_geometry(self.packed.width, self.packed.height, window.frames as i32)
    }

    fn upload_targets(&self, window: &H3Window, latents: &H3WindowLatents) -> Result<MlxH3AvState> {
        let upload = |values: &[f32], rows: usize, features: usize| -> Result<Array> {
            if values.len() != rows * features {
                return Err(Error::Msg(
                    "minimax-h3 windows: target latent shape mismatch".into(),
                ));
            }
            Ok(Array::from_slice(
                values,
                &[1, rows as i32, features as i32],
            ))
        };
        Ok(MlxH3AvState::new(
            upload(
                &latents.video,
                window.video_latents.len() * self.packed.video_rows_per_latent,
                self.packed.video_features,
            )?,
            upload(
                &latents.audio,
                window.audio_latents.len() * self.packed.audio_channels,
                self.packed.audio_features,
            )?,
        ))
    }
}

impl H3WindowBackend for WindowBackend<'_> {
    fn geometry(&self, window: &H3Window) -> GenResult<H3CarryGeometry> {
        Ok(H3CarryGeometry {
            frames: window.frames,
            ..self.packed
        })
    }

    fn predict(
        &mut self,
        window: &H3Window,
        step: &H3WindowStep,
        latents: &H3WindowLatents,
        scene: Option<&H3WindowScene>,
    ) -> GenResult<H3WindowLatents> {
        self.decoding = false;
        self.bind(window)?;
        let targets = self.upload_targets(window, latents)?;
        let conditioning = self.active.as_ref().expect("the current window is bound");
        let layout = &conditioning.layout;
        let video = prepend_condition_rows(layout, conditioning.video.as_ref(), &targets.video)?;
        let audio =
            prepend_condition_audio_rows(layout, conditioning.audio.as_ref(), &targets.audio)?;

        let packed = self.geometry(window)?;
        let protection = self
            .plan
            .protection_for(&self.req, window, step, packed, scene)?;
        let model = self.model.as_mut().expect("the current DiT is bound");
        let prefix_noise = if step.held_video_latents > 0
            && protection.as_ref().is_some_and(|p| p.needs_context_noise())
        {
            let rows = step.held_video_latents * self.packed.video_rows_per_latent;
            let initial = self.plan.initial_latents(window, packed)?;
            let features = self.packed.video_features;
            Some(Array::from_slice(
                &initial.video[..rows * features],
                &[1, rows as i32, features as i32],
            ))
        } else {
            None
        };
        model.prepare_window_protection(
            protection.as_ref(),
            self.packed.video_features as i32,
            prefix_noise,
            &self.schedule,
            &self.req.cancel,
        )?;
        if let Some(veda) = self
            .req
            .extensions
            .h3
            .as_ref()
            .and_then(|h3| h3.veda.as_ref())
            .filter(|v| v.enabled)
        {
            *self.provider.veda_report.borrow_mut() = mlx_gen::gen_core::VedaExecutionReport {
                requested: true,
                ..Default::default()
            };
            model.prepare_veda(
                veda,
                self.provider.veda_component.as_deref(),
                self.provider.veda_report.clone(),
            );
        }
        let mut predictor =
            crate::step_curve::StepCurveVelocity::new(model, conditioning.curve.clone());
        let (video, audio) = predict_joint_step(
            &mut predictor,
            layout,
            &self.schedule,
            &self.adaln,
            step.index,
            &MlxH3AvState::new(video, audio),
        )?;
        let targets = |values: &Array, prefix| -> Result<Array> {
            Ok(
                crate::tensor::slice_axis(values, 1, prefix, values.shape()[1])?
                    .as_dtype(Dtype::Float32)?,
            )
        };
        let video = targets(&video, layout.num_condition_video_rows())?;
        let audio = targets(&audio, layout.num_condition_audio_rows())?;
        mlx_gen::exec_policy::materialize_all([&video, &audio])?;
        if let Some(reason) = self.provider.veda_report.borrow().fallback_reason.as_ref() {
            if self
                .req
                .extensions
                .h3
                .as_ref()
                .and_then(|h3| h3.veda.as_ref())
                .is_some_and(|v| v.enabled)
            {
                return Err(GenError::Unsupported(format!(
                    "{MODEL_ID}: windows cannot resume across a Veda route fallback: {reason}"
                )));
            }
        }
        let windows = self.plan.windows().len();
        let current = match step.phase {
            H3WindowPhase::Early => Some(window.index * self.plan.handoff_step() + step.index + 1),
            H3WindowPhase::Blend => Some(step.index * windows + window.index + 1),
            H3WindowPhase::Scene | H3WindowPhase::Preview => None,
        };
        if let Some(current) = current {
            (self.on_progress)(Progress::Step {
                current: current as u32,
                total: (windows * self.schedule.num_evals()) as u32,
            });
        }
        Ok(H3WindowLatents {
            video: video.as_slice::<f32>().to_vec(),
            audio: audio.as_slice::<f32>().to_vec(),
        })
    }

    fn carry_weights_identity(&self) -> Option<[u8; 32]> {
        Some(self.seal.digest())
    }

    fn verify_unchanged(&self) -> GenResult<()> {
        self.seal.verify_unchanged()
    }

    fn decode(
        &mut self,
        window: &H3Window,
        latents: &H3WindowLatents,
    ) -> GenResult<H3WindowDecoded> {
        release((self.active.take(), self.model.take()));
        if !self.decoding {
            (self.on_progress)(Progress::Decoding);
            self.decoding = true;
        }
        let av = self.upload_targets(window, latents)?;
        let geometry = self.native_geometry(window)?;
        self.req.frames = Some(window.frames as u32);
        let unpacked = unpack_generated_latents(&geometry.joint, self.patch, &av.video, &av.audio)?;
        let frames = self.provider.decode_video(&self.req, &unpacked.video)?;
        if self.req.cancel.is_cancelled() {
            return Err(GenError::Canceled);
        }
        let audio = self.provider.decode_audio(&unpacked.audio)?;
        let sample_count = window.native_audio_samples(audio.sample_rate)?;
        let audio = fit_audio_to_sample_count(audio, &geometry, sample_count)?;
        Ok(H3WindowDecoded { frames, audio })
    }
}
