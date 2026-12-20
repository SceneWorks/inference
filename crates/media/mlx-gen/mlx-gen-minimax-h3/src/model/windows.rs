//! Native MLX conditioning, prediction and decode for the shared H3 timeline sampler.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gen_core_h3::h3_continuity::{seal_weights_with_sources, H3CarryWeightSeal};
use gen_core_h3::h3_memory::NativeAllocationFactsExt;
use gen_core_h3::h3_windows::{
    run_windows, H3Window, H3WindowBackend, H3WindowDecoded, H3WindowLatents, H3WindowPhase,
    H3WindowPlan, H3WindowScene, H3WindowStep,
};
use mlx_gen::gen_core::h3_continuity::H3CarryGeometry;
use mlx_gen::gen_core::video_windows::{
    VideoWindowConditioningObservation, VideoWindowRequest, VideoWindowRun, VideoWindowSink,
};
use mlx_gen::gen_core::{Error as GenError, MemoryBudget, Result as GenResult};
use mlx_rs::{Array, Dtype};
use sha2::{Digest, Sha256};

use super::generate::VideoLayout;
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
        let mut native_req = req.clone_with_conditioning(Vec::new());
        native_req.duration = None;
        apply_window_request(&plan, req, &mut native_req, first)?;
        // The ordinary clip gate checks the model inputs without expecting a linked carry
        // state. The continuous plan already validates its own scene and protection controls.
        let protection = native_req
            .extensions
            .h3
            .as_mut()
            .and_then(|h3| h3.protection.take());
        let geometry = request_geometry(&native_req)?;
        let (task, _) = MiniMaxH3Task::resolve_request(&native_req)?;

        let transformer_window = self.requested_transformer_window(&native_req)?;
        let cfg = self.task_dit_config(task)?;
        let packed = carry_geometry(&geometry, &cfg)?;
        validate_protection_blocks(req, &cfg)?;
        if req.cancel.is_cancelled() {
            return Err(GenError::Canceled);
        }
        let native_peak = self.native_window_peak(
            req,
            &mut native_req,
            &plan,
            packed,
            cfg.text_dim as u64,
            transformer_window,
        )?;
        require_window_headroom(
            crate::continuity::live_unified_budget()?,
            native_peak,
            plan.memory_allowance(packed)?.combined_bytes(),
        )?;
        if let Some(protection) = protection {
            native_req.extensions.h3_mut().protection = Some(protection);
        }
        let device = mlx_rs::Stream::task_local_or_default()
            .get_device()
            .map_err(Error::from)?;
        let device_identity = mlx_gen::memory::checkpoint_device_identity(&device)?;
        let selected = self.task_dit_dir(task);
        let seal = seal_weights_with_sources(&self.load_spec, &[("selected_dit", &selected)])?;
        let identity = window_checkpoint_identity(
            &device_identity,
            seal.digest(),
            task,
            self.dtype,
            native_req.memory.unwrap_or_default(),
            transformer_window,
        )?;

        let schedule = plan.schedule().clone();
        let adaln = crate::denoise::adaln_schedule(&schedule)?;
        let mut backend = WindowBackend {
            provider: self,
            req: native_req,
            source_req: req,
            plan: &plan,
            seal: &seal,
            device,
            task,
            patch: cfg.patch_size,
            text_features: cfg.text_dim as u64,
            transformer_window,
            packed,
            schedule,
            adaln,
            staging_root: None,
            scratch: None,
            staged: BTreeMap::new(),
            stage_owners: Vec::new(),
            stage_through: job.pause_after_window.unwrap_or(plan.windows().len() - 1),

            model: None,
            active: None,
            origin: None,
            decoding: false,
            last_clean_motion: (0, 0),
            on_progress,
        };
        run_windows(&plan, job, identity, &mut backend, sink, &req.cancel)
    }

    fn native_window_peak(
        &self,
        source: &GenerationRequest,
        req: &mut GenerationRequest,
        plan: &H3WindowPlan,
        packed: H3CarryGeometry,
        text_width: u64,
        transformer_window: Option<u32>,
    ) -> GenResult<u64> {
        use mlx_gen::gen_core::veda::workspace::Request;
        let contract = &self.memory_strategy;
        let native = contract
            .phase_facts
            .as_ref()
            .and_then(|facts| facts.native_quant.as_ref())
            .ok_or_else(|| {
                admission_error("selected source lacks H3 native allocation metadata")
            })?;
        let conditioning = native
            .conditioning
            .as_ref()
            .ok_or_else(|| admission_error("selected source lacks H3 codec allocation metadata"))?;
        let text_weights = native
            .conditioning_stream
            .as_ref()
            .map_or(contract.asset_facts.conditioning_bytes, |facts| {
                facts.peak_bytes(transformer_window)
            });
        let trailing_scene = Request::from(source).trailing_scene;
        let evaluations = plan.schedule().num_evals();
        plan.windows().iter().try_fold(0, |peak: u64, window| {
            apply_window_request(plan, source, req, window)?;
            validate_window_request(&self.descriptor.capabilities, req)?;
            let actual = Request {
                width: packed.width,
                height: packed.height,
                trailing_scene,
                ..Request::from(&*req)
            };
            // The window allowance already charges the protected model view and trailing plane.
            let shape = Request {
                trailing_scene: false,
                ..actual
            };
            let rows = native.request_rows(shape, evaluations)?;
            let codec = gen_core_h3::h3_conditioning_memory::workspace_with_patch(
                &shape,
                conditioning,
                native.selected_patch(shape)?,
            )?;
            let mut denoise = native.denoise_peak_bytes_windowed(rows, transformer_window)?;
            let veda = crate::memory_strategy::veda_workspace_bound_for_contract(actual, contract)?;
            if let Some(veda) = &veda {
                denoise = denoise.max(native.denoise_peak_bytes_with_veda(
                    rows,
                    transformer_window,
                    veda,
                )?);
            }
            let overlay = native.adapter_resident_bytes_windowed(rows, transformer_window)?;
            let dit = native
                .precompute_peak_bytes_windowed(rows, transformer_window)?
                .max(native.resident_peak_bytes_windowed(rows, transformer_window)?)
                .max(denoise);
            // The F32 conditioner context survives until the native DiT binds its input.
            let text_context = rows
                .conditioning
                .saturating_mul(text_width)
                .saturating_mul(4);
            let encode = if codec.conditioning_bytes == 0 {
                0
            } else {
                native
                    .conditioning_resident_bytes
                    .saturating_add(codec.conditioning_bytes)
                    .max(native.conditioning_load_bytes)
            };
            let codec_peak = native
                .video_decode_resident_bytes
                .saturating_add(codec.video_decode_bytes)
                .max(native.video_decode_load_bytes)
                .max(
                    native
                        .audio_decode_resident_bytes
                        .saturating_add(codec.audio_decode_bytes),
                )
                .max(native.audio_decode_load_bytes);
            let window_peak = text_weights
                .saturating_add(text_context)
                .max(encode.saturating_add(text_context))
                .max(
                    dit.saturating_add(overlay)
                        .saturating_add(codec.step_curve_bytes)
                        .saturating_add(text_context),
                )
                .max(codec_peak);
            Ok(peak.max(window_peak))
        })
    }
}

fn apply_window_request(
    plan: &H3WindowPlan,
    source: &GenerationRequest,
    req: &mut GenerationRequest,
    window: &H3Window,
) -> GenResult<()> {
    req.prompt.clear();
    req.prompt.push_str(&window.prompt);
    req.frames = Some(window.frames as u32);
    (req.width, req.height) = plan.canvas();
    req.seed = Some(window.seed);
    req.conditioning.clear();
    req.conditioning = plan.conditioning_for(source, window)?;
    req.extensions.h3_mut().checkpoint = Some(plan.checkpoint());
    Ok(())
}

fn window_checkpoint_identity(
    device: &serde_json::Value,
    weight_digest: [u8; 32],
    task: MiniMaxH3Task,
    dtype: Dtype,
    memory: mlx_gen::gen_core::GenerationMemory,
    transformer_window: Option<u32>,
) -> GenResult<[u8; 32]> {
    // The checkpoint stores a numeric solver trajectory, so strict recovery must use the same
    // execution device, layout and memory route as the producer.
    let mut identity = Sha256::new();
    identity.update(b"sceneworks-h3-windows-mlx-v2");
    identity
        .update(serde_json::to_vec(device).map_err(|error| admission_error(&error.to_string()))?);
    identity.update(weight_digest);
    identity.update(format!(
        "{task:?}:{dtype:?}:{memory:?}:{transformer_window:?}"
    ));
    Ok(identity.finalize().into())
}

fn admission_error(message: &str) -> GenError {
    GenError::Unsupported(format!("{MODEL_ID} windows: {message}"))
}

fn require_window_headroom(
    budget: MemoryBudget,
    native_peak: u64,
    window_allowance: u64,
) -> GenResult<()> {
    let needed = native_peak
        .checked_add(window_allowance)
        .ok_or_else(|| admission_error("native window estimate overflows"))?;
    if !budget.fits(needed) {
        return Err(admission_error(&format!(
            "{needed} unified-memory bytes needed for the native physical window and its solver, {} available",
            budget.effective_bytes(),
        )));
    }
    Ok(())
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
struct ConditioningRecipe {
    frames: usize,
    prompt: Arc<str>,
    // A mapped keyframe/guide can carry different source media at the same local position.
    // Independent reference inputs are shared unchanged within this request.
    anchored_window: Option<usize>,
}

fn remember_conditioning(
    owners: &mut BTreeMap<ConditioningRecipe, usize>,
    window: &H3Window,
    conditioning: &[Conditioning],
) -> (usize, bool) {
    let anchored = conditioning.iter().any(|input| {
        matches!(
            input,
            Conditioning::Keyframe { .. } | Conditioning::GuideClip { .. }
        )
    });
    let recipe = ConditioningRecipe {
        frames: window.frames,
        prompt: window.prompt.clone(),
        anchored_window: anchored.then_some(window.index),
    };
    match owners.entry(recipe) {
        std::collections::btree_map::Entry::Occupied(occupied) => (*occupied.get(), false),
        std::collections::btree_map::Entry::Vacant(vacant) => (*vacant.insert(window.index), true),
    }
}

struct StagedConditioning {
    layout: VideoLayout,
    observation: VideoWindowConditioningObservation,
}

struct ActiveConditioning {
    index: usize,
    layout: PackedLayout,
    video: Option<Array>,
    audio: Option<Array>,
    curve: Option<crate::step_curve::StepCurveRows>,
    observation: VideoWindowConditioningObservation,
}

struct WindowBackend<'a> {
    provider: &'a MiniMaxH3,
    req: GenerationRequest,
    source_req: &'a GenerationRequest,
    plan: &'a H3WindowPlan,
    seal: &'a H3CarryWeightSeal,
    device: mlx_rs::Device,
    task: MiniMaxH3Task,
    patch: [i32; 3],
    text_features: u64,
    transformer_window: Option<u32>,
    packed: H3CarryGeometry,
    schedule: JointSchedule,
    adaln: TimestepSchedule,
    staging_root: Option<PathBuf>,
    scratch: Option<tempfile::TempDir>,
    staged: BTreeMap<usize, StagedConditioning>,
    stage_owners: Vec<usize>,
    stage_through: usize,
    model: Option<JointDit>,
    active: Option<ActiveConditioning>,
    origin: Option<f64>,
    decoding: bool,
    last_clean_motion: (usize, usize),
    on_progress: &'a mut dyn FnMut(Progress),
}

impl Drop for WindowBackend<'_> {
    fn drop(&mut self) {
        if self.active.is_some() || self.model.is_some() {
            release((self.active.take(), self.model.take()));
        }
    }
}

impl WindowBackend<'_> {
    fn verify_device(&self) -> GenResult<()> {
        if mlx_rs::Stream::task_local_or_default()
            .get_device()
            .map_err(Error::from)?
            != self.device
        {
            return Err(admission_error(
                "the selected MLX device changed during native window execution",
            ));
        }
        Ok(())
    }

    fn scratch_file(&self, index: usize) -> PathBuf {
        self.scratch
            .as_ref()
            .expect("conditioning stage has a private directory")
            .path()
            .join(format!("conditioning-{index}.safetensors"))
    }

    fn stage_conditioning(&mut self) -> Result<()> {
        if !self.stage_owners.is_empty() {
            return Ok(());
        }
        self.stage_owners.reserve(self.stage_through + 1);
        let mut recipes = BTreeMap::new();
        // A staged early pause only prepares its accepted prefix. On an actual resume this is
        // called after required checkpoints are verified, and only if prediction is still needed.
        for index in 0..=self.stage_through {
            if self.req.cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
            let window = self.plan.windows()[index].clone();
            apply_window_request(self.plan, self.source_req, &mut self.req, &window)?;
            let (owner, needs_encoding) =
                remember_conditioning(&mut recipes, &window, &self.req.conditioning);
            if needs_encoding {
                self.prepare_conditioning(&window)?;
            }
            self.stage_owners.push(owner);
        }
        Ok(())
    }

    fn prepare_conditioning(&mut self, window: &H3Window) -> Result<()> {
        if self.scratch.is_none() {
            let dir = tempfile::Builder::new().prefix("attempt-").tempdir_in(
                self.staging_root
                    .as_ref()
                    .expect("the job owns its staging root"),
            )?;
            self.scratch = Some(dir);
        }
        let geometry = self.native_geometry(window)?;
        let (_, resolution) = MiniMaxH3Task::resolve_request(&self.req)?;
        let mut prepared = if resolution.is_composed() || resolution.shape.keyframes > 0 {
            let references = request_references(&self.req)?;
            self.provider.prepare_composed_conditioning(
                &self.req,
                &resolution,
                references.as_ref(),
                &geometry,
                self.patch,
                self.transformer_window,
                true,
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
        // The tag sequence can be long for image/video references. Spill it with the context,
        // leaving only the compact reference and anchor geometry on the host across a sweep.
        let text_tags = std::mem::take(prepared.layout.text_tags_mut());
        let text_tags = Array::from_slice(&text_tags, &[text_tags.len() as i32]);
        let entries = [
            ("context", Some(&prepared.context)),
            ("text_tags", Some(&text_tags)),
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
        let task = match resolution.task {
            gen_core_h3::h3_task::H3Task::T2va => "t2va",
            gen_core_h3::h3_task::H3Task::Fl2va => "fl2va",
            gen_core_h3::h3_task::H3Task::Ref2va => "ref2va",
        };
        self.staged.insert(
            window.index,
            StagedConditioning {
                layout: prepared.layout,
                observation: VideoWindowConditioningObservation {
                    checkpoint: resolution.checkpoint.as_str().into(),
                    task: task.into(),
                    count: self.req.conditioning.len(),
                },
            },
        );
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
        self.stage_conditioning()?;
        apply_window_request(self.plan, self.source_req, &mut self.req, window)?;
        let owner = self.stage_owners[window.index];
        let geometry = self.native_geometry(window)?;
        let mut inputs = Array::load_safetensors(self.scratch_file(owner))?;
        let text_tags = inputs
            .remove("text_tags")
            .ok_or_else(|| Error::Msg("minimax-h3 windows: staged text tags are missing".into()))?;
        let staged = &self.staged[&owner];
        let mut layout_spec = staged.layout.clone();
        let observation = staged.observation.clone();
        *layout_spec.text_tags_mut() = mlx_gen::array::host_i32(&text_tags)?;
        let mut layout = layout_spec.pack(&geometry, self.patch)?;
        layout.place_window_targets(
            self.origin.expect("window zero established the clock"),
            window,
        )?;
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
            observation,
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
        clean_motion: Option<&H3WindowLatents>,
    ) -> GenResult<H3WindowLatents> {
        self.decoding = false;
        self.last_clean_motion = (0, 0);
        self.verify_device()?;
        self.bind(window)?;
        self.verify_device()?;
        let targets = self.upload_targets(window, latents)?;
        let conditioning = self.active.as_ref().expect("the current window is bound");
        let mut layout = Cow::Borrowed(&conditioning.layout);
        let video = prepend_condition_rows(&layout, conditioning.video.as_ref(), &targets.video)?;
        let audio =
            prepend_condition_audio_rows(&layout, conditioning.audio.as_ref(), &targets.audio)?;
        let mut model_view = MlxH3AvState::new(video, audio);
        if let Some(clean_motion) = clean_motion {
            let holds = crate::continuity::CarryRows::prepare_window_prefix(
                layout.to_mut(),
                clean_motion,
                step.held_video_latents,
                step.held_audio_latents,
                &model_view,
            )?;
            model_view = holds.apply(model_view)?;
        }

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
            &layout,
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
            &layout,
            &self.schedule,
            &self.adaln,
            step.index,
            &model_view,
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
        if clean_motion.is_some() {
            self.last_clean_motion = (step.held_video_latents, step.held_audio_latents);
        }
        let windows = self.plan.windows().len();
        let current = match step.phase {
            H3WindowPhase::Early => Some(window.index * self.plan.handoff_step() + step.index + 1),
            H3WindowPhase::Blend => Some(step.index * windows + window.index + 1),
            H3WindowPhase::Scene
            | H3WindowPhase::Context
            | H3WindowPhase::FrontTarget
            | H3WindowPhase::Preview => None,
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

    fn begin(&mut self, workspace: &Path) -> GenResult<()> {
        let root = workspace.join(".mlx-h3-conditioning-v1");
        match fs::create_dir(&root) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                if !fs::symlink_metadata(&root)?.file_type().is_dir()
                    || fs::canonicalize(&root)? != root
                {
                    return Err(GenError::Msg(
                        "minimax-h3 windows: invalid conditioning scratch directory".into(),
                    ));
                }
                // The shared scheduler holds the exclusive job lock. Only delete recognized
                // private output from an earlier process that did not get to run TempDir::drop.
                remove_stale_conditioning(&root)?;
            }
            Err(error) => return Err(error.into()),
        }
        self.staging_root = Some(root);
        Ok(())
    }

    fn extra_workspace_bytes(&self) -> GenResult<u64> {
        let request = mlx_gen::gen_core::veda::workspace::Request::from(&self.req);
        let curve = gen_core_h3::h3_refmod::request_step_curve(&self.req).is_some();
        let width = self
            .text_features
            .max((self.packed.video_features * (1 + usize::from(curve))) as u64)
            .max(self.packed.audio_features as u64)
            + 1; // per-text-row tag alongside context
        let mut recipes = BTreeMap::new();
        self.plan.windows()[..=self.stage_through]
            .iter()
            .try_fold(0_u64, |total, window| {
                let conditioning = self.plan.conditioning_for(self.source_req, window)?;
                if !remember_conditioning(&mut recipes, window, &conditioning).1 {
                    return Ok(total);
                }
                let geometry = mlx_gen::gen_core::veda::workspace::Request {
                    width: self.packed.width,
                    height: self.packed.height,
                    frames: window.frames as u32,
                    conditioning: &conditioning,
                    prompt: &window.prompt,
                    trailing_scene: false, // built and discarded in the model view
                    ..request
                };
                let (rows, _) = gen_core_h3::veda::workspace::h3_row_bound_with_patch(
                    geometry,
                    self.patch.map(|extent| extent as usize),
                )?;
                let targets = window.video_latents.len() * self.packed.video_rows_per_latent
                    + window.audio_latents.len() * self.packed.audio_channels;
                // At most five safetensors headers plus shape/offset metadata in a single file.
                rows.saturating_sub(targets as u64)
                    .checked_mul(width * 4) // conservative even for BF16 conditioning
                    .and_then(|bytes| bytes.checked_add(4096))
                    .and_then(|bytes| total.checked_add(bytes))
                    .ok_or_else(|| {
                        GenError::Msg("minimax-h3 windows: conditioning reserve overflows".into())
                    })
            })
    }

    fn conditioning_observation(&self) -> Option<VideoWindowConditioningObservation> {
        self.active
            .as_ref()
            .map(|active| active.observation.clone())
    }

    fn applied_clean_motion(&self) -> (usize, usize) {
        self.last_clean_motion
    }

    fn applied_scene_front(&self, step: usize) -> bool {
        self.model
            .as_ref()
            .is_some_and(|model| model.applied_scene_front(step))
    }

    fn carry_weights_identity(&self) -> Option<[u8; 32]> {
        Some(self.seal.digest())
    }

    fn verify_unchanged(&self) -> GenResult<()> {
        self.verify_device()?;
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
        self.verify_device()?;
        let av = self.upload_targets(window, latents)?;
        let geometry = self.native_geometry(window)?;
        self.req.frames = Some(window.frames as u32);
        let unpacked = unpack_generated_latents(&geometry.joint, self.patch, &av.video, &av.audio)?;
        let frames = self.provider.decode_video(&self.req, &unpacked.video)?;
        if self.req.cancel.is_cancelled() {
            return Err(GenError::Canceled);
        }
        let audio = self.provider.decode_audio(&unpacked.audio)?;
        let sample_count = window.decoder_audio_samples(audio.sample_rate)?;
        let audio = fit_audio_to_sample_count(audio, &geometry, sample_count)?;
        Ok(H3WindowDecoded { frames, audio })
    }
}

fn remove_stale_conditioning(root: &Path) -> GenResult<()> {
    for attempt in fs::read_dir(root)? {
        let attempt = attempt?;
        if !attempt.file_type()?.is_dir()
            || !attempt
                .file_name()
                .to_str()
                .is_some_and(|name| name.starts_with("attempt-"))
        {
            return Err(GenError::Msg(
                "minimax-h3 windows: unknown entry in conditioning scratch".into(),
            ));
        }
        for file in fs::read_dir(attempt.path())? {
            let file = file?;
            let typed = file.file_name().to_str().is_some_and(|name| {
                name.strip_prefix("conditioning-")
                    .and_then(|name| name.strip_suffix(".safetensors"))
                    .is_some_and(|index| index.parse::<usize>().is_ok())
            });
            if !typed || !file.file_type()?.is_file() {
                return Err(GenError::Msg(
                    "minimax-h3 windows: unknown staged conditioning file".into(),
                ));
            }
            fs::remove_file(file.path())?;
        }
        fs::remove_dir(attempt.path())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_sized_portrait_canvas_reaches_mlx_window_admission_without_later_keyframes() {
        use mlx_gen::gen_core::video_windows::VideoWindowBlend;

        let source = GenerationRequest {
            prompt: "a portrait timeline".into(),
            width: 0,
            height: 0,
            steps: Some(4),
            conditioning: vec![Conditioning::Keyframe {
                image: mlx_gen::media::Image {
                    width: 36,
                    height: 64,
                    pixels: vec![127; 36 * 64 * 3],
                },
                frame_idx: 0,
                strength: 1.0,
            }],
            ..Default::default()
        };
        let job = VideoWindowRequest {
            total_frames: 482,
            window_frames: 192,
            overlap_frames: 39,
            handoff_step: 2,
            blend: VideoWindowBlend::Linear,
            blend_strength: 1.0,
            seed: 7534,
            windows: Vec::new(),
            workspace: PathBuf::from("unused"),
            checkpoint_byte_limit: None,
            pause_after_window: None,
            pause_after_blend_step: None,
            require_resume_after_blend_step: None,
            preview_on_pause: false,
        };

        let plan = H3WindowPlan::new(&source, &job).unwrap();
        let expected_canvas = (768, 1344);
        assert_eq!(plan.canvas(), expected_canvas);
        assert_eq!(plan.windows().len(), 3);
        let caps = descriptor().capabilities;
        for window in plan.windows() {
            let mut physical = source.clone();
            apply_window_request(&plan, &source, &mut physical, window).unwrap();
            assert_eq!((physical.width, physical.height), expected_canvas);
            assert_eq!(physical.conditioning.len(), usize::from(window.index == 0));

            let geometry = request_geometry(&physical).unwrap();
            assert_eq!((geometry.width, geometry.height), expected_canvas);
            let admission = validate_window_request(&caps, &physical).unwrap();
            assert_eq!((admission.width, admission.height), expected_canvas);
            assert_eq!(admission.frames as usize, window.frames);
            assert_eq!(admission.condition_video_tokens > 0, window.index == 0);
        }
    }

    #[test]
    fn repeated_clock_windows_have_one_conditioning_load_per_recipe() {
        let mut window = H3Window {
            index: 0,
            start_frame: 0,
            frames: 192,
            prompt: "one caption".into(),
            seed: 7534,
            video_latents: 0..57,
            audio_latents: 0..320,
            output_frames: 0..172,
        };
        let mut owners = BTreeMap::new();
        let mut stage_calls = 0;
        for index in 0..4 {
            window.index = index;
            window.seed += 1; // native conditioning uses fixed augmentation per input slot
            if index == 2 {
                window.prompt = "a changed caption".into();
            }
            if index == 3 {
                window.frames = 175;
            }
            let (owner, new_stage) = remember_conditioning(&mut owners, &window, &[]);
            assert_eq!(owner, if index == 1 { 0 } else { index });
            stage_calls += usize::from(new_stage);
        }
        assert_eq!(stage_calls, 3);
    }

    #[test]
    fn checkpoint_identity_changes_with_mlx_device_facts() {
        let identity = |device: &serde_json::Value| {
            window_checkpoint_identity(
                device,
                [7; 32],
                MiniMaxH3Task::T2va,
                Dtype::Bfloat16,
                Default::default(),
                Some(4),
            )
            .unwrap()
        };
        let metal =
            serde_json::json!({"device_type": "Gpu", "device_index": 0, "hardware": ["M5"]});
        let mut other = metal.clone();
        other["device_type"] = serde_json::json!("Cpu");
        assert_ne!(identity(&metal), identity(&other));
        other = metal.clone();
        other["device_index"] = serde_json::json!(1);
        assert_ne!(identity(&metal), identity(&other));
        other = metal.clone();
        other["hardware"] = serde_json::json!(["M4"]);
        assert_ne!(identity(&metal), identity(&other));
        assert_eq!(identity(&metal), identity(&metal.clone()));
    }

    #[test]
    fn rejects_a_budget_that_only_fits_the_solver_allowance() {
        let low = MemoryBudget {
            total_bytes: 150,
            committed_bytes: 20,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 11,
        };
        assert!(low.fits(20));
        assert!(low.fits(100));
        assert!(matches!(
            require_window_headroom(low, 100, 20),
            Err(GenError::Unsupported(message)) if message.contains("120") && message.contains("119")
        ));
        require_window_headroom(
            MemoryBudget {
                total_bytes: 151,
                ..low
            },
            100,
            20,
        )
        .expect("the combined peak prices the solver allowance once");
    }
}
