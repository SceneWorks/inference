//! Candle execution of the shared native H3 window schedule.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use candle_gen::candle_core::{safetensors, Tensor};
use gen_core::h3_continuity::H3CarryGeometry;
use gen_core::video_windows::{
    VideoWindowConditioningObservation, VideoWindowRequest, VideoWindowRun, VideoWindowSink,
};
use gen_core_h3::h3_continuity::H3CarryWeightSeal;
use gen_core_h3::h3_windows::{
    run_windows, H3Window, H3WindowBackend, H3WindowDecoded, H3WindowLatents, H3WindowPhase,
    H3WindowPlan, H3WindowScene, H3WindowStep,
};
use sha2::{Digest, Sha256};

use crate::continuity::{replace_rows, RowReplacement};
use crate::denoise::{JointStep, JointVelocity, PackedLayout};
use crate::dit::adaln::TimestepSchedule;
use crate::drivers::CandleH3AvState;
use crate::pipeline::{prepend_condition_audio_rows, unpatchify_video_rows};

use super::*;

pub(super) enum VideoRender {
    Complete(Box<GenerationOutput>),
    WindowConditioning {
        prepared: Box<WindowConditioning>,
        task: MiniMaxH3Task,
        checkpoint: gen_core::H3Checkpoint,
    },
}

impl VideoRender {
    pub(super) fn complete(output: GenerationOutput) -> Self {
        Self::Complete(Box::new(output))
    }

    pub(super) fn conditioning(
        task: MiniMaxH3Task,
        checkpoint: gen_core::H3Checkpoint,
        layout: PackedLayout,
        context: Tensor,
        video: Option<Tensor>,
        audio: Option<Tensor>,
        blurred: Option<Tensor>,
    ) -> Self {
        Self::WindowConditioning {
            prepared: Box::new(WindowConditioning {
                layout,
                context,
                video,
                audio,
                blurred,
            }),
            task,
            checkpoint,
        }
    }
}

/// The exact inputs produced by the existing video conditioning stages. References, guide
/// audio, RefMods and prepared keyframes use the same loaders as ordinary renders.
pub(super) struct WindowConditioning {
    layout: PackedLayout,
    context: Tensor,
    video: Option<Tensor>,
    audio: Option<Tensor>,
    blurred: Option<Tensor>,
}

impl WindowConditioning {
    fn store(self, path: &Path) -> Result<()> {
        let mut tensors = HashMap::new();
        self.layout.store_window_layout(&mut tensors)?;
        for (name, value) in [
            ("context", Some(self.context)),
            ("video", self.video),
            ("audio", self.audio),
            ("blurred", self.blurred),
        ] {
            if let Some(value) = value {
                tensors.insert(name.into(), value.to_device(&Device::Cpu)?);
            }
        }
        Ok(safetensors::save(&tensors, path)?)
    }

    fn load(
        path: &Path,
        geometry: crate::denoise::JointGeometry,
        window: &H3Window,
        origin: f64,
        device: &Device,
    ) -> Result<Self> {
        let mut tensors = safetensors::load(path, &Device::Cpu)?;
        let layout =
            PackedLayout::load_window_layout(&mut tensors, geometry, origin, window, device)?;
        let mut take = |name| {
            tensors
                .remove(name)
                .map(|value| value.to_device(device))
                .transpose()
        };
        let context = take("context")?.ok_or_else(|| {
            CandleError::Msg(format!("{MODEL_ID}: missing window text embedding"))
        })?;
        Ok(Self {
            layout,
            context,
            video: take("video")?,
            audio: take("audio")?,
            blurred: take("blurred")?,
        })
    }
}

/// An ephemeral conditioning cache, separate from the published and resumable denoise state.
/// At most one offloaded conditioning block is loaded on the accelerator.
struct ConditioningCache {
    root: tempfile::TempDir,
    media_origin: f64,
    slots: Vec<usize>,
    observations: HashMap<usize, VideoWindowConditioningObservation>,
}

impl ConditioningCache {
    fn path(&self, slot: usize) -> PathBuf {
        self.root.path().join(format!("{slot}.safetensors"))
    }
}

const CONDITIONING_SPILL: &str = "h3-candle-conditioning-v1";
const ATTEMPT_PREFIX: &str = "attempt-";
const ATTEMPT_ID_LENGTH: usize = 12;

/// The shared scheduler holds the job lock. This directory is private to Candle,
/// and only numeric conditioning slot files are owned by this cache.
fn clear_conditioning_slots(root: &Path) -> gen_core::Result<()> {
    if !fs_entry_is_directory(root)? {
        return Ok(());
    }
    let entries = match std::fs::read_dir(root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    for entry in entries {
        let entry = entry?;
        let name = entry.file_name();
        let path = Path::new(&name);
        let slot = path.extension().is_some_and(|ext| ext == "safetensors")
            && path
                .file_stem()
                .and_then(|stem| stem.to_str())
                .is_some_and(|stem| {
                    !stem.is_empty() && stem.bytes().all(|byte| byte.is_ascii_digit())
                });
        if slot {
            match entry.file_type() {
                Ok(kind) if kind.is_file() => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error.into()),
                Ok(_) => {
                    return Err(gen_core::Error::Unsupported(format!(
                        "{MODEL_ID}: conditioning spill slot is not a regular file"
                    )))
                }
            }
            match std::fs::remove_file(entry.path()) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
    }
    Ok(())
}

fn fs_entry_is_directory(path: &Path) -> gen_core::Result<bool> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) if meta.is_dir() => Ok(true),
        Ok(_) => Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: conditioning spill is not an owned directory"
        ))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error.into()),
    }
}

fn reclaim_conditioning_spill(root: &Path) -> gen_core::Result<()> {
    if !fs_entry_is_directory(root)? {
        return Ok(());
    }
    clear_conditioning_slots(root)?;
    for entry in std::fs::read_dir(root)? {
        let entry = entry?;
        let name = entry.file_name();
        let owned = name
            .to_str()
            .and_then(|name| name.strip_prefix(ATTEMPT_PREFIX))
            .is_some_and(|id| {
                id.len() == ATTEMPT_ID_LENGTH && id.bytes().all(|b| b.is_ascii_alphanumeric())
            });
        if owned {
            let attempt = entry.path();
            clear_conditioning_slots(&attempt)?;
            // Leave unrelated entries alone, even within a recognized stale attempt.
            let _ = std::fs::remove_dir(attempt);
        }
    }
    Ok(())
}

fn has_timeline_anchors(req: &GenerationRequest) -> bool {
    req.conditioning.iter().any(|condition| {
        matches!(
            condition,
            gen_core::Conditioning::Keyframe { .. } | gen_core::Conditioning::GuideClip { .. }
        )
    })
}

pub(super) fn physical_request(
    req: &GenerationRequest,
    plan: &H3WindowPlan,
    window: &H3Window,
) -> gen_core::Result<GenerationRequest> {
    let mut local = req.clone_with_conditioning(plan.conditioning_for(req, window)?);
    (local.width, local.height) = plan.canvas();
    local.frames = Some(window.frames as u32);
    local.duration = None;
    local.prompt = window.prompt.to_string();
    local.seed = Some(window.seed);
    local
        .memory
        .get_or_insert_with(Default::default)
        .stage_residency = true;
    let h3 = local.extensions.h3_mut();
    h3.continuity = None;
    h3.protection = None;
    h3.checkpoint = Some(plan.checkpoint());
    Ok(local)
}

/// Overlay the predecessor's clean tail for this model call only. The shared scheduler keeps
/// its own noisy state and still owns the positions, overlap restoration and Euler update.
fn clean_motion_view(
    layout: &mut PackedLayout,
    base: CandleH3AvState,
    compact: &H3WindowLatents,
    step: &H3WindowStep,
) -> Result<CandleH3AvState> {
    let video_rows = step.held_video_latents * layout.rows_per_frame();
    let video_prefix = layout.num_condition_video_rows();
    let audio_prefix = layout.num_condition_audio_rows();
    let audio_times = step.held_audio_latents;
    let audio_stride = layout.geometry().num_audio_latents;
    let audio_channels = layout.audio_channels();
    let mut video_holds = Vec::new();
    if video_rows != 0 {
        video_holds.push(RowReplacement {
            target: video_prefix..video_prefix + video_rows,
            values: Tensor::from_slice(
                &compact.video,
                (1, video_rows, base.video.dim(2)?),
                base.video.device(),
            )?,
        });
    }
    let mut audio_holds = Vec::new();
    if audio_times != 0 {
        let uploaded = Tensor::from_slice(
            &compact.audio,
            (1, audio_times * audio_channels, base.audio.dim(2)?),
            base.audio.device(),
        )?;
        for channel in 0..audio_channels {
            let start = audio_prefix + channel * audio_stride;
            audio_holds.push(RowReplacement {
                target: start..start + audio_times,
                values: uploaded.narrow(1, channel * audio_times, audio_times)?,
            });
        }
    }
    layout.mark_clean_holds(
        video_holds.iter().map(|hold| hold.target.clone()),
        audio_holds.iter().map(|hold| hold.target.clone()),
    )?;
    let view = CandleH3AvState::new(
        replace_rows(&base.video, &video_holds, None)?,
        replace_rows(&base.audio, &audio_holds, None)?,
    );

    #[cfg(all(test, feature = "model-inference-proof"))]
    {
        verify_clean_motion_rows(
            &view.video,
            &video_holds,
            &compact.video,
            layout.video_indices(),
            layout,
            crate::denoise::VIDEO_TAG,
        )?;
        verify_clean_motion_rows(
            &view.audio,
            &audio_holds,
            &compact.audio,
            layout.audio_indices(),
            layout,
            crate::denoise::AUDIO_TAG,
        )?;
    }
    Ok(view)
}

#[cfg(all(test, feature = "model-inference-proof"))]
fn verify_clean_motion_rows(
    rows: &Tensor,
    holds: &[RowReplacement],
    compact: &[f32],
    positions: &[u32],
    layout: &PackedLayout,
    tag: u32,
) -> Result<()> {
    let mut expected = compact.iter().map(|value| value.to_bits());
    for hold in holds {
        let actual = rows
            .narrow(1, hold.target.start, hold.target.len())?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!(actual
            .iter()
            .all(|value| Some(value.to_bits()) == expected.next()));
        assert!(positions[hold.target.clone()].iter().all(|&packed| {
            layout.row_classes()[packed as usize] == crate::denoise::RowClass::ConditionAudio as u32
                && layout.token_tags()[packed as usize] == tag
        }));
    }
    assert!(expected.next().is_none());
    Ok(())
}

fn checkpoint_identity(
    weights: [u8; 32],
    device: &str,
    dtype: DType,
    tier: Option<crate::tier::Tier>,
    memory: Option<gen_core::GenerationMemory>,
    checkpoint: gen_core::H3Checkpoint,
) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(b"MiniMax-H3 Candle continuous windows v2");
    hash.update(weights);
    hash.update(format!(
        "{device}|{dtype:?}|{tier:?}|{memory:?}|{checkpoint:?}"
    ));
    hash.finalize().into()
}

struct Blender<'a> {
    provider: &'a MiniMaxH3,
    request: &'a GenerationRequest,
    plan: &'a H3WindowPlan,
    task: MiniMaxH3Task,
    geometry: RequestGeometry,
    shape: H3CarryGeometry,
    schedule: TimestepSchedule,
    patch: [usize; 3],
    seal: &'a H3CarryWeightSeal,
    device_binding: String,
    workspace: Option<PathBuf>,
    workspace_bytes: u64,
    progress: &'a mut dyn FnMut(Progress),
    residency: Option<crate::residency::RequestGuard>,
    prepared: Option<PreparedJointDit>,
    conditions: Option<ConditioningCache>,
    conditioning_count: usize,
    scene_front_applied: bool,
    clean_motion_applied: (usize, usize),
    conditioning_observation: Option<VideoWindowConditioningObservation>,
}

impl Blender<'_> {
    fn shape_for(&self, window: &H3Window) -> H3CarryGeometry {
        H3CarryGeometry {
            frames: window.frames,
            ..self.shape
        }
    }

    fn geometry_for(&self, window: &H3Window) -> Result<RequestGeometry> {
        let mut geometry = self.geometry;
        geometry.joint = crate::denoise::JointGeometry::new(
            window.frames,
            geometry.joint.latent_height,
            geometry.joint.latent_width,
        )?;
        Ok(geometry)
    }

    fn condition(&mut self) -> Result<ConditioningCache> {
        let workspace = self.workspace.as_ref().expect("locked window workspace");
        if !fs_entry_is_directory(workspace)? {
            std::fs::create_dir(workspace).map_err(candle_gen::candle_core::Error::from)?;
        }
        // The handle removes only this run's own scratch. A new run can take the job lock
        // before this handle is dropped, so cleanup must never target a shared slot name.
        let root = tempfile::Builder::new()
            .prefix(ATTEMPT_PREFIX)
            .rand_bytes(ATTEMPT_ID_LENGTH)
            .tempdir_in(workspace)
            .map_err(candle_gen::candle_core::Error::from)?;
        let mut cache = ConditioningCache {
            root,
            media_origin: 0.0,
            slots: Vec::with_capacity(self.plan.windows().len()),
            observations: HashMap::new(),
        };
        let mut equivalent = HashMap::new();
        for window in &self.plan.windows()[..self.conditioning_count] {
            if self.request.cancel.is_cancelled() {
                return Err(CandleError::Canceled);
            }
            let path = cache.path(window.index);
            // For a reused prompt the request's conditioning inputs and its physical geometry
            // are the same. Positions are always rebased from the native layout at read time.
            let inputs = (window.prompt.as_ref(), window.frames);
            if let Some(prior) = equivalent
                .get(&inputs)
                .filter(|_| !has_timeline_anchors(self.request))
            {
                cache.slots.push(*prior);
                continue;
            }
            let local = physical_request(self.request, self.plan, window)?;
            let rendered = self.provider.render(
                &local,
                &std::cell::Cell::new(false),
                &mut None,
                true,
                self.progress,
            )?;
            let VideoRender::WindowConditioning {
                prepared,
                task,
                checkpoint,
            } = rendered
            else {
                return Err(CandleError::Msg(format!(
                    "{MODEL_ID}: window conditioning did not finish"
                )));
            };
            let task_name = match task {
                MiniMaxH3Task::T2va => "t2va",
                MiniMaxH3Task::Fl2va => "fl2va",
                MiniMaxH3Task::Ref2va => "ref2va",
            };
            if window.index == 0 {
                cache.media_origin = prepared.layout.window_media_origin();
            }
            prepared.store(&path)?;
            cache.observations.insert(
                window.index,
                VideoWindowConditioningObservation {
                    checkpoint: checkpoint.as_str().to_owned(),
                    task: task_name.to_owned(),
                    count: local.conditioning.len(),
                },
            );
            equivalent.insert(inputs, window.index);
            cache.slots.push(window.index);
        }
        Ok(cache)
    }

    fn begin_prediction(&mut self) -> Result<()> {
        self.verify_unchanged()?;
        if self.conditions.is_none() {
            self.begin_staged_native()?;
            self.conditions = Some(self.condition()?);
        }
        if self.prepared.is_none() {
            self.verify_unchanged()?;
            self.residency = Some(crate::residency::RequestGuard::enter(
                self.request,
                self.provider.load_shape,
                &self.provider.device,
            )?);
            let dit = self.provider.load_task_dit(self.task.partition())?;
            self.prepared = Some(PreparedJointDit::prepare(dit, self.schedule.clone())?);
        }
        Ok(())
    }

    fn predict_tensor(
        &mut self,
        window: &H3Window,
        step: &H3WindowStep,
        latents: &H3WindowLatents,
        scene: Option<&H3WindowScene>,
        clean_motion: Option<&H3WindowLatents>,
    ) -> Result<H3WindowLatents> {
        self.begin_prediction()?;
        let cache = self.conditions.as_ref().expect("prepared conditioning");
        let device = &self.provider.device;
        let slot = cache.slots[window.index];
        let cond = WindowConditioning::load(
            &cache.path(slot),
            self.geometry_for(window)?.joint,
            window,
            cache.media_origin,
            device,
        )?;
        let WindowConditioning {
            mut layout,
            context,
            video,
            audio,
            blurred,
        } = cond;
        let shape = self.shape_for(window);
        let video_rows = layout.generated_video_rows().len();
        let audio_rows = layout.audio_indices().len() - layout.num_condition_audio_rows();
        let video_latents = Tensor::from_slice(
            &latents.video,
            (1, video_rows, self.shape.video_features),
            device,
        )?;
        let audio_latents = Tensor::from_slice(
            &latents.audio,
            (1, audio_rows, self.shape.audio_features),
            device,
        )?;
        let base = CandleH3AvState::new(
            prepend_condition_rows(&layout, video.as_ref(), &video_latents)?,
            prepend_condition_audio_rows(&layout, audio.as_ref(), &audio_latents)?,
        );
        drop((video_latents, audio_latents));
        let CandleH3AvState {
            video: video_input,
            audio: audio_input,
        } = match clean_motion {
            Some(compact) => clean_motion_view(&mut layout, base, compact, step)?,
            None => base,
        };
        let mut model = JointDit::from_prepared(
            self.prepared.take().expect("prepared window DiT"),
            layout.clone(),
            &context,
        )?;
        model.set_cancel(&self.request.cancel);
        if let Some(protection) =
            self.plan
                .protection_for(self.request, window, step, shape, scene)?
        {
            let initial = if protection.context_noise_weight(0, step.video_sigma) > 0.0
                && step.held_video_latents != 0
            {
                let noise = self.plan.initial_latents(window, shape)?;
                let noise = Tensor::from_vec(
                    noise.video,
                    (1, video_rows, self.shape.video_features),
                    device,
                )?;
                prepend_condition_rows(&layout, video.as_ref(), &noise)?
            } else {
                video_input.clone()
            };
            model.set_window_protection(
                &protection,
                step.held_video_latents,
                &initial,
                self.schedule.num_steps(),
            )?;
        }
        let curve = match (
            gen_core_h3::h3_refmod::request_step_curve(self.request),
            video,
            blurred,
        ) {
            (Some(curve), Some(pristine), Some(blurred)) => Some(
                crate::step_curve::StepCurveRows::new(pristine, blurred, curve)?,
            ),
            _ => None,
        };
        let row_timesteps = PackedLayout::row_timesteps(step.video_timestep, step.audio_timestep);
        let indices = self.schedule.adaln_indices(
            step.index,
            layout.row_classes(),
            layout.token_tags(),
            device,
        )?;
        let mut curved = crate::step_curve::StepCurveVelocity::new(&mut model, curve);
        let (video, audio) = curved.forward(&JointStep {
            index: step.index,
            layout: &layout,
            video_rows: &video_input,
            audio_rows: &audio_input,
            adaln_indices: &indices,
            row_timesteps,
        })?;
        drop(curved);
        self.scene_front_applied = model.window_front_applied(step.index);
        self.clean_motion_applied = clean_motion.map_or((0, 0), |_| {
            (step.held_video_latents, step.held_audio_latents)
        });
        self.conditioning_observation = cache.observations.get(&slot).cloned();
        let video = video.narrow(1, layout.num_condition_video_rows(), video_rows)?;
        let audio = audio.narrow(1, layout.num_condition_audio_rows(), audio_rows)?;
        self.prepared = model.into_prepared();
        Ok(H3WindowLatents {
            video: video
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
            audio: audio
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?,
        })
    }

    fn release_prediction(&mut self) -> Result<()> {
        let mapped = self.prepared.take().is_some();
        let active = self.residency.take().is_some();
        if mapped || active {
            crate::dit::release_device_memory(&self.provider.device)?;
        }
        Ok(())
    }

    fn begin_staged_native(&self) -> Result<()> {
        if self.request.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        // Admission credits components left by ordinary resident rendering. Checkpoint-only
        // replay may decode without conditioning or prediction, so reclaim them at this boundary.
        self.provider
            .evict_staged_warm(&mut candle_gen::lock_recover(&self.provider.warm))
    }

    fn decode_window(
        &mut self,
        window: &H3Window,
        latents: &H3WindowLatents,
    ) -> Result<H3WindowDecoded> {
        // Keep the staged decode peak independent of whether denoising was resumed.
        self.release_prediction()?;
        self.verify_unchanged()?;
        self.begin_staged_native()?;
        (self.progress)(Progress::Decoding);
        if self.request.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        self.verify_unchanged()?;
        let geometry = self.geometry_for(window)?;
        let g = geometry.joint;
        let device = &self.provider.device;
        let video = Tensor::from_slice(
            &latents.video,
            (
                1,
                g.num_latent_frames * self.shape.video_rows_per_latent,
                self.shape.video_features,
            ),
            device,
        )?;
        let video = unpatchify_video_rows(
            &video,
            crate::config::LATENT_CHANNELS,
            g.num_latent_frames,
            g.latent_height,
            g.latent_width,
            self.patch,
        )?;
        let vae =
            MiniMaxH3VideoVae::load_decode_only(&self.provider.root, device, self.provider.dtype)?;
        let decoded = vae.decode(&video)?;
        drop((vae, video));
        crate::dit::release_device_memory(device)?;
        let frames = decoded_frames_to_images(&decoded)?;
        drop(decoded);

        if self.request.cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        let audio = Tensor::from_slice(
            &latents.audio,
            (
                1,
                self.shape.audio_channels,
                g.num_audio_latents,
                self.shape.audio_features,
            ),
            device,
        )?
        .transpose(2, 3)?
        .contiguous()?;
        let (config, weights) = self.provider.load_audio_vae()?;
        let vae = crate::audio_vae::MiniMaxH3AudioVae::from_weights(
            &weights,
            &config,
            device,
            self.provider.dtype,
        )?;
        drop(weights);
        let track = vae.decode_audio_track(&audio)?;
        drop((vae, audio));
        crate::dit::release_device_memory(device)?;
        let track = validate_audio_format(crate::pipeline::fit_audio_to_sample_count(
            track,
            &geometry,
            window.decoder_audio_samples(AUDIO_SAMPLE_RATE)?,
        )?)?;
        self.verify_unchanged()?;
        Ok(H3WindowDecoded {
            frames,
            audio: track,
        })
    }
}

impl Drop for Blender<'_> {
    fn drop(&mut self) {
        if let Err(error) = self.release_prediction() {
            tracing::warn!(%error, "minimax-h3: releasing continuous-window device state");
        }
    }
}

impl H3WindowBackend for Blender<'_> {
    fn begin(&mut self, workspace: &Path) -> gen_core::Result<()> {
        let root = workspace.join(CONDITIONING_SPILL);
        reclaim_conditioning_spill(&root)?;
        self.workspace = Some(root);
        Ok(())
    }

    fn extra_workspace_bytes(&self) -> gen_core::Result<u64> {
        Ok(self.workspace_bytes)
    }

    fn verify_unchanged(&self) -> gen_core::Result<()> {
        candle_gen::execution::verify_checkpoint_device_binding(
            &self.provider.device,
            &self.device_binding,
        )?;
        self.seal.verify_unchanged()
    }

    fn conditioning_observation(&self) -> Option<VideoWindowConditioningObservation> {
        self.conditioning_observation.clone()
    }

    fn applied_scene_front(&self, _step: usize) -> bool {
        self.scene_front_applied
    }

    fn applied_clean_motion(&self) -> (usize, usize) {
        self.clean_motion_applied
    }

    fn carry_weights_identity(&self) -> Option<[u8; 32]> {
        Some(self.seal.digest())
    }

    fn geometry(&self, window: &H3Window) -> gen_core::Result<H3CarryGeometry> {
        Ok(self.shape_for(window))
    }

    fn predict(
        &mut self,
        window: &H3Window,
        step: &H3WindowStep,
        latents: &H3WindowLatents,
        scene: Option<&H3WindowScene>,
        clean_motion: Option<&H3WindowLatents>,
    ) -> gen_core::Result<H3WindowLatents> {
        let prediction = self.predict_tensor(window, step, latents, scene, clean_motion)?;
        let phase = match step.phase {
            H3WindowPhase::Early => "early",
            H3WindowPhase::Blend => "blend",
            H3WindowPhase::Scene => "scene",
            H3WindowPhase::Preview => "preview",
            H3WindowPhase::Context => "context",
            H3WindowPhase::FrontTarget => "front_target",
        };
        candle_gen::execution::policy(
            "h3_window_evaluation",
            serde_json::json!({
                "window": window.index, "step": step.index, "phase": phase,
            }),
        );
        let count = self.plan.windows().len();
        let handoff = self.plan.handoff_step();
        let completed = match step.phase {
            H3WindowPhase::Early => Some(window.index * handoff + step.index + 1),
            H3WindowPhase::Blend => Some(count * step.index + window.index + 1),
            H3WindowPhase::Scene
            | H3WindowPhase::Preview
            | H3WindowPhase::Context
            | H3WindowPhase::FrontTarget => None,
        };
        if let Some(completed) = completed {
            (self.progress)(Progress::Step {
                current: completed as u32,
                total: (count * self.schedule.num_steps()) as u32,
            });
        }
        Ok(prediction)
    }

    fn decode(
        &mut self,
        window: &H3Window,
        latents: &H3WindowLatents,
    ) -> gen_core::Result<H3WindowDecoded> {
        Ok(self.decode_window(window, latents)?)
    }
}

/// Reserve disk for each distinct conditioning recipe at the maximum native text capacity.
fn conditioning_workspace_bytes(
    provider: &MiniMaxH3,
    request: &GenerationRequest,
    geometry: &RequestGeometry,
    shape: &H3CarryGeometry,
) -> gen_core::Result<u64> {
    let native = crate::drivers::render_window_plan_for_request_geometry(
        request,
        geometry.width,
        geometry.height,
        geometry.joint.num_frames as u32,
    )?;
    let text = crate::text_encoder::encoder::MAX_TEXT_POSITIONS as u128;
    let hidden = crate::text_encoder::MiniMaxH3TeConfig::from_component_dir(
        &provider.tiers.text_encoder_dir,
    )?
    .hidden_size as u128;
    let condition_video = native.condition_video_tokens as u128;
    let condition_audio = native.condition_audio_rows as u128;
    let packed_rows = text
        + condition_video
        + condition_audio
        + geometry.joint.num_latent_frames as u128 * shape.video_rows_per_latent as u128
        + geometry.joint.num_audio_latents as u128 * shape.audio_channels as u128;
    // Positions are stored as F64, plus packed indices, token tags, and condition spans.
    // The video prefix may also contain a distinct blurred step-curve version.
    let bytes = 4096
        + packed_rows * 40
        + text * hidden * 4
        + condition_video * shape.video_features as u128 * 8
        + condition_audio * shape.audio_features as u128 * 4;
    u64::try_from(bytes).map_err(|_| {
        gen_core::Error::Msg(format!("{MODEL_ID}: conditioning cache estimate overflows"))
    })
}

fn admit_window_memory(pool: &str, required: u64, capacity: Option<u64>) -> gen_core::Result<()> {
    let available = capacity.ok_or_else(|| {
        gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: could not read available {pool} memory for continuous windows"
        ))
    })?;
    if required > available {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: one physical window needs {required} bytes of {pool} memory, {available} available"
        )));
    }
    Ok(())
}

impl MiniMaxH3 {
    pub(super) fn render_windows(
        &self,
        req: &GenerationRequest,
        job: &VideoWindowRequest,
        sink: &mut dyn VideoWindowSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<VideoWindowRun> {
        if req
            .extensions
            .h3
            .as_ref()
            .and_then(|h3| h3.veda.as_ref())
            .is_some_and(|veda| veda.enabled)
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: continuous windows require exact dense attention, disable Veda"
            )));
        }
        if req.active_nag().is_some() {
            return Err(gen_core::Error::Unsupported(
                "minimax-h3: synchronized windows do not support active NAG".into(),
            ));
        }
        let plan = H3WindowPlan::new(req, job)?;
        let local = physical_request(req, &plan, &plan.windows()[0])?;
        self.validate_video_request_mode(&local, true)?;
        let (task, _, resolution) = self.resolve_task_with_resolution(&local)?;
        let geometry = self.request_geometry(&local)?;
        let cfg = self.task_dit_config(task)?;
        if let Some(attention) = req
            .extensions
            .h3
            .as_ref()
            .and_then(|h3| h3.protection.as_deref())
            .and_then(|protection| protection.attention.as_ref())
            .filter(|attention| attention.balance != 1.0)
        {
            validate_scene_attention_layers(&attention.blocks, cfg.num_layers)?;
        }
        let patch @ [pt, ph, pw] = cfg.patch_size;
        let g = geometry.joint;
        if pt != 1
            || ph == 0
            || pw == 0
            || g.latent_height % ph != 0
            || g.latent_width % pw != 0
            || cfg.in_channels != crate::config::LATENT_CHANNELS
            || cfg.audio_in_channels != crate::audio_config::AUDIO_LATENT_CHANNELS
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: checkpoint latent geometry is incompatible with continuous native windows"
            )));
        }
        let shape = H3CarryGeometry {
            width: geometry.width,
            height: geometry.height,
            frames: g.num_frames,
            video_rows_per_latent: (g.latent_height / ph) * (g.latent_width / pw),
            video_features: crate::config::LATENT_CHANNELS * ph * pw,
            audio_channels: AUDIO_OUTPUT_CHANNELS as usize,
            audio_features: crate::audio_config::AUDIO_LATENT_CHANNELS,
        };
        let conditioning_count = job
            .pause_after_window
            .map_or(plan.windows().len(), |index| index + 1);
        let windows = &plan.windows()[..conditioning_count];
        let anchors = has_timeline_anchors(req);
        let unique: std::collections::HashSet<_> = windows
            .iter()
            .map(|window| (window.prompt.as_ref(), window.frames))
            .collect();
        let cache_slots = if anchors { windows.len() } else { unique.len() };
        // With no timeline anchors, windows of the same physical length share reference geometry.
        // The longest prompt bounds the row estimator's prompt sizing for that geometry.
        let mut candidates = Vec::new();
        if anchors {
            candidates.extend(windows);
        } else {
            let mut largest = std::collections::BTreeMap::new();
            for window in windows {
                largest
                    .entry(window.frames)
                    .and_modify(|prior: &mut &H3Window| {
                        if window.prompt.len() > prior.prompt.len() {
                            *prior = window;
                        }
                    })
                    .or_insert(window);
            }
            candidates.extend(largest.into_values());
        }
        let allowance = plan.memory_allowance(shape)?;
        let stream = local
            .memory
            .filter(|memory| memory.stream_transformer_blocks)
            .map(|memory| memory.transformer_window_size.unwrap_or(1));
        let (mut device_base, mut host_base, mut active_conditioning_bytes) = (0, 0, 0);
        for window in candidates {
            let request = physical_request(req, &plan, window)?;
            self.validate_video_request_mode(&request, true)?;
            let physical = self.request_geometry(&request)?;
            device_base = device_base.max(
                crate::memory_strategy::video_estimate(
                    &self.contract,
                    &self.tiers.text_encoder_dir,
                    cfg.hidden_size as u64,
                    &request,
                    plan.schedule().num_evals(),
                    0,
                    stream,
                )?
                .staged_peak,
            );
            host_base = host_base.max(crate::memory_strategy::host_peak_bytes(
                &self.continuity_source,
                (&request).into(),
                stream.is_some(),
            )?);
            active_conditioning_bytes = active_conditioning_bytes.max(
                conditioning_workspace_bytes(self, &request, &physical, &shape)?,
            );
        }
        let workspace_bytes = active_conditioning_bytes
            .checked_mul(cache_slots as u64)
            .ok_or_else(|| {
                gen_core::Error::Msg(format!("{MODEL_ID}: conditioning cache estimate overflows"))
            })?;
        let device_peak = gen_core::checked_byte_total(
            MODEL_ID,
            "continuous window device peak",
            [device_base, allowance.device_bytes],
        )?;
        let host_peak = gen_core::checked_byte_total(
            MODEL_ID,
            "continuous window host peak",
            [
                host_base,
                allowance.host_bytes,
                active_conditioning_bytes,
                active_conditioning_bytes,
            ],
        )?;
        let host_available = gen_core::core_llm::available_host_memory_bytes();
        if self.device.is_cuda() {
            let held = candle_gen::lock_recover(&self.warm).held_bytes();
            let device_available =
                crate::warm::device_free_bytes(&self.device).map(|free| free.saturating_add(held));
            admit_window_memory("CUDA device", device_peak, device_available)?;
            admit_window_memory("host", host_peak, host_available)?;
        } else {
            let unified = gen_core::checked_byte_total(
                MODEL_ID,
                "continuous window unified peak",
                [device_peak, host_peak],
            )?;
            admit_window_memory("unified", unified, host_available)?;
        }
        if let Some(mut admitted) = crate::memory_strategy::active_context() {
            admitted.predicted_peak_bytes = gen_core::checked_byte_total(
                MODEL_ID,
                "continuous window workspace",
                [admitted.predicted_peak_bytes, allowance.device_bytes],
            )?
            .max(device_peak);
            candle_gen::request_scope::admit(self.memory_strategy_safety_check(&admitted))?;
        }
        tracing::info!(
            host_peak,
            device_peak,
            checkpoint_bytes = allowance.checkpoint_bytes,
            conditioning_cache_bytes = workspace_bytes,
            "minimax-h3: bounded continuous-window allowance"
        );
        let seal = self.continuity_weights_seal(task)?;
        let device_binding = candle_gen::execution::checkpoint_device_binding(&self.device)?;
        let identity = checkpoint_identity(
            seal.digest(),
            &device_binding,
            self.dtype,
            self.tier,
            local.memory,
            resolution.checkpoint,
        );
        let mut native = Blender {
            provider: self,
            request: req,
            plan: &plan,
            task,
            geometry,
            shape,
            schedule: crate::denoise::adaln_schedule(plan.schedule())?,
            patch,
            seal: &seal,
            device_binding,
            workspace: None,
            workspace_bytes,
            progress: on_progress,
            residency: None,
            prepared: None,
            conditions: None,
            conditioning_count,
            scene_front_applied: false,
            clean_motion_applied: (0, 0),
            conditioning_observation: None,
        };
        run_windows(&plan, job, identity, &mut native, sink, &req.cancel)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h3_window_checkpoint_rejects_changed_device_or_gemm_policy() {
        use gen_core::window_checkpoint::WindowCheckpointStore;

        let root = tempfile::tempdir().unwrap();
        let slot = "blended-0-2.bin";
        let counts = [2, 1];
        let key = |binding| {
            checkpoint_identity(
                [7; 32],
                binding,
                DType::BF16,
                None,
                None,
                gen_core::H3Checkpoint::Base,
            )
        };
        let original = "cuda:uuid-1:sm_120:reduced_gemm=[false, false, false]";
        let mut store = WindowCheckpointStore::open(
            root.path(),
            "h3-device-binding-test",
            *b"H3WJOIN\x01",
            |name| (name == slot).then_some(Some(counts)),
            None,
            true,
        )
        .unwrap();
        store
            .write(slot, key(original), counts, [&[1.0, 2.0], &[3.0]])
            .unwrap();
        assert!(store.lookup(slot, key(original), counts).unwrap().is_some());
        for changed in [
            "cuda:uuid-2:sm_120:reduced_gemm=[false, false, false]",
            "cuda:uuid-1:sm_100:reduced_gemm=[false, false, false]",
            "cuda:uuid-1:sm_120:reduced_gemm=[true, false, false]",
        ] {
            assert!(
                store.lookup(slot, key(changed), counts).unwrap().is_none(),
                "{changed}"
            );
        }
    }

    #[test]
    fn candle_h3_advertises_continuous_windows_without_weights() {
        let provider = super::super::tests::validator();
        let generator: &dyn Generator = &provider;
        assert!(generator.supports_video_windows());
    }

    #[test]
    fn physical_windows_use_the_planned_canvas_for_geometry_and_admission() {
        let provider = super::super::tests::validator();
        let workspace = tempfile::tempdir().unwrap();
        let job = VideoWindowRequest {
            total_frames: 482,
            window_frames: 192,
            overlap_frames: 39,
            handoff_step: 2,
            blend: gen_core::video_windows::VideoWindowBlend::Linear,
            blend_strength: 1.0,
            seed: 17,
            windows: Vec::new(),
            workspace: workspace.path().to_path_buf(),
            checkpoint_byte_limit: None,
            pause_after_window: None,
            pause_after_blend_step: None,
            require_resume_after_blend_step: None,
            preview_on_pause: false,
        };
        let keyframe = gen_core::Conditioning::Keyframe {
            image: Image {
                width: 36,
                height: 64,
                pixels: vec![0; 36 * 64 * Image::CHANNELS],
            },
            frame_idx: 0,
            strength: 1.0,
        };

        for (requested, canvas, conditioning) in [
            ((0, 0), (768, 1344), vec![keyframe.clone()]),
            ((384, 224), (384, 224), vec![keyframe]),
            ((0, 0), (1344, 768), Vec::new()),
        ] {
            let has_keyframe = !conditioning.is_empty();
            let req = GenerationRequest {
                prompt: "a person standing by a window".into(),
                width: requested.0,
                height: requested.1,
                steps: Some(4),
                conditioning,
                ..Default::default()
            };
            let plan = H3WindowPlan::new(&req, &job).unwrap();
            assert_eq!(plan.canvas(), canvas);
            assert_eq!(plan.windows().len(), 3);
            for window in plan.windows() {
                let local = physical_request(&req, &plan, window).unwrap();
                let expected_keyframes = usize::from(has_keyframe && window.index == 0);
                assert_eq!(local.keyframes().len(), expected_keyframes);
                provider.validate_video_request_mode(&local, true).unwrap();
                let geometry = provider.request_geometry(&local).unwrap();
                assert_eq!((geometry.width, geometry.height), canvas);
                assert_eq!(geometry.joint.num_frames, window.frames);

                // Host admission sizes its media directly from this request. The device estimate
                // uses its packed target and conditioning grids.
                let admission = gen_core_h3::veda::workspace::Request::from(&local);
                assert_eq!((admission.width, admission.height), canvas);
                assert_eq!(admission.frames as usize, window.frames);
                let (target, references) =
                    gen_core_h3::veda::workspace::h3_visual_grids(admission).unwrap();
                assert_eq!(
                    target,
                    [
                        geometry.joint.num_latent_frames as u64,
                        u64::from(canvas.1 / 32),
                        u64::from(canvas.0 / 32),
                    ]
                );
                assert_eq!(references.len(), expected_keyframes);
            }
        }
    }

    #[test]
    fn cached_window_decode_evicts_credited_warm_weights_before_loading_codecs() {
        let source = tempfile::tempdir().unwrap();
        let root = super::super::tests::staged_root(&source);
        let mut provider = MiniMaxH3::load(&LoadSpec::new(WeightsSource::Dir(root))).unwrap();
        provider.device = Device::Cpu;
        let task = MiniMaxH3Task::T2va;
        let seal = provider.continuity_weights_seal(task).unwrap();
        {
            let mut warm = candle_gen::lock_recover(&provider.warm);
            warm.video_vae = Some(Held {
                item: MiniMaxH3VideoVae::retained_slot_fixture().unwrap(),
                bytes: 1024,
            });
        }
        assert_eq!(provider.retained_weight_bytes(), Some(1024));

        let request = GenerationRequest {
            prompt: "cached window".into(),
            width: 384,
            height: 224,
            frames: Some(124),
            steps: Some(2),
            ..Default::default()
        };
        let workspace = tempfile::tempdir().unwrap();
        let job = VideoWindowRequest {
            total_frames: 124,
            window_frames: 124,
            overlap_frames: 39,
            handoff_step: 1,
            blend: gen_core::video_windows::VideoWindowBlend::Linear,
            blend_strength: 1.0,
            seed: 17,
            windows: Vec::new(),
            workspace: workspace.path().to_path_buf(),
            checkpoint_byte_limit: None,
            pause_after_window: None,
            pause_after_blend_step: None,
            require_resume_after_blend_step: None,
            preview_on_pause: false,
        };
        let plan = H3WindowPlan::new(&request, &job).unwrap();
        let geometry = provider.request_geometry(&request).unwrap();
        let shape = H3CarryGeometry {
            width: geometry.width,
            height: geometry.height,
            frames: geometry.joint.num_frames,
            video_rows_per_latent: geometry.joint.latent_height * geometry.joint.latent_width / 4,
            video_features: crate::config::LATENT_CHANNELS * 4,
            audio_channels: AUDIO_OUTPUT_CHANNELS as usize,
            audio_features: crate::audio_config::AUDIO_LATENT_CHANNELS,
        };
        let mut progress_seen = false;
        let mut progress = |event| {
            assert!(matches!(event, Progress::Decoding));
            assert_eq!(provider.retained_weight_bytes(), None);
            progress_seen = true;
            // This observes the actual decode lifecycle without loading either codec.
            request.cancel.cancel();
        };
        let mut backend = Blender {
            provider: &provider,
            request: &request,
            plan: &plan,
            task,
            geometry,
            shape,
            schedule: crate::denoise::adaln_schedule(plan.schedule()).unwrap(),
            patch: [1, 2, 2],
            seal: &seal,
            device_binding: candle_gen::execution::checkpoint_device_binding(&provider.device)
                .unwrap(),
            workspace: None,
            workspace_bytes: 0,
            progress: &mut progress,
            residency: None,
            prepared: None,
            conditions: None,
            conditioning_count: 0,
            scene_front_applied: false,
            clean_motion_applied: (0, 0),
            conditioning_observation: None,
        };
        // The fully cached path calls decode directly after workspace setup, with no prediction
        // or conditioning preparation to reclaim a previous ordinary render's warm components.
        backend.begin(&job.workspace).unwrap();
        assert_eq!(provider.retained_weight_bytes(), Some(1024));
        let cached = H3WindowLatents {
            video: Vec::new(),
            audio: Vec::new(),
        };
        assert!(matches!(
            backend.decode(&plan.windows()[0], &cached),
            Err(gen_core::Error::Canceled)
        ));
        drop(backend);
        assert!(progress_seen);
        assert_eq!(provider.retained_weight_bytes(), None);
    }

    #[test]
    fn continuous_windows_refuse_insufficient_device_and_host_budgets() {
        for pool in ["CUDA device", "host", "unified"] {
            let rejection = admit_window_memory(pool, 100, Some(99)).unwrap_err();
            assert!(rejection.to_string().contains(pool));
            assert!(admit_window_memory(pool, 100, None).is_err());
            assert!(admit_window_memory(pool, 100, Some(100)).is_ok());
        }
    }

    #[test]
    fn protection_checks_the_loaded_checkpoint_layer_count() {
        assert!(validate_scene_attention_layers(&[0, 30, 31], 32).is_ok());
        let mismatch = validate_scene_attention_layers(&[31, 32], 32).unwrap_err();
        assert!(mismatch
            .to_string()
            .contains("selected checkpoint's 32 layers"));
    }

    #[test]
    fn reopening_conditioning_spill_reclaims_owned_slots_only() {
        let workspace = tempfile::tempdir().unwrap();
        let root = workspace.path().join(CONDITIONING_SPILL);
        std::fs::create_dir(&root).unwrap();
        std::fs::write(root.join("0.safetensors"), b"aborted write").unwrap();
        std::fs::write(root.join("123.safetensors"), b"stale").unwrap();
        std::fs::write(root.join("notes.safetensors"), b"unrelated").unwrap();
        let stale = root.join("attempt-0123456789ab");
        std::fs::create_dir(&stale).unwrap();
        std::fs::write(stale.join("0.safetensors"), b"stale attempt").unwrap();
        let unrelated = root.join("attempt-foreign");
        std::fs::create_dir(&unrelated).unwrap();
        std::fs::write(unrelated.join("0.safetensors"), b"unrelated folder").unwrap();
        std::fs::write(workspace.path().join("1.safetensors"), b"outside").unwrap();
        reclaim_conditioning_spill(&root).unwrap();
        assert!(!stale.exists());
        assert!(unrelated.join("0.safetensors").is_file());
        assert!(!root.join("0.safetensors").exists());
        assert!(!root.join("123.safetensors").exists());
        assert!(root.join("notes.safetensors").is_file());
        assert!(workspace.path().join("1.safetensors").is_file());
    }
}
