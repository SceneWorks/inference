//! MLX conditioning, native clean estimates and streaming decode for the LTX-2.3 timeline.

use std::collections::{BTreeMap, HashMap};
use std::fs;

use gen_core_ltx::ltx_windows::{
    run_windows, LtxWindow, LtxWindowBackend, LtxWindowDecoded, LtxWindowLatents, LtxWindowPlan,
    LtxWindowScene, LtxWindowStep,
};
use mlx_gen::driver::DriverEvaluationKind;
use mlx_gen::gen_core::ltx_continuity::{LtxCarryGeometry, LtxCarryStage};
use mlx_gen::gen_core::multistream::ResolvedSchedule;
use mlx_gen::gen_core::phase::ScaleContext;
use mlx_gen::gen_core::video_windows::{
    VideoWindowConditioningObservation, VideoWindowEvaluationPhase, VideoWindowRequest,
    VideoWindowRun, VideoWindowSink,
};
use mlx_gen::gen_core::{Error as GenError, PinnedWeightsFile, Result as GenResult};
use mlx_gen::tiling::TilingConfig;
use sha2::{Digest, Sha256};

use super::conditioning::{EncodedClip, EncodedKeyframe};
use super::*;
use crate::conditioning::{
    apply_denoise_mask, apply_keyframes, unpatchify_grid, I2vConditioning, Keyframe,
    VideoTokenState,
};
use crate::continuity::{audio_grid, read_rows, video_grid, AudioHold, CarryWeights, ExactHold};
use crate::drivers::{LtxMlxAvDistilledDriver, MlxAudioLayout, MlxAvState, MlxVideoLayout};
use crate::pipeline::{append_iclora_clips, resolve_mlx_schedule, DistilledAvConditioning};

#[cfg(feature = "model-inference-proof")]
mod proof;

const STAGING_DIRECTORY: &str = ".mlx-ltx23-conditioning-v1";
const STAGING_FILE_OVERHEAD: u64 = 256 * 1024;
const GIB: u64 = 1 << 30;

impl Ltx {
    pub(super) fn generate_windows(
        &self,
        req: &GenerationRequest,
        job: &VideoWindowRequest,
        sink: &mut dyn VideoWindowSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> GenResult<VideoWindowRun> {
        let weights = self.carry_weights.as_ref().ok_or_else(|| {
            GenError::Unsupported("continuous LTX windows require LTX-2.3 Distilled".into())
        })?;
        let mut plan = LtxWindowPlan::new(req, job)?;
        let mut guide_window = None;
        let mut workspace_bytes = 0u64;
        let mut largest_clip_tokens = 0;
        let mut largest_visual_encode = 0;
        let first = &plan.windows()[0];
        let packed = plan.geometry(first);
        for window in plan.windows() {
            check_cancel(req)?;
            let native = plan.conditioning_for(req, window)?;
            self.validate_request_shape(&native)?;
            if guide_window.is_none() && !native.video_clips().is_empty() {
                guide_window = Some(window.index);
            }
            let bounds = conditioning_sizes(&native, plan.geometry(window), &self.config)?;
            workspace_bytes = workspace_bytes
                .checked_add(bounds.staging_bytes)
                .ok_or_else(|| invalid("conditioning storage size overflows"))?;
            largest_clip_tokens = largest_clip_tokens.max(bounds.clip_tokens);
            largest_visual_encode = largest_visual_encode.max(bounds.visual_encode_bytes);
        }
        check_cancel(req)?;
        let decode_tiling = self.admit_continuous(
            &plan,
            req,
            weights,
            packed,
            largest_clip_tokens,
            largest_visual_encode,
        )?;
        plan.check_workspace(job, workspace_bytes)?;
        plan.bind_conditioning(req)?;
        let device = mlx_rs::Stream::task_local_or_default()
            .get_device()
            .map_err(Error::from)?;
        let device_identity = mlx_gen::memory::checkpoint_device_identity(&device)?;
        let guide_pin = guide_window
            .map(|index| -> GenResult<Option<PinnedWeightsFile>> {
                let native = plan.conditioning_for(req, &plan.windows()[index])?;
                self.validate_for_generate(&native)
            })
            .transpose()?
            .flatten();
        let first = &plan.windows()[0];
        let digest = weights.verified_digest(&req.cancel)?;
        let mut identity = Sha256::new();
        identity.update(b"sceneworks-ltx23-native-windows-mlx-v3");
        identity.update(
            serde_json::to_vec(&device_identity).map_err(|error| invalid(&error.to_string()))?,
        );
        identity.update(digest);
        identity
            .update(format!("{:?}:{:?}:{decode_tiling:?}", self.stat_dt, req.memory).as_bytes());
        if let Some(pin) = guide_pin.as_ref() {
            pin.ensure_unchanged()?;
        }

        let _compile_glue = crate::CompileGlueGuard::enable();
        let mut backend = WindowBackend {
            provider: self,
            request: req,
            plan: &plan,
            weights,
            guide_pin,
            device,
            decode_tiling,
            native_request: plan.conditioning_for(req, first)?,
            stage_through: job.pause_after_window.unwrap_or(plan.windows().len() - 1),
            workspace_bytes,
            staging_root: None,
            staging: None,
            text_owners: Vec::new(),
            visual_recipes: Vec::new(),
            model: None,
            active: None,
            stage1: resolve_mlx_schedule("ltx_windows_stage1", &STAGE1_SIGMAS)?,
            stage2: resolve_mlx_schedule("ltx_windows_stage2", &STAGE2_SIGMAS)?,
            early_steps: job.handoff_step,
            clean_motion: (0, 0),
            scene_applied: false,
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

    fn admit_continuous(
        &self,
        plan: &LtxWindowPlan,
        req: &GenerationRequest,
        weights: &CarryWeights,
        geometry: LtxCarryGeometry,
        largest_clip_tokens: u64,
        largest_visual_encode: u64,
    ) -> GenResult<Option<TilingConfig>> {
        let memory = req.memory.unwrap_or_default();
        let execution = match self.memory_strategy.as_ref() {
            Some(contract) => {
                crate::memory_strategy_2_5::validate_request_memory(contract, &memory)?
            }
            None => crate::memory_strategy_2_5::validate_direct_request_memory(MODEL_ID, &memory)?,
        };
        if execution.stream_blocks && !self.adapters.is_empty() {
            return Err(GenError::Unsupported(
                "LTX-2.3 continuous windows cannot stream transformer blocks with installed adapters".into(),
            ));
        }
        let fallback;
        let assets = if let Some(contract) = self.memory_strategy.as_ref() {
            &contract.asset_facts
        } else {
            fallback = crate::memory_strategy::window_asset_facts(weights.load_spec())?;
            &fallback
        };
        let (_, height, width) = stage_plane(geometry, LtxCarryStage::Stage2);
        let frames = plan
            .windows()
            .iter()
            .map(|w| w.video_latents.len())
            .max()
            .unwrap_or(0) as u64;
        let audio = plan
            .windows()
            .iter()
            .map(|w| w.audio_latents.len())
            .max()
            .unwrap_or(0) as u64;
        let video = frames * height as u64 * width as u64;
        // Stage-one guide tokens consume real transformer work, but are absent in stage two.
        let video_peak = video.max(video / 4 + largest_clip_tokens);
        let tokens = video_peak + audio + (MAX_PROMPT_TOKENS as u64);
        let features = u64::try_from(self.config.inner_dim().max(self.config.audio_inner_dim()))
            .map_err(|_| invalid("invalid transformer width"))?;
        let heads = u64::try_from(
            self.config
                .num_attention_heads
                .max(self.config.audio_num_attention_heads),
        )
        .map_err(|_| invalid("invalid transformer heads"))?;
        // This is an upper bound over the active block: F32 score and softmax buffers plus
        // overlapping Q/K/V, residual, cross-modal and FFN activations. Bound scores at the
        // selected chunk's real limit when that route is configured.
        let square_scores = tokens.saturating_mul(tokens).saturating_mul(heads);
        let scores = execution
            .attention_chunk_size
            .map_or(square_scores, |chunk| square_scores.min(u64::from(chunk)));
        let workspace = scores
            .saturating_mul(8)
            .saturating_add(tokens.saturating_mul(features).saturating_mul(64));
        let transformer = crate::memory_strategy::window_transformer_weight_bound(
            &self.transformer_path,
            assets.transformer_bytes,
            execution.window_size,
            u64::from(crate::memory_strategy::activation_dtype_width(
                weights.load_spec(),
            )),
        )?;
        let adapter_bytes = crate::memory_strategy::window_adapter_bound(
            weights.load_spec(),
            assets.overlay_bytes,
        )?;
        let denoise = transformer
            .saturating_add(adapter_bytes)
            .saturating_add(workspace);
        let audio_decode = if plan.audio_enabled() {
            audio.saturating_mul(1920).saturating_mul(512)
        } else {
            0
        };
        let component_peak = assets
            .conditioning_bytes
            .saturating_add((2 * GIB).max(largest_visual_encode))
            .max(denoise);
        let allowance = plan.memory_allowance()?.combined_bytes();
        let budget = crate::continuity::live_unified_budget()?;
        let needed = component_peak
            .checked_add(allowance)
            .ok_or_else(|| invalid("unified memory allowance overflows"))?;
        if !budget.fits(needed) {
            return Err(GenError::Unsupported(format!(
                "LTX-2.3 windows require up to {needed} unified-memory bytes for the active physical window; {} are available",
                budget.effective_bytes()
            )));
        }
        let decode_budget = budget
            .effective_bytes()
            .saturating_sub(allowance.saturating_add(audio_decode));
        let spatial = crate::memory_strategy::requested_decode_spatial(req)?;
        let frames = i32::try_from(geometry.frames)
            .map_err(|_| invalid("physical frames exceed provider limit"))?;
        Ok(crate::pipeline::window_decode_tiling(
            geometry.height as i32,
            geometry.width as i32,
            frames,
            spatial,
            decode_budget,
        )?)
    }
}

fn check_cancel(req: &GenerationRequest) -> GenResult<()> {
    if req.cancel.is_cancelled() {
        return Err(GenError::Canceled);
    }
    Ok(())
}

fn invalid(message: &str) -> GenError {
    GenError::Msg(format!("LTX-2.3 continuous windows: {message}"))
}

struct ConditioningSizes {
    staging_bytes: u64,
    clip_tokens: u64,
    visual_encode_bytes: u64,
}

fn conditioning_sizes(
    req: &GenerationRequest,
    geometry: LtxCarryGeometry,
    model: &LtxConfig,
) -> GenResult<ConditioningSizes> {
    let text_features = u64::try_from(model.cross_attention_dim)
        .and_then(|video| u64::try_from(model.audio_cross_attention_dim).map(|audio| video + audio))
        .map_err(|_| invalid("invalid text projection shape"))?;
    let keyframes = req
        .conditioning
        .iter()
        .filter(|input| {
            matches!(
                input,
                Conditioning::Keyframe { .. } | Conditioning::Reference { .. }
            )
        })
        .count() as u64;
    let clips = req.video_clips();
    let clip_rows = clips
        .iter()
        .map(|clip| clip.frames.len().div_ceil(TEMPORAL_SCALE as usize))
        .sum::<usize>() as u64;
    // Bound the full fitted clip encoder while retaining the other staged native latents. The
    // full F32 video codec model uses the measured decoder workspace slope as a conservative
    // proxy for the shrinking encoder, and no visual work is charged for unconditioned windows.
    let max_guide_frames = clips
        .iter()
        .map(|clip| clip.frames.len())
        .max()
        .unwrap_or(0);
    let encode_bound = |width, height, frames| {
        crate::pipeline::conservative_video_decode_peak_bytes(width, height, frames)
            .ok_or_else(|| invalid("visual encoder allowance overflows"))
    };
    let image_peak = if keyframes > 0 {
        encode_bound(geometry.width, geometry.height, 1)?
    } else {
        0
    };
    let guide_peak = if max_guide_frames > 0 {
        let frames = u32::try_from(max_guide_frames)
            .map_err(|_| invalid("guide frame count exceeds provider range"))?;
        encode_bound(geometry.width / 2, geometry.height / 2, frames)?
    } else {
        0
    };
    let smaller = geometry.video_plane_values(LtxCarryStage::Stage1)? as u64;
    let larger = geometry.video_plane_values(LtxCarryStage::Stage2)? as u64;
    let staging_bytes = 2 * STAGING_FILE_OVERHEAD
        + (MAX_PROMPT_TOKENS as u64) * text_features * 4
        + keyframes * (smaller + larger) * 4
        + clip_rows * smaller * 4;
    Ok(ConditioningSizes {
        staging_bytes,
        clip_tokens: clip_rows * smaller / LATENT_CHANNELS as u64,
        visual_encode_bytes: image_peak.max(guide_peak),
    })
}

fn stage_plane(geometry: LtxCarryGeometry, stage: LtxCarryStage) -> (usize, usize, usize) {
    let [channels, height, width] = geometry.video_plane_shape(stage);
    (channels, height, width)
}

type KeyframePlacement = (i32, f32);
type ClipPlacement = (i32, f32);

#[derive(Default)]
struct VisualPlacement {
    keyframes: Vec<KeyframePlacement>,
    clips: Vec<ClipPlacement>,
}

struct ActiveConditioning {
    index: usize,
    video_ctx: Array,
    audio_ctx: Array,
    keyframes: Vec<EncodedKeyframe>,
    clips: Vec<EncodedClip>,
    observation: VideoWindowConditioningObservation,
    video_pos: [Array; 2],
    audio_pos: Array,
    rope_epochs: [u64; 2],
}

struct WindowBackend<'a> {
    provider: &'a Ltx,
    request: &'a GenerationRequest,
    plan: &'a LtxWindowPlan,
    weights: &'a CarryWeights,
    guide_pin: Option<PinnedWeightsFile>,
    device: mlx_rs::Device,
    decode_tiling: Option<TilingConfig>,
    native_request: GenerationRequest,
    stage_through: usize,
    workspace_bytes: u64,
    staging_root: Option<PathBuf>,
    staging: Option<tempfile::TempDir>,
    text_owners: Vec<usize>,
    visual_recipes: Vec<VisualPlacement>,
    model: Option<AvDiT>,
    active: Option<ActiveConditioning>,
    stage1: ResolvedSchedule,
    stage2: ResolvedSchedule,
    early_steps: usize,
    clean_motion: (usize, usize),
    scene_applied: bool,
    on_progress: &'a mut dyn FnMut(Progress),
}

impl Drop for WindowBackend<'_> {
    fn drop(&mut self) {
        self.release_model();
    }
}

/// Construct before any codec arrays so cache eviction follows their drop on success or error.
struct DecodeCache;

impl Drop for DecodeCache {
    fn drop(&mut self) {
        mlx_rs::memory::clear_cache();
    }
}

impl WindowBackend<'_> {
    fn release_model(&mut self) {
        let active = self.active.take();
        let model = self.model.take();
        if active.is_some() || model.is_some() {
            drop((active, model));
            mlx_rs::memory::clear_cache();
        }
    }

    fn staged_file(&self, kind: &str, index: usize) -> PathBuf {
        self.staging
            .as_ref()
            .expect("private conditioning stage")
            .path()
            .join(format!("{kind}-{index}.safetensors"))
    }

    fn stage_conditioning(&mut self) -> Result<()> {
        if self.staging.is_some() {
            return Ok(());
        }
        self.staging = Some(
            tempfile::Builder::new().prefix("attempt-").tempdir_in(
                self.staging_root
                    .as_ref()
                    .expect("scheduler opened the job workspace"),
            )?,
        );
        let mut text_recipes = BTreeMap::new();
        {
            let text = self.provider.build_text_encoder()?;
            for window in &self.plan.windows()[..=self.stage_through] {
                check_cancel(self.request)?;
                let mut owner = window.index;
                match text_recipes.entry(window.prompt.clone()) {
                    std::collections::btree_map::Entry::Occupied(entry) => owner = *entry.get(),
                    std::collections::btree_map::Entry::Vacant(entry) => {
                        let (video, audio) =
                            mlx_gen::gen_core::with_prompt_encoding(self.on_progress, || {
                                self.provider.encode_text_context(&text, &window.prompt)
                            })?;
                        mlx_gen::exec_policy::materialize_all([&video, &audio])?;
                        Array::save_safetensors(
                            [("video", &video), ("audio", &audio)],
                            None,
                            self.staged_file("text", owner),
                        )?;
                        entry.insert(owner);
                    }
                }
                self.text_owners.push(owner);
            }
        }
        mlx_rs::memory::clear_cache();

        // Gemma and the request-scoped VAE encoder do not overlap in memory. Only a single
        // window's encoded inputs are materialized when its predictor runs.
        for window in &self.plan.windows()[..=self.stage_through] {
            check_cancel(self.request)?;
            let req = self.plan.conditioning_for(self.request, window)?;
            let (keyframes, clips) = self.provider.stage_visual_conditioning(&req)?;
            let mut placement = VisualPlacement::default();
            let mut entries = Vec::new();
            for (i, (stage1, stage2, frame, strength)) in keyframes.iter().enumerate() {
                entries.push((format!("keyframe-1-{i}"), stage1));
                entries.push((format!("keyframe-2-{i}"), stage2));
                placement.keyframes.push((*frame, *strength));
            }
            for (i, (latent, frame, strength)) in clips.iter().enumerate() {
                entries.push((format!("clip-{i}"), latent));
                placement.clips.push((*frame, *strength));
            }
            if !entries.is_empty() {
                Array::save_safetensors(entries, None, self.staged_file("visual", window.index))?;
            }
            self.visual_recipes.push(placement);
        }
        Ok(())
    }

    fn bind(&mut self, window: &LtxWindow) -> Result<()> {
        if self
            .active
            .as_ref()
            .is_some_and(|active| active.index == window.index)
        {
            return Ok(());
        }
        drop(self.active.take());
        self.stage_conditioning()?;
        self.native_request = self.plan.conditioning_for(self.request, window)?;
        let mut text =
            Array::load_safetensors(self.staged_file("text", self.text_owners[window.index]))?;
        let video_ctx = take_array(&mut text, "video")?;
        let audio_ctx = take_array(&mut text, "audio")?;
        let visual = &self.visual_recipes[window.index];
        let mut images = if visual.keyframes.is_empty() && visual.clips.is_empty() {
            HashMap::new()
        } else {
            Array::load_safetensors(self.staged_file("visual", window.index))?
        };
        let keyframes = visual
            .keyframes
            .iter()
            .enumerate()
            .map(|(i, &(frame, strength))| {
                Ok((
                    take_array(&mut images, &format!("keyframe-1-{i}"))?,
                    take_array(&mut images, &format!("keyframe-2-{i}"))?,
                    frame,
                    strength,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let clips = visual
            .clips
            .iter()
            .enumerate()
            .map(|(i, &(frame, strength))| {
                Ok((
                    take_array(&mut images, &format!("clip-{i}"))?,
                    frame,
                    strength,
                ))
            })
            .collect::<Result<Vec<_>>>()?;

        if self.model.is_none() {
            (self.on_progress)(Progress::Loading(mlx_gen::gen_core::LoadPhase::Renderer));
            self.model = Some(
                self.provider
                    .build_transformer(&self.native_request, self.guide_pin.as_ref())?,
            );
        }
        let model = self.model.as_ref().expect("bound LTX transformer");
        let geometry = self.plan.geometry(window);
        let video_pos = LtxCarryStage::ALL.map(|stage| {
            let (_, height, width) = stage_plane(geometry, stage);
            let frames = window.video_latents.len();
            let values = crate::positions::video_grid_with_intervals(
                frames,
                height,
                width,
                geometry.fps as f32,
                |row| window.video_position_seconds(row),
            );
            Array::from_slice(&values, &[1, 3, (frames * height * width) as i32, 2])
        });
        let rows = window.audio_latents.len();
        let audio_times: Vec<_> = (0..rows)
            .flat_map(|row| window.audio_position_seconds(row))
            .collect();
        let audio_pos = Array::from_slice(&audio_times, &[1, 1, rows as i32, 2]);
        let observation = VideoWindowConditioningObservation {
            checkpoint: "distilled".into(),
            task: match (keyframes.is_empty(), clips.is_empty()) {
                (_, false) => "iclora",
                (false, _) => "keyframes",
                _ => "t2va",
            }
            .into(),
            count: keyframes.len() + clips.len(),
        };
        self.active = Some(ActiveConditioning {
            index: window.index,
            video_ctx,
            audio_ctx,
            keyframes,
            clips,
            observation,
            video_pos,
            audio_pos,
            rope_epochs: [model.next_rope_epoch(), model.next_rope_epoch()],
        });
        Ok(())
    }

    fn report_step(&mut self, window: &LtxWindow, step: &LtxWindowStep) {
        let (offset, early) = match step.stage {
            LtxCarryStage::Stage1 => (0, self.early_steps),
            LtxCarryStage::Stage2 => (STAGE1_SIGMAS.len() - 1, self.early_steps.min(2)),
        };
        let windows = self.plan.windows().len();
        let current = match step.phase {
            VideoWindowEvaluationPhase::Early => window.index * early + step.index + 1,
            VideoWindowEvaluationPhase::Blend => step.index * windows + window.index + 1,
            _ => return,
        };
        (self.on_progress)(Progress::Step {
            current: (offset * windows + current) as u32,
            total: ((STAGE1_SIGMAS.len() + STAGE2_SIGMAS.len() - 2) * windows) as u32,
        });
    }
}

fn take_array(values: &mut HashMap<String, Array>, name: &str) -> Result<Array> {
    values.remove(name).ok_or_else(|| {
        Error::Msg(format!(
            "LTX-2.3 continuous conditioning tensor '{name}' is missing"
        ))
    })
}

fn upload_video(values: &[f32], rows: usize, plane: [usize; 3], dtype: Dtype) -> Result<Array> {
    if values.len() != rows * plane.iter().product::<usize>() {
        return Err(Error::Msg("LTX-2.3 continuous video shape mismatch".into()));
    }
    Ok(video_grid(values, rows, plane)?.as_dtype(dtype)?)
}

fn upload_audio(values: &[f32], rows: usize, dtype: Dtype) -> Result<Array> {
    if values.len() != rows * LtxCarryGeometry::AUDIO_ROW_VALUES {
        return Err(Error::Msg("LTX-2.3 continuous audio shape mismatch".into()));
    }
    Ok(audio_grid(values, rows, AUDIO_LATENT_CHANNELS, AUDIO_MEL_BINS)?.as_dtype(dtype)?)
}

fn stage_index(stage: LtxCarryStage) -> usize {
    usize::from(stage == LtxCarryStage::Stage2)
}

fn video_view(
    video: &Array,
    active: &ActiveConditioning,
    step: &LtxWindowStep,
    plane: [usize; 3],
    motion: Option<&LtxWindowLatents>,
    scene: Option<&LtxWindowScene>,
) -> Result<Option<I2vConditioning>> {
    if active.keyframes.is_empty() && motion.is_none() && scene.is_none() {
        return Ok(None);
    }
    let mut owned = Vec::new();
    for (stage1, stage2, frame, strength) in &active.keyframes {
        let source = if step.stage == LtxCarryStage::Stage1 {
            stage1
        } else {
            stage2
        };
        owned.push((source.as_dtype(video.dtype())?, *frame, *strength));
    }
    if let Some(motion) = motion.filter(|_| step.held_video_latents != 0) {
        owned.push((
            upload_video(&motion.video, step.held_video_latents, plane, video.dtype())?,
            0,
            1.0,
        ));
    }
    if let Some(scene) = scene {
        owned.push((
            upload_video(&scene.video, 1, plane, video.dtype())?,
            scene.target_row as i32,
            scene.strength,
        ));
    }
    let keyframes: Vec<_> = owned
        .iter()
        .map(|(latent, frame, strength)| Keyframe {
            latent,
            frame_idx: *frame,
            strength: *strength,
        })
        .collect();
    let mut view = apply_keyframes(video, &keyframes)?;
    let blended = apply_denoise_mask(video, &view.clean_latent, &view.denoise_mask)?;
    view.latent = ExactHold::new(&view.clean_latent, &view.denoise_mask)?.restore(&blended)?;
    Ok(Some(view))
}

fn prune_staged_conditioning(root: &Path) -> GenResult<()> {
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let owned = entry.file_name().to_str().is_some_and(|name| {
            name.strip_prefix("attempt-").is_some_and(|suffix| {
                suffix.len() == 6 && suffix.bytes().all(|byte| byte.is_ascii_alphanumeric())
            })
        });
        if !owned || !entry.file_type()?.is_dir() {
            return Err(invalid(
                "unexpected entry in the private conditioning workspace",
            ));
        }
        for file in fs::read_dir(entry.path())? {
            let file = file?;
            let staged = file.file_name().to_str().is_some_and(|name| {
                name.strip_prefix("text-")
                    .or_else(|| name.strip_prefix("visual-"))
                    .and_then(|name| name.strip_suffix(".safetensors"))
                    .is_some_and(|index| index.parse::<usize>().is_ok())
            });
            if !staged || !file.file_type()?.is_file() {
                return Err(invalid("unexpected file in a private conditioning attempt"));
            }
            fs::remove_file(file.path())?;
        }
        fs::remove_dir(entry.path())?;
    }
    Ok(())
}

impl LtxWindowBackend for WindowBackend<'_> {
    fn begin(&mut self, workspace: &Path) -> GenResult<()> {
        let root = workspace.join(STAGING_DIRECTORY);
        match fs::create_dir(&root) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                if !fs::symlink_metadata(&root)?.file_type().is_dir()
                    || fs::canonicalize(&root)? != root
                {
                    return Err(invalid("invalid private conditioning workspace"));
                }
                // The shared scheduler owns the workspace lock. Recover space from abandoned
                // provider-owned attempt directories, without touching caller or committed data.
                prune_staged_conditioning(&root)?;
            }
            Err(error) => return Err(error.into()),
        }
        self.staging_root = Some(root);
        Ok(())
    }

    fn extra_workspace_bytes(&self) -> GenResult<u64> {
        Ok(self.workspace_bytes)
    }

    fn verify_unchanged(&self) -> GenResult<()> {
        if mlx_rs::Stream::task_local_or_default()
            .get_device()
            .map_err(Error::from)?
            != self.device
        {
            return Err(invalid(
                "the selected MLX device changed during native window execution",
            ));
        }
        self.weights.verified_digest(&self.request.cancel)?;
        if let Some(pin) = self.guide_pin.as_ref() {
            pin.ensure_unchanged()?;
        }
        Ok(())
    }

    fn predict(
        &mut self,
        window: &LtxWindow,
        step: &LtxWindowStep,
        latents: &LtxWindowLatents,
        clean_motion: Option<&LtxWindowLatents>,
        scene: Option<&LtxWindowScene>,
    ) -> GenResult<LtxWindowLatents> {
        check_cancel(self.request)?;
        self.clean_motion = (0, 0);
        self.scene_applied = false;
        self.bind(window)?;
        let active = self.active.as_ref().expect("bound LTX conditioning");
        let dit = self.model.as_ref().expect("bound LTX transformer");
        let geometry = self.plan.geometry(window);
        let rows = window.video_latents.len();
        let audio_rows = window.audio_latents.len();
        let plane = geometry.video_plane_shape(step.stage);
        let dt = self.provider.stat_dt;
        let video = upload_video(&latents.video, rows, plane, dt)?;
        let audio = upload_audio(&latents.audio, audio_rows, dt)?;
        let video_cond = video_view(&video, active, step, plane, clean_motion, scene)?;
        let audio_hold = clean_motion
            .filter(|_| step.held_audio_latents != 0)
            .map(|motion| AudioHold::window_prefix(&audio, &motion.audio, step.held_audio_latents))
            .transpose()?;
        let audio = audio_hold.as_ref().map_or(&audio, |hold| &hold.latent);
        let audio_layout = Some(MlxAudioLayout::from_array(audio));
        let stage = stage_index(step.stage);
        let positions = &active.video_pos[stage];
        let clips: Vec<_> = if step.stage == LtxCarryStage::Stage1 {
            active
                .clips
                .iter()
                .map(|(latent, frame, strength)| StageClip {
                    stage1: latent,
                    frame_idx: *frame,
                    strength: *strength,
                })
                .collect()
        } else {
            Vec::new()
        };
        let token_view = if clips.is_empty() {
            None
        } else {
            let state = match video_cond.as_ref() {
                Some(view) => VideoTokenState::from_i2v(view, positions)?,
                None => VideoTokenState::base(&video, positions)?,
            };
            Some(append_iclora_clips(
                state,
                &clips,
                geometry.fps as f32,
                window.start_frame,
            )?)
        };
        let shape = [
            1,
            plane[0] as i32,
            rows as i32,
            plane[1] as i32,
            plane[2] as i32,
        ];
        let (layout, native_video, video_pos) = match token_view.as_ref() {
            Some(view) => (
                MlxVideoLayout::Tokens {
                    clean_latent: &view.clean_latent,
                    denoise_mask: &view.denoise_mask,
                },
                &view.latent,
                &view.positions,
            ),
            None => (
                MlxVideoLayout::Grid {
                    shape,
                    i2v: video_cond.as_ref(),
                },
                video_cond.as_ref().map_or(&video, |view| &view.latent),
                positions,
            ),
        };
        let conditioning = DistilledAvConditioning {
            video_ctx: &active.video_ctx,
            audio_ctx: &active.audio_ctx,
            video_pos,
            audio_pos: &active.audio_pos,
            generated_slots: None,
            rope_epoch: Some(active.rope_epochs[stage]),
        };
        let scales = ScaleContext::new().with_pass(stage);
        let table = if stage == 0 {
            &self.stage1
        } else {
            &self.stage2
        };
        if table.step_window(step.index) != Some((step.sigma, step.next_sigma)) {
            return Err(invalid(
                "native step does not match its resolved distilled schedule",
            ));
        }
        #[cfg(feature = "model-inference-proof")]
        let audit = proof::enabled()
            .then(|| proof::Prediction::new(window, step, latents, clean_motion, scene, plane));
        let driver = LtxMlxAvDistilledDriver::new(
            "mlx_ltx_continuous_av",
            table.clone(),
            layout,
            audio_layout,
            |video: &Array, timestep: &Array, audio: Option<(&Array, &Array)>, _, _| {
                let audio = audio.expect("LTX continuous denoise always has native audio");
                #[cfg(feature = "model-inference-proof")]
                if let Some(audit) = audit.as_ref() {
                    audit.observe((video, timestep), audio, &conditioning)?;
                }
                let (video, audio) =
                    conditioning.predict(dit, (video, timestep), audio, Some(&scales), None)?;
                Ok((video, Some(audio)))
            },
        )
        .with_carry(video_cond.is_some(), audio_hold.as_ref())?;
        let state = MlxAvState::av(native_video.clone(), audio.clone());
        let (mut clean_video, clean_audio) =
            driver.evaluate_clean_estimate(&state, step.sigma, DriverEvaluationKind::Trajectory)?;
        if let Some(view) = token_view.as_ref() {
            let indices: Vec<_> = (0..view.target_tokens).collect();
            let target = clean_video
                .take_axis(Array::from_slice(&indices, &[view.target_tokens]), 1)
                .map_err(Error::from)?;
            clean_video = unpatchify_grid(&target, shape[1], shape[2], shape[3], shape[4])?;
        }
        let clean_audio =
            clean_audio.ok_or_else(|| invalid("native clean estimate omitted audio"))?;
        let output = LtxWindowLatents {
            video: read_rows(&clean_video, &(0..rows), &[0, 2, 1, 3, 4])?,
            audio: read_rows(&clean_audio, &(0..audio_rows), &[0, 2, 1, 3])?,
        };
        check_cancel(self.request)?;
        #[cfg(feature = "model-inference-proof")]
        crate::model_inference_device::record_model_inference_device();
        self.clean_motion = (
            video_cond
                .as_ref()
                .and(clean_motion)
                .map_or(0, |_| step.held_video_latents),
            audio_hold.as_ref().map_or(0, |hold| {
                step.held_audio_latents.min(hold.latent.shape()[2] as usize)
            }),
        );
        self.scene_applied = video_cond.is_some() && scene.is_some();
        #[cfg(feature = "model-inference-proof")]
        if let Some(audit) = audit.as_ref() {
            let applied = audit.finish(&output)?;
            self.clean_motion = applied.clean_motion;
            self.scene_applied = applied.scene;
        }
        self.report_step(window, step);
        Ok(output)
    }

    fn conditioning_observation(
        &self,
        window: &LtxWindow,
    ) -> Option<VideoWindowConditioningObservation> {
        self.active
            .as_ref()
            .filter(|active| active.index == window.index)
            .map(|active| active.observation.clone())
    }

    fn upscale_video(&mut self, window: &LtxWindow, clean_video: &[f32]) -> GenResult<Vec<f32>> {
        check_cancel(self.request)?;
        let rows = window.video_latents.len();
        let plane = self
            .plan
            .geometry(window)
            .video_plane_shape(LtxCarryStage::Stage1);
        let video = upload_video(clean_video, rows, plane, self.provider.stat_dt)?;
        let upsampled = crate::upsampler::upsample_latents(
            &video,
            &self.provider.upsampler,
            &self.provider.latent_mean,
            &self.provider.latent_std,
        )?;
        let output = read_rows(&upsampled, &(0..rows), &[0, 2, 1, 3, 4])?;
        #[cfg(feature = "model-inference-proof")]
        crate::model_inference_device::record_model_inference_device();
        Ok(output)
    }

    fn decode(
        &mut self,
        window: &LtxWindow,
        latents: &LtxWindowLatents,
    ) -> GenResult<LtxWindowDecoded> {
        check_cancel(self.request)?;
        #[cfg(feature = "model-inference-proof")]
        proof::decode_memory(window, "start");
        self.release_model();
        let req = self.plan.conditioning_for(self.request, window)?;
        let plane = self
            .plan
            .geometry(window)
            .video_plane_shape(LtxCarryStage::Stage2);
        (self.on_progress)(Progress::Decoding);
        let frames = {
            let _cache = DecodeCache;
            let video = upload_video(
                &latents.video,
                window.video_latents.len(),
                plane,
                self.provider.stat_dt,
            )?;
            #[cfg(feature = "model-inference-proof")]
            if window.index == 0 && proof::enabled() {
                let planes = plane.iter().product::<usize>();
                proof::check_decoder_origin(&video, &latents.video[..planes])?;
            }
            let decoded = crate::pipeline::decode_to_frames_selected(
                &self.provider.vae,
                &video,
                &req.cancel,
                self.decode_tiling,
            )?;
            let frames = mlx_gen::image::u8_frames_to_images(&decoded)?;
            #[cfg(feature = "model-inference-proof")]
            proof::decode_memory(window, "video-readback");
            frames
        };
        check_cancel(&req)?;
        #[cfg(feature = "model-inference-proof")]
        proof::decode_memory(window, "video-released");
        let audio = if self.plan.audio_enabled() {
            let _cache = DecodeCache;
            let audio = upload_audio(
                &latents.audio,
                window.audio_latents.len(),
                self.provider.stat_dt,
            )?;
            let track = crate::pipeline::decode_window_audio_track(
                &self.provider.audio_decoder,
                &self.provider.vocoder,
                &audio,
                self.provider.audio_sample_rate,
                &req.cancel,
            )?;
            #[cfg(feature = "model-inference-proof")]
            proof::decode_memory(window, "audio-readback");
            Some(track)
        } else {
            None
        };
        check_cancel(&req)?;
        #[cfg(feature = "model-inference-proof")]
        {
            proof::decode_memory(window, "released");
            crate::model_inference_device::record_model_inference_device();
        }
        Ok(LtxWindowDecoded { frames, audio })
    }

    fn applied_clean_motion(&self) -> (usize, usize) {
        self.clean_motion
    }

    fn applied_scene_front(&self, _step: &LtxWindowStep) -> bool {
        self.scene_applied
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staged_conditioning_budget_counts_actual_stage_one_guide_tokens() {
        let geometry = LtxCarryGeometry {
            width: 256,
            height: 192,
            frames: 361,
            fps: 24,
        };
        let model = LtxConfig::video_only_defaults();
        let plain = conditioning_sizes(&GenerationRequest::default(), geometry, &model).unwrap();
        let guided = conditioning_sizes(
            &GenerationRequest {
                conditioning: vec![Conditioning::VideoClip {
                    frames: vec![Image::default(); 9],
                    frame_idx: 0,
                    strength: 0.7,
                }],
                ..Default::default()
            },
            geometry,
            &model,
        )
        .unwrap();
        assert_eq!(plain.clip_tokens, 0);
        assert_eq!(plain.visual_encode_bytes, 0);
        assert_eq!(guided.clip_tokens, 24);
        assert!(guided.visual_encode_bytes > 0);
        assert_eq!(guided.staging_bytes - plain.staging_bytes, 24 * 128 * 4);
    }

    #[test]
    fn private_cleanup_preserves_unrecognized_entries() {
        let root = tempfile::tempdir().unwrap();
        let attempt = tempfile::Builder::new()
            .prefix("attempt-")
            .tempdir_in(root.path())
            .unwrap();
        let file = attempt.path().join("external.bin");
        fs::write(&file, b"unowned").unwrap();
        assert!(prune_staged_conditioning(root.path()).is_err());
        assert_eq!(fs::read(file).unwrap(), b"unowned");
    }
}
